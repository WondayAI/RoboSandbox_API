"""Run concurrent rollouts against local RPC services or Kubernetes Pods.

AsyncPodPool assigns one Pod to each active rollout and retries eligible
failures. Configure the pool with explicit URLs or StatefulSet coordinates.

Usage
-----
1. Zero-GPU local self-test (spawns 2 in-process DemoSourceRobotEnv RPC Pods)::

    python demos/consumer/rl/parallel_rollouts.py

2. Against a Kubernetes ``StatefulSet`` + Headless Service::

    python demos/consumer/rl/parallel_rollouts.py \\
      --statefulset-name wondersim-server --headless-service wondersim-headless --replicas 4 \\
      --token-file /run/secrets/sim_auth_token \\
      --task manual_88f3f176_8bf3_4c28_8dca_786b9fa5e170 \\
      --env-cfg pi_x5_mobile --action-type ee --rollouts 8 --steps 5

3. Or pass explicit comma-separated Pod URLs::

    python demos/consumer/rl/parallel_rollouts.py \\
      --urls ws://pod-0:19100,ws://pod-1:19100 --token-file /run/secrets/sim_auth_token \\
      --task manual_88f3f176_8bf3_4c28_8dca_786b9fa5e170 --env-cfg pi_x5_mobile
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from robosandbox_api.base_env.rpc import (  # noqa: E402
    AsyncPodPool,
    PodSlot,
    PoolStats,
    RolloutOutcome,
    statefulset_pod_urls,
)


async def _run_local_demo(num_pods: int, num_rollouts: int, steps: int) -> PoolStats:
    """Zero-GPU local demo spawning in-process DemoSourceRobotEnv RPC Pods."""
    from demos.provider.mock_robot import DemoSourceRobotEnv
    from robosandbox_api.base_env.rpc import RpcEnvServer, ServerConfig

    servers: list[RpcEnvServer] = []
    backends: list[DemoSourceRobotEnv] = []
    for _ in range(num_pods):
        backend = DemoSourceRobotEnv()
        srv = RpcEnvServer(
            backend,
            ServerConfig(
                host="127.0.0.1",
                port=0,
                auth_token="demo-pool-token",
                session_idle_timeout_s=30.0,
                sim_call_timeout_s=10.0,
            ),
        )
        await srv.start()
        backends.append(backend)
        servers.append(srv)

    try:
        async with AsyncPodPool(
            [srv.url for srv in servers],
            auth_token="demo-pool-token",
            quarantine_s=1.0,
        ) as pool:
            stats = PoolStats()
            await asyncio.gather(
                *[
                    pool.run_rollout(
                        episode_idx=i,
                        task_name="align_blocks",
                        action_type="joint",
                        image_encoding="jpeg",
                        max_steps=steps,
                        seed=100 + i,
                        stats=stats,
                    )
                    for i in range(num_rollouts)
                ]
            )
            return stats
    finally:
        for srv in servers:
            await srv.stop()
        for backend in backends:
            backend.close()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Async multi-GPU K8s StatefulSet Pod-Pool RL rollout demo"
    )
    p.add_argument(
        "--urls",
        type=str,
        default="",
        help="Comma-separated Pod WebSocket URLs (overrides --statefulset-name).",
    )
    p.add_argument("--statefulset-name", type=str, default="", help="K8s StatefulSet name")
    p.add_argument(
        "--headless-service",
        type=str,
        default="wondersim-headless",
        help="K8s Headless Service name (default: wondersim-headless)",
    )
    p.add_argument("--namespace", type=str, default=None, help="Optional K8s namespace")
    p.add_argument("--replicas", type=int, default=4, help="StatefulSet replica count")
    p.add_argument("--port", type=int, default=19100, help="SimServer WS port")
    p.add_argument("--token", type=str, default=None, help="Service credential (prefer --token-file)")
    p.add_argument("--token-file", type=str, default=None, help="Path to auth token file")
    p.add_argument("--task", type=str, default="align_blocks", help="Task name")
    p.add_argument("--env-cfg", type=str, default=None, help="Optional env_cfg_type")
    p.add_argument("--action-type", type=str, default="joint", choices=("joint", "ee"))
    p.add_argument("--rollouts", type=int, default=6, help="Total concurrent rollouts")
    p.add_argument("--steps", type=int, default=5, help="Max steps per episode")
    p.add_argument("--local-pods", type=int, default=2, help="Local fake Pods when no URLs given")
    return p.parse_args()


async def _main_async() -> None:
    args = _parse_args()
    token = args.token
    if not token and args.token_file:
        token = Path(args.token_file).read_text(encoding="utf-8").strip()

    urls = [u.strip() for u in args.urls.split(",") if u.strip()]
    if not urls and args.statefulset_name.strip():
        urls = statefulset_pod_urls(
            args.statefulset_name,
            args.headless_service,
            args.replicas,
            namespace=args.namespace,
            port=args.port,
        )

    if not urls:
        print(
            f"[parallel_rollouts] Starting zero-GPU local demo: "
            f"{args.local_pods} Pods, {args.rollouts} concurrent rollouts..."
        )
        stats = await _run_local_demo(args.local_pods, args.rollouts, args.steps)
    else:
        print(
            f"[parallel_rollouts] Connecting AsyncPodPool to {len(urls)} Pods "
            f"for {args.rollouts} rollouts on task={args.task!r}..."
        )
        async with AsyncPodPool(urls, auth_token=token) as pool:
            stats = PoolStats()
            await asyncio.gather(
                *[
                    pool.run_rollout(
                        episode_idx=i,
                        task_name=args.task,
                        env_cfg_type=args.env_cfg,
                        action_type=args.action_type,
                        image_encoding="jpeg",
                        max_steps=args.steps,
                        seed=1000 + i,
                        stats=stats,
                    )
                    for i in range(args.rollouts)
                ]
            )

    print(
        f"[parallel_rollouts] Summary: succeeded={stats.succeeded}/{stats.total_rollouts} "
        f"infra_retries={stats.infra_retries} sim_retries={stats.sim_retries} "
        f"policy_failures={stats.policy_failures} "
        f"dropped_invalid_reward={stats.dropped_invalid_reward}"
    )
    for o in sorted(stats.outcomes, key=lambda x: x.episode_idx):
        print(
            f"  ep={o.episode_idx:02d} pod={o.pod_url} ok={o.ok} "
            f"valid_reward={o.has_valid_reward} score={o.score:.3f} "
            f"steps={o.steps} attempts={o.attempts} wall={o.wall_s:.3f}s"
            + (f" fault={o.fault_owner}/{o.error_code}" if not o.ok else "")
        )


__all__ = ["AsyncPodPool", "PodSlot", "PoolStats", "RolloutOutcome", "statefulset_pod_urls"]

if __name__ == "__main__":
    asyncio.run(_main_async())
