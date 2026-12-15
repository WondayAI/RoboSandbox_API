"""Exercise synchronous and asynchronous RPC and share an episode by credential.

Run a local service with ``python demos/consumer/deployment/rpc_sessions.py``.
For a running service, pass ``--url`` and ``--token-file``. The rollout
examples require a task with at least two slots. Both clients run in this
process. See ``demos/consumer/evaluation/examiner.py`` for a separate process.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
import time
from pathlib import Path

# Allow running directly from repo checkout without installing.
_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demos.common.episode_loops import (  # noqa: E402
    _dummy_action_from_obs,
    run_closed_book_eval,
    run_rl_rollout,
)
from demos.provider.mock_robot import DemoSourceRobotEnv  # noqa: E402
from robosandbox_api import (  # noqa: E402
    connect_rpc,
    connect_rpc_async,
)
from robosandbox_api.base_env.rpc import RpcEnvServer, ServerConfig  # noqa: E402


async def run_async_rl_sample(
    url: str, auth_token: str | None, task_name: str, env_cfg_type: str = "dual_yam"
) -> None:
    """Async RL consumer using AsyncRpcEnv (same API as sync RpcEnv)."""
    async with connect_rpc_async(url, auth_token=auth_token) as env:
        sess = await env.create_session(
            tasks=task_name,
            env_cfg_type=env_cfg_type,
            num_envs=2,
            terminate_on_success=True,
            image_encoding="jpeg",
            max_steps=3,
            force=True,
        )
        rst = await env.reset(seeds=[201, 202])
        actions = [_dummy_action_from_obs(o) for o in rst["observations"]]
        res = await env.step(actions)
        cam_name, cam = next(iter((res["observations"][0].get("vision") or {}).items()))
        img = cam["color"]
        print(
            f"[AsyncRL] session={sess['session_id']} cam={cam_name} decoded_rgb_shape={img.shape} "
            f"rewards={res.get('rewards')}"
        )
        await env.finish()
        await env.close_session()


def run_linked_exam(url, auth_token, task_name, env_cfg_type):
    from demos.common.episode_loops import run_policy_with_isolated_view
    from robosandbox_api import connect_rpc
    from robosandbox_api.access import exam_view, issue_token

    with connect_rpc(url, auth_token=auth_token) as examiner:
        examiner.create_session(tasks=task_name, env_cfg_type=env_cfg_type, num_envs=1,
                                max_steps=3, force=True)
        examiner.reset(seeds=[1000])
        with exam_view(auth=issue_token(examiner)) as candidate:
            run_policy_with_isolated_view(candidate)
        print("Examiner report", examiner.finish()["summary"])
        examiner.close_session()


def _resolve_task_name(env: object, requested: str | None) -> str:
    if requested:
        return requested
    caps = env.capabilities()  # type: ignore[attr-defined]
    task_ids = caps.get("task_ids") or []
    if not task_ids:
        raise RuntimeError("Environment capabilities() reported no task_ids; pass --task explicitly.")
    return str(task_ids[0])


def _resolve_env_cfg_type(env: object, requested: str | None) -> str:
    if requested:
        return requested
    caps = env.capabilities()  # type: ignore[attr-defined]
    default_cfg = caps.get("default_env_cfg_type")
    if isinstance(default_cfg, str) and default_cfg.strip():
        return default_cfg.strip()
    avail = caps.get("available_env_cfgs")
    if isinstance(avail, list) and avail:
        return str(avail[0])
    return "dual_yam"


def main() -> None:
    parser = argparse.ArgumentParser(description="RoboSandbox_API Remote RPC Demo")
    parser.add_argument("--url", type=str, default=None, help="Existing WS server URL (e.g. ws://127.0.0.1:19100)")
    parser.add_argument("--token", type=str, default=None, help="Service credential (prefer --token-file)")
    parser.add_argument("--token-file", type=Path, default=None, help="Service credential file")
    parser.add_argument("--task", type=str, default=None, help="Task name (auto-picked from capabilities() if omitted)")
    parser.add_argument("--env-cfg-type", type=str, default=None, help="Robot env_cfg_type (auto-discovered if omitted)")
    args = parser.parse_args()

    server: RpcEnvServer | None = None
    thread: threading.Thread | None = None
    url = args.url
    auth_token = (
        args.token.strip()
        if args.token
        else args.token_file.read_text(encoding="utf-8").strip()
        if args.token_file is not None
        else None
    )

    if url is None:
        # Start a local demo RPC server wrapping DemoSourceRobotEnv on an ephemeral port.
        auth_token = auth_token or "demo-examiner-token"
        server = RpcEnvServer(
            DemoSourceRobotEnv(),
            ServerConfig(host="127.0.0.1", port=0, auth_token=auth_token),
        )
        ready_url: list[str] = []
        thread = threading.Thread(
            target=server.serve_forever_main_thread,
            kwargs={"install_signal_handlers": False, "on_ready": ready_url.append},
            daemon=True,
        )
        thread.start()
        deadline = time.monotonic() + 5.0
        while not ready_url and time.monotonic() < deadline:
            time.sleep(0.02)
        if not ready_url:
            raise RuntimeError("local demo RpcEnvServer failed to start")
        url = ready_url[0]
        print(f"=== RPC (local demo server at {url}) ===")
    else:
        print(f"=== RPC (connecting to {url}) ===")

    try:
        print("\n--- Synchronous training ---")
        with connect_rpc(url, auth_token=auth_token) as env:
            task_name = _resolve_task_name(env, args.task)
            env_cfg_type = _resolve_env_cfg_type(env, args.env_cfg_type)
            run_rl_rollout(
                env,
                tasks={task_name: 1, "cover_blocks": 1} if args.url is None else task_name,
                env_cfg_type=env_cfg_type,
                num_envs=None if args.url is None else 2,
                image_encoding="jpeg",
                max_steps=4,
            )

            print("\n--- In-process evaluation via SessionLink ---")
            run_closed_book_eval(
                env,
                task_name=task_name,
                env_cfg_type=env_cfg_type,
                num_envs=2,
                image_encoding="jpeg",
                max_steps=3,
            )

        print("\n--- Asynchronous training ---")
        asyncio.run(run_async_rl_sample(url, auth_token, task_name, env_cfg_type))

        if auth_token is not None:
            run_linked_exam(url, auth_token, task_name, env_cfg_type)
    finally:
        if server is not None:
            server.request_stop()
        if thread is not None:
            thread.join(timeout=5.0)


if __name__ == "__main__":
    main()
