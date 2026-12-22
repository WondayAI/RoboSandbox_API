"""Run concurrent episodes on two local RPC servers, explicit URLs or a StatefulSet."""

import argparse
import asyncio
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from robosandbox_api import AsyncPodPool, RpcEnvServer, ServerConfig, statefulset_pod_urls

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.provider.mock_robot import DemoSourceRobotEnv


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--urls", help="Comma-separated RPC URLs")
    target.add_argument("--statefulset-name")
    parser.add_argument("--headless-service", default="wondersim-headless")
    parser.add_argument("--namespace")
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--task", default="align_blocks")
    parser.add_argument("--env-cfg")
    parser.add_argument("--rollouts", type=int, default=6)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()

    if args.rollouts < 1:
        parser.error("--rollouts must be positive")
    token = args.token_file.read_text().strip() if args.token_file else None
    async with AsyncExitStack() as stack:
        if args.urls:
            urls = args.urls.split(",")
        elif args.statefulset_name:
            urls = statefulset_pod_urls(
                args.statefulset_name, args.headless_service, args.replicas, namespace=args.namespace
            )
        else:
            urls = []
            for _ in range(args.replicas):
                env = stack.enter_context(DemoSourceRobotEnv())
                server = RpcEnvServer(env, ServerConfig(host="127.0.0.1", port=0, auth_token=token))
                await server.start()
                stack.push_async_callback(server.stop)
                urls.append(server.url)

        async with AsyncPodPool(urls, auth_token=token) as pool:
            results = await asyncio.gather(
                *(
                    pool.run_rollout(
                        episode_idx=i,
                        task_name=args.task,
                        env_cfg_type=args.env_cfg,
                        seed=100 + i,
                        max_steps=args.steps,
                    )
                    for i in range(args.rollouts)
                )
            )

    for result in results:
        if not result.ok:
            raise RuntimeError(
                f"{args.task} episode {result.episode_idx} on {result.pod_url}: {result.error}"
            )
        print(args.task, result.episode_idx, result.pod_url, "steps", result.steps, "score", result.score)
    print(f"succeeded={len(results)}/{args.rollouts}")


if __name__ == "__main__":
    asyncio.run(main())
