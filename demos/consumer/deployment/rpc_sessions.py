"""Run two slots over async RPC. Omit --url to start a local server."""

import argparse
import asyncio
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from robosandbox_api import RpcEnvServer, ServerConfig, connect_rpc_async, hold_action

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.provider.mock_robot import DemoSourceRobotEnv


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--env-cfg-type")
    args = parser.parse_args()

    token = args.token_file.read_text().strip() if args.token_file else None
    url = args.url
    async with AsyncExitStack() as stack:
        if url is None:
            backend = stack.enter_context(DemoSourceRobotEnv())
            server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0, auth_token=token))
            await server.start()
            stack.push_async_callback(server.stop)
            url = server.url

        async with connect_rpc_async(url, auth_token=token) as env:
            task = args.task or (await env.capabilities())["task_ids"][0]
            await env.create_session(tasks=task, env_cfg_type=args.env_cfg_type, num_envs=2, max_steps=1)
            try:
                await env.reset(seeds=[100, 101])
                observations = (await env.get_obs())["observations"]
                actions = [hold_action(obs, env.action_spec) for obs in observations]
                result = await env.take_action(actions)
                print(task, "Executed", result["executed"])
                print("Scores", (await env.finish())["scores"])
            finally:
                await env.close_session()


if __name__ == "__main__":
    asyncio.run(main())
