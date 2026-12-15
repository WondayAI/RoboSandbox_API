"""Host one episode locally and pass a short-lived grant to a child via stdin."""

import asyncio
import json
import secrets
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from robosandbox_api import RpcEnvServer, ServerConfig, open_source
from robosandbox_api.access import issue_token, revoke_token

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.provider.mock_robot import DemoSourceRobotEnv


async def examine(env):
    env.create_session(tasks="align_blocks", action_type="joint", max_steps=4)
    try:
        env.reset(seeds=[42])
        auth = issue_token(env, ttl_s=60)
        try:
            await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-I", "-B", str(Path(__file__).with_name("candidate.py"))],
                input=json.dumps(asdict(auth)),
                text=True,
                env={},
                check=True,
                timeout=30,
            )
        finally:
            revoke_token(env, auth.grant_id)
        print("Examiner scores", env.finish()["scores"])
    finally:
        env.close_session()


async def main():
    with open_source(DemoSourceRobotEnv) as env:
        config = ServerConfig(host="127.0.0.1", port=0, auth_token=secrets.token_urlsafe(32))
        server = RpcEnvServer(env, config)
        await server.start()
        try:
            await examine(env)
        finally:
            await server.stop()


if __name__ == "__main__":
    asyncio.run(main())
