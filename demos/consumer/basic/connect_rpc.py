"""Connect to the running server from demos/provider/serve.py."""

import argparse
from pathlib import Path

from robosandbox_api import connect_rpc, hold_action

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:19100")
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    token = args.token_file.read_text().strip() if args.token_file else None

    with connect_rpc(args.url, auth_token=token) as env:
        print("Tasks", env.capabilities()["task_ids"])
        env.create_session(tasks="align_blocks", action_type="joint", num_envs=1, max_steps=1)
        try:
            env.reset(seeds=[42])
            obs = env.get_obs()["observations"][0]
            env.take_action([hold_action(obs, env.action_spec)])
            print("Scores", env.finish()["scores"])
        finally:
            env.close_session()
