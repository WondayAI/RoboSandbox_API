"""Serve the demo environment on loopback for consumer/basic/connect_rpc.py."""

import argparse
import sys
from pathlib import Path

from robosandbox_api import serve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from demos.provider.mock_robot import DemoSourceRobotEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=19100)
    parser.add_argument("--token-file")
    args = parser.parse_args()
    serve(
        DemoSourceRobotEnv(),
        host="127.0.0.1",
        port=args.port,
        auth_token_file=args.token_file,
        on_ready=lambda url: print("Listening on", url, flush=True),
    )
