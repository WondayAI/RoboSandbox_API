"""Expose the RoboTwin submodule adapter as a standard RoboSandbox_API RPC service.

Run inside the RoboTwin conda/Python environment so external RL or inference
processes can connect over WebSocket without SAPIEN dependencies:

    python adapters/robotwin/serve.py \
      --host 127.0.0.1 --port 19100 \
      --task-config demo_clean \
      --auth-token-file /run/secrets/ctrl.token
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adapters.robotwin.env import DEFAULT_ROBOTWIN_ROOT, RoboTwinEnv  # noqa: E402
from robosandbox_api.base_env.rpc.server import resolve_server_auth_token, serve  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve RoboTwin over RoboSandbox_API RPC")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_ROBOTWIN_ROOT)
    parser.add_argument(
        "--assets-root",
        type=Path,
        default=os.environ.get("ROBOTWIN_ASSETS_PATH"),
    )
    parser.add_argument("--task-config", type=str, default="demo_clean")
    parser.add_argument("--host", type=str, default=os.environ.get("ROBOSANDBOX_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ROBOSANDBOX_PORT", "19100")))
    parser.add_argument("--auth-token", type=str, default=os.environ.get("ROBOSANDBOX_AUTH_TOKEN"))
    parser.add_argument(
        "--auth-token-file",
        type=Path,
        default=os.environ.get("ROBOSANDBOX_AUTH_TOKEN_FILE"),
    )
    parser.add_argument(
        "--require-auth",
        action=argparse.BooleanOptionalAction,
        default=True if os.environ.get("ROBOSANDBOX_REQUIRE_AUTH") == "1" else None,
        help="Refuse to start without an auth token (default: required unless bound to loopback).",
    )
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="Exit cleanly when stdin reaches EOF (for managed parent-process supervision).",
    )
    args = parser.parse_args()

    try:
        auth_token = resolve_server_auth_token(
            host=args.host,
            auth_token=args.auth_token,
            auth_token_file=args.auth_token_file,
            require_auth=args.require_auth,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    env = RoboTwinEnv(
        repo_root=args.repo_root,
        assets_root=args.assets_root,
        task_config=args.task_config,
    )
    serve(
        env,
        host=args.host,
        port=args.port,
        auth_token=auth_token,
        require_auth=args.require_auth,
        main_thread=True,
        parent_watch=args.parent_watch,
        on_ready=lambda url: print(f"[RoboTwin RPC] Ready at {url}", flush=True),
    )


if __name__ == "__main__":
    main()
