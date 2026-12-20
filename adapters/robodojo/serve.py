"""Expose the official RoboDojo submodule adapter as a standard RoboSandbox_API RPC service.

Run inside the RoboDojo Isaac Sim Python environment (always keeps Isaac Sim /
PhysX on Python's main thread via ``MainThreadDispatcher``):

    python adapters/robodojo/serve.py \
      --host 127.0.0.1 --port 19100 \
      --assets-root /path/to/RoboDojo/Assets \
      --env-cfg-type arx_x5 --device-id 0 --headless \
      --auth-token-file /run/secrets/ctrl.token
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ADAPTER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ADAPTER_DIR.parents[1]
# Running this file puts its directory first on sys.path, where ``env.py`` would
# shadow RoboDojo's ``env`` namespace package. Import the adapter by package path.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _ADAPTER_DIR]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adapters.robodojo.env import DEFAULT_ROBODOJO_ROOT, RoboDojoEnv  # noqa: E402
from robosandbox_api.base_env.rpc.server import resolve_server_auth_token, serve  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve RoboDojo over RoboSandbox_API RPC")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_ROBODOJO_ROOT)
    parser.add_argument("--assets-root", type=Path, default=None)
    parser.add_argument("--env-cfg-type", type=str, default="arx_x5")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--headless", action="store_true", default=True)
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
    # Isaac Sim forwards unrecognized sys.argv entries to Kit, and Kit writes its
    # command line to the Kit log. Keep serve.py options, tokens included, out of it.
    sys.argv = sys.argv[:1]

    try:
        auth_token = resolve_server_auth_token(
            host=args.host,
            auth_token=args.auth_token,
            auth_token_file=args.auth_token_file,
            require_auth=args.require_auth,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    env = RoboDojoEnv(
        repo_root=args.repo_root,
        assets_root=args.assets_root,
        default_env_cfg_type=args.env_cfg_type,
        headless=args.headless,
        device_id=args.device_id,
    )
    serve(
        env,
        host=args.host,
        port=args.port,
        auth_token=auth_token,
        require_auth=args.require_auth,
        main_thread=True,
        parent_watch=args.parent_watch,
        on_ready=lambda url: print(f"[RoboDojo RPC] Ready at {url}", flush=True),
    )


if __name__ == "__main__":
    main()
