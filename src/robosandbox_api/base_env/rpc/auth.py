"""Transport authentication for the RPC control connection."""

from __future__ import annotations

import hmac
from pathlib import Path


def authenticates(presented, expected: str) -> bool:
    return isinstance(presented, str) and hmac.compare_digest(
        presented.encode("utf-8"), expected.encode("utf-8")
    )


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def resolve_server_auth_token(
    *,
    host: str,
    auth_token: str | None = None,
    auth_token_file: str | Path | None = None,
    require_auth: bool | None = None,
) -> str | None:
    """Return the control-plane token for a server, failing closed when one is required.

    ``require_auth=None`` requires a token unless ``host`` is a loopback address.
    Without a token every connection gets the full control role, so an exam
    deployment (examiner and examinee on one endpoint) always needs one.
    """
    token = auth_token or None
    if token is None and auth_token_file is not None:
        token = Path(auth_token_file).read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError(f"auth token file {auth_token_file} is empty")
    required = require_auth if require_auth is not None else host not in _LOOPBACK_HOSTS
    if required and token is None:
        raise ValueError(
            f"RPC server on {host!r} requires an auth token; pass auth_token or "
            "auth_token_file, or require_auth=False for a trusted local run"
        )
    return token
