"""Short-lived, per-episode credentials. Only the recipient gets the bearer secret."""

from __future__ import annotations

import hashlib
import math
import secrets
import threading
from dataclasses import dataclass, field
from time import monotonic, time

from ..base_env.errors import ErrorCode, SandboxError
from ..base_env.observations import sensor_options
from .gateway import SessionGateway, denied


@dataclass(frozen=True)
class SessionAuth:
    endpoint: str
    token: str = field(repr=False)
    grant_id: str
    expires_at: float


def _digest(secret: str) -> bytes:
    return hashlib.sha256(secret.encode()).digest()


class Grants:
    """One registry per service instance, shared with its trusted Source owner."""

    def __init__(self):
        self._entries: dict[bytes, SessionGateway] = {}
        self._lock = threading.Lock()

    def issue(self, state, generation, ttl_s, sensors):
        if type(ttl_s) not in (int, float) or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise SandboxError(ErrorCode.INVALID_FRAME, "ttl_s must be finite and positive")
        if not generation:
            raise denied()
        gate = SessionGateway(
            state, state.require(generation), sensors, deadline=monotonic() + ttl_s
        )
        token = secrets.token_urlsafe(32)
        with self._lock:
            for key, item in list(self._entries.items()):
                try:
                    item.check()
                except SandboxError:
                    del self._entries[key]
            gate.check()
            self._entries[_digest(token)] = gate
        return dict(token=token, grant_id=gate.grant_id, expires_at=time() + ttl_s)

    def bind(self, token):
        if not isinstance(token, str) or not token:
            raise denied()
        with self._lock:
            gate = self._entries.get(_digest(token))
            if gate is None:
                raise denied()
            gate.check()
            return gate

    def revoke(self, grant_id):
        with self._lock:
            for key, gate in self._entries.items():
                if gate.grant_id == grant_id:
                    gate.revoked = True
                    del self._entries[key]
                    break

    def clear(self):
        with self._lock:
            for gate in self._entries.values():
                gate.revoked = True
            self._entries.clear()


def _host(env):
    ref = getattr(env._session, "host", None)
    host = ref() if ref else None
    if host is None:
        raise SandboxError(
            ErrorCode.UNSUPPORTED_OPERATION, "serve the Source instance with authentication first"
        )
    return host


def issue_token(env, *, ttl_s=900, sensors=None, endpoint=None) -> SessionAuth:
    """Issue on a hosted Source instance or the current RPC/Docker control connection."""
    if hasattr(env, "_async"):
        return env._run(
            issue_token_async(env._async, ttl_s=ttl_s, sensors=sensors, endpoint=endpoint)
        )
    host = _host(env)
    episode = env._session.require()
    data = host._grants.issue(env._session, episode.generation, ttl_s, sensors)
    return SessionAuth(endpoint or host.url, **data)


def revoke_token(env, grant_id: str) -> None:
    if hasattr(env, "_async"):
        env._run(revoke_token_async(env._async, grant_id))
    else:
        _host(env)._grants.revoke(grant_id)


async def issue_token_async(env, *, ttl_s=900, sensors=None, endpoint=None) -> SessionAuth:
    from ..base_env.rpc.wire import MessageType

    episode = env._session.require()
    frame = await env._request(
        MessageType.ISSUE_TOKEN,
        dict(ttl_s=ttl_s, sensors=sensor_options(sensors), episode_id=episode.generation),
        session_id=episode.session_id,
        batch_id=episode.batch_id,
    )
    return SessionAuth(endpoint or env.config.url, **frame.payload)


async def revoke_token_async(env, grant_id: str) -> None:
    from ..base_env.rpc.wire import MessageType

    await env._request(MessageType.REVOKE_TOKEN, {"grant_id": grant_id})
