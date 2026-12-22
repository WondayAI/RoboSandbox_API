"""Peer Provider 2 (Server side): WebSocket + HTTP probe server & main-thread dispatcher.

Serves either:
- Any :class:`SandboxEnv` (e.g. a :class:`BaseEnv` source adapter) — turning any
  source environment into an isolated RPC service in one line via :func:`serve`.
- Any low-level :class:`SimEnvHandler` that already returns standard Robot Data
  Format v2.0 payloads.

"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import weakref
import inspect
import json
import logging
import queue
import signal
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable
from urllib.parse import urlsplit
from uuid import uuid4

import websockets
from websockets.asyncio.server import Server, ServerConnection
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from robosandbox_api.base_env.protocol import (
    PROTOCOL_VERSION,
    ErrorCode,
    SandboxEnv,
    SandboxError,
)
from robosandbox_api.base_env.rpc.wire import (
    REQUEST_RESPONSE_PAIRS,
    MessageType,
    RpcFrame,
    decode_frame,
    encode_frame,
    normalize_keepalive,
)
from robosandbox_api.base_env.doc import distinct_specs, render_doc
from robosandbox_api.base_env.source import _normalize_finish_result, _normalize_score_result
from robosandbox_api.base_env.types import CreateSessionResult
from robosandbox_api.data_format import robot_description
from ..session import (
    Episode,
    SessionState,
    accepts_env_ids,
    action_env_ids,
    build_session_result,
    expected_episode,
    select_env_ids,
    session_task_specs,
    slot_ids,
    validate_reset,
)
from .auth import authenticates, resolve_server_auth_token

logger = logging.getLogger(__name__)

T = TypeVar("T")
_RequestKey = tuple[str | None, str]
_STOP_SENTINEL = object()


@dataclass
class _Creation:
    """All transports awaiting the same idempotent create request."""

    waiters: int = 0
    config: dict[str, Any] | None = None
    response: bytes | None = None


_HTTP_REASONS = {
    200: "OK",
    204: "No Content",
    404: "Not Found",
    503: "Service Unavailable",
}

_PRE_AUTH_METHODS = frozenset(
    {
        MessageType.HELLO.value,
        MessageType.HEARTBEAT.value,
        MessageType.HEALTH.value,
        MessageType.CLOSE.value,
    }
)

@runtime_checkable
class SimEnvHandler(Protocol):
    """Low-level backend handler contract for multi-session simulator servers.

    ``get_obs``, ``cancel_chunk``, ``get_doc()``, ``get_meta_info(env_ids)`` and
    ``get_robot_description(env_ids)`` are optional. Without the last three, the
    server derives them from the active session's ``task_specs``.
    """

    def get_health(self) -> dict[str, Any]: ...
    def get_capabilities(self) -> dict[str, Any]: ...
    def create_session(self, params: dict[str, Any]) -> dict[str, Any]: ...
    def close_session(self, session_id: str) -> dict[str, Any]: ...
    def reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]: ...
    def take_action(
        self, session_id: str, actions: Any, *, batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]: ...
    def take_action_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]: ...
    def score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]: ...
    def finish(self, session_id: str, *, batch_id: str | None = None) -> dict[str, Any]: ...
    def abort(
        self, session_id: str, *, batch_id: str | None = None, reason: str = ""
    ) -> dict[str, Any]: ...
    def shutdown(self) -> None: ...


class _SandboxEnvHandlerAdapter:
    """Thin adapter exposing any SandboxEnv (e.g. BaseEnv) as a SimEnvHandler."""

    def __init__(self, env: SandboxEnv) -> None:
        self._env = env

    def get_health(self) -> dict[str, Any]:
        return self._env.health()

    def get_capabilities(self) -> dict[str, Any]:
        return self._env.capabilities()

    def get_doc(self) -> str:
        return self._env.get_doc()

    def get_meta_info(self, env_ids: list[int] | None = None) -> list[dict[str, Any]]:
        return [dict(info) for info in self._env.get_meta_info(env_ids)]

    def get_robot_description(self, env_ids: list[int] | None = None) -> list[dict[str, Any]]:
        return [dict(description) for description in self._env.get_robot_description(env_ids)]

    def create_session(self, params: dict[str, Any]) -> dict[str, Any]:
        known = {
            "tasks",
            "task_name",
            "env_cfg_type",
            "num_envs",
            "sensors",
            "reward_mode",
            "image_encoding",
            "jpeg_quality",
            "max_steps",
            "auto_reset",
            "terminate_on_success",
            "output_subdir",
            "force",
        }
        kwargs = {k: v for k, v in params.items() if k in known}
        extra = {k: v for k, v in params.items() if k not in known}
        if extra:
            kwargs["extra"] = extra
        return self._env.create_session(**kwargs)

    def close_session(self, session_id: str) -> dict[str, Any]:
        return self._env.close_session(session_id)

    def reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
        known = {
            "env_ids",
            "seeds",
            "layout_ids",
            "max_steps",
            "record_video",
            "hard_reset",
            "video_tag",
            "batch_id",
        }
        kwargs = {k: v for k, v in params.items() if k in known}
        return self._env.reset(session_id=session_id, **kwargs)

    def take_action(
        self, session_id: str, actions: Any, *, batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        options = {"env_ids": env_ids} if env_ids is not None else {}
        return self._env.take_action(actions, session_id=session_id, batch_id=batch_id, **options)

    def take_action_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        options = {"env_ids": env_ids} if env_ids is not None else {}
        return self._env.take_action_chunk(
            action_chunks, session_id=session_id, batch_id=batch_id, **options
        )

    def get_obs(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        return self._env.get_obs(
            env_ids=env_ids, session_id=session_id, batch_id=batch_id
        )

    def cancel_chunk(
        self,
        session_id: str,
        *,
        env_ids: list[int] | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        return self._env.cancel_chunk(
            env_ids=env_ids, session_id=session_id, batch_id=batch_id
        )

    def score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        options = {"env_ids": env_ids} if env_ids is not None else {}
        return self._env.score(
            final_check=final_check, session_id=session_id, batch_id=batch_id, **options
        )

    def finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        return self._env.finish(session_id=session_id, batch_id=batch_id)

    def abort(
        self, session_id: str, *, batch_id: str | None = None, reason: str = ""
    ) -> dict[str, Any]:
        return self._env.abort(reason=reason, session_id=session_id, batch_id=batch_id)

    def shutdown(self) -> None:
        self._env.close()


def _as_handler(backend: SandboxEnv | SimEnvHandler) -> Any:
    if isinstance(backend, SimEnvHandler):
        return backend
    if isinstance(backend, SandboxEnv):
        return _SandboxEnvHandlerAdapter(backend)
    raise TypeError(
        f"backend must implement SandboxEnv or SimEnvHandler, got {type(backend).__name__}"
    )


class MainThreadDispatcher:
    """Thread-safe FIFO work queue for GPU/Vulkan/Isaac main-thread engines."""

    def __init__(self) -> None:
        self._queue: queue.Queue[Any] = queue.Queue()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._stopped = False
        self._owner_thread_id: int | None = None

    @property
    def owner_thread_id(self) -> int | None:
        return self._owner_thread_id

    def is_owner_thread(self) -> bool:
        return (
            self._owner_thread_id is not None
            and threading.get_ident() == self._owner_thread_id
        )

    def submit(
        self, fn: Callable[..., T], *args: Any, **kwargs: Any
    ) -> concurrent.futures.Future[T]:
        fut: concurrent.futures.Future[T] = concurrent.futures.Future()
        with self._lock:
            if self._stopped:
                fut.set_exception(RuntimeError("main-thread dispatcher is stopped"))
                return fut
            self._queue.put((fn, args, kwargs, fut))
        return fut

    async def run_async(
        self, fn: Callable[..., T], *args: Any, **kwargs: Any
    ) -> T:
        return await asyncio.wrap_future(self.submit(contextvars.copy_context().run, fn, *args, **kwargs))

    def run_once(self, timeout_s: float = 0.1) -> bool:
        if self._owner_thread_id is None:
            self._owner_thread_id = threading.get_ident()
        try:
            item = self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return not self._stop_event.is_set()
        if item is _STOP_SENTINEL:
            return False
        fn, args, kwargs, fut = item
        if fut.set_running_or_notify_cancel():
            try:
                fut.set_result(fn(*args, **kwargs))
            except BaseException as exc:
                fut.set_exception(exc)
        return True

    def run_forever(self, *, poll_interval_s: float = 0.2) -> None:
        self._owner_thread_id = threading.get_ident()
        while not self._stop_event.is_set():
            if not self.run_once(timeout_s=poll_interval_s):
                break
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not _STOP_SENTINEL and not item[3].done():
                item[3].set_exception(
                    RuntimeError("main-thread dispatcher stopped before execution")
                )

    def stop(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            self._stop_event.set()
            self._queue.put(_STOP_SENTINEL)


def _json_http_response(status: int, payload: Mapping[str, Any]) -> Response:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = Headers(
        [("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(body)))]
    )
    return Response(status, _HTTP_REASONS.get(status, "OK"), headers, body)


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 19100
    server_name: str = "robosandbox_server"
    auth_token: str | None = field(default=None, repr=False)
    require_auth: bool | None = None
    ws_ping_interval_s: float | None = 20.0
    ws_ping_timeout_s: float | None = 20.0
    response_cache_size: int = 256
    response_cache_max_bytes: int = 256 * 1024 * 1024
    max_concurrent_requests: int = 64
    session_idle_timeout_s: float | None = None
    session_reap_interval_s: float = 5.0
    sim_call_timeout_s: float | None = None
    # Upper bound for one incoming WebSocket frame (client -> server carries actions only).
    max_message_bytes: int | None = 64 * 1024 * 1024

    def __post_init__(self) -> None:
        self.ws_ping_interval_s, self.ws_ping_timeout_s = normalize_keepalive(
            self.ws_ping_interval_s, self.ws_ping_timeout_s
        )
        if self.max_concurrent_requests < 1:
            raise ValueError(
                f"max_concurrent_requests must be >= 1, got {self.max_concurrent_requests!r}"
            )
        if self.session_idle_timeout_s is not None and self.session_idle_timeout_s <= 0:
            raise ValueError(
                f"session_idle_timeout_s must be > 0 or None, got {self.session_idle_timeout_s!r}"
            )
        if self.session_reap_interval_s <= 0:
            raise ValueError(
                f"session_reap_interval_s must be > 0, got {self.session_reap_interval_s!r}"
            )
        if self.sim_call_timeout_s is not None and self.sim_call_timeout_s <= 0:
            raise ValueError(
                f"sim_call_timeout_s must be > 0 or None, got {self.sim_call_timeout_s!r}"
            )
        if self.max_message_bytes is not None and self.max_message_bytes < 1:
            raise ValueError(
                f"max_message_bytes must be >= 1 or None, got {self.max_message_bytes!r}"
            )
        if self.auth_token is not None and (not isinstance(self.auth_token, str) or not self.auth_token):
            raise ValueError("auth_token must be a non-empty string")
        resolve_server_auth_token(host=self.host, auth_token=self.auth_token, require_auth=self.require_auth)


class RpcEnvServer:
    """WebSocket + HTTP probe RPC server hosting a SandboxEnv or SimEnvHandler."""

    def __init__(
        self,
        backend: SandboxEnv | SimEnvHandler,
        config: ServerConfig | None = None,
        *,
        dispatcher: MainThreadDispatcher | None = None,
    ) -> None:
        self._handler = _as_handler(backend)
        self._session_snapshot = getattr(backend, "_session_snapshot", None)
        self.config = config or ServerConfig()
        self.dispatcher = dispatcher
        self.instance_id = uuid4().hex
        self._started_at = time.monotonic()

        self._server: Server | None = None
        self._bound_port: int | None = None
        self._sim_lock: asyncio.Lock | None = None
        self._sim_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._stop_event: asyncio.Event | None = None
        self._stop_requested: bool = False
        self._bg_loop: asyncio.AbstractEventLoop | None = None

        self._connections: dict[int, Any] = {}
        self._source_state = getattr(backend, "_session", None)
        self._states: dict[str, SessionState] = {}
        self._pending_check = contextvars.ContextVar("pending_check", default=None)
        self._authority = None
        self._authority_lock = threading.Lock()
        # Active sessions -> last activity timestamp (monotonic seconds) for idle reaper
        self._active_sessions: dict[str, float] = {}
        self._sim_inflight_count: int = 0
        self._reaper_task: asyncio.Task[None] | None = None
        self._reaped_sessions_count: int = 0
        self._last_reaped_session_id: str | None = None
        # Sim-call timeout watchdog tracking
        self._hung_sim_future: concurrent.futures.Future[Any] | asyncio.Task[None] | None = None
        self._hung_sim_op: str | None = None
        self._sim_timeout_count: int = 0
        # The service owns accepted requests. Socket loss must not discard the
        # result of an action already running on the simulation thread.
        self._requests: set[asyncio.Task[None]] = set()
        # One replay namespace per grant, separate from full and public calls.
        self._response_cache: OrderedDict[_RequestKey, tuple[tuple[Any, ...], bytes]] = OrderedDict()
        self._cache_bytes: int = 0
        self._inflight: dict[_RequestKey, tuple[tuple[Any, ...], asyncio.Future[bytes]]] = {}
        self._creations: dict[str, _Creation] = {}

    @property
    def url(self) -> str:
        port = self._bound_port if self._bound_port is not None else self.config.port
        return f"ws://{self.config.host}:{port}"

    @property
    def http_base_url(self) -> str:
        port = self._bound_port if self._bound_port is not None else self.config.port
        return f"http://{self.config.host}:{port}"

    # ------------------------------------------------------------------
    # Authentication & least-privilege authorization
    # ------------------------------------------------------------------

    @property
    def _grants(self):
        if self.config.auth_token is None:
            raise SandboxError(ErrorCode.UNAUTHORIZED, "authenticated service required")
        with self._authority_lock:
            if self._authority is None:
                from robosandbox_api import _create_session_authority
                self._authority = _create_session_authority()
            return self._authority

    def _state(self, sid: str) -> SessionState:
        state = self._source_state or self._states.get(sid)
        if state is None or state.config.get("session_id") != sid:
            raise SandboxError(ErrorCode.STALE_EPISODE, "unknown session")
        return state

    def _check_session(self, frame: RpcFrame) -> None:
        # A provider may recycle its ID during force replacement.
        if frame.session_generation is not None:
            state = self._source_state or self._states.get(frame.session_id or "")
            if state is None or state.generation != frame.session_generation:
                raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "session was replaced", retryable=False)

    def _episode(self, sid: str, bid: str | None) -> Episode:
        episode = self._state(sid).require()
        if bid is not None and bid != episode.batch_id:
            raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
        return episode

    def _authorize_frame(self, frame: RpcFrame, ws: ServerConnection) -> Any:
        method = frame.message_type
        secret = frame.payload.pop("auth_token", None)
        session_token = frame.payload.pop("session_token", None)
        control = self.config.auth_token
        connection = self._connections.get(id(ws))
        if method == MessageType.HELLO:
            if frame.payload.get("protocol_version", PROTOCOL_VERSION) != PROTOCOL_VERSION:
                raise SandboxError(ErrorCode.INVALID_FRAME, "unsupported RPC protocol version")
            if session_token is not None:
                if control is None or secret is not None:
                    raise SandboxError(ErrorCode.UNAUTHORIZED, "invalid session credentials")
                connection = self._grants.bind(session_token)
            elif control is None or authenticates(secret, control):
                connection = "full"
            else:
                raise SandboxError(ErrorCode.UNAUTHORIZED, "invalid or missing auth_token")
            self._connections[id(ws)] = connection
        elif connection is None:
            if control is None or authenticates(secret, control):
                connection = "full"
            elif method not in _PRE_AUTH_METHODS:
                raise SandboxError(ErrorCode.UNAUTHORIZED, "authentication required")

        if connection not in (None, "full"):
            connection.authorize_request(frame)
        return connection

    def _build_health_payload(self, *, detailed: bool) -> dict[str, Any]:
        """Return readiness and include backend details on control connections.

        Unauthenticated probes and exam connections see liveness alone, never
        the active session, backend details, or server instance identity.
        """
        raw = self._handler.get_health() or {}
        status = str(raw.get("status", "ready"))
        ok = bool(raw.get("ok", status != "crashed"))
        ready = bool(raw.get("ready", ok and status in {"ready", "busy"}))
        hung = self._hung_sim_future
        sim_hung = hung is not None and not hung.done()
        if sim_hung:
            ok = False
            ready = False
            status = "timeout"
        public = {
            "ok": ok,
            "ready": ready,
            "status": status,
            "protocol_version": PROTOCOL_VERSION,
        }
        if not detailed:
            return public
        details = dict(raw.get("details") or {})
        if self.config.session_idle_timeout_s is not None:
            details["session_idle_timeout_s"] = self.config.session_idle_timeout_s
        if self._reaped_sessions_count > 0:
            details["reaped_sessions"] = self._reaped_sessions_count
            if self._last_reaped_session_id is not None:
                details["last_reaped_session_id"] = self._last_reaped_session_id
        if self.config.sim_call_timeout_s is not None:
            details["sim_call_timeout_s"] = self.config.sim_call_timeout_s
        if self._sim_timeout_count > 0:
            details["sim_timeouts"] = self._sim_timeout_count
        if sim_hung:
            details["sim_call_hung"] = True
            if self._hung_sim_op is not None:
                details["hung_operation"] = self._hung_sim_op
        return {
            **raw,
            **public,
            "server_instance_id": self.instance_id,
            "uptime_s": round(time.monotonic() - self._started_at, 3),
            "details": details,
        }

    def _handle_http_request(
        self, _conn: ServerConnection, request: Request
    ) -> Response | None:
        path = urlsplit(request.path).path
        if path == "/healthz":
            health = self._build_health_payload(detailed=False)
            return _json_http_response(200 if health["ok"] else 503, health)
        if path == "/readyz":
            health = self._build_health_payload(detailed=False)
            return _json_http_response(200 if (health["ok"] and health["ready"]) else 503, health)
        if path == "/favicon.ico":
            return Response(204, "No Content", Headers([]), b"")
        if (request.headers.get("Upgrade") or "").lower() != "websocket":
            if path in ("", "/"):
                return _json_http_response(
                    200,
                    {
                        "service": self.config.server_name,
                        "protocol_version": PROTOCOL_VERSION,
                        "ws_url": self.url,
                        "endpoints": {"healthz": "/healthz", "readyz": "/readyz"},
                        "health": self._build_health_payload(detailed=False),
                    },
                )
            return _json_http_response(404, {"error": "not_found", "path": path})
        return None

    # ------------------------------------------------------------------
    # Simulation dispatch
    # ------------------------------------------------------------------

    def _get_sim_lock(self) -> asyncio.Lock:
        if self._sim_lock is None:
            self._sim_lock = asyncio.Lock()
        return self._sim_lock

    def _get_sim_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._sim_executor is None:
            self._sim_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="robosandbox-sim-worker"
            )
        return self._sim_executor

    @staticmethod
    async def _call_unlocked(fn: Callable[..., Any], sid: str, **kwargs: Any) -> Any:
        """Run observation and cancellation calls without waiting for the simulator lock."""
        if inspect.iscoroutinefunction(fn):
            return await fn(sid, **kwargs)
        return await asyncio.to_thread(fn, sid, **kwargs)

    async def _best_effort_cancel_chunk(
        self,
        session_id: str | None,
        *,
        batch_id: str | None = None,
        generation: str | None = None,
    ) -> None:
        if not session_id:
            return
        cancel_fn = getattr(self._handler, "cancel_chunk", None)
        if not callable(cancel_fn):
            return
        with suppress(Exception):
            timeout = min(1.0, self.config.sim_call_timeout_s or 1.0)
            token = expected_episode.set(generation) if generation is not None else None
            try:
                if inspect.iscoroutinefunction(cancel_fn):
                    if generation is not None:
                        self._state(session_id).require(generation)
                    coro = cancel_fn(session_id, batch_id=batch_id)
                else:
                    def _invoke() -> Any:
                        if generation is not None:
                            self._state(session_id).require(generation)
                        return cancel_fn(session_id, batch_id=batch_id)

                    coro = asyncio.to_thread(_invoke)
                # A blocked cancellation hook must not consume another full
                # simulator timeout before the client receives ENV_TIMEOUT.
                await asyncio.wait_for(coro, timeout=timeout)
            finally:
                if token is not None:
                    expected_episode.reset(token)

    def _check_sim_ready(self) -> None:
        hung = self._hung_sim_future
        if hung is not None:
            if not hung.done():
                raise SandboxError(
                    ErrorCode.ENV_TIMEOUT,
                    "simulator thread is still blocked by a previous timed-out call",
                    details={"hung_operation": self._hung_sim_op},
                )
            self._hung_sim_future = None
            self._hung_sim_op = None

    async def _run_on_sim_thread(
        self,
        fn: Callable[..., Any],
        *args: Any,
        timeout_s: float | None = None,
        action_episode: Episode | None = None,
        creating_session: bool = False,
        replaced: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Execute a handler call on the simulator thread (caller must hold ``_sim_lock``)."""
        self._check_sim_ready()
        op_name = getattr(fn, "__name__", type(fn).__name__)
        check = self._pending_check.get()
        if check and not inspect.iscoroutinefunction(fn):
            original = fn

            def guarded(*params: Any, **options: Any) -> Any:
                check()
                return original(*params, **options)

            fn = guarded

        async def _on_timeout(exc: asyncio.TimeoutError) -> SandboxError:
            self._sim_timeout_count += 1
            if action_episode is not None:
                await self._best_effort_cancel_chunk(
                    action_episode.session_id,
                    batch_id=action_episode.batch_id,
                    generation=action_episode.generation,
                )
            return SandboxError(
                ErrorCode.ENV_TIMEOUT,
                f"simulator call {op_name!r} timed out after {timeout_s}s",
                details={"timeout_s": timeout_s, "operation": op_name},
                # A dispatched action may already have moved the robot.
                retryable=action_episode is None,
            )

        if self.dispatcher is not None:
            raw_fut: concurrent.futures.Future[Any] = self.dispatcher.submit(contextvars.copy_context().run, fn, *args, **kwargs)
            awaitable: asyncio.Future[Any] = asyncio.wrap_future(raw_fut)
        elif inspect.iscoroutinefunction(fn):
            coro = fn(*args, **kwargs)
            if timeout_s is not None:
                try:
                    return await asyncio.wait_for(coro, timeout=timeout_s)
                except asyncio.TimeoutError as exc:
                    raise await _on_timeout(exc) from exc
            return await coro
        else:
            raw_fut = self._get_sim_executor().submit(contextvars.copy_context().run, fn, *args, **kwargs)
            awaitable = asyncio.wrap_future(raw_fut)

        if timeout_s is None:
            result = await awaitable
        else:
            try:
                result = await asyncio.wait_for(asyncio.shield(awaitable), timeout=timeout_s)
            except asyncio.TimeoutError as exc:
                self._hung_sim_future = raw_fut
                self._hung_sim_op = op_name
                loop = asyncio.get_running_loop()

                def _consume_asyncio_exc(f: asyncio.Future[Any]) -> None:
                    if not f.cancelled():
                        try:
                            f.exception()
                        except BaseException:
                            pass

                awaitable.add_done_callback(_consume_asyncio_exc)

                def _on_hung_done(f: concurrent.futures.Future[Any]) -> None:
                    if not f.cancelled():
                        try:
                            f.exception()
                        except BaseException:
                            pass

                    def _clear() -> None:
                        if self._hung_sim_future is f:
                            self._hung_sim_future = None
                            self._hung_sim_op = None

                    try:
                        loop.call_soon_threadsafe(_clear)
                    except RuntimeError:
                        pass

                raw_fut.add_done_callback(_on_hung_done)
                if creating_session:
                    # A timed-out synchronous allocator can still return an ID.
                    # Keep the watchdog active until that allocation is retired.
                    cleanup = asyncio.create_task(self._discard_late_creation(awaitable, replaced))
                    self._requests.add(cleanup)
                    cleanup.add_done_callback(self._requests.discard)
                    self._hung_sim_future = cleanup
                raise await _on_timeout(exc) from exc

        if inspect.isawaitable(result):
            if timeout_s is not None:
                try:
                    return await asyncio.wait_for(result, timeout=timeout_s)
                except asyncio.TimeoutError as exc:
                    raise await _on_timeout(exc) from exc
            return await result
        return result

    @asynccontextmanager
    async def _sim_guard(self) -> AsyncIterator[None]:
        """Serialize simulator mutations with the corresponding session transitions."""
        timeout_s = self.config.sim_call_timeout_s
        lock = self._get_sim_lock()
        self._sim_inflight_count += 1
        try:
            if timeout_s is not None:
                try:
                    await asyncio.wait_for(lock.acquire(), timeout=timeout_s)
                except asyncio.TimeoutError as exc:
                    self._sim_timeout_count += 1
                    raise SandboxError(
                        ErrorCode.ENV_TIMEOUT,
                        f"timed out after {timeout_s}s waiting for simulator lock",
                        details={"timeout_s": timeout_s, "operation": "sim_lock"},
                    ) from exc
            else:
                await lock.acquire()
            try:
                check = self._pending_check.get()
                if check is not None:
                    check()
                # Check the watchdog before retiring any session or episode.
                self._check_sim_ready()
                yield
            finally:
                lock.release()
        finally:
            self._sim_inflight_count = max(0, self._sim_inflight_count - 1)

    async def _call_sim(
        self,
        fn: Callable[..., Any],
        *args: Any,
        episode: Episode | None = None,
        **kwargs: Any,
    ) -> Any:
        async with self._sim_guard():
            if episode is not None:
                # A reset may have reused the batch ID while this call was queued.
                self._state(episode.session_id).require(episode.generation)
            return await self._run_on_sim_thread(
                fn, *args, timeout_s=self.config.sim_call_timeout_s, **kwargs
            )

    def _touch_session(self, session_id: str) -> None:
        if session_id in self._states or (
            self._source_state is not None and self._source_state.config.get("session_id") == session_id
        ):
            self._active_sessions[session_id] = time.monotonic()

    def _forget_session(self, session_id: str) -> None:
        self._active_sessions.pop(session_id, None)
        state = self._states.pop(session_id, None)
        if state is not None:
            state.end()

    async def _close_on_sim_thread(self, sid: str) -> dict[str, Any]:
        return await self._run_on_sim_thread(
            self._handler.close_session, sid,
            timeout_s=self.config.sim_call_timeout_s,
        )

    async def _release_unclaimed(self, sid: str, *, idle: bool = False) -> bool:
        """Forget only confirmed releases. The caller holds the simulator lock."""
        self._active_sessions.setdefault(sid, time.monotonic())
        try:
            # The reaper retries on its next sweep. An undelivered session has
            # no owner to retry, so give a rejected close one more attempt.
            for _ in range(1 if idle else 2):
                if (await self._close_on_sim_thread(sid)).get("ok", True) is True:
                    self._forget_session(sid)
                    return True
            logger.warning("Provider did not confirm close_session(%s)", sid)
        except SandboxError as exc:
            if exc.code is ErrorCode.SESSION_NOT_FOUND:
                self._forget_session(sid)
            else:
                logger.warning("Automatic close_session(%s) failed: %s", sid, exc)
        except Exception:
            logger.exception("Automatic close_session(%s) failed", sid)
        return False

    async def _discard_late_creation(self, future: asyncio.Future[Any], replaced: str | None) -> None:
        """Retire both sides of a timed-out replacement once the simulator is free."""
        try:
            result = await future
        except Exception:
            result = None
        sid = result.get("session_id") if isinstance(result, Mapping) else None
        async with self._get_sim_lock():
            if self._hung_sim_future is not asyncio.current_task():
                return
            self._hung_sim_future = self._hung_sim_op = None
            if replaced is not None and replaced != sid:
                await self._release_unclaimed(replaced)
            if not isinstance(sid, str) or not sid or sid in self._states:
                return
            if self._source_state is not None and self._source_state.config.get("session_id") != sid:
                return
            await self._release_unclaimed(sid)

    async def _discard_creation(self, config: dict[str, Any]) -> None:
        """An owner that never received its session ID cannot release it."""
        sid = config["session_id"]
        async with self._get_sim_lock():
            state = self._source_state or self._states.get(sid)
            if state is None or state.config is not config:
                # Another request may already have replaced even the same ID.
                return
            await self._release_unclaimed(sid)

    async def _reap_idle_session(self, session_id: str, timeout_s: float) -> None:
        lock = self._get_sim_lock()
        if lock.locked() or self._sim_inflight_count > 0:
            return
        hung = self._hung_sim_future
        if hung is not None and not hung.done():
            return
        async with lock:
            last_seen = self._active_sessions.get(session_id)
            if last_seen is None:
                return
            idle_s = time.monotonic() - last_seen
            if idle_s < timeout_s:
                return
            state = self._source_state or self._states.get(session_id)
            if state is not None and state.current is not None and state.config.get("session_id") == session_id:
                await self._best_effort_cancel_chunk(
                    session_id, batch_id=state.current.batch_id, generation=state.current.generation,
                )
            try:
                await self._run_on_sim_thread(
                    self._handler.abort,
                    session_id,
                    batch_id=None,
                    reason="session_idle_timeout",
                    timeout_s=self.config.sim_call_timeout_s,
                )
            except SandboxError as exc:
                if exc.code is ErrorCode.SESSION_NOT_FOUND:
                    self._forget_session(session_id)
                    return
                logger.debug(
                    "Idle-reaper abort(%s) returned non-fatal %s: %s",
                    session_id,
                    exc.code.value,
                    exc.message,
                )
            except Exception:
                logger.exception("Idle-reaper abort(%s) raised unexpected error", session_id)

            if not await self._release_unclaimed(session_id, idle=True):
                return

            self._reaped_sessions_count += 1
            self._last_reaped_session_id = session_id
            logger.warning(
                "Reaped idle zombie session %s after %.1fs without client activity "
                "(timeout=%.1fs; simulator stage kept warm)",
                session_id,
                idle_s,
                timeout_s,
            )

    async def _reaper_loop(self) -> None:
        timeout_s = self.config.session_idle_timeout_s
        if timeout_s is None:
            return
        interval_s = min(self.config.session_reap_interval_s, max(0.05, timeout_s / 4.0))
        try:
            while True:
                await asyncio.sleep(interval_s)
                if not self._active_sessions:
                    continue
                if self._sim_inflight_count > 0 or self._get_sim_lock().locked():
                    continue
                now = time.monotonic()
                expired = [
                    sid
                    for sid, last_seen in list(self._active_sessions.items())
                    if (now - last_seen) >= timeout_s
                ]
                for sid in expired:
                    await self._reap_idle_session(sid, timeout_s)
        except asyncio.CancelledError:
            return

    @staticmethod
    def _reply(
        frame: RpcFrame,
        payload: dict[str, Any] | SandboxError,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
        session_generation: str | None = None,
    ) -> RpcFrame:
        if isinstance(payload, SandboxError):
            message_type = MessageType.ERROR.value
            payload = payload.to_error_payload()
        else:
            message_type = REQUEST_RESPONSE_PAIRS[frame.message_type]
        return RpcFrame(
            message_type=message_type,
            request_id=frame.request_id,
            session_id=frame.session_id if session_id is None else session_id,
            batch_id=frame.batch_id if batch_id is None else batch_id,
            session_generation=session_generation,
            step=frame.step,
            payload=payload,
        )

    async def _encode_reply(
        self, frame: RpcFrame, reply: RpcFrame | None, *, invalidated: str | None = None,
    ) -> bytes:
        if reply is None:
            return b""
        if invalidated and reply.message_type == MessageType.ERROR:
            reply.payload["invalidated"] = invalidated
        creation = None
        if reply.message_type == MessageType.CREATE_SESSION_RESULT:
            creation = self._creations.get(frame.request_id)
            if creation is not None:
                creation.config = self._state(reply.session_id).config
        try:
            data = encode_frame(reply)
            if creation is not None:
                # ws.send completing cannot tell us that the peer accepted the
                # frame. Enforce its receive limit before handing off the ID.
                limit = frame.payload.get("_max_reply_bytes")
                if limit is not None and len(data) > limit:
                    raise SandboxError(ErrorCode.CAPACITY_EXCEEDED, f"RPC response exceeds max_message_bytes={limit}")
                creation.response = data
            return data
        except SandboxError as exc:
            if creation is not None and creation.config is not None:
                await self._discard_creation(creation.config)
                creation.config = None
            # The operation may already have mutated the simulator. Cache a
            # non-retryable response without any provider data or error details.
            if exc.code == ErrorCode.CAPACITY_EXCEEDED:
                failure = SandboxError(exc.code, exc.message)
            else:
                failure = SandboxError(
                    ErrorCode.INVALID_FRAME, "operation failed",
                    fault_owner="sim", retryable=False, has_valid_reward=False,
                )
            error = self._reply(frame, failure)
            if invalidated:
                error.payload["invalidated"] = invalidated
            return encode_frame(error)

    def _session_specs(self, session_id: str | None) -> list[dict[str, Any]]:
        state = self._source_state or self._states.get(session_id or "")
        return session_task_specs(state.config) if state is not None else []

    async def _handler_session_result(
        self, res: dict[str, Any], params: dict[str, Any]
    ) -> CreateSessionResult:
        """Validate standard low-level handler slots and release failed sessions."""
        try:
            specs = session_task_specs(res)
            return build_session_result(res, params, specs)
        except Exception:
            sid = res.get("session_id")
            if isinstance(sid, str) and sid:
                await self._release_unclaimed(sid)
            raise

    def _derived_doc(self, session_id: str | None) -> str:
        specs = distinct_specs(self._session_specs(session_id))
        return render_doc(
            capabilities=self._handler.get_capabilities(),
            task_specs=specs,
            robot=robot_description(specs[0]) if specs else None,
        )

    def _derived_robot(self, session_id: str | None, env_id: int = 0) -> dict[str, Any]:
        specs = self._session_specs(session_id)
        if not specs:
            raise SandboxError(
                ErrorCode.SESSION_NOT_FOUND,
                "create_session() must be called before get_robot_description()",
            )
        if type(env_id) is not int or env_id < 0 or env_id >= len(specs):
            raise SandboxError(ErrorCode.INVALID_FRAME, f"invalid env_id: {env_id!r}")
        return dict(robot_description(specs[env_id]))

    @staticmethod
    def _require_session_id(frame: RpcFrame) -> str:
        sid = frame.payload.get("session_id") or frame.session_id
        if not isinstance(sid, str) or not sid.strip():
            raise SandboxError(
                ErrorCode.SESSION_NOT_FOUND,
                f"{frame.message_type} requires a non-empty session_id",
            )
        return sid

    @staticmethod
    def _optional_batch_id(frame: RpcFrame) -> str | None:
        bid = frame.payload.get("batch_id", frame.batch_id)
        return str(bid) if bid is not None else None

    async def _join_snapshot(self, episode: Episode):
        if self._session_snapshot is None:
            return episode.snapshot
        return await self._call_sim(self._session_snapshot, episode.generation, episode=episode)

    async def _dispatch_frame(self, frame: RpcFrame, *, connection: Any = "full") -> RpcFrame | None:
        mtype = frame.message_type
        if mtype == MessageType.CLOSE.value:
            return None

        if mtype == MessageType.HELLO.value:
            linked = {}
            if connection != "full":
                linked["linked"] = connection.snapshot(await self._join_snapshot(connection.check()))
            return self._reply(
                frame,
                {
                    "ok": True,
                    "server": self.config.server_name,
                    "protocol_version": PROTOCOL_VERSION,
                    "supports_take_action_env_ids": True,
                    "supports_replay_only": True,
                    "supports_creation_ack": True,
                    "server_instance_id": self.instance_id,
                    **linked,
                },
            )
        if mtype == MessageType.SESSION_SNAPSHOT:
            # Only control connections can read unfiltered snapshots. A linked
            # connection receives its public snapshot as part of the handshake.
            if connection != "full":
                raise SandboxError(ErrorCode.UNAUTHORIZED, "control connection required")
            state = self._state(self._require_session_id(frame))
            episode = state.require(frame.payload.get("episode_id"))
            if frame.batch_id != episode.batch_id:
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            return self._reply(frame, await self._join_snapshot(episode))
        if mtype in (MessageType.ISSUE_TOKEN, MessageType.REVOKE_TOKEN):
            if connection != "full" or self.config.auth_token is None:
                raise SandboxError(ErrorCode.UNAUTHORIZED, "authenticated service required")
            if mtype == MessageType.REVOKE_TOKEN:
                self._grants.revoke(frame.payload.get("grant_id"))
                return self._reply(frame, {"ok": True})
            state = self._state(self._require_session_id(frame))
            if state.require().batch_id != frame.batch_id:
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            data = self._grants.issue(state, frame.payload.get("episode_id"),
                                      frame.payload.get("ttl_s"), frame.payload.get("sensors"))
            return self._reply(frame, data)
        if mtype == MessageType.HEARTBEAT.value:
            hb_sid = frame.payload.get("session_id") or frame.session_id
            if connection is not None and isinstance(hb_sid, str) and hb_sid in self._active_sessions:
                self._touch_session(hb_sid)
            return self._reply(frame, {"ok": True})
        if mtype == MessageType.HEALTH.value:
            return self._reply(
                frame,
                self._build_health_payload(detailed=connection == "full"),
            )
        if mtype == MessageType.CAPABILITIES.value:
            caps = dict(self._handler.get_capabilities() or {})
            caps.setdefault("protocol_version", PROTOCOL_VERSION)
            caps.setdefault("server_instance_id", self.instance_id)
            caps["supports_get_obs"] = True
            caps.setdefault(
                "supports_cancel_chunk", callable(getattr(self._handler, "cancel_chunk", None))
            )
            return self._reply(frame, caps)

        if mtype == MessageType.GET_DOC.value:
            get_doc = getattr(self._handler, "get_doc", None)
            if callable(get_doc):
                text = await asyncio.to_thread(get_doc)
            else:
                text = await asyncio.to_thread(self._derived_doc, frame.session_id)
            return self._reply(frame, {"text": str(text)})

        if mtype == MessageType.GET_META_INFO.value:
            specs = self._session_specs(frame.session_id)
            if not specs:
                raise SandboxError(
                    ErrorCode.SESSION_NOT_FOUND,
                    "create_session() must be called before get_meta_info()",
                )
            raw_ids = frame.payload.get("env_ids")
            env_ids = list(range(len(specs))) if raw_ids is None else select_env_ids(raw_ids, len(specs))
            get_meta_info = getattr(self._handler, "get_meta_info", None)
            if callable(get_meta_info):
                metadata = await asyncio.to_thread(get_meta_info, env_ids)
            else:
                metadata = [specs[i].get("metadata") or {} for i in env_ids]
            if not isinstance(metadata, Sequence) or isinstance(metadata, (str, bytes)):
                raise SandboxError(ErrorCode.INTERNAL, "get_meta_info must return a sequence")
            if not all(isinstance(info, Mapping) for info in metadata):
                raise SandboxError(ErrorCode.INTERNAL, "get_meta_info entries must be mappings")
            return self._reply(
                frame,
                {"meta_infos": [dict(info) for info in metadata]},
            )

        if mtype == MessageType.GET_ROBOT_DESCRIPTION.value:
            specs = self._session_specs(frame.session_id)
            if not specs:
                raise SandboxError(
                    ErrorCode.SESSION_NOT_FOUND,
                    "create_session() must be called before get_robot_description()",
                )
            raw_ids = frame.payload.get("env_ids")
            env_ids = list(range(len(specs))) if raw_ids is None else select_env_ids(raw_ids, len(specs))
            describe_robot = getattr(self._handler, "get_robot_description", None)
            if callable(describe_robot):
                descriptions = await asyncio.to_thread(describe_robot, env_ids)
            else:
                descriptions = [
                    await asyncio.to_thread(self._derived_robot, frame.session_id, i)
                    for i in env_ids
                ]
            if not isinstance(descriptions, Sequence) or isinstance(descriptions, (str, bytes)):
                raise SandboxError(ErrorCode.INTERNAL, "get_robot_description must return a sequence")
            if not all(isinstance(description, Mapping) for description in descriptions):
                raise SandboxError(ErrorCode.INTERNAL, "get_robot_description entries must be mappings")
            return self._reply(
                frame,
                {"robot_descriptions": [dict(description) for description in descriptions]},
            )

        if mtype == MessageType.CREATE_SESSION.value:
            params = dict(frame.payload)
            limit = params.pop("_max_reply_bytes", None)
            params.pop("_confirm_delivery", None)
            if limit is not None and (type(limit) is not int or limit < 1):
                raise SandboxError(ErrorCode.INVALID_FRAME, "invalid response byte limit")
            async with self._sim_guard():
                self._check_session(frame)
                # A low-level handler can own several live sessions. Only the
                # explicitly replaced session can be retired by this request.
                replaced = frame.session_id if self._source_state is None and params.get("force") else None
                if replaced is not None:
                    self._state(replaced)
                    self._forget_session(replaced)
                try:
                    res = dict(await self._run_on_sim_thread(
                        self._handler.create_session, params, timeout_s=self.config.sim_call_timeout_s,
                        creating_session=True, replaced=replaced,
                    ))
                except Exception:
                    if replaced is not None and self._hung_sim_future is None:
                        await self._release_unclaimed(replaced)
                    raise
                if self._source_state is None:
                    # Retire the old ID even if the new result is malformed or
                    # collides with another session. Preserve in-place replacements.
                    if replaced is not None and replaced != res.get("session_id"):
                        await self._release_unclaimed(replaced)
                    if res.get("session_id") in self._states:
                        raise SandboxError(ErrorCode.SLOT_BUSY, "handler returned an active session ID")
                    result = await self._handler_session_result(res, params)
                    self._states.setdefault(result["session_id"], SessionState()).create(result)
                    res = dict(result)
            sid = res["session_id"]
            self._touch_session(sid)
            res["sensors"] = asdict(res["sensors"])
            return self._reply(frame, res, session_id=sid, session_generation=self._state(sid).generation)

        if mtype == MessageType.CLOSE_SESSION.value:
            sid = self._require_session_id(frame)
            async with self._sim_guard():
                self._check_session(frame)
                res = dict(await self._close_on_sim_thread(sid))
                if res.get("ok", True) is True:
                    self._forget_session(sid)
            return self._reply(frame, res, session_id=sid)

        if mtype == MessageType.RESET.value:
            sid = self._require_session_id(frame)
            params = {k: v for k, v in frame.payload.items() if k != "session_id"}
            async with self._sim_guard():
                self._check_session(frame)
                state = self._state(sid)
                if self._source_state is None:
                    previous = state.current
                    ids = validate_reset(
                        params, state.config["num_envs"], has_episode=previous is not None,
                    )
                    state.end()
                res = await self._run_on_sim_thread(
                    self._handler.reset, sid, params,
                    timeout_s=self.config.sim_call_timeout_s,
                )
                if self._source_state is None:
                    res = state.reset(
                        dict(res), previous=previous, requested_ids=ids,
                    )
            self._touch_session(sid)
            batch_id = state.require(res["episode_id"]).batch_id
            return self._reply(frame, res, session_id=sid, batch_id=batch_id)

        if mtype in (MessageType.TAKE_ACTION, MessageType.TAKE_ACTION_CHUNK):
            sid = self._require_session_id(frame)
            chunk = mtype == MessageType.TAKE_ACTION_CHUNK
            key = "action_chunks" if chunk else "actions"
            if key not in frame.payload:
                raise SandboxError(ErrorCode.INVALID_ACTION, f"{mtype} payload missing '{key}'")
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            episode = self._episode(sid, bid)
            actions = frame.payload[key]
            ids = action_env_ids(actions, frame.payload.get("env_ids"), episode.num_envs)
            handler = self._handler.take_action_chunk if chunk else self._handler.take_action
            async with self._sim_guard():
                state = self._state(sid)
                state.require(episode.generation)
                if self._source_state is None:
                    actions, options, steps = episode.action_args(
                        actions, ids, ids is None or accepts_env_ids(handler), chunk=chunk,
                    )
                else:
                    options = {"env_ids": ids} if ids is not None else {}
                try:
                    res = await self._run_on_sim_thread(
                        handler, sid, actions, batch_id=bid, action_episode=episode,
                        timeout_s=self.config.sim_call_timeout_s, **options
                    )
                    if self._source_state is None:
                        raw = dict(res)
                        if chunk:
                            res = episode.take_action_chunk(raw, env_ids=ids, steps=steps)
                        else:
                            res = episode.take_action(raw, env_ids=ids)
                except BaseException:
                    if self._source_state is None:
                        # A low-level handler may have already moved the robot.
                        state.retire_for_abort(episode)
                    raise
            self._touch_session(sid)
            return self._reply(frame, res, session_id=sid, batch_id=episode.batch_id)

        if mtype == MessageType.GET_OBS.value:
            get_obs_fn = getattr(self._handler, "get_obs", None)
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            episode = self._episode(sid, bid)
            env_ids = slot_ids(frame.payload.get("env_ids"), episode.num_envs)
            res = None
            if "observations" not in episode.snapshot:
                res = await self._call_sim(get_obs_fn, sid, batch_id=bid, env_ids=env_ids, episode=episode)
            elif callable(get_obs_fn):
                raw = await self._call_unlocked(get_obs_fn, sid, batch_id=bid, env_ids=env_ids)
                res = dict(raw)
            self._state(sid).require(episode.generation)
            if res is None or self._source_state is None:
                res = episode.get_obs(env_ids, res)
            self._touch_session(sid)
            return self._reply(frame, res, session_id=sid, batch_id=episode.batch_id)

        if mtype == MessageType.CANCEL_CHUNK.value:
            cancel_fn = getattr(self._handler, "cancel_chunk", None)
            if not callable(cancel_fn):
                raise SandboxError(
                    ErrorCode.UNSUPPORTED_OPERATION,
                    "this server does not implement cancel_chunk()",
                )
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            episode = self._episode(sid, bid)
            env_ids = slot_ids(frame.payload.get("env_ids"), episode.num_envs)
            raw = await self._call_unlocked(cancel_fn, sid, batch_id=bid, env_ids=env_ids)
            res = dict(raw)
            if not isinstance(res.get("ok"), bool):
                raise SandboxError(ErrorCode.INVALID_FRAME, "cancel_chunk must return a boolean ok")
            batch_id = self._state(sid).require(episode.generation).batch_id
            return self._reply(frame, {"ok": res["ok"]}, session_id=sid, batch_id=batch_id)

        if mtype == MessageType.SCORE.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            final_check = bool(frame.payload.get("final_check", False))
            raw_ids = frame.payload.get("env_ids")
            episode = self._episode(sid, bid)
            num_envs = episode.num_envs
            ids = select_env_ids(raw_ids, num_envs)
            options = {"env_ids": ids} if (ids is not None and self._source_state is not None) else {}
            raw = await self._call_sim(
                self._handler.score,
                sid,
                batch_id=bid,
                final_check=final_check,
                episode=episode,
                **options,
            )
            # Source providers select slots themselves. Handler results are
            # session-wide and must be checked before indexing the subset.
            expected = len(options["env_ids"]) if options else num_envs
            res = dict(_normalize_score_result(raw, expected=expected))
            if ids is not None and self._source_state is None:
                for key in ("scores", "goal_success", "dones", "step_counts", "reward_breakdown"):
                    res[key] = [res[key][i] for i in ids]
            self._touch_session(sid)
            return self._reply(frame, res, session_id=sid)

        if mtype == MessageType.FINISH.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            episode = self._episode(sid, bid)
            num_envs = episode.num_envs
            raw = await self._call_sim(
                self._handler.finish, sid, batch_id=bid, episode=episode
            )
            res = dict(_normalize_finish_result(raw, expected=num_envs, snapshot=episode.snapshot))
            self._touch_session(sid)
            if sid in self._states:
                self._states[sid].end()
            return self._reply(frame, res, session_id=sid)

        if mtype == MessageType.ABORT.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            reason = str(frame.payload.get("reason", ""))
            state = self._state(sid)
            generation, bid = state.abort_target(bid)
            episode = state.current
            # Signal any in-flight take_action_chunk to stop at the next step boundary
            # before waiting on _sim_lock for the abort mutation itself.
            cancel_fn = getattr(self._handler, "cancel_chunk", None)
            if episode is not None and episode.generation == generation and callable(cancel_fn):
                try:
                    await self._call_unlocked(cancel_fn, sid, batch_id=bid)
                except SandboxError as exc:
                    # The chunk may have failed before the signal reached it.
                    # Only the matching retired generation can still be aborted.
                    if exc.code != ErrorCode.STALE_EPISODE or state.current is not None:
                        raise
            async with self._sim_guard():
                if self._state(sid) is not state or state.abort_target(bid) != (generation, bid):
                    raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
                if self._source_state is None and episode is not None:
                    state.retire_for_abort(episode)
                res = dict(await self._run_on_sim_thread(
                    self._handler.abort,
                    sid,
                    batch_id=bid,
                    reason=reason,
                    timeout_s=self.config.sim_call_timeout_s,
                ))
                if self._source_state is None:
                    state.end()
            self._touch_session(sid)
            return self._reply(frame, res, session_id=sid)

        raise SandboxError(
            ErrorCode.UNKNOWN_MESSAGE_TYPE, f"unsupported message_type: {mtype!r}"
        )

    # ------------------------------------------------------------------
    # Request deduplication & WebSocket connection handling
    # ------------------------------------------------------------------

    def _cache_put(self, req_id: _RequestKey, fp: tuple[Any, ...], data: bytes) -> None:
        old = self._response_cache.pop(req_id, None)
        if old is not None:
            self._cache_bytes -= len(old[1])
        if len(data) > self.config.response_cache_max_bytes:
            return
        self._response_cache[req_id] = (fp, data)
        self._cache_bytes += len(data)
        while (
            len(self._response_cache) > self.config.response_cache_size
            or self._cache_bytes > self.config.response_cache_max_bytes
        ):
            _, (_, evicted) = self._response_cache.popitem(last=False)
            self._cache_bytes -= len(evicted)

    async def _handle_decoded_frame(
        self, frame: RpcFrame, ws: ServerConnection
    ) -> bytes | None:
        try:
            connection = self._authorize_frame(frame, ws)
            self._check_session(frame)
            selection = None
            if frame.payload.get("env_ids") is not None:
                if frame.message_type == MessageType.TAKE_ACTION:
                    ids = action_env_ids(frame.payload.get("actions"), frame.payload["env_ids"])
                    selection = None if ids is None else tuple(ids)
                elif frame.message_type == MessageType.TAKE_ACTION_CHUNK:
                    ids = action_env_ids(frame.payload.get("action_chunks"), frame.payload["env_ids"])
                    selection = None if ids is None else tuple(ids)
                elif frame.message_type == MessageType.SCORE:
                    ids = select_env_ids(frame.payload["env_ids"])
                    selection = None if ids is None else tuple(ids)
        except SandboxError as exc:
            return encode_frame(self._reply(frame, exc))

        if frame.message_type == MessageType.CLOSE.value:
            return None

        gate = None if connection in ("full", None) else connection
        generation = gate.generation if gate else frame.payload.get("episode_id")
        key = (gate.grant_id if gate else connection, frame.request_id)
        fp = (frame.message_type, frame.session_id, frame.session_generation, frame.batch_id,
              frame.step, generation, selection)
        if frame.message_type in (
            MessageType.HELLO,
            MessageType.SESSION_SNAPSHOT,
            MessageType.ISSUE_TOKEN,
            MessageType.REVOKE_TOKEN,
            MessageType.HEARTBEAT,
        ):
            # Never put credentials or an initial observation into a replay cache.
            try:
                return await self._encode_reply(frame, await self._dispatch_frame(frame, connection=connection))
            except SandboxError as exc:
                return encode_frame(self._reply(frame, SandboxError(exc.code, exc.message)))

        cached = self._response_cache.get(key)
        inflight = self._inflight.get(key)
        existing = cached or inflight
        if existing is not None and existing[0] != fp:
            error = SandboxError(
                ErrorCode.INVALID_FRAME, f"request_id {frame.request_id!r} reused with different call"
            )
            return encode_frame(self._reply(frame, error))
        if cached is not None:
            self._response_cache.move_to_end(key)
            return cached[1]
        if inflight is not None:
            response = await asyncio.shield(inflight[1])
            if gate:
                try:
                    gate.check()
                except SandboxError as exc:
                    return encode_frame(self._reply(frame, SandboxError(exc.code, exc.message)))
            return response

        if frame.replay_only:
            # The original action may have run even when its reply was evicted.
            error = SandboxError(ErrorCode.STALE_EPISODE, "action result no longer available", retryable=False)
            return encode_frame(self._reply(frame, error))

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bytes] = loop.create_future()
        self._inflight[key] = (fp, fut)
        try:
            # Optional control-only error metadata distinguishes a provider
            # mutation from a rejected request that left the old session live.
            state = None
            if connection == "full" and frame.session_id:
                state = self._source_state or self._states.get(frame.session_id)
                if state is not None and state.config.get("session_id") != frame.session_id:
                    state = None
            config = state.config if state else None
            previous = state.current if state else None
            if generation is None and previous is not None and frame.message_type in (
                MessageType.ABORT, MessageType.CANCEL_CHUNK,
            ):
                # A lock-free cancel can reach the worker after reset has reused
                # the batch ID. Carry the original generation into that worker.
                generation = previous.generation
            try:
                token = expected_episode.set(generation)
                check_token = self._pending_check.set(gate.check if gate else None)
                try:
                    reply = await self._dispatch_frame(frame, connection=connection)
                    if gate and reply is not None and frame.message_type != MessageType.HEALTH.value:
                        ids = frame.payload.get("env_ids") if frame.message_type == MessageType.GET_OBS.value else None
                        reply.payload = gate.project(reply.payload, env_ids=ids)
                finally:
                    expected_episode.reset(token)
                    self._pending_check.reset(check_token)
            except SandboxError as exc:
                reply = self._reply(frame, exc)
            except Exception:
                logger.exception("Unhandled error handling %s", frame.message_type)
                error = SandboxError(ErrorCode.INTERNAL, f"internal server error while handling {frame.message_type}")
                reply = self._reply(frame, error)
            if gate and reply is not None and reply.message_type == MessageType.ERROR:
                reply = self._reply(frame, SandboxError(ErrorCode(reply.payload["code"]), "operation failed"))
            invalidated = None
            if state is not None and frame.session_id is not None:
                if state.config is not config or (
                    self._source_state is None and self._states.get(frame.session_id) is not state
                ):
                    invalidated = "session"
                    if self._source_state and state.config.get("session_id") != frame.session_id:
                        self._active_sessions.pop(frame.session_id, None)
                elif state.current is not previous:
                    invalidated = "episode"
            data = await self._encode_reply(frame, reply, invalidated=invalidated)
            if data:
                self._cache_put(key, fp, data)
            if not fut.done():
                fut.set_result(data)
            return data or None
        finally:
            self._inflight.pop(key, None)
            if not fut.done():
                fut.cancel()

    async def _creation_done(self, frame: RpcFrame, creation: _Creation) -> None:
        creation.waiters -= 1
        if creation.waiters:
            return
        self._creations.pop(frame.request_id, None)
        if creation.config is None:
            return
        # A later replay must never receive a released session ID.
        key = ("full", frame.request_id)
        cached = self._response_cache.get(key)
        if cached is not None and cached[1] is creation.response:
            error = self._reply(frame, SandboxError(ErrorCode.SESSION_NOT_FOUND, "creation expired"))
            self._cache_put(key, cached[0], encode_frame(error))
        await self._discard_creation(creation.config)

    async def _handle_connection(self, ws: ServerConnection) -> None:
        send_lock = asyncio.Lock()
        sem = asyncio.Semaphore(self.config.max_concurrent_requests)
        tasks: set[asyncio.Task[None]] = set()
        pending: dict[str, tuple[RpcFrame, _Creation]] = {}

        async def _send_locked(payload: bytes) -> None:
            async with send_lock:
                await ws.send(payload)

        async def _process_and_reply(frame: RpcFrame) -> None:
            creation = None
            if frame.message_type == MessageType.CREATE_SESSION and self._connections.get(id(ws)) in (None, "full"):
                creation = self._creations.setdefault(frame.request_id, _Creation())
                creation.waiters += 1
            try:
                response_bytes = await self._handle_decoded_frame(frame, ws)
                if not response_bytes:
                    return
                delivery = creation if creation and creation.response is response_bytes else None
                if delivery and frame.payload.get("_confirm_delivery") is True:
                    # A completed send can sit unread past the client deadline.
                    # Keep one waiter per socket until receipt or EOF.
                    if frame.request_id not in pending:
                        pending[frame.request_id] = (frame, delivery)
                        delivery.waiters += 1
                    delivery = None
                await _send_locked(response_bytes)
                if delivery:
                    delivery.config = None  # Legacy peer.
            except ConnectionClosed:
                pass
            finally:
                sem.release()
                if creation is not None:
                    await self._creation_done(frame, creation)

        try:
            async for raw in ws:
                binary = isinstance(raw, (bytes, bytearray, memoryview))
                try:
                    if not binary:
                        raise SandboxError(ErrorCode.INVALID_FRAME, "binary frames required")
                    frame = decode_frame(raw)
                except SandboxError as exc:
                    prefix = "invalid" if binary else "text"
                    err = RpcFrame(
                        message_type=MessageType.ERROR.value,
                        request_id=f"{prefix}-{uuid4().hex[:8]}",
                        payload=exc.to_error_payload(),
                    )
                    await _send_locked(encode_frame(err))
                    continue

                if frame.message_type == MessageType.CLOSE.value:
                    break

                if pending and frame.message_type == MessageType.HEARTBEAT:
                    ack = frame.payload.get("creation_ack")
                    if isinstance(ack, str) and ack in pending:
                        request, creation = pending.pop(ack)
                        creation.config = None
                        await self._creation_done(request, creation)
                        continue

                # Process HELLO inline so authentication completes before
                # any concurrent requests on the same socket are dispatched.
                if frame.message_type == MessageType.HELLO.value:
                    response_bytes = await self._handle_decoded_frame(frame, ws)
                    if response_bytes:
                        await _send_locked(response_bytes)
                    continue

                await sem.acquire()
                task = asyncio.create_task(_process_and_reply(frame))
                tasks.add(task)
                self._requests.add(task)
                task.add_done_callback(self._requests.discard)
                task.add_done_callback(tasks.discard)
        except ConnectionClosed:
            pass
        finally:
            # A reconnect can await the same in-flight result by request ID.
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            for request, creation in pending.values():
                await self._creation_done(request, creation)
            self._connections.pop(id(ws), None)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._server = await websockets.serve(
            self._handle_connection,
            self.config.host,
            self.config.port,
            ping_interval=self.config.ws_ping_interval_s,
            ping_timeout=self.config.ws_ping_timeout_s,
            max_size=self.config.max_message_bytes,
            # Only non-browser clients: reject handshakes that carry an Origin header.
            origins=[None],
            process_request=self._handle_http_request,
        )
        sockets = self._server.sockets
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])
        if self._source_state is not None and self.config.auth_token is not None:
            self._source_state.host = weakref.ref(self)
        if self.config.session_idle_timeout_s is not None and self._reaper_task is None:
            self._reaper_task = asyncio.create_task(self._reaper_loop())

    async def stop(self) -> None:
        if self._authority is not None:
            self._authority.clear()
        if self._source_state is not None:
            self._source_state.host = None
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            try:
                await self._reaper_task
            except asyncio.CancelledError:
                pass
            self._reaper_task = None
        if self._server is not None:
            self._server.close()
            for task in tuple(self._requests):
                task.cancel()
            await self._server.wait_closed()
            self._server = None
        self._response_cache.clear()
        self._cache_bytes = 0
        if self._sim_executor is not None:
            self._sim_executor.shutdown(wait=False)
            self._sim_executor = None

    async def serve_forever(
        self,
        *,
        on_ready: Callable[[str], None] | None = None,
    ) -> None:
        self._bg_loop = asyncio.get_running_loop()
        try:
            await self.start()
            self._stop_event = asyncio.Event()
            if self._stop_requested:
                self._stop_event.set()
            if on_ready is not None:
                on_ready(self.url)
            await self._stop_event.wait()
        finally:
            try:
                await self.stop()
            finally:
                self._bg_loop = None

    def request_stop(self) -> None:
        self._stop_requested = True
        if self._bg_loop is not None and self._stop_event is not None:
            self._bg_loop.call_soon_threadsafe(self._stop_event.set)
        elif self._stop_event is not None:
            self._stop_event.set()
        if self.dispatcher is not None:
            self.dispatcher.stop()

    def serve_forever_main_thread(
        self,
        *,
        install_signal_handlers: bool = True,
        on_ready: Callable[[str], None] | None = None,
    ) -> None:
        """Run asyncio WS/HTTP server on a background thread and sim calls on the main thread."""
        if self.dispatcher is None:
            self.dispatcher = MainThreadDispatcher()

        ready_evt = threading.Event()
        bg_error: list[BaseException] = []

        def _ready(url: str) -> None:
            ready_evt.set()
            if on_ready is not None:
                on_ready(url)

        def _io_thread() -> None:
            try:
                asyncio.run(self.serve_forever(on_ready=_ready))
            except BaseException as exc:
                bg_error.append(exc)
            finally:
                self.dispatcher.stop()
                ready_evt.set()

        thread = threading.Thread(target=_io_thread, name="robosandbox-ws-io", daemon=True)
        thread.start()
        ready_evt.wait()

        prev_handlers: dict[int, Any] = {}
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            def _handle_sig(_signum: int, _frame: Any) -> None:
                self.request_stop()

            for sig in (signal.SIGINT, signal.SIGTERM):
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_sig)

        try:
            self.dispatcher.run_forever()
        finally:
            try:
                self.request_stop()
                thread.join(timeout=5.0)
                if thread.is_alive():
                    raise TimeoutError("RPC server IO thread did not stop within 5s")
                if bg_error:
                    raise bg_error[0]
            finally:
                for sig, prev in prev_handlers.items():
                    signal.signal(sig, prev)
                self._handler.shutdown()


def _start_parent_watcher(
    on_eof: Callable[[], None],
    *,
    stream: Any = None,
) -> threading.Thread:
    """Monitor ``stdin`` (or ``stream``) in a daemon thread; call ``on_eof`` on EOF."""
    target = sys.stdin.buffer if stream is None else stream

    def _watch() -> None:
        try:
            while True:
                chunk = target.read(1)
                if not chunk:
                    break
        except (OSError, ValueError):
            pass
        on_eof()

    thread = threading.Thread(
        target=_watch, name="robosandbox-parent-watch", daemon=True
    )
    thread.start()
    return thread


def serve(
    backend: SandboxEnv | SimEnvHandler,
    *,
    host: str = "127.0.0.1",
    port: int = 19100,
    auth_token: str | None = None,
    auth_token_file: str | Path | None = None,
    require_auth: bool | None = None,
    session_idle_timeout_s: float | None = None,
    sim_call_timeout_s: float | None = None,
    main_thread: bool = True,
    parent_watch: bool = False,
    on_ready: Callable[[str], None] | None = None,
) -> None:
    """Expose any Source environment or SimEnvHandler as a WebSocket RPC service.

    See :func:`resolve_server_auth_token` for when a control token is required.
    """
    server = RpcEnvServer(
        backend,
        ServerConfig(
            host=host,
            port=port,
            auth_token=resolve_server_auth_token(
                host=host,
                auth_token=auth_token,
                auth_token_file=auth_token_file,
                require_auth=require_auth,
            ),
            require_auth=require_auth,
            session_idle_timeout_s=session_idle_timeout_s,
            sim_call_timeout_s=sim_call_timeout_s,
        ),
    )
    if parent_watch:
        _start_parent_watcher(server.request_stop)
    if main_thread:
        server.serve_forever_main_thread(on_ready=on_ready)
    else:
        asyncio.run(server.serve_forever(on_ready=on_ready))


__all__ = [
    "MainThreadDispatcher",
    "RpcEnvServer",
    "ServerConfig",
    "SimEnvHandler",
    "resolve_server_auth_token",
    "serve",
]
