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
from collections.abc import Callable, Mapping, Sequence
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
    FaultOwner,
    SandboxEnv,
    SandboxError,
    classify_error_code,
)
from robosandbox_api.base_env.rpc.wire import (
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
    SessionState,
    action_env_ids,
    build_session_result,
    expected_episode,
    select_env_ids,
    session_task_specs,
)
from .auth import authenticates, resolve_server_auth_token

logger = logging.getLogger(__name__)

T = TypeVar("T")
_RequestKey = tuple[str | None, str]
_STOP_SENTINEL = object()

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
        self._hung_sim_future: concurrent.futures.Future[Any] | None = None
        self._hung_sim_op: str | None = None
        self._sim_timeout_count: int = 0
        # The service owns accepted requests. Socket loss must not discard the
        # result of an action already running on the simulation thread.
        self._requests: set[asyncio.Task[None]] = set()
        # One replay namespace per grant, separate from full and public calls.
        self._response_cache: OrderedDict[_RequestKey, tuple[tuple[Any, ...], bytes]] = OrderedDict()
        self._cache_bytes: int = 0
        self._inflight: dict[_RequestKey, tuple[tuple[Any, ...], asyncio.Future[bytes]]] = {}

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

    async def _best_effort_cancel_chunk(
        self, session_id: str | None, *, batch_id: str | None = None
    ) -> None:
        if not session_id:
            return
        cancel_fn = getattr(self._handler, "cancel_chunk", None)
        if not callable(cancel_fn):
            return
        try:
            if inspect.iscoroutinefunction(cancel_fn):
                await cancel_fn(session_id, batch_id=batch_id)
            else:
                await asyncio.to_thread(cancel_fn, session_id, batch_id=batch_id)
        except Exception:
            pass

    async def _run_on_sim_thread(
        self,
        fn: Callable[..., Any],
        *args: Any,
        timeout_s: float | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Execute a handler call on the simulator thread (caller must hold ``_sim_lock``)."""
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

        op_name = getattr(fn, "__name__", type(fn).__name__)
        check = self._pending_check.get()
        if check and not inspect.iscoroutinefunction(fn):
            original = fn

            def guarded(*params: Any, **options: Any) -> Any:
                check()
                return original(*params, **options)

            fn = guarded
        if self.dispatcher is not None:
            raw_fut: concurrent.futures.Future[Any] = self.dispatcher.submit(contextvars.copy_context().run, fn, *args, **kwargs)
            awaitable: asyncio.Future[Any] = asyncio.wrap_future(raw_fut)
        elif inspect.iscoroutinefunction(fn):
            coro = fn(*args, **kwargs)
            if timeout_s is not None:
                try:
                    return await asyncio.wait_for(coro, timeout=timeout_s)
                except asyncio.TimeoutError as exc:
                    self._sim_timeout_count += 1
                    await self._best_effort_cancel_chunk(session_id)
                    raise SandboxError(
                        ErrorCode.ENV_TIMEOUT,
                        f"simulator call {op_name!r} timed out after {timeout_s}s",
                        details={"timeout_s": timeout_s, "operation": op_name},
                    ) from exc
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
                self._sim_timeout_count += 1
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
                await self._best_effort_cancel_chunk(session_id)
                raise SandboxError(
                    ErrorCode.ENV_TIMEOUT,
                    f"simulator call {op_name!r} timed out after {timeout_s}s",
                    details={"timeout_s": timeout_s, "operation": op_name},
                ) from exc

        if inspect.isawaitable(result):
            if timeout_s is not None:
                try:
                    return await asyncio.wait_for(result, timeout=timeout_s)
                except asyncio.TimeoutError as exc:
                    self._sim_timeout_count += 1
                    await self._best_effort_cancel_chunk(session_id)
                    raise SandboxError(
                        ErrorCode.ENV_TIMEOUT,
                        f"simulator call {op_name!r} timed out after {timeout_s}s",
                        details={"timeout_s": timeout_s, "operation": op_name},
                    ) from exc
            return await result
        return result

    async def _call_sim(
        self,
        fn: Callable[..., Any],
        *args: Any,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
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
                return await self._run_on_sim_thread(
                    fn, *args, timeout_s=timeout_s, session_id=session_id, **kwargs
                )
            finally:
                lock.release()
        finally:
            self._sim_inflight_count = max(0, self._sim_inflight_count - 1)

    def _touch_session(self, session_id: str) -> None:
        if session_id:
            self._active_sessions[session_id] = time.monotonic()

    def _forget_session(self, session_id: str) -> None:
        self._active_sessions.pop(session_id, None)
        state = self._states.pop(session_id, None)
        if state is not None:
            state.end()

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
            await self._best_effort_cancel_chunk(session_id)
            try:
                await self._run_on_sim_thread(
                    self._handler.abort,
                    session_id,
                    batch_id=None,
                    reason="session_idle_timeout",
                    timeout_s=self.config.sim_call_timeout_s,
                    session_id=session_id,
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

            try:
                await self._run_on_sim_thread(
                    self._handler.close_session,
                    session_id,
                    timeout_s=self.config.sim_call_timeout_s,
                    session_id=session_id,
                )
            except SandboxError as exc:
                if exc.code is ErrorCode.SESSION_NOT_FOUND:
                    self._forget_session(session_id)
                    return
                logger.warning(
                    "Idle-reaper close_session(%s) failed with %s: %s",
                    session_id,
                    exc.code.value,
                    exc.message,
                )
                return
            except Exception:
                logger.exception("Idle-reaper close_session(%s) raised unexpected error", session_id)
                return

            self._forget_session(session_id)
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
    def _reply(frame: RpcFrame, message_type: str, payload: dict[str, Any]) -> RpcFrame:
        return RpcFrame(
            message_type=message_type,
            request_id=frame.request_id,
            session_id=frame.session_id,
            batch_id=frame.batch_id,
            step=frame.step,
            payload=payload,
        )

    @staticmethod
    def _error_reply(
        frame: RpcFrame,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
        *,
        fault_owner: FaultOwner | None = None,
        retryable: bool | None = None,
        has_valid_reward: bool | None = None,
    ) -> RpcFrame:
        default_cls = classify_error_code(code)
        return RpcFrame(
            message_type=MessageType.ERROR.value,
            request_id=frame.request_id,
            session_id=frame.session_id,
            batch_id=frame.batch_id,
            step=frame.step,
            payload={
                "code": code.value,
                "message": message,
                "details": details or {},
                "fault_owner": fault_owner if fault_owner is not None else default_cls.fault_owner,
                "retryable": retryable if retryable is not None else default_cls.retryable,
                "has_valid_reward": (
                    has_valid_reward
                    if has_valid_reward is not None
                    else default_cls.has_valid_reward
                ),
            },
        )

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
                await self._call_sim(self._handler.close_session, sid, session_id=sid)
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

    async def _dispatch_frame(self, frame: RpcFrame, *, connection: Any = "full") -> RpcFrame | None:
        mtype = frame.message_type
        if mtype == MessageType.CLOSE.value:
            return None

        if mtype == MessageType.HELLO.value:
            return self._reply(
                frame,
                MessageType.HELLO_ACK.value,
                {
                    "ok": True,
                    "server": self.config.server_name,
                    "protocol_version": PROTOCOL_VERSION,
                    "supports_take_action_env_ids": True,
                    "server_instance_id": self.instance_id,
                    **({"linked": connection.snapshot()} if connection != "full" else {}),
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
            return self._reply(frame, MessageType.SESSION_SNAPSHOT_RESULT.value, episode.snapshot)
        if mtype in (MessageType.ISSUE_TOKEN, MessageType.REVOKE_TOKEN):
            if connection != "full" or self.config.auth_token is None:
                raise SandboxError(ErrorCode.UNAUTHORIZED, "authenticated service required")
            if mtype == MessageType.REVOKE_TOKEN:
                self._grants.revoke(frame.payload.get("grant_id"))
                return self._reply(frame, MessageType.REVOKE_TOKEN_RESULT.value, {"ok": True})
            state = self._state(self._require_session_id(frame))
            if state.require().batch_id != frame.batch_id:
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            data = self._grants.issue(state, frame.payload.get("episode_id"),
                                      frame.payload.get("ttl_s"), frame.payload.get("sensors"))
            return self._reply(frame, MessageType.ISSUE_TOKEN_RESULT.value, data)
        if mtype == MessageType.HEARTBEAT.value:
            hb_sid = frame.payload.get("session_id") or frame.session_id
            if connection is not None and isinstance(hb_sid, str) and hb_sid in self._active_sessions:
                self._touch_session(hb_sid)
            return self._reply(frame, MessageType.HEARTBEAT_ACK.value, {"ok": True})
        if mtype == MessageType.HEALTH.value:
            return self._reply(
                frame,
                MessageType.HEALTH_RESULT.value,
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
            return self._reply(frame, MessageType.CAPABILITIES_RESULT.value, caps)

        if mtype == MessageType.GET_DOC.value:
            get_doc = getattr(self._handler, "get_doc", None)
            if callable(get_doc):
                text = await asyncio.to_thread(get_doc)
            else:
                text = await asyncio.to_thread(self._derived_doc, frame.session_id)
            return self._reply(frame, MessageType.GET_DOC_RESULT.value, {"text": str(text)})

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
                MessageType.GET_META_INFO_RESULT.value,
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
                MessageType.GET_ROBOT_DESCRIPTION_RESULT.value,
                {"robot_descriptions": [dict(description) for description in descriptions]},
            )

        if mtype == MessageType.CREATE_SESSION.value:
            params = dict(frame.payload)
            res = dict(await self._call_sim(self._handler.create_session, params))
            if self._source_state is None:
                if params.get("force"):
                    # The handler has replaced every earlier session.
                    for old in list(self._states):
                        self._forget_session(old)
                result = await self._handler_session_result(res, params)
                self._states.setdefault(result["session_id"], SessionState()).create(result)
                res = dict(result)
            sid = res["session_id"]
            self._touch_session(sid)
            res["sensors"] = asdict(res["sensors"])
            reply = self._reply(frame, MessageType.CREATE_SESSION_RESULT.value, res)
            reply.session_id = sid
            return reply

        if mtype == MessageType.CLOSE_SESSION.value:
            sid = self._require_session_id(frame)
            res = dict(await self._call_sim(self._handler.close_session, sid, session_id=sid))
            self._forget_session(sid)
            reply = self._reply(frame, MessageType.CLOSE_SESSION_RESULT.value, res)
            reply.session_id = sid
            return reply

        if mtype == MessageType.RESET.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            params = {k: v for k, v in frame.payload.items() if k != "session_id"}
            res = await self._call_sim(self._handler.reset, sid, params, session_id=sid)
            self._touch_session(sid)
            state = self._state(sid)
            if self._source_state is None:
                res = state.reset(dict(res))
            reply = self._reply(frame, MessageType.RESET_RESULT.value, res)
            reply.session_id = sid
            reply.batch_id = state.require(res["episode_id"]).batch_id
            return reply

        if mtype == MessageType.TAKE_ACTION.value:
            sid = self._require_session_id(frame)
            if "actions" not in frame.payload:
                raise SandboxError(ErrorCode.INVALID_ACTION, "take_action payload missing 'actions'")
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            episode = self._state(sid).require()
            if bid is not None and bid != episode.batch_id:
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            actions = frame.payload["actions"]
            ids = action_env_ids(actions, frame.payload.get("env_ids"), episode.num_envs)
            options = {"env_ids": ids} if ids is not None else {}
            res = await self._call_sim(
                self._handler.take_action, sid, actions, batch_id=bid, session_id=sid, **options
            )
            self._touch_session(sid)
            if self._source_state is None:
                res = episode.take_action(dict(res), env_ids=ids)
            reply = self._reply(frame, MessageType.TAKE_ACTION_RESULT.value, res)
            reply.session_id = sid
            reply.batch_id = episode.batch_id
            return reply

        if mtype == MessageType.TAKE_ACTION_CHUNK.value:
            sid = self._require_session_id(frame)
            if "action_chunks" not in frame.payload:
                raise SandboxError(ErrorCode.INVALID_ACTION, "take_action_chunk payload missing 'action_chunks'")
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            episode = self._state(sid).require()
            if bid is not None and bid != episode.batch_id:
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            chunks = frame.payload["action_chunks"]
            ids = action_env_ids(chunks, frame.payload.get("env_ids"), episode.num_envs)
            options = {"env_ids": ids} if ids is not None else {}
            res = await self._call_sim(
                self._handler.take_action_chunk, sid, chunks, batch_id=bid, session_id=sid, **options
            )
            self._touch_session(sid)
            if self._source_state is None:
                res = episode.take_action_chunk(dict(res), env_ids=ids)
            reply = self._reply(frame, MessageType.TAKE_ACTION_CHUNK_RESULT.value, res)
            reply.session_id = sid
            reply.batch_id = episode.batch_id
            return reply

        if mtype == MessageType.GET_OBS.value:
            get_obs_fn = getattr(self._handler, "get_obs", None)
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            state = self._state(sid)
            episode = state.require()
            if bid is not None and bid != episode.batch_id:
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            raw_ids = frame.payload.get("env_ids")
            if raw_ids is None:
                env_ids = None
            elif isinstance(raw_ids, list) and not any(
                type(i) is not int or i < 0 or i >= episode.num_envs for i in raw_ids
            ):
                env_ids = list(raw_ids)
            else:
                raise SandboxError(ErrorCode.INVALID_FRAME, "invalid env_ids")
            res = None
            if callable(get_obs_fn):
                if inspect.iscoroutinefunction(get_obs_fn):
                    raw = await get_obs_fn(sid, batch_id=bid, env_ids=env_ids)
                else:
                    raw = await asyncio.to_thread(get_obs_fn, sid, batch_id=bid, env_ids=env_ids)
                res = dict(raw)
            state.require(episode.generation)
            if res is None or self._source_state is None:
                res = episode.get_obs(env_ids, res)
            self._touch_session(sid)
            reply = self._reply(frame, MessageType.GET_OBS_RESULT.value, res)
            reply.session_id = sid
            reply.batch_id = episode.batch_id
            return reply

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
            raw_ids = frame.payload.get("env_ids")
            if raw_ids is None:
                env_ids = None
            elif (
                not isinstance(raw_ids, list)
                or any(type(i) is not int for i in raw_ids)
            ):
                raise SandboxError(ErrorCode.INVALID_FRAME, "env_ids must be a list of integers")
            else:
                env_ids = list(raw_ids)
            kwargs: dict[str, Any] = {"batch_id": bid, "env_ids": env_ids}
            if inspect.iscoroutinefunction(cancel_fn):
                raw = await cancel_fn(sid, **kwargs)
            else:
                raw = await asyncio.to_thread(cancel_fn, sid, **kwargs)
            res = dict(raw)
            if not isinstance(res.get("ok"), bool):
                raise SandboxError(ErrorCode.INVALID_FRAME, "cancel_chunk must return a boolean ok")
            reply = self._reply(
                frame, MessageType.CANCEL_CHUNK_RESULT.value, {"ok": res["ok"]}
            )
            reply.session_id = sid
            reply.batch_id = bid if bid is not None else self._state(sid).require().batch_id
            return reply

        if mtype == MessageType.SCORE.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            final_check = bool(frame.payload.get("final_check", False))
            raw_ids = frame.payload.get("env_ids")
            num_envs = self._state(sid).require().num_envs
            ids = select_env_ids(raw_ids, num_envs)
            options = {"env_ids": ids} if (ids is not None and self._source_state is not None) else {}
            raw = await self._call_sim(
                self._handler.score,
                sid,
                batch_id=bid,
                final_check=final_check,
                session_id=sid,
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
            reply = self._reply(frame, MessageType.SCORE_RESULT.value, res)
            reply.session_id = sid
            return reply

        if mtype == MessageType.FINISH.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            num_envs = self._state(sid).require().num_envs
            raw = await self._call_sim(
                self._handler.finish, sid, batch_id=bid, session_id=sid
            )
            res = dict(_normalize_finish_result(raw, expected=num_envs))
            self._touch_session(sid)
            if sid in self._states:
                self._states[sid].end()
            reply = self._reply(frame, MessageType.FINISH_RESULT.value, res)
            reply.session_id = sid
            return reply

        if mtype == MessageType.ABORT.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            reason = str(frame.payload.get("reason", ""))
            # Signal any in-flight take_action_chunk to stop at the next step boundary
            # before waiting on _sim_lock for the abort mutation itself.
            cancel_fn = getattr(self._handler, "cancel_chunk", None)
            if callable(cancel_fn):
                if inspect.iscoroutinefunction(cancel_fn):
                    await cancel_fn(sid, batch_id=bid)
                else:
                    await asyncio.to_thread(cancel_fn, sid, batch_id=bid)
            res = dict(
                await self._call_sim(
                    self._handler.abort,
                    sid,
                    batch_id=bid,
                    reason=reason,
                    session_id=sid,
                )
            )
            self._touch_session(sid)
            if sid in self._states:
                self._states[sid].end()
            reply = self._reply(frame, MessageType.ABORT_RESULT.value, res)
            reply.session_id = sid
            return reply

        raise SandboxError(
            ErrorCode.UNKNOWN_MESSAGE_TYPE, f"unsupported message_type: {mtype!r}"
        )

    # ------------------------------------------------------------------
    # Request deduplication & WebSocket connection handling
    # ------------------------------------------------------------------

    def _cache_put(self, req_id: _RequestKey, fp: tuple[Any, ...], data: bytes) -> None:
        if len(data) > self.config.response_cache_max_bytes:
            return
        old = self._response_cache.pop(req_id, None)
        if old is not None:
            self._cache_bytes -= len(old[1])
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
            return encode_frame(
                self._error_reply(
                    frame,
                    exc.code,
                    exc.message,
                    exc.details,
                    fault_owner=exc.fault_owner,
                    retryable=exc.retryable,
                    has_valid_reward=exc.has_valid_reward,
                )
            )

        if frame.message_type == MessageType.CLOSE.value:
            return None

        gate = None if connection in ("full", None) else connection
        generation = gate.generation if gate else frame.payload.get("episode_id")
        key = (gate.grant_id if gate else connection, frame.request_id)
        fp = (frame.message_type, frame.session_id, frame.batch_id, frame.step, generation, selection)
        if frame.message_type in (
            MessageType.HELLO,
            MessageType.SESSION_SNAPSHOT,
            MessageType.ISSUE_TOKEN,
            MessageType.REVOKE_TOKEN,
            MessageType.HEARTBEAT,
        ):
            # Never put credentials or an initial observation into a replay cache.
            try:
                return encode_frame(await self._dispatch_frame(frame, connection=connection))
            except SandboxError as exc:
                return encode_frame(self._error_reply(frame, exc.code, exc.message))

        cached = self._response_cache.get(key)
        if cached is not None:
            cached_fp, cached_bytes = cached
            if cached_fp != fp:
                return encode_frame(
                    self._error_reply(
                        frame, ErrorCode.INVALID_FRAME, f"request_id {frame.request_id!r} reused with different call"
                    )
                )
            self._response_cache.move_to_end(key)
            return cached_bytes

        inflight = self._inflight.get(key)
        if inflight is not None:
            in_fp, fut = inflight
            if in_fp != fp:
                return encode_frame(
                    self._error_reply(
                        frame, ErrorCode.INVALID_FRAME, f"request_id {frame.request_id!r} reused with different call"
                    )
                )
            response = await asyncio.shield(fut)
            if gate:
                try:
                    gate.check()
                except SandboxError as exc:
                    return encode_frame(self._error_reply(frame, exc.code, exc.message))
            return response

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bytes] = loop.create_future()
        self._inflight[key] = (fp, fut)
        try:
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
                reply = self._error_reply(
                    frame,
                    exc.code,
                    exc.message,
                    exc.details,
                    fault_owner=exc.fault_owner,
                    retryable=exc.retryable,
                    has_valid_reward=exc.has_valid_reward,
                )
            except Exception:
                logger.exception("Unhandled error handling %s", frame.message_type)
                reply = self._error_reply(
                    frame,
                    ErrorCode.INTERNAL,
                    f"internal server error while handling {frame.message_type}",
                )
            if gate and reply is not None and reply.message_type == MessageType.ERROR:
                reply = self._error_reply(frame, ErrorCode(reply.payload["code"]), "operation failed")
            data = encode_frame(reply) if reply is not None else b""
            if data:
                self._cache_put(key, fp, data)
            if not fut.done():
                fut.set_result(data)
            return data or None
        finally:
            self._inflight.pop(key, None)
            if not fut.done():
                fut.cancel()

    async def _handle_connection(self, ws: ServerConnection) -> None:
        send_lock = asyncio.Lock()
        sem = asyncio.Semaphore(self.config.max_concurrent_requests)
        tasks: set[asyncio.Task[None]] = set()

        async def _send_locked(payload: bytes) -> None:
            async with send_lock:
                await ws.send(payload)

        async def _process_and_reply(frame: RpcFrame) -> None:
            try:
                response_bytes = await self._handle_decoded_frame(frame, ws)
                if response_bytes:
                    await _send_locked(response_bytes)
            except ConnectionClosed:
                pass
            finally:
                sem.release()

        try:
            async for raw in ws:
                if not isinstance(raw, (bytes, bytearray, memoryview)):
                    invalid_cls = classify_error_code(ErrorCode.INVALID_FRAME)
                    err = RpcFrame(
                        message_type=MessageType.ERROR.value,
                        request_id=f"text-{uuid4().hex[:8]}",
                        payload={
                            "code": ErrorCode.INVALID_FRAME.value,
                            "message": "binary frames required",
                            "details": {},
                            "fault_owner": invalid_cls.fault_owner,
                            "retryable": invalid_cls.retryable,
                            "has_valid_reward": invalid_cls.has_valid_reward,
                        },
                    )
                    await _send_locked(encode_frame(err))
                    continue

                try:
                    frame = decode_frame(raw)
                except SandboxError as exc:
                    err = RpcFrame(
                        message_type=MessageType.ERROR.value,
                        request_id=f"invalid-{uuid4().hex[:8]}",
                        payload=exc.to_error_payload(),
                    )
                    await _send_locked(encode_frame(err))
                    continue

                if frame.message_type == MessageType.CLOSE.value:
                    break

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
        await self.start()
        self._stop_event = asyncio.Event()
        if self._stop_requested:
            self._stop_event.set()
        if on_ready is not None:
            on_ready(self.url)
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()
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

        def _io_thread() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._bg_loop = loop
            try:
                async def _run() -> None:
                    await self.start()
                    self._stop_event = asyncio.Event()
                    if self._stop_requested:
                        self._stop_event.set()
                    ready_evt.set()
                    if on_ready is not None:
                        on_ready(self.url)
                    await self._stop_event.wait()
                    await self.stop()

                loop.run_until_complete(_run())
            except BaseException as exc:
                bg_error.append(exc)
                ready_evt.set()
                self.dispatcher.stop()
            finally:
                loop.close()
                self._bg_loop = None

        thread = threading.Thread(target=_io_thread, name="robosandbox-ws-io", daemon=True)
        thread.start()
        ready_evt.wait()
        if bg_error:
            raise bg_error[0]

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
            self.request_stop()
            thread.join(timeout=5.0)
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
