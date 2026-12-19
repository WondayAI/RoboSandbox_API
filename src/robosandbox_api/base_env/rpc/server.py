"""Peer Provider 2 (Server side): WebSocket + HTTP probe server & main-thread dispatcher.

Serves either:
- Any :class:`SandboxEnv` (e.g. a :class:`BaseEnv` source adapter) — turning any
  source environment into an isolated RPC service in one line via :func:`serve`.
- Any low-level :class:`SimEnvHandler` (e.g. WonderSim ``Maniverse_SimServer``).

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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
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
from robosandbox_api.base_env.source import _call_describe_task_compat
from robosandbox_api.base_env.types import ActionType
from robosandbox_api.data_format import check_action_spec, robot_description
from robosandbox_api.data_format.normalize import normalize_frames, normalize_task_spec
from ..session import SessionState, expected_episode, session_task_specs, write_session_specs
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

    ``observe``, ``cancel_chunk``, ``get_doc(task_name, env_cfg_type,
    action_type)`` and ``get_robot_description(env_cfg_type)`` are optional.
    Without the last two, the server derives both from ``describe_task``.
    """

    def get_health(self) -> dict[str, Any]: ...
    def get_capabilities(self) -> dict[str, Any]: ...
    def describe_task(self, task_name: str, env_cfg_type: str | None = None) -> dict[str, Any]: ...
    def create_session(self, params: dict[str, Any]) -> dict[str, Any]: ...
    def close_session(self, session_id: str) -> dict[str, Any]: ...
    def reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]: ...
    def step(self, session_id: str, actions: Any, *, batch_id: str | None = None) -> dict[str, Any]: ...
    def step_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]: ...
    def score(
        self, session_id: str, *, batch_id: str | None = None, final_check: bool = False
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

    def describe_task(
        self,
        task_name: str,
        env_cfg_type: str | None = None,
        *,
        action_type: ActionType | None = None,
    ) -> dict[str, Any]:
        return _call_describe_task_compat(
            self._env.describe_task, task_name, env_cfg_type, action_type
        )

    def get_doc(
        self,
        task_name: str | None = None,
        env_cfg_type: str | None = None,
        action_type: ActionType | None = None,
    ) -> str:
        return self._env.get_doc(task_name, env_cfg_type, action_type=action_type)

    def get_robot_description(self, env_cfg_type: str | None = None) -> dict[str, Any]:
        return dict(self._env.get_robot_description(env_cfg_type))

    def create_session(self, params: dict[str, Any]) -> dict[str, Any]:
        known = {
            "tasks",
            "task_name",
            "env_cfg_type",
            "num_envs",
            "sensors",
            "action_type",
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

    def step(
        self, session_id: str, actions: Any, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        return self._env.step(actions, session_id=session_id, batch_id=batch_id)

    def step_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]:
        return self._env.step_chunk(
            action_chunks,
            return_intermediate_obs=return_intermediate_obs,
            session_id=session_id,
            batch_id=batch_id,
        )

    def observe(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        return self._env.observe(
            env_ids=env_ids, session_id=session_id, batch_id=batch_id
        )

    def cancel_chunk(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        return self._env.cancel_chunk(session_id=session_id, batch_id=batch_id)

    def score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
    ) -> dict[str, Any]:
        return self._env.score(
            final_check=final_check, session_id=session_id, batch_id=batch_id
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

    async def _describe(self, fn: Callable[..., T], *args: Any) -> T:
        """Run a read-only description call where the backend wants it."""
        if getattr(self._handler, "describe_task_on_main_thread", False):
            return await self._call_sim(fn, *args)
        return await asyncio.to_thread(fn, *args)

    @staticmethod
    def _optional_text(frame: RpcFrame, key: str) -> str | None:
        value = frame.payload.get(key)
        if value is not None and not isinstance(value, str):
            raise SandboxError(ErrorCode.INVALID_FRAME, f"{key} must be a string")
        return value

    def _session_specs(self, session_id: str | None) -> list[dict[str, Any]]:
        state = self._source_state or self._states.get(session_id or "")
        return session_task_specs(state.config) if state is not None else []

    def _spec_for(self, task_name: str, env_cfg_type: str | None, action_type: str | None) -> dict[str, Any]:
        return self._format_spec(
            _call_describe_task_compat(self._handler.describe_task, task_name, env_cfg_type, action_type)
        )

    def _format_spec(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """A handler's task description in the format. ``BaseEnv`` already returns one."""
        return normalize_task_spec(spec) if self._source_state is None else dict(spec)

    def _format_frames(self, res: dict[str, Any]) -> dict[str, Any]:
        """A handler's reset, step or observe result with its frames in the format."""
        return normalize_frames(res) if self._source_state is None else res

    async def _adopt_handler_specs(self, res: dict[str, Any]) -> None:
        """Report a handler's slots and ``action_spec`` in the format, as ``BaseEnv`` does.

        Specs that cannot be read, or a slot that declares an action path outside
        the format, close the new session and raise.
        """
        try:
            specs = [normalize_task_spec(spec) for spec in session_task_specs(res)]
            for spec in specs:
                if action_spec := (spec.get("metadata") or {}).get("action_spec"):
                    check_action_spec(action_spec)
            if isinstance(res.get("task_spec"), Mapping):
                res["task_spec"] = normalize_task_spec(res["task_spec"])
        except Exception:
            sid = res.get("session_id")
            if isinstance(sid, str) and sid:
                await self._call_sim(self._handler.close_session, sid, session_id=sid)
            raise
        write_session_specs(res, specs)

    def _derived_doc(
        self,
        session_id: str | None,
        task_name: str | None,
        env_cfg_type: str | None,
        action_type: str | None,
    ) -> str:
        specs = (
            [self._spec_for(task_name, env_cfg_type, action_type)]
            if task_name is not None
            else distinct_specs(self._session_specs(session_id))
        )
        return render_doc(
            capabilities=self._handler.get_capabilities(),
            task_specs=specs,
            robot=robot_description(specs[0]) if specs else None,
        )

    def _derived_robot(self, session_id: str | None, env_cfg_type: str | None) -> dict[str, Any]:
        specs = self._session_specs(session_id) if env_cfg_type is None else []
        if not specs:
            task_ids = (self._handler.get_capabilities() or {}).get("task_ids") or []
            if not task_ids:
                raise SandboxError(ErrorCode.TASK_NOT_FOUND, "no task is available to describe the robot")
            specs = [self._spec_for(str(task_ids[0]), env_cfg_type, None)]
        return dict(robot_description(specs[0]))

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
            caps.setdefault("supports_observe", callable(getattr(self._handler, "observe", None)))
            caps.setdefault(
                "supports_cancel_chunk", callable(getattr(self._handler, "cancel_chunk", None))
            )
            return self._reply(frame, MessageType.CAPABILITIES_RESULT.value, caps)

        if mtype == MessageType.DESCRIBE_TASK.value:
            task_name = frame.payload.get("task_name")
            if not isinstance(task_name, str) or not task_name.strip():
                raise SandboxError(ErrorCode.INVALID_FRAME, "describe_task requires 'task_name'")
            env_cfg_type = frame.payload.get("env_cfg_type")
            action_type = frame.payload.get("action_type")
            res = self._format_spec(
                await self._describe(
                    _call_describe_task_compat,
                    self._handler.describe_task,
                    task_name,
                    env_cfg_type,
                    action_type,
                )
            )
            return self._reply(frame, MessageType.DESCRIBE_TASK_RESULT.value, res)

        if mtype == MessageType.GET_DOC.value:
            task_name, env_cfg_type, action_type = (
                self._optional_text(frame, key)
                for key in ("task_name", "env_cfg_type", "action_type")
            )
            get_doc = getattr(self._handler, "get_doc", None)
            if callable(get_doc):
                text = await self._describe(get_doc, task_name, env_cfg_type, action_type)
            else:
                text = await self._describe(
                    self._derived_doc, frame.session_id, task_name, env_cfg_type, action_type
                )
            return self._reply(frame, MessageType.GET_DOC_RESULT.value, {"text": str(text)})

        if mtype == MessageType.GET_ROBOT_DESCRIPTION.value:
            env_cfg_type = self._optional_text(frame, "env_cfg_type")
            describe_robot = getattr(self._handler, "get_robot_description", None)
            if callable(describe_robot):
                res = await self._describe(describe_robot, env_cfg_type)
            else:
                res = await self._describe(self._derived_robot, frame.session_id, env_cfg_type)
            return self._reply(frame, MessageType.GET_ROBOT_DESCRIPTION_RESULT.value, dict(res))

        if mtype == MessageType.CREATE_SESSION.value:
            params = dict(frame.payload)
            start = time.perf_counter()
            res = dict(await self._call_sim(self._handler.create_session, params))
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            sid = res.get("session_id")
            if self._source_state is None:
                if params.get("force"):
                    # The handler has replaced every earlier session.
                    for old in list(self._states):
                        self._forget_session(old)
                await self._adopt_handler_specs(res)
                if isinstance(sid, str) and sid:
                    self._states.setdefault(sid, SessionState()).create(res)
            if isinstance(sid, str) and sid:
                self._touch_session(sid)
            reply = self._reply(frame, MessageType.CREATE_SESSION_RESULT.value, res)
            if isinstance(sid, str):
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
            start = time.perf_counter()
            res = self._format_frames(
                dict(await self._call_sim(self._handler.reset, sid, params, session_id=sid))
            )
            self._touch_session(sid)
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            if sid in self._states and res.get("batch_id"):
                res["session_id"] = sid
                res.pop("episode_id", None)
                self._states[sid].reset(res)
            reply = self._reply(frame, MessageType.RESET_RESULT.value, res)
            reply.session_id = sid
            if res.get("batch_id") is not None:
                reply.batch_id = str(res["batch_id"])
            return reply

        if mtype == MessageType.STEP.value:
            sid = self._require_session_id(frame)
            if "actions" not in frame.payload:
                raise SandboxError(ErrorCode.INVALID_ACTION, "step payload missing 'actions'")
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            start = time.perf_counter()
            res = self._format_frames(
                dict(
                    await self._call_sim(
                        self._handler.step,
                        sid,
                        frame.payload["actions"],
                        batch_id=bid,
                        session_id=sid,
                    )
                )
            )
            self._touch_session(sid)
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            if sid in self._states and self._states[sid].current is not None:
                self._states[sid].require().update(res)
            reply = self._reply(frame, MessageType.STEP_RESULT.value, res)
            reply.session_id = sid
            if res.get("batch_id") is not None:
                reply.batch_id = str(res["batch_id"])
            return reply

        if mtype == MessageType.STEP_CHUNK.value:
            sid = self._require_session_id(frame)
            if "action_chunks" not in frame.payload:
                raise SandboxError(ErrorCode.INVALID_ACTION, "step_chunk payload missing 'action_chunks'")
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            ret_inter = bool(frame.payload.get("return_intermediate_obs", False))
            start = time.perf_counter()
            res = self._format_frames(
                dict(
                    await self._call_sim(
                        self._handler.step_chunk,
                        sid,
                        frame.payload["action_chunks"],
                        batch_id=bid,
                        return_intermediate_obs=ret_inter,
                        session_id=sid,
                    )
                )
            )
            self._touch_session(sid)
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            if sid in self._states and self._states[sid].current is not None:
                self._states[sid].require().update(res)
            reply = self._reply(frame, MessageType.STEP_CHUNK_RESULT.value, res)
            reply.session_id = sid
            if res.get("batch_id") is not None:
                reply.batch_id = str(res["batch_id"])
            return reply

        if mtype == MessageType.OBSERVE.value:
            observe_fn = getattr(self._handler, "observe", None)
            if not callable(observe_fn):
                raise SandboxError(
                    ErrorCode.UNSUPPORTED_OPERATION, "this server does not implement observe()"
                )
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            raw_ids = frame.payload.get("env_ids")
            env_ids = [int(i) for i in raw_ids] if raw_ids is not None else None
            start = time.perf_counter()
            if inspect.iscoroutinefunction(observe_fn):
                res = dict(await observe_fn(sid, batch_id=bid, env_ids=env_ids))
            else:
                res = dict(await asyncio.to_thread(observe_fn, sid, batch_id=bid, env_ids=env_ids))
            res = self._format_frames(res)
            self._touch_session(sid)
            res.setdefault("session_id", sid)
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            reply = self._reply(frame, MessageType.OBSERVE_RESULT.value, res)
            reply.session_id = sid
            if res.get("batch_id") is not None:
                reply.batch_id = str(res["batch_id"])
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
            if inspect.iscoroutinefunction(cancel_fn):
                res = dict(await cancel_fn(sid, batch_id=bid))
            else:
                res = dict(await asyncio.to_thread(cancel_fn, sid, batch_id=bid))
            res.setdefault("session_id", sid)
            reply = self._reply(frame, MessageType.CANCEL_CHUNK_RESULT.value, res)
            reply.session_id = sid
            if res.get("batch_id") is not None:
                reply.batch_id = str(res["batch_id"])
            return reply

        if mtype == MessageType.SCORE.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            final_check = bool(frame.payload.get("final_check", False))
            res = dict(
                await self._call_sim(
                    self._handler.score,
                    sid,
                    batch_id=bid,
                    final_check=final_check,
                    session_id=sid,
                )
            )
            self._touch_session(sid)
            reply = self._reply(frame, MessageType.SCORE_RESULT.value, res)
            reply.session_id = sid
            return reply

        if mtype == MessageType.FINISH.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            bid = self._optional_batch_id(frame)
            res = dict(
                await self._call_sim(
                    self._handler.finish, sid, batch_id=bid, session_id=sid
                )
            )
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
            # Signal any in-flight step_chunk to stop at the next step boundary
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
        fp = (frame.message_type, frame.session_id, frame.batch_id, frame.step, generation)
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
                    if gate and reply is not None and frame.message_type != MessageType.HEALTH:
                        reply.payload = gate.project(reply.payload)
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
