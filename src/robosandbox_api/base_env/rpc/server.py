"""WebSocket RPC server, HTTP probes and simulator thread dispatch for BaseEnv."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import inspect
import json
import logging
import queue
import signal
import sys
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import ExitStack, asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar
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
    SandboxError,
)
from robosandbox_api.base_env.rpc.wire import (
    REQUEST_RESPONSE_PAIRS,
    MessageType,
    RpcFrame,
    decode_frame,
    encode_frame,
    normalize_keepalive,
    payload_digest,
)
from robosandbox_api.base_env.source import BaseEnv
from robosandbox_api.base_env.types import CreateSessionResult

from ..errors import request_id
from ..session import Episode, expected_episode
from .auth import authenticates, resolve_server_auth_token

logger = logging.getLogger(__name__)

T = TypeVar("T")
_RequestKey = tuple[str | None, str]
_STOP_SENTINEL = object()
_ACTIONS = (MessageType.TAKE_ACTION, MessageType.TAKE_ACTION_CHUNK)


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


_SESSION_PARAMS = inspect.signature(BaseEnv.create_session).parameters.keys() - {"self", "extra"}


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
    """Host one shared BaseEnv or create an independent BaseEnv per session.

    A supplied instance can also be controlled locally. Factory-created environments
    belong to the server and are closed on the simulator thread.
    """

    def __init__(
        self,
        backend: BaseEnv | Callable[[], BaseEnv],
        config: ServerConfig | None = None,
        *,
        dispatcher: MainThreadDispatcher | None = None,
    ) -> None:
        if not isinstance(backend, BaseEnv) and not callable(backend):
            raise TypeError(f"expected a BaseEnv instance or factory, got {type(backend).__name__}")
        self._backend = backend
        self._sessions: dict[str, BaseEnv] = {}
        self._idle: BaseEnv | None = None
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
        self._action_deadline = contextvars.ContextVar("action_deadline")
        self._operation = contextvars.ContextVar("operation", default=None)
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
        self._hung_sim_future: asyncio.Future[Any] | None = None
        self._hung_sim_op: str | None = None
        self._sim_timeout_count: int = 0
        # The service owns accepted requests. Socket loss must not discard the
        # result of an action already running on the simulation thread.
        self._requests: set[asyncio.Task[Any]] = set()
        # One replay namespace per grant, separate from full and public calls.
        self._response_cache: OrderedDict[_RequestKey, tuple[tuple[Any, ...], bytes]] = OrderedDict()
        # Keep only the identity of committed writes after the bounded reply cache evicts them.
        self._committed: weakref.WeakKeyDictionary[Episode, dict[_RequestKey, tuple]] = weakref.WeakKeyDictionary()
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

    def _lookup(self, sid: str) -> BaseEnv | None:
        # A local owner may create or replace its session outside RPC.
        if isinstance(self._backend, BaseEnv):
            return self._backend if self._backend.session_id == sid else None
        return self._sessions.get(sid)

    def _env(self, sid: str) -> BaseEnv:
        env = self._lookup(sid)
        if env is None:
            raise SandboxError(ErrorCode.STALE_EPISODE, f"unknown session {sid!r}")
        return env

    def _check_session(self, frame: RpcFrame) -> None:
        if frame.session_generation is not None:
            env = self._lookup(frame.session_id or "")
            if env is None or env._session.generation != frame.session_generation:
                raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "session was replaced", retryable=False)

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
        if isinstance(self._backend, BaseEnv):
            raw = self._backend.health()
        else:
            health = [env.health() for env in tuple(self._sessions.values())]
            ok = all(item["ok"] for item in health)
            ready = all(item["ready"] for item in health)
            raw = {"ok": ok, "ready": ready, "status": "ready" if ready else "unavailable",
                   "details": {"active_sessions": len(health)}}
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

    async def _cancel_timed_out(self, episode: Episode) -> None:
        # A blocked cancellation hook must not delay the timeout response indefinitely.
        token = expected_episode.set(episode.generation)
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self._env(episode.session_id).cancel_chunk,
                                  session_id=episode.session_id, batch_id=episode.batch_id),
                timeout=min(1.0, self.config.sim_call_timeout_s or 1.0),
            )
        except (asyncio.TimeoutError, SandboxError) as exc:
            logger.warning("Cancellation of timed-out session %s failed: %s", episode.session_id, exc)
        finally:
            expected_episode.reset(token)

    def _check_sim_ready(self) -> None:
        hung = self._hung_sim_future
        if hung is not None:
            if not hung.done():
                raise SandboxError(
                    ErrorCode.QUEUE_TIMEOUT,
                    "simulator thread is still blocked by a previous timed-out call",
                    source="server", write_state="unchanged",
                    details={"hung_operation": self._hung_sim_op},
                )
            self._hung_sim_future = None
            self._hung_sim_op = None

    async def _run_on_sim_thread(
        self,
        fn: Callable[..., Any],
        *args: Any,
        action_episode: Episode | None = None,
        **kwargs: Any,
    ) -> Any:
        """Execute an environment call on the simulator thread (caller must hold ``_sim_lock``)."""
        self._check_sim_ready()
        timeout_s = self.config.sim_call_timeout_s
        op_name = getattr(fn, "__name__", type(fn).__name__)
        check = self._pending_check.get()
        if check:
            original = fn

            def guarded(*params: Any, **options: Any) -> Any:
                check()
                return original(*params, **options)

            fn = guarded

        executor = self.dispatcher or self._get_sim_executor()
        future = executor.submit(contextvars.copy_context().run, fn, *args, **kwargs)
        awaitable = asyncio.wrap_future(future)
        if timeout_s is None:
            return await awaitable
        done, _ = await asyncio.wait({awaitable}, timeout=timeout_s)
        if done:
            return await awaitable
        self._hung_sim_op = op_name
        self._sim_timeout_count += 1
        error = SandboxError(
            ErrorCode.ENV_TIMEOUT, f"simulator call {op_name!r} timed out after {timeout_s}s",
            details={"timeout_s": timeout_s, "operation": op_name}, source="server",
            write_state="pending" if self._operation.get() in (
                *_ACTIONS, MessageType.RESET, MessageType.FINISH, MessageType.ABORT,
                MessageType.CREATE_SESSION, MessageType.CLOSE_SESSION,
            ) else None,
        )
        logger.warning("simulator deadline exceeded", extra=dict(
            operation=op_name, request_id=request_id.get(), source="server", code=error.code.value,
            elapsed_s=timeout_s, write_state=error.write_state,
        ))
        if action_episode is not None:
            # Publish a provisional reply. Keep the worker, lock and replay entry
            # until the original call commits its actual result or failure.
            self._hung_sim_future = awaitable
            await self._cancel_timed_out(action_episode)
            self._action_deadline.get().set_result(error)
            try:
                return await asyncio.shield(awaitable)
            finally:
                self._hung_sim_future = self._hung_sim_op = None
        if fn == self._create_session:
            # An allocator can still return an ID after the response deadline.
            cleanup = asyncio.create_task(self._discard_late_creation(awaitable))
            self._requests.add(cleanup)
            cleanup.add_done_callback(self._requests.discard)
            self._hung_sim_future = cleanup
        else:
            self._hung_sim_future = awaitable
            awaitable.add_done_callback(self._late_call_done)
        raise error

    def _late_call_done(self, future: asyncio.Future[Any]) -> None:
        if self._hung_sim_future is future:
            self._hung_sim_future = self._hung_sim_op = None
        if not future.cancelled() and (error := future.exception()) is not None:
            logger.error("Timed-out simulator operation failed: %s", type(error).__name__)

    @asynccontextmanager
    async def _sim_guard(self) -> AsyncIterator[None]:
        """Serialize simulator mutations with the corresponding session transitions."""
        timeout_s = self.config.sim_call_timeout_s
        self._check_sim_ready()
        lock = self._get_sim_lock()
        self._sim_inflight_count += 1
        try:
            if timeout_s is not None:
                try:
                    await asyncio.wait_for(lock.acquire(), timeout=timeout_s)
                except asyncio.TimeoutError as exc:
                    self._sim_timeout_count += 1
                    raise SandboxError(
                        ErrorCode.QUEUE_TIMEOUT,
                        f"timed out after {timeout_s}s waiting for simulator lock",
                        source="server", write_state="unchanged",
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
                self._env(episode.session_id)._session.require(episode.generation)
            return await self._run_on_sim_thread(fn, *args, **kwargs)

    def _unbound_env(self) -> BaseEnv:
        """Reuse an instance prepared for pre-session capabilities or documentation."""
        if isinstance(self._backend, BaseEnv):
            return self._backend
        if self._idle is None:
            env = self._backend()
            if not isinstance(env, BaseEnv) or env.session_id is not None:
                raise TypeError(f"environment factory must return an unbound BaseEnv, got {env!r}")
            self._idle = env
        return self._idle

    def _create_session(self, params: dict[str, Any], replaced: str | None) -> CreateSessionResult:
        env = self._env(replaced) if replaced is not None else self._unbound_env()
        if replaced is None:
            self._idle = None
        try:
            result = env.create_session(**params)
            if env is self._backend:
                return result
            sid = result["session_id"]
            if sid != replaced and sid in self._sessions:
                raise SandboxError(ErrorCode.SLOT_BUSY, f"duplicate session_id {sid!r}")
        except BaseException:
            # Preflight rejection leaves an existing session intact.
            if env is not self._backend and (replaced is None or env.session_id != replaced):
                if replaced is not None:
                    del self._sessions[replaced]
                env._session.host = None
                env.close()
            raise
        if replaced is not None and replaced != sid:
            del self._sessions[replaced]
        self._sessions[sid] = env
        if self.config.auth_token is not None:
            env._session.host = weakref.ref(self)
        return result

    def _touch_session(self, session_id: str) -> None:
        if self._lookup(session_id) is not None:
            self._active_sessions[session_id] = time.monotonic()

    def _close_session(self, sid: str) -> dict[str, Any]:
        env = self._env(sid)
        result = env.close_session(sid)
        if result["ok"] and env is not self._backend:
            del self._sessions[sid]
            env._session.host = None
            env.close()
        return result

    async def _close_on_sim_thread(self, sid: str) -> dict[str, Any]:
        result = await self._run_on_sim_thread(self._close_session, sid)
        if result["ok"]:
            self._active_sessions.pop(sid, None)
        return result

    async def _release_unclaimed(self, sid: str, *, idle: bool = False) -> bool:
        """Forget only confirmed releases. The caller holds the simulator lock."""
        self._active_sessions.setdefault(sid, time.monotonic())
        try:
            # The reaper retries on its next sweep. An undelivered session has
            # no owner to retry, so give a rejected close one more attempt.
            for _ in range(1 if idle else 2):
                if (await self._close_on_sim_thread(sid))["ok"]:
                    return True
            logger.warning("Provider did not confirm close_session(%s)", sid)
        except SandboxError as exc:
            if exc.code is ErrorCode.SESSION_NOT_FOUND:
                self._active_sessions.pop(sid, None)
            else:
                logger.warning("Automatic close_session(%s) failed: %s", sid, exc)
        except Exception:
            logger.exception("Automatic close_session(%s) failed", sid)
        return False

    async def _discard_late_creation(self, future: asyncio.Future[Any]) -> None:
        """Release an allocation that completed after the client received ENV_TIMEOUT."""
        try:
            result = await future
        except Exception:
            logger.exception("Timed-out session creation failed on the simulator thread")
            return
        async with self._get_sim_lock():
            self._hung_sim_future = self._hung_sim_op = None
            await self._release_unclaimed(result["session_id"])

    async def _discard_creation(self, config: dict[str, Any]) -> None:
        """An owner that never received its session ID cannot release it."""
        sid = config["session_id"]
        async with self._get_sim_lock():
            env = self._lookup(sid)
            if env is None or env._session.config is not config:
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
            env = self._lookup(session_id)
            if env is None:
                self._active_sessions.pop(session_id)
                return
            if env._session.current is not None:
                try:
                    await self._run_on_sim_thread(
                        env.abort, session_id=session_id, reason="session_idle_timeout",
                    )
                except Exception:
                    logger.exception("Idle-reaper abort(%s) failed", session_id)

            if not await self._release_unclaimed(session_id, idle=True):
                return

            self._reaped_sessions_count += 1
            self._last_reaped_session_id = session_id
            logger.warning(
                "Reaped idle zombie session %s after %.1fs without client activity "
                "(timeout=%.1fs)",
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
        self, frame: RpcFrame, reply: RpcFrame | None, *, invalidated: str | None = None, gate=None,
    ) -> bytes:
        if reply is None:
            return b""
        if invalidated and reply.message_type == MessageType.ERROR:
            reply.payload["invalidated"] = invalidated
        creation = None
        if reply.message_type == MessageType.CREATE_SESSION_RESULT:
            creation = self._creations.get(frame.request_id)
            if creation is not None:
                creation.config = self._env(reply.session_id)._session.config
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
            # Never cache unencodable provider details or repeat a mutation.
            if exc.code == ErrorCode.CAPACITY_EXCEEDED:
                failure = SandboxError(exc.code, exc.message)
            else:
                failure = SandboxError(
                    ErrorCode.INVALID_PROVIDER_RESULT, f"cannot encode {frame.message_type} result",
                    source="server", write_state="pending" if frame.message_type in _ACTIONS else None,
                )
            error = self._reply(frame, gate.error(failure) if gate else failure)
            if invalidated:
                error.payload["invalidated"] = invalidated
            return encode_frame(error)

    @staticmethod
    def _require_session_id(frame: RpcFrame) -> str:
        sid = frame.session_id
        if "session_id" in frame.payload and frame.payload["session_id"] != sid:
            raise SandboxError(
                ErrorCode.INVALID_FRAME,
                f"{frame.message_type} session_id mismatch: {sid!r} vs {frame.payload['session_id']!r}",
            )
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

    async def _join_snapshot(self, episode: Episode) -> dict[str, Any]:
        # A live capture may include provider-specific instructions as well as images.
        capture = getattr(self._env(episode.session_id), "_session_snapshot", None)
        if capture is None:
            return episode.snapshot
        return await self._call_sim(capture, episode.generation, episode=episode)

    async def _abort(self, env: BaseEnv, sid: str, bid: str | None, reason: str) -> dict[str, Any]:
        state = env._session
        generation, bid = state.abort_target(bid)
        # Signal the running chunk before waiting for the simulator lock.
        if state.current is not None:
            try:
                await asyncio.to_thread(env.cancel_chunk, session_id=sid, batch_id=bid)
            except SandboxError as exc:
                # A chunk that failed while receiving the signal still needs cleanup.
                if exc.code != ErrorCode.STALE_EPISODE or state.current is not None:
                    raise
        async with self._sim_guard():
            if self._env(sid)._session is not state or state.abort_target(bid) != (generation, bid):
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            return await self._run_on_sim_thread(
                env.abort, session_id=sid, batch_id=bid, reason=reason,
            )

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
            state = self._env(self._require_session_id(frame))._session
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
            state = self._env(self._require_session_id(frame))._session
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
        if mtype in (MessageType.CAPABILITIES, MessageType.GET_DOC):
            if frame.session_id is not None:
                env = self._env(frame.session_id)
            elif isinstance(self._backend, BaseEnv):
                env = self._backend
            else:
                env = await self._call_sim(self._unbound_env)
            if mtype == MessageType.GET_DOC:
                return self._reply(frame, {"text": await asyncio.to_thread(env.get_doc)})
            caps = dict(env.capabilities())
            caps.setdefault("protocol_version", PROTOCOL_VERSION)
            caps.setdefault("server_instance_id", self.instance_id)
            caps["supports_get_obs"] = True
            caps.setdefault("supports_cancel_chunk", True)
            return self._reply(frame, caps)

        if mtype in (MessageType.GET_META_INFO, MessageType.GET_ROBOT_DESCRIPTION):
            env = self._env(self._require_session_id(frame))
            ids = frame.payload.get("env_ids")
            if mtype == MessageType.GET_META_INFO:
                return self._reply(frame, {"meta_infos": await asyncio.to_thread(env.get_meta_info, ids)})
            descriptions = await asyncio.to_thread(env.get_robot_description, ids)
            return self._reply(frame, {"robot_descriptions": descriptions})

        if mtype == MessageType.CREATE_SESSION.value:
            params = dict(frame.payload)
            limit = params.pop("_max_reply_bytes", None)
            params.pop("_confirm_delivery", None)
            if limit is not None and (type(limit) is not int or limit < 1):
                raise SandboxError(ErrorCode.INVALID_FRAME, "invalid response byte limit")
            extra = {k: params.pop(k) for k in params.keys() - _SESSION_PARAMS}
            if extra:
                params["extra"] = extra
            replaced = frame.session_id if params.get("force") else None
            async with self._sim_guard():
                self._check_session(frame)
                res = await self._run_on_sim_thread(self._create_session, params, replaced)
            sid = res["session_id"]
            self._touch_session(sid)
            res["sensors"] = asdict(res["sensors"])
            return self._reply(frame, res, session_id=sid, session_generation=self._env(sid)._session.generation)

        if mtype == MessageType.CLOSE_SESSION:
            sid = self._require_session_id(frame)
            async with self._sim_guard():
                self._check_session(frame)
                res = await self._close_on_sim_thread(sid)
            return self._reply(frame, res, session_id=sid)

        if mtype == MessageType.RESET:
            sid = self._require_session_id(frame)
            async with self._sim_guard():
                self._check_session(frame)
                env = self._env(sid)
                params = {**frame.payload, "session_id": sid}
                params.pop("episode_id", None)
                res = await self._run_on_sim_thread(env.reset, **params)
            self._touch_session(sid)
            batch_id = env._session.require(res["episode_id"]).batch_id
            return self._reply(frame, res, session_id=sid, batch_id=batch_id)

        if mtype in (
            MessageType.TAKE_ACTION, MessageType.TAKE_ACTION_CHUNK, MessageType.GET_OBS,
            MessageType.CANCEL_CHUNK, MessageType.SCORE, MessageType.FINISH, MessageType.ABORT,
        ):
            sid = self._require_session_id(frame)
            env = self._env(sid)
            bid = self._optional_batch_id(frame)
            self._touch_session(sid)
            if mtype == MessageType.ABORT:
                res = await self._abort(env, sid, bid, frame.payload.get("reason", ""))
                self._touch_session(sid)
                return self._reply(frame, res, session_id=sid)

            episode = env._session.require()
            if bid is not None and bid != episode.batch_id:
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            bid = episode.batch_id
            ids = frame.payload.get("env_ids")
            if mtype in (MessageType.TAKE_ACTION, MessageType.TAKE_ACTION_CHUNK):
                chunk = mtype == MessageType.TAKE_ACTION_CHUNK
                key = "action_chunks" if chunk else "actions"
                if key not in frame.payload:
                    raise SandboxError(ErrorCode.INVALID_ACTION, f"{mtype} payload missing '{key}'")
                res = await self._call_sim(
                    env.take_action_chunk if chunk else env.take_action, frame.payload[key],
                    session_id=sid, batch_id=bid, env_ids=ids, episode=episode, action_episode=episode,
                )
            elif mtype == MessageType.GET_OBS and "observations" not in episode.snapshot:
                res = await self._call_sim(
                    env.get_obs, session_id=sid, batch_id=bid, env_ids=ids, episode=episode,
                )
            elif mtype in (MessageType.GET_OBS, MessageType.CANCEL_CHUNK):
                fn = env.get_obs if mtype == MessageType.GET_OBS else env.cancel_chunk
                res = await asyncio.to_thread(fn, session_id=sid, batch_id=bid, env_ids=ids)
                env._session.require(episode.generation)
            elif mtype == MessageType.SCORE:
                res = await self._call_sim(
                    env.score, session_id=sid, batch_id=bid, env_ids=ids,
                    final_check=frame.payload.get("final_check", False), episode=episode,
                )
            else:
                res = await self._call_sim(env.finish, session_id=sid, batch_id=bid, episode=episode)
            self._touch_session(sid)
            return self._reply(frame, res, session_id=sid, batch_id=bid)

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
        except SandboxError as exc:
            return encode_frame(self._reply(frame, exc))
        gate = None if connection in ("full", None) else connection

        def failure(exc: SandboxError) -> bytes:
            return encode_frame(self._reply(frame, gate.error(exc) if gate else exc))

        if frame.replay_only and frame.message_type not in _ACTIONS:
            return failure(SandboxError(ErrorCode.INVALID_FRAME, "only actions support replay queries"))
        if frame.message_type == MessageType.CLOSE:
            return None
        generation = gate.generation if gate else frame.payload.get("episode_id")
        episode = None
        try:
            self._check_session(frame)
            if frame.message_type in _ACTIONS:
                env = self._env(self._require_session_id(frame))
                state = env._session
                if frame.replay_only and state.current is None and generation is not None:
                    # A failed action may have retired this generation for explicit abort.
                    if state.abort_target(frame.batch_id)[0] != generation:
                        raise SandboxError(ErrorCode.STALE_EPISODE, "episode is no longer active")
                else:
                    episode = state.require(generation)
                    generation = episode.generation
                if episode is not None and frame.batch_id is not None and frame.batch_id != episode.batch_id:
                    raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch", source="server")
        except SandboxError as exc:
            return failure(exc)
        key = (gate.grant_id if gate else connection, frame.request_id)
        fp = (frame.message_type, frame.session_id, frame.session_generation, frame.batch_id,
              frame.step, generation, payload_digest(frame.payload))
        if frame.message_type in (
            MessageType.HELLO,
            MessageType.SESSION_SNAPSHOT,
            MessageType.ISSUE_TOKEN,
            MessageType.REVOKE_TOKEN,
            MessageType.HEARTBEAT,
        ):
            # Never put credentials or an initial observation into a replay cache.
            try:
                return await self._encode_reply(frame, await self._dispatch_frame(frame, connection=connection), gate=gate)
            except SandboxError as exc:
                return failure(exc)

        cached = self._response_cache.get(key)
        inflight = self._inflight.get(key)
        existing = cached or inflight
        if existing is not None and existing[0] != fp:
            error = SandboxError(
                ErrorCode.INVALID_FRAME, f"request_id {frame.request_id!r} reused with different call"
            )
            return failure(error)
        if cached is not None:
            self._response_cache.move_to_end(key)
            return cached[1]
        if inflight is not None:
            done, _ = await asyncio.wait({inflight[1]}, timeout=self.config.sim_call_timeout_s)
            if not done:
                return failure(SandboxError(ErrorCode.ENV_TIMEOUT, "original request still running",
                                            source="server", write_state="pending"))
            try:
                if gate:
                    gate.check()
                elif frame.message_type in _ACTIONS and env._session.abort_target(frame.batch_id)[0] != generation:
                    raise SandboxError(ErrorCode.STALE_EPISODE, "episode changed during result query")
            except SandboxError as exc:
                return failure(exc)
            return inflight[1].result()

        committed = self._committed.get(episode, {}).get(key) if episode is not None else None
        if committed is not None:
            if committed != fp:
                return failure(SandboxError(ErrorCode.INVALID_FRAME, "request ID reused with different action"))
            # An arbitrary unknown query must never freeze someone else's episode.
            episode.write_pending = True
        if frame.replay_only or committed is not None:
            return failure(SandboxError(ErrorCode.CONNECTION_LOST, "original action result unavailable",
                                        source="server", write_state="pending"))

        if episode is not None and episode.write_pending:
            return failure(SandboxError(ErrorCode.SLOT_BUSY, "previous action remains unconfirmed",
                                        source="server", write_state="unchanged"))
        deadline = None
        if frame.message_type in _ACTIONS and self.config.sim_call_timeout_s is not None:
            deadline = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(self._execute_request(frame, connection, gate, generation, key, fp, deadline, episode))
        self._inflight[key] = (fp, task)
        self._requests.add(task)
        task.add_done_callback(self._requests.discard)
        if deadline is not None:
            await asyncio.wait({task, deadline}, return_when=asyncio.FIRST_COMPLETED)
            if deadline.done() and not task.done():
                return failure(deadline.result())
        return await asyncio.shield(task)

    async def _execute_request(self, frame, connection, gate, generation, key, fp, deadline, episode):
        request_id.set(frame.request_id)
        self._action_deadline.set(deadline)
        self._operation.set(frame.message_type)
        try:
            # Optional control-only error metadata distinguishes a provider
            # mutation from a rejected request that left the old session live.
            env = self._lookup(frame.session_id) if connection == "full" and frame.session_id else None
            state = env._session if env is not None else None
            config = state.config if state else None
            previous = state.current if state else None
            if generation is None and previous is not None and frame.message_type in (
                MessageType.ABORT, MessageType.CANCEL_CHUNK,
            ):
                # A lock-free cancel can reach the worker after reset has reused
                # the batch ID. Carry the original generation into that worker.
                generation = previous.generation
            invalidated = None
            try:
                expected_episode.set(generation)
                self._pending_check.set(gate.check if gate else None)
                reply = await self._dispatch_frame(frame, connection=connection)
                if episode is not None:
                    steps = "executed" if frame.message_type == MessageType.TAKE_ACTION else "executed_steps"
                    if any(reply.payload[steps]):
                        self._committed.setdefault(episode, {})[key] = fp
                if gate and reply is not None and frame.message_type != MessageType.HEALTH:
                    ids = frame.payload.get("env_ids") if frame.message_type == MessageType.GET_OBS else None
                    reply.payload = gate.project(reply.payload, env_ids=ids)
            except SandboxError as exc:
                if exc.code == ErrorCode.QUEUE_TIMEOUT and exc.source == "server":
                    logger.warning("simulator queue timeout", extra=dict(
                        operation=frame.message_type, request_id=frame.request_id, source=exc.source,
                        code=exc.code.value, write_state=exc.write_state,
                    ))
                reply = self._reply(frame, gate.error(exc) if gate else exc)
                if (frame.message_type == MessageType.CREATE_SESSION and exc.code == ErrorCode.ENV_TIMEOUT
                        and exc.details.get("operation") == self._create_session.__name__):
                    # A dispatched replacement can still commit after the watchdog fires.
                    invalidated = "session"
            except Exception as exc:
                logger.error("%s request %s failed: %s", frame.message_type, frame.request_id, type(exc).__name__)
                error = SandboxError(ErrorCode.INTERNAL, f"internal server error while handling {frame.message_type}",
                                     source="server")
                reply = self._reply(frame, gate.error(error) if gate else error)
            if state is not None and frame.session_id is not None:
                if invalidated == "session" or self._lookup(frame.session_id) is None:
                    self._active_sessions.pop(frame.session_id, None)
                if state.config is not config:
                    invalidated = "session"
                elif invalidated is None and state.current is not previous:
                    invalidated = "episode"
            data = await self._encode_reply(frame, reply, invalidated=invalidated, gate=gate)
            if data:
                self._cache_put(key, fp, data)
            return data
        finally:
            self._inflight.pop(key, None)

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
        if isinstance(self._backend, BaseEnv) and self.config.auth_token is not None:
            self._backend._session.host = weakref.ref(self)
        if self.config.session_idle_timeout_s is not None and self._reaper_task is None:
            self._reaper_task = asyncio.create_task(self._reaper_loop())

    def _close_owned(self) -> None:
        with ExitStack() as stack:
            if self._idle is not None:
                stack.callback(self._idle.close)
                self._idle = None
            for env in self._sessions.values():
                env._session.host = None
                stack.callback(env.close)
            self._sessions.clear()

    async def stop(self) -> None:
        if self._authority is not None:
            self._authority.clear()
        if isinstance(self._backend, BaseEnv):
            self._backend._session.host = None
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
        self._committed.clear()
        self._cache_bytes = 0
        self._active_sessions.clear()
        if self.dispatcher is not None and not isinstance(self._backend, BaseEnv):
            await self.dispatcher.run_async(self._close_owned)
        if self._sim_executor is not None:
            try:
                if not isinstance(self._backend, BaseEnv):
                    await asyncio.wrap_future(self._sim_executor.submit(self._close_owned))
            finally:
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
                if isinstance(self._backend, BaseEnv):
                    self._backend.close()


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
    backend: BaseEnv | Callable[[], BaseEnv],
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
    """Serve a shared BaseEnv instance or a zero-argument factory for independent sessions.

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
    "resolve_server_auth_token",
    "serve",
]
