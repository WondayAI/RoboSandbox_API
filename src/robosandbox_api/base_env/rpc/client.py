"""Peer Provider 2 (Client side): Async and sync WebSocket RPC environment clients."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, TypeVar
from uuid import uuid4

import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed
from websockets.frames import CloseCode

from ..session import (
    Episode, SessionState, action_env_ids, expected_episode, late_action_result, select_env_ids,
    session_action_spec, slot_ids,
)
from robosandbox_api.base_env.protocol import (
    PROTOCOL_VERSION,
    ErrorCode,
    SandboxError,
    ServerRestartedError,
)
from robosandbox_api.base_env.rpc.wire import (
    REQUEST_RESPONSE_PAIRS,
    MessageType,
    RpcFrame,
    decode_frame,
    encode_frame,
    normalize_keepalive,
)
from robosandbox_api.base_env.source import _reset_params, _session_params
from robosandbox_api.base_env.observations import SensorConfig, sensor_options
from robosandbox_api.base_env.types import (
    AbortResult,
    CancelChunkResult,
    Capabilities,
    CloseSessionResult,
    CreateSessionResult,
    FinishResult,
    HealthStatus,
    ImageEncoding,
    GetObsResult,
    MetadataInfo,
    ResetResult,
    RewardMode,
    ScoreResult,
    TakeActionChunkResult,
    TakeActionResult,
    TaskSpec,
    clone_data,
    decode_obs_images,
)
from robosandbox_api.data_format import ActionSpec, RobotDescription

logger = logging.getLogger(__name__)
T = TypeVar("T")

_ACTION_FIELDS = {
    MessageType.TAKE_ACTION: "actions",
    MessageType.TAKE_ACTION_CHUNK: "action_chunks",
}


def _decode_payload_images(payload: dict[str, Any]) -> dict[str, Any]:
    obs = payload.get("observations")
    if obs is not None:
        decode_obs_images(obs)
    infos = payload.get("infos")
    if isinstance(infos, list):
        for info in infos:
            if isinstance(info, dict) and info.get("final_observation") is not None:
                decode_obs_images(info["final_observation"])
    return payload


@dataclass
class RpcConfig:
    url: str
    auth_token: str | None = field(default=None, repr=False)
    connect_timeout_s: float = 10.0
    handshake_timeout_s: float = 10.0
    request_timeout_s: float = 1200.0
    max_connect_attempts: int = 30
    connect_retry_delay_s: float = 0.5
    max_connect_seconds: float | None = 60.0
    ws_ping_interval_s: float | None = 20.0
    ws_ping_timeout_s: float | None = 20.0
    decode_images: bool = True
    # One reply can contain a batch of RGB-D camera frames.
    max_message_bytes: int = 1024**3

    def __post_init__(self) -> None:
        if not self.url:
            raise ValueError("url must not be empty")
        if type(self.max_message_bytes) is not int or self.max_message_bytes < 1:
            raise ValueError("max_message_bytes must be a positive integer")
        self.ws_ping_interval_s, self.ws_ping_timeout_s = normalize_keepalive(
            self.ws_ping_interval_s, self.ws_ping_timeout_s
        )


class AsyncRpcEnv:
    """Asynchronous WebSocket RPC client implementing :class:`AsyncSandboxEnv`."""

    def __init__(self, config: RpcConfig) -> None:
        self.config = config
        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._unconfirmed_actions: dict[str, tuple[RpcFrame, str | None]] = {}
        self._pending: dict[str, asyncio.Future[RpcFrame]] = {}
        self._connect_lock = asyncio.Lock()
        self._create_lock = asyncio.Lock()
        self._reset_lock = asyncio.Lock()
        self._unconfirmed_resets: set[str] = set()
        self._send_lock = asyncio.Lock()
        self._server_instance_id: str | None = None
        self._handshake_done = False
        self._closed = False
        self._close_epoch = 0

        self.session_id: str | None = None
        self._session_generation: str | None = None
        self._session = SessionState()
        self._session_token: str | None = None
        self._supports_take_action_env_ids = False
        self._supports_replay_only = False
        self._supports_creation_ack = False
        self.batch_id: str | None = None
        self.action_spec: ActionSpec | None = None
        self.task_specs: tuple[TaskSpec, ...] = ()

    @property
    def server_instance_id(self) -> str | None:
        return self._server_instance_id

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._handshake_done and not self._closed

    async def connect(self) -> dict[str, Any]:
        epoch = self._close_epoch
        async with self._connect_lock:
            if epoch != self._close_epoch:
                raise ConnectionError("client closed while waiting to connect")
            self._closed = False
            return await self._ensure_connected_locked()

    async def close(self) -> None:
        # Disconnecting doesn't end the server episode. Keep its generation
        # alongside the batch ID so reconnects cannot target a later reset.
        self._closed = True
        self._close_epoch += 1
        ws = self._ws
        if ws is not None:
            with suppress(Exception):
                frame = RpcFrame(
                    message_type=MessageType.CLOSE.value,
                    request_id=uuid4().hex,
                    session_id=self.session_id,
                )
                async with self._send_lock:
                    await asyncio.wait_for(ws.send(encode_frame(frame)), timeout=1.0)
        await self._teardown_ws(ConnectionError("client closed"))

    async def __aenter__(self) -> AsyncRpcEnv:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Transport internals
    # ------------------------------------------------------------------

    async def _teardown_ws(self, exc: Exception) -> None:
        self._handshake_done = False
        task, self._recv_task = self._recv_task, None
        ws, self._ws = self._ws, None
        self._fail_pending(exc)
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            with suppress(BaseException):
                await task
        if ws is not None:
            with suppress(Exception):
                await ws.close()

    def _fail_pending(self, exc: Exception) -> None:
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    async def _recv_loop(self, ws: ClientConnection) -> None:
        disconnect_err: ConnectionError | SandboxError | None = None
        try:
            async for raw in ws:
                frame = decode_frame(raw)
                fut = self._pending.pop(frame.request_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(frame)
            # ``websockets`` exits ``async for`` cleanly without raising on
            # ``ConnectionClosedOK`` (e.g. server graceful shutdown / K8s Pod
            # termination sending close code 1000/1001). Reject all in-flight
            # futures immediately instead of stalling until ``request_timeout_s``.
            code = getattr(ws, "close_code", None)
            reason = getattr(ws, "close_reason", "")
            disconnect_err = ConnectionError(
                f"WebSocket closed by peer (code={code}, reason={reason!r})"
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if (
                isinstance(exc, ConnectionClosed)
                and exc.sent is not None
                and exc.sent.code == CloseCode.MESSAGE_TOO_BIG
                and not exc.rcvd_then_sent
            ):
                # Reconnecting would request the same oversized reply again.
                disconnect_err = SandboxError(
                    ErrorCode.CAPACITY_EXCEEDED,
                    f"RPC response exceeds max_message_bytes={self.config.max_message_bytes}",
                )
            else:
                disconnect_err = ConnectionError(f"WebSocket disconnected: {exc}")
        finally:
            if self._ws is ws:
                self._handshake_done = False
                self._ws = None
                if disconnect_err is not None:
                    self._fail_pending(disconnect_err)

    async def _ensure_connected_locked(self) -> dict[str, Any]:
        if self._closed:
            raise ConnectionError("client closed")
        if (
            self._ws is not None
            and self._handshake_done
            and self._recv_task is not None
            and not self._recv_task.done()
        ):
            return {"ok": True, "server_instance_id": self._server_instance_id}

        deadline = (
            time.monotonic() + self.config.max_connect_seconds
            if self.config.max_connect_seconds is not None
            else None
        )
        last_err: Exception | None = None

        for attempt in range(1, self.config.max_connect_attempts + 1):
            if self._closed:
                raise ConnectionError("client closed during connect")
            try:
                ws = await websockets.connect(
                    self.config.url,
                    open_timeout=self.config.connect_timeout_s,
                    ping_interval=self.config.ws_ping_interval_s,
                    ping_timeout=self.config.ws_ping_timeout_s,
                    max_size=self.config.max_message_bytes,
                )
                if self._closed:
                    await ws.close()
                    raise ConnectionError("client closed during connect")
                self._handshake_done = False
                self._ws = ws
                self._recv_task = asyncio.create_task(self._recv_loop(ws))
                hello = {"protocol_version": PROTOCOL_VERSION}
                if self._session_token:
                    hello["session_token"] = self._session_token
                if self.config.auth_token is not None:
                    hello["auth_token"] = self.config.auth_token
                ack = await self._send_once(
                    RpcFrame(MessageType.HELLO.value, uuid4().hex, payload=hello),
                    timeout_s=self.config.handshake_timeout_s,
                )
                if self._closed:
                    raise ConnectionError("client closed during handshake")
                if ack.payload.get("protocol_version") != PROTOCOL_VERSION:
                    raise SandboxError(ErrorCode.INVALID_FRAME, "unsupported RPC protocol version")
                if self._session_token and "linked" not in ack.payload:
                    raise SandboxError(ErrorCode.UNAUTHORIZED, "session binding not confirmed")
                self._supports_take_action_env_ids = ack.payload.get("supports_take_action_env_ids") is True
                self._supports_replay_only = ack.payload.get("supports_replay_only") is True
                self._supports_creation_ack = ack.payload.get("supports_creation_ack") is True
                new_id = ack.payload.get("server_instance_id")
                if self._server_instance_id is not None and str(new_id) != self._server_instance_id:
                    old_id = self._server_instance_id
                    self._server_instance_id = new_id
                    self._clear_session()
                    raise ServerRestartedError(
                        f"server restarted (old={old_id}, new={new_id})"
                    )
                if new_id is not None:
                    self._server_instance_id = str(new_id)
                self._handshake_done = True
                return dict(ack.payload)
            except SandboxError as exc:
                await self._teardown_ws(exc)
                raise
            except Exception as exc:
                last_err = exc
                await self._teardown_ws(ConnectionError(str(exc)))
                if self._closed or attempt >= self.config.max_connect_attempts:
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                await asyncio.sleep(self.config.connect_retry_delay_s)
            except BaseException:
                await self._teardown_ws(ConnectionError("handshake cancelled"))
                raise

        if self._closed:
            raise ConnectionError("client closed during connect") from last_err
        raise SandboxError(
            ErrorCode.CONNECT_FAILED, f"could not connect after {self.config.max_connect_attempts} attempts: {last_err}",
            source="transport", write_state="unchanged",
        ) from last_err

    async def _close_abandoned_session(
        self, session_id: str, session_generation: str | None
    ) -> None:
        """Best-effort release when cancellation interrupts creation confirmation."""
        with suppress(Exception):
            cfg = RpcConfig(
                url=self.config.url,
                auth_token=self.config.auth_token,
                connect_timeout_s=min(self.config.connect_timeout_s, 3.0),
                handshake_timeout_s=min(self.config.handshake_timeout_s, 3.0),
                request_timeout_s=min(self.config.request_timeout_s, 5.0),
                max_connect_attempts=2,
                connect_retry_delay_s=0.1,
                max_connect_seconds=5.0,
                decode_images=False,
            )
            async with AsyncRpcEnv(cfg) as cleaner:
                if (
                    self._server_instance_id is not None
                    and cleaner.server_instance_id is not None
                    and cleaner.server_instance_id != self._server_instance_id
                ):
                    return
                frame = RpcFrame(
                    message_type=MessageType.CLOSE_SESSION.value,
                    request_id=uuid4().hex,
                    session_id=session_id,
                    session_generation=session_generation,
                    payload={"session_id": session_id},
                )
                await cleaner._send_once(frame, timeout_s=cfg.request_timeout_s)

    async def _send_once(self, frame: RpcFrame, *, timeout_s: float) -> RpcFrame:
        ws = self._ws
        if ws is None:
            raise ConnectionError("not connected")
        # Older protocol 3.0 servers silently ignore extra payload keys. A full
        # permutation would move the wrong slots. Check each connection, including
        # replay after a reconnect and requests made through a session link.
        if (
            (frame.message_type in _ACTION_FIELDS or frame.message_type == MessageType.SCORE)
            and frame.payload.get("env_ids") is not None
            and not self._supports_take_action_env_ids
        ):
            raise SandboxError(
                ErrorCode.UNSUPPORTED_OPERATION,
                f"server does not support {frame.message_type}(env_ids=...)",
            )
        confirm = frame.message_type == MessageType.CREATE_SESSION and self._supports_creation_ack
        if confirm:
            frame.payload["_confirm_delivery"] = True
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[RpcFrame] = loop.create_future()
        config, episode = self._session.config, self._session.current
        instance = self._server_instance_id
        if frame.request_id in self._pending:
            raise SandboxError(ErrorCode.SLOT_BUSY, "already waiting for this action result",
                               write_state="pending", details={"request_id": frame.request_id})
        self._pending[frame.request_id] = fut
        sent = False
        ack_attempted = False
        reply: RpcFrame | None = None
        try:
            async with self._send_lock:
                data = encode_frame(frame)
                sent = True
                await ws.send(data)
            reply = await asyncio.wait_for(asyncio.shield(fut), timeout=timeout_s)
            if confirm and reply.message_type == MessageType.CREATE_SESSION_RESULT:
                # A write on the server doesn't guarantee the caller received
                # its reservation. Confirm on this exact socket before reuse.
                ack = RpcFrame(
                    MessageType.HEARTBEAT.value, uuid4().hex, session_id=reply.session_id,
                    session_generation=reply.session_generation, payload={"creation_ack": frame.request_id},
                )
                async with self._send_lock:
                    ack_attempted = True
                    await ws.send(encode_frame(ack))
        except BaseException as exc:
            if (sent and isinstance(exc, asyncio.CancelledError) and frame.message_type in _ACTION_FIELDS
                    and episode is self._session.current and config is self._session.config):
                # The local task stopped waiting, but the worker may still commit.
                frame.replay_only = True
                self._unconfirmed_actions[frame.request_id] = (frame, instance)
                late_cb = late_action_result.get()
                timer = loop.call_later(timeout_s, self._pending.pop, frame.request_id, None)

                def on_late(done: asyncio.Future[RpcFrame]) -> None:
                    timer.cancel()
                    if done.cancelled() or done.exception() is not None:
                        return
                    late = done.result()
                    if late.message_type == MessageType.ERROR and late.payload.get("write_state") == "pending":
                        return
                    if self._unconfirmed_actions.pop(frame.request_id, None) is None:
                        return
                    if late_cb is not None and late.message_type == REQUEST_RESPONSE_PAIRS[frame.message_type]:
                        late_cb(late.payload)

                fut.add_done_callback(on_late)
            else:
                self._pending.pop(frame.request_id, None)
                if not fut.done():
                    fut.cancel()
                elif not fut.cancelled():
                    fut.exception()
            if sent and frame.message_type == MessageType.RESET and frame.session_id and self._session.config is config:
                # The server may commit after a disconnect, timeout or cancellation.
                # A partial reset can retain the batch ID while changing episodes.
                self._unconfirmed_reset(frame.session_id)
            if frame.message_type == MessageType.CREATE_SESSION and (
                isinstance(exc, (asyncio.TimeoutError, asyncio.CancelledError)) or ack_attempted
            ):
                # A late session ID has no caller to release it. Drop this
                # transport so the server can reclaim an undelivered result.
                if frame.session_id is not None and self._session.config is config:
                    self._clear_session()
                async with self._connect_lock:
                    if self._ws is ws:
                        await self._teardown_ws(ConnectionError("create_session interrupted"))
                    else:
                        with suppress(Exception):
                            await ws.close()
                if ack_attempted and reply is not None and reply.session_id:
                    await asyncio.shield(
                        self._close_abandoned_session(reply.session_id, reply.session_generation)
                    )
            if not isinstance(exc, asyncio.TimeoutError):
                raise
            raise SandboxError(
                ErrorCode.TIMEOUT,
                f"request {frame.message_type!r} timed out after {timeout_s}s",
                source="transport", details={"request_id": frame.request_id, "timeout_s": timeout_s},
                write_state="pending" if sent and frame.message_type in (
                    *_ACTION_FIELDS, MessageType.FINISH, MessageType.RESET, MessageType.ABORT, MessageType.CREATE_SESSION,
                ) else None,
            ) from exc

        # A later reset or replacement may already have arrived, even with
        # identical session and batch IDs.
        current = (
            frame.session_id is not None and frame.session_id == self.session_id
            and frame.session_generation == self._session_generation
            and config is self._session.config and episode is self._session.current
            and (episode is None or frame.payload.get("episode_id", episode.generation) == episode.generation)
        )
        if reply.message_type == MessageType.ERROR.value:
            error = SandboxError.from_error_payload(reply.payload)
            if current:
                if reply.payload.get("invalidated") == "session" or error.code == ErrorCode.SESSION_NOT_FOUND:
                    self._clear_session()
                elif reply.payload.get("invalidated") == "episode":
                    self._end_episode()
            if (frame.message_type == MessageType.RESET and frame.session_id
                    and error.write_state == "pending" and self._session.config is config):
                self._unconfirmed_reset(frame.session_id)
            raise error

        expected = REQUEST_RESPONSE_PAIRS.get(frame.message_type)
        if expected is not None and reply.message_type != expected:
            raise SandboxError(
                ErrorCode.INVALID_PROVIDER_RESULT,
                f"expected reply {expected!r} for {frame.message_type!r}, got {reply.message_type!r}",
            )
        if frame.message_type in _ACTION_FIELDS and frame.session_generation and not current:
            raise SandboxError(ErrorCode.STALE_EPISODE, "episode changed before action reply")
        if current and frame.message_type in (MessageType.FINISH, MessageType.ABORT):
            self._end_episode()
        return reply

    async def _request(
        self,
        message_type: MessageType,
        payload: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
        timeout_s: float | None = None,
    ) -> RpcFrame:
        owned = session_id is not None and session_id == self.session_id
        frame = RpcFrame(
            message_type=message_type.value,
            request_id=uuid4().hex,
            session_id=session_id,
            session_generation=self._session_generation if owned else None,
            batch_id=batch_id,
            payload=clone_data(payload) if message_type in _ACTION_FIELDS else dict(payload or {}),
        )
        if message_type in (
            MessageType.TAKE_ACTION, MessageType.TAKE_ACTION_CHUNK, MessageType.CANCEL_CHUNK,
            MessageType.GET_OBS, MessageType.SCORE, MessageType.FINISH, MessageType.ABORT,
        ):
            if session_id in self._unconfirmed_resets:
                raise SandboxError(ErrorCode.STALE_EPISODE, "reset all slots after an unconfirmed reset")
            episode = self._session.current
            if owned and episode is not None:
                frame.payload["episode_id"] = episode.generation
        generation = expected_episode.get()
        if generation is not None:
            frame.payload["episode_id"] = generation
        effective_timeout = (
            self.config.request_timeout_s if timeout_s is None else float(timeout_s)
        )
        if (message_type in _ACTION_FIELDS or message_type == MessageType.FINISH
                or (message_type == MessageType.SCORE and frame.payload.get("final_check"))):
            self._require_confirmed_actions(session_id)
        async with self._connect_lock:
            await self._ensure_connected_locked()
            ws = self._ws
            instance = self._server_instance_id
        try:
            return await self._send_once(frame, timeout_s=effective_timeout)
        except SandboxError as exc:
            if exc.source == "transport" and exc.code == ErrorCode.TIMEOUT:
                logger.warning("RPC deadline exceeded", extra=dict(
                    operation=message_type.value, request_id=frame.request_id, source=exc.source,
                    code=exc.code.value, elapsed_s=effective_timeout, write_state=exc.write_state,
                ))
            if message_type not in _ACTION_FIELDS or exc.write_state != "pending":
                raise
        except (ConnectionClosed, ConnectionError, OSError) as exc:
            logger.warning("RPC connection lost", extra=dict(
                operation=message_type.value, request_id=frame.request_id, source="transport",
                code=ErrorCode.CONNECTION_LOST.value,
            ))
            async with self._connect_lock:
                if self._ws is ws:
                    await self._teardown_ws(ConnectionError("connection dropped"))
                if not self._closed and message_type not in _ACTION_FIELDS:
                    await self._ensure_connected_locked()
            if not self._closed and message_type in (
                MessageType.HEALTH, MessageType.CAPABILITIES, MessageType.GET_DOC, MessageType.GET_META_INFO,
                MessageType.GET_ROBOT_DESCRIPTION, MessageType.SESSION_SNAPSHOT, MessageType.GET_OBS,
            ):
                try:
                    return await self._send_once(frame, timeout_s=effective_timeout)
                except (ConnectionClosed, ConnectionError, OSError) as retry_error:
                    raise SandboxError(ErrorCode.CONNECTION_LOST, f"lost {message_type.value} reply after reconnect",
                                       source="transport") from retry_error
            if message_type not in _ACTION_FIELDS:
                write = message_type in (MessageType.CREATE_SESSION, MessageType.CLOSE_SESSION,
                                         MessageType.RESET, MessageType.FINISH, MessageType.ABORT)
                raise SandboxError(ErrorCode.CONNECTION_LOST, f"lost {message_type.value} reply",
                                   source="transport", write_state="pending" if write else None) from exc
        # The original request may still commit. Never send a second mutation.
        frame.replay_only = True
        if owned and self._session.current is not episode:
            raise SandboxError(ErrorCode.STALE_EPISODE, "episode changed while waiting for action")
        self._unconfirmed_actions[frame.request_id] = (frame, instance)
        if self._closed:
            raise SandboxError(ErrorCode.CONNECTION_LOST, "client closed during action", source="transport",
                               write_state="pending", details={"request_id": frame.request_id})
        return await self._recover_action(frame, effective_timeout)

    def _require_confirmed_actions(self, session_id: str | None) -> None:
        for pending, _ in self._unconfirmed_actions.values():
            if pending.session_id == session_id:
                raise SandboxError(ErrorCode.SLOT_BUSY, "recover the outstanding action before writing",
                                   write_state="pending", details={"request_id": pending.request_id})

    async def _recover_action(self, frame: RpcFrame, timeout_s: float) -> RpcFrame:
        request_id = frame.request_id
        _, instance = self._unconfirmed_actions[request_id]
        try:
            async with self._connect_lock:
                await self._ensure_connected_locked()
            if request_id not in self._unconfirmed_actions:
                raise SandboxError(ErrorCode.STALE_EPISODE, "episode changed before result query")
            if not instance or instance != self._server_instance_id or not self._supports_replay_only:
                raise SandboxError(ErrorCode.CONNECTION_LOST, "server cannot verify action delivery",
                                   source="transport", write_state="pending")
            result = await self._send_once(frame, timeout_s=timeout_s)
            if request_id not in self._unconfirmed_actions:
                raise SandboxError(ErrorCode.STALE_EPISODE, "episode changed during result query")
        except SandboxError as exc:
            if exc.write_state == "pending" or exc.code in (ErrorCode.CONNECT_FAILED, ErrorCode.UNAUTHORIZED):
                exc.write_state = "pending"
                exc.details["request_id"] = request_id
                exc.pending_action_id = request_id
            else:
                self._unconfirmed_actions.pop(request_id, None)
            raise
        except (ConnectionClosed, ConnectionError, OSError) as exc:
            error = SandboxError(ErrorCode.CONNECTION_LOST, "lost action verification reply",
                                 source="transport", write_state="pending", details={"request_id": request_id})
            error.pending_action_id = request_id
            raise error from exc
        self._unconfirmed_actions.pop(request_id, None)
        logger.info("action recovered", extra=dict(operation=frame.message_type, request_id=request_id))
        return result

    async def recover_action(self, request_id: str) -> TakeActionResult | TakeActionChunkResult:
        """Query a pending action on its original service, without executing it again."""
        if request_id not in self._unconfirmed_actions:
            raise SandboxError(ErrorCode.INVALID_FRAME, f"no pending action for request_id={request_id!r}")
        frame, _ = self._unconfirmed_actions[request_id]
        generation = expected_episode.get()
        if generation is not None and generation != frame.payload.get("episode_id"):
            raise SandboxError(ErrorCode.STALE_EPISODE, "action belongs to another episode")
        return (await self._recover_action(frame, self.config.request_timeout_s)).payload

    def _forget_actions(self, sid: str | None) -> None:
        self._unconfirmed_actions = {key: action for key, action in self._unconfirmed_actions.items()
                                     if action[0].session_id != sid}

    def _resolve_session_id(self, session_id: str | None) -> str:
        sid = session_id if session_id is not None else self.session_id
        if not sid:
            raise SandboxError(
                ErrorCode.SESSION_NOT_FOUND, "no active session_id; call create_session() first"
            )
        return sid

    # ------------------------------------------------------------------
    # AsyncSandboxEnv API
    # ------------------------------------------------------------------

    async def health(self) -> HealthStatus:
        return dict((await self._request(MessageType.HEALTH)).payload)  # type: ignore[return-value]

    async def capabilities(self) -> Capabilities:
        reply = await self._request(MessageType.CAPABILITIES, session_id=self.session_id)
        return dict(reply.payload)  # type: ignore[return-value]

    async def get_doc(self) -> str:
        reply = await self._request(MessageType.GET_DOC, {}, session_id=self.session_id)
        return str(reply.payload.get("text", ""))

    async def get_meta_info(self, env_ids: Sequence[int] | None = None) -> list[MetadataInfo]:
        ids = select_env_ids(env_ids, self._session.config.get("num_envs")) if env_ids is not None else None
        payload = {"env_ids": ids} if ids is not None else {}
        reply = await self._request(
            MessageType.GET_META_INFO, payload, session_id=self.session_id
        )
        return list(reply.payload.get("meta_infos") or [])  # type: ignore[return-value]

    async def get_robot_description(
        self, env_ids: Sequence[int] | None = None
    ) -> list[RobotDescription]:
        ids = select_env_ids(env_ids, self._session.config.get("num_envs")) if env_ids is not None else None
        payload = {"env_ids": ids} if ids is not None else {}
        reply = await self._request(
            MessageType.GET_ROBOT_DESCRIPTION, payload, session_id=self.session_id
        )
        return list(reply.payload.get("robot_descriptions") or [])  # type: ignore[return-value]

    async def create_session(
        self,
        *,
        tasks: str | Sequence[str] | Mapping[str, int] | None = None,
        task_name: str | None = None,
        env_cfg_type: str | None = None,
        num_envs: int | None = None,
        sensors: SensorConfig | None = None,
        reward_mode: RewardMode | None = None,
        image_encoding: ImageEncoding = "raw",
        jpeg_quality: int = 95,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        auto_reset: bool = False,
        terminate_on_success: bool = False,
        output_subdir: str | None = None,
        force: bool = False,
        extra: Mapping[str, Any] | None = None,
    ) -> CreateSessionResult:
        if tasks is None and task_name is None:
            raise ValueError("either 'tasks' or 'task_name' is required")
        payload = _session_params(
            sensors=sensor_options(sensors), image_encoding=image_encoding, jpeg_quality=jpeg_quality,
            auto_reset=auto_reset, terminate_on_success=terminate_on_success, force=force,
            reward_mode=reward_mode, tasks=tasks, task_name=task_name, env_cfg_type=env_cfg_type,
            num_envs=num_envs, max_steps=max_steps, output_subdir=output_subdir,
        )
        if extra:
            if set(payload).intersection(extra):
                raise ValueError("duplicate session parameters")
            payload.update(extra)
        payload["_max_reply_bytes"] = self.config.max_message_bytes

        async with self._create_lock:
            reply = await self._request(
                MessageType.CREATE_SESSION, payload, session_id=self.session_id if force else None,
            )
            result = dict(reply.payload)
            result["sensors"] = SensorConfig(**result["sensors"])
            self._forget_actions(self.session_id)
            self.session_id = result["session_id"]
            self._session_generation = reply.session_generation
            self._unconfirmed_resets.discard(self.session_id)
            self._session.create(result)
            self.batch_id = None
            self.task_specs = tuple(clone_data(spec) for spec in result["task_specs"])
            self.action_spec = clone_data(session_action_spec(self.task_specs))
            return result  # type: ignore[return-value]

    def _unconfirmed_reset(self, sid: str) -> None:
        self._unconfirmed_resets.add(sid)
        if sid == self.session_id:
            self._end_episode()

    def _end_episode(self) -> None:
        self._forget_actions(self.session_id)
        self.batch_id = None
        self._session.end()

    def _clear_session(self) -> None:
        self._end_episode()
        self.session_id = None
        self._session_generation = None
        self._session.config = {}
        self.action_spec = None
        self.task_specs = ()

    async def close_session(self, session_id: str | None = None) -> CloseSessionResult:
        sid = self._resolve_session_id(session_id)
        config = self._session.config
        reply = await self._request(
            MessageType.CLOSE_SESSION, {"session_id": sid}, session_id=sid
        )
        if reply.payload.get("ok", True) is True and self._session.config is config:
            self._unconfirmed_resets.discard(sid)
            if sid == self.session_id:
                self._clear_session()
        return dict(reply.payload)  # type: ignore[return-value]

    async def reset(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        seeds: Sequence[int] | None = None,
        layout_ids: Sequence[str | int | None] | None = None,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        record_video: bool = False,
        hard_reset: bool = False,
        video_tag: str | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ResetResult:
        sid = self._resolve_session_id(session_id)
        config = self._session.config if sid == self.session_id else None
        n = config.get("num_envs") if config is not None else None
        payload, ids = _reset_params(
            n, env_ids=env_ids, seeds=seeds, layout_ids=layout_ids, max_steps=max_steps,
            record_video=record_video, hard_reset=hard_reset, video_tag=video_tag, batch_id=batch_id,
        )
        payload["session_id"] = sid

        # Reset replies replace the local generation. Submit the next reset
        # only after the preceding one has updated or invalidated that cache.
        def check_binding() -> None:
            if config is not (self._session.config if sid == self.session_id else None):
                raise SandboxError(ErrorCode.STALE_EPISODE, "session changed during reset")

        async with self._reset_lock:
            check_binding()
            if ids is not None and len(ids) != n:
                self._require_confirmed_actions(sid)
            if sid in self._unconfirmed_resets and ids is not None and ids != list(range(n or 0)):
                raise SandboxError(ErrorCode.STALE_EPISODE, "reset all slots after an unconfirmed reset")
            reply = await self._request(
                MessageType.RESET, payload, session_id=sid, batch_id=batch_id
            )
            check_binding()
            result = ResetResult(**reply.payload)
            self._forget_actions(sid)
            self._unconfirmed_resets.discard(sid)
            if config is not None:
                self.batch_id = reply.batch_id
                if self.batch_id is not None:
                    # The server owns the frames. Links fetch them when they open.
                    self._session.current = Episode(
                        sid, self.batch_id, result["episode_id"], config, config["num_envs"], {},
                    )
            return result

    async def _episode_request(
        self, method: MessageType, session_id: str | None, batch_id: str | None,
        env_ids: Sequence[int] | None = None, **payload: Any,
    ) -> dict[str, Any]:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload["session_id"] = sid
        if bid is not None:
            payload["batch_id"] = bid
        if env_ids is not None:
            n = self._session.config.get("num_envs") if sid == self.session_id else None
            if method in _ACTION_FIELDS:
                payload["env_ids"] = action_env_ids(payload[_ACTION_FIELDS[method]], env_ids, n)
            elif method == MessageType.SCORE:
                payload["env_ids"] = select_env_ids(env_ids, n)
            else:
                payload["env_ids"] = slot_ids(env_ids, n)
        reply = await self._request(method, payload, session_id=sid, batch_id=bid)
        return reply.payload

    async def take_action(
        self,
        actions: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionResult:
        return await self._episode_request(
            MessageType.TAKE_ACTION, session_id, batch_id, env_ids, actions=actions,
        )

    async def take_action_chunk(
        self,
        action_chunks: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionChunkResult:
        return await self._episode_request(
            MessageType.TAKE_ACTION_CHUNK, session_id, batch_id, env_ids, action_chunks=action_chunks,
        )

    async def _session_snapshot(self, generation: str) -> dict[str, Any]:
        # Another connection may have advanced this episode since our last request.
        episode = self._session.require(generation)
        reply = await self._request(
            MessageType.SESSION_SNAPSHOT,
            {"episode_id": generation},
            session_id=episode.session_id,
            batch_id=episode.batch_id,
        )
        return _decode_payload_images(reply.payload) if self.config.decode_images else reply.payload

    async def get_obs(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> GetObsResult:
        data = await self._episode_request(MessageType.GET_OBS, session_id, batch_id, env_ids)
        if self.config.decode_images:
            decode_obs_images(data["observations"])
        return GetObsResult(
            observations=data["observations"], step_counts=data["step_counts"], dones=data["dones"],
        )

    async def cancel_chunk(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> CancelChunkResult:
        data = await self._episode_request(MessageType.CANCEL_CHUNK, session_id, batch_id, env_ids)
        return CancelChunkResult(ok=bool(data["ok"]))

    async def score(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ScoreResult:
        payload = await self._episode_request(
            MessageType.SCORE, session_id, batch_id, env_ids, final_check=bool(final_check),
        )
        return ScoreResult(
            scores=payload["scores"],
            goal_success=payload["goal_success"],
            dones=payload["dones"],
            step_counts=payload["step_counts"],
            reward_breakdown=payload["reward_breakdown"],
        )

    async def finish(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> FinishResult:
        payload = await self._episode_request(MessageType.FINISH, session_id, batch_id)
        fields = (
            "scores", "goal_success", "dones", "step_counts", "reward_breakdown",
            "summary", "artifacts", "video_paths",
        )
        return FinishResult(**{key: payload[key] for key in fields if key in payload})

    async def abort(
        self,
        *,
        reason: str = "",
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> AbortResult:
        payload = await self._episode_request(MessageType.ABORT, session_id, batch_id, reason=str(reason))
        return dict(payload)  # type: ignore[return-value]


class RpcEnv:
    """Synchronous WebSocket RPC client implementing :class:`SandboxEnv`.

    Runs :class:`AsyncRpcEnv` on a dedicated background asyncio thread so WS
    heartbeats stay alive during long blocking training or inference steps.
    """

    def __init__(self, config: RpcConfig) -> None:
        self._closed = False
        self._lifecycle_lock = threading.Lock()
        self._calls = set()
        self._start_loop(config)

    def _start_loop(self, config: RpcConfig) -> None:
        self._async = AsyncRpcEnv(config)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name="robosandbox-rpc-loop", daemon=True
        )
        self._thread.start()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run(self, coro: Coroutine[Any, Any, T]) -> T:
        # A first handshake can be initiated by any method. Retire a failed
        # loop only after every caller using that loop has received its result.
        with self._lifecycle_lock:
            if self._closed or self._loop.is_closed():
                coro.close()
                raise ConnectionError("RpcEnv is closed")
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
            self._calls.add(future)
        try:
            return future.result()
        finally:
            with self._lifecycle_lock:
                self._calls.discard(future)
                if (not self._closed and not self._calls
                        and self.server_instance_id is None and not self._async.is_connected):
                    self._stop_loop()

    @property
    def session_id(self) -> str | None:
        return self._async.session_id

    @property
    def _session(self) -> SessionState:
        return self._async._session

    @property
    def batch_id(self) -> str | None:
        return self._async.batch_id

    @property
    def server_instance_id(self) -> str | None:
        return self._async.server_instance_id

    @property
    def action_spec(self) -> ActionSpec | None:
        return clone_data(self._async.action_spec) if self._async.action_spec is not None else None

    @property
    def task_specs(self) -> tuple[TaskSpec, ...]:
        return tuple(clone_data(s) for s in self._async.task_specs)

    def connect(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            if self._loop.is_closed() and not self._closed:
                # An explicit retry after an initial handshake failure.
                self._start_loop(self._async.config)
        return self._run(self._async.connect())

    def health(self) -> HealthStatus:
        return self._run(self._async.health())

    def capabilities(self) -> Capabilities:
        return self._run(self._async.capabilities())

    def get_doc(self) -> str:
        return self._run(self._async.get_doc())

    def get_meta_info(self, env_ids: Sequence[int] | None = None) -> list[MetadataInfo]:
        return self._run(self._async.get_meta_info(env_ids))

    def get_robot_description(
        self, env_ids: Sequence[int] | None = None
    ) -> list[RobotDescription]:
        return self._run(self._async.get_robot_description(env_ids))

    def create_session(self, **kwargs: Any) -> CreateSessionResult:
        return self._run(self._async.create_session(**kwargs))

    def close_session(self, session_id: str | None = None) -> CloseSessionResult:
        return self._run(self._async.close_session(session_id))

    def reset(self, **kwargs: Any) -> ResetResult:
        return self._run(self._async.reset(**kwargs))

    def take_action(
        self,
        actions: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionResult:
        return self._run(
            self._async.take_action(actions, env_ids, session_id=session_id, batch_id=batch_id)
        )

    def take_action_chunk(
        self,
        action_chunks: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionChunkResult:
        return self._run(
            self._async.take_action_chunk(
                action_chunks, env_ids, session_id=session_id, batch_id=batch_id
            )
        )

    def recover_action(self, request_id: str) -> TakeActionResult | TakeActionChunkResult:
        return self._run(self._async.recover_action(request_id))

    def _session_snapshot(self, generation: str) -> dict[str, Any]:
        return self._run(self._async._session_snapshot(generation))

    def get_obs(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> GetObsResult:
        return self._run(
            self._async.get_obs(
                env_ids=env_ids, session_id=session_id, batch_id=batch_id
            )
        )

    def cancel_chunk(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> CancelChunkResult:
        return self._run(
            self._async.cancel_chunk(
                env_ids=env_ids, session_id=session_id, batch_id=batch_id
            )
        )

    def score(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ScoreResult:
        return self._run(
            self._async.score(
                env_ids=env_ids, final_check=final_check, session_id=session_id, batch_id=batch_id
            )
        )

    def finish(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> FinishResult:
        return self._run(
            self._async.finish(session_id=session_id, batch_id=batch_id)
        )

    def abort(
        self,
        *,
        reason: str = "",
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> AbortResult:
        return self._run(
            self._async.abort(
                reason=reason, session_id=session_id, batch_id=batch_id
            )
        )

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            for future in self._calls:
                future.cancel()
            if not self._loop.is_closed():
                self._stop_loop()

    def _stop_loop(self) -> None:
        with suppress(Exception):
            asyncio.run_coroutine_threadsafe(self._async.close(), self._loop).result(
                timeout=5.0
            )
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        self._loop.close()

    def __enter__(self) -> RpcEnv:
        try:
            self.connect()
        except BaseException:
            # Python skips __exit__ when entering a context manager fails.
            self.close()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def connect_rpc(
    url: str,
    *,
    auth_token: str | None = None,
    request_timeout_s: float = 1200.0,
    decode_images: bool = True,
    env_cls: type[RpcEnv] = RpcEnv,
    **kwargs: Any,
) -> RpcEnv:
    """Create a synchronous RPC environment client.

    ``env_cls`` must accept :class:`RpcConfig`. It defaults to ``RpcEnv`` so
    generic callers keep the existing behavior. Specialized consumers can
    provide a subclass with benchmark-specific client behavior.
    """
    return env_cls(
        RpcConfig(
            url=url,
            auth_token=auth_token,
            request_timeout_s=request_timeout_s,
            decode_images=decode_images,
            **kwargs,
        )
    )


def connect_rpc_async(
    url: str,
    *,
    auth_token: str | None = None,
    request_timeout_s: float = 1200.0,
    decode_images: bool = True,
    async_env_cls: type[AsyncRpcEnv] = AsyncRpcEnv,
    **kwargs: Any,
) -> AsyncRpcEnv:
    """Create an asynchronous RPC environment client.

    ``async_env_cls`` must accept :class:`RpcConfig`. It defaults to
    ``AsyncRpcEnv`` so generic callers keep the existing behavior.
    """
    return async_env_cls(
        RpcConfig(
            url=url,
            auth_token=auth_token,
            request_timeout_s=request_timeout_s,
            decode_images=decode_images,
            **kwargs,
        )
    )


__all__ = [
    "AsyncRpcEnv",
    "RpcConfig",
    "RpcEnv",
    "connect_rpc",
    "connect_rpc_async",
]
