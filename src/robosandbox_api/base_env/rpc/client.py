"""Peer Provider 2 (Client side): Async and sync WebSocket RPC environment clients."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar
from uuid import uuid4

import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed
from websockets.frames import CloseCode

from ..session import Episode, SessionState, action_env_ids, expected_episode, select_env_ids, session_action_spec
from robosandbox_api.base_env.protocol import (
    PROTOCOL_VERSION,
    VALID_FAULT_OWNERS,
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
    parse_error_code,
)
from robosandbox_api.base_env.source import serialize_max_steps, serialize_tasks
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

T = TypeVar("T")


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
        self._pending: dict[str, asyncio.Future[RpcFrame]] = {}
        self._connect_lock = asyncio.Lock()
        self._send_lock = asyncio.Lock()
        self._server_instance_id: str | None = None
        self._closed = False

        self.session_id: str | None = None
        self._session = SessionState()
        self._session_token: str | None = None
        self._supports_take_action_env_ids = False
        self.batch_id: str | None = None
        self.action_spec: ActionSpec | None = None
        self.task_specs: tuple[TaskSpec, ...] = ()

    @property
    def server_instance_id(self) -> str | None:
        return self._server_instance_id

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and not self._closed

    async def connect(self) -> dict[str, Any]:
        self._closed = False
        async with self._connect_lock:
            return await self._ensure_connected_locked()

    async def close(self) -> None:
        self._closed = True
        self._session.end()
        ws = self._ws
        if ws is not None:
            try:
                frame = RpcFrame(
                    message_type=MessageType.CLOSE.value,
                    request_id=uuid4().hex,
                    session_id=self.session_id,
                )
                async with self._send_lock:
                    await asyncio.wait_for(ws.send(encode_frame(frame)), timeout=1.0)
            except Exception:
                pass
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
        task = self._recv_task
        self._recv_task = None
        ws = self._ws
        self._ws = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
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
            if disconnect_err is not None:
                for fut in list(self._pending.values()):
                    if not fut.done():
                        fut.set_exception(disconnect_err)
                self._pending.clear()
            if self._ws is ws:
                self._ws = None

    async def _ensure_connected_locked(self) -> dict[str, Any]:
        if self._ws is not None and self._recv_task is not None and not self._recv_task.done():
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
                self._ws = ws
                self._recv_task = asyncio.create_task(self._recv_loop(ws))
                ack = await self._send_once(
                    RpcFrame(
                        message_type=MessageType.HELLO.value,
                        request_id=uuid4().hex,
                        payload={
                            "protocol_version": PROTOCOL_VERSION,
                            **({"session_token": self._session_token} if self._session_token else {}),
                            **(
                                {"auth_token": self.config.auth_token}
                                if self.config.auth_token is not None
                                else {}
                            ),
                        },
                    ),
                    timeout_s=self.config.handshake_timeout_s,
                )
                if ack.payload.get("protocol_version") != PROTOCOL_VERSION:
                    raise SandboxError(ErrorCode.INVALID_FRAME, "unsupported RPC protocol version")
                if self._session_token and "linked" not in ack.payload:
                    raise SandboxError(ErrorCode.UNAUTHORIZED, "session binding not confirmed")
                self._supports_take_action_env_ids = ack.payload.get("supports_take_action_env_ids") is True
                new_id = ack.payload.get("server_instance_id")
                if (
                    self._server_instance_id is not None
                    and new_id is not None
                    and str(new_id) != self._server_instance_id
                ):
                    await self._teardown_ws(ServerRestartedError("server restarted"))
                    raise ServerRestartedError(
                        f"server restarted (old={self._server_instance_id}, new={new_id})"
                    )
                if new_id is not None:
                    self._server_instance_id = str(new_id)
                return dict(ack.payload)
            except (SandboxError, ServerRestartedError):
                await self._teardown_ws(ConnectionError("handshake failed"))
                raise
            except Exception as exc:
                last_err = exc
                await self._teardown_ws(ConnectionError(str(exc)))
                if attempt >= self.config.max_connect_attempts:
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                await asyncio.sleep(self.config.connect_retry_delay_s)

        raise ConnectionError(
            f"failed to connect to {self.config.url}: {last_err}"
        ) from last_err

    async def _send_once(self, frame: RpcFrame, *, timeout_s: float) -> RpcFrame:
        ws = self._ws
        if ws is None:
            raise ConnectionError("not connected")
        # Older protocol 3.0 servers silently ignore extra payload keys. A full
        # permutation would move the wrong slots. Check each connection, including
        # replay after a reconnect and requests made through a session link.
        if (
            frame.message_type in (MessageType.TAKE_ACTION, MessageType.TAKE_ACTION_CHUNK, MessageType.SCORE)
            and frame.payload.get("env_ids") is not None
            and not self._supports_take_action_env_ids
        ):
            raise SandboxError(
                ErrorCode.UNSUPPORTED_OPERATION,
                f"server does not support {frame.message_type}(env_ids=...)",
            )
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[RpcFrame] = loop.create_future()
        self._pending[frame.request_id] = fut
        try:
            async with self._send_lock:
                await ws.send(encode_frame(frame))
            reply = await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            self._pending.pop(frame.request_id, None)
            raise SandboxError(
                ErrorCode.TIMEOUT,
                f"request {frame.message_type!r} timed out after {timeout_s}s",
            ) from exc
        except BaseException:
            self._pending.pop(frame.request_id, None)
            if fut.done() and not fut.cancelled():
                fut.exception()
            raise

        if reply.message_type == MessageType.ERROR.value:
            code = parse_error_code(reply.payload.get("code"))
            raw_owner = reply.payload.get("fault_owner")
            fault_owner = raw_owner if raw_owner in VALID_FAULT_OWNERS else None
            raw_retryable = reply.payload.get("retryable")
            retryable = raw_retryable if isinstance(raw_retryable, bool) else None
            raw_valid_reward = reply.payload.get("has_valid_reward")
            has_valid_reward = (
                raw_valid_reward if isinstance(raw_valid_reward, bool) else None
            )
            raise SandboxError(
                code,
                str(reply.payload.get("message", "remote RPC error")),
                details=dict(reply.payload.get("details") or {}),
                fault_owner=fault_owner,  # type: ignore[arg-type]
                retryable=retryable,
                has_valid_reward=has_valid_reward,
            )

        expected = REQUEST_RESPONSE_PAIRS.get(frame.message_type)
        if expected is not None and reply.message_type != expected:
            raise SandboxError(
                ErrorCode.INVALID_FRAME,
                f"expected reply {expected!r} for {frame.message_type!r}, got {reply.message_type!r}",
            )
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
        frame = RpcFrame(
            message_type=message_type.value,
            request_id=uuid4().hex,
            session_id=session_id,
            batch_id=batch_id,
            payload=dict(payload or {}),
        )
        if expected_episode.get() is not None:
            frame.payload["episode_id"] = expected_episode.get()
        effective_timeout = (
            self.config.request_timeout_s if timeout_s is None else float(timeout_s)
        )
        # Reusing the exact request_id allows idempotent replay on transient disconnect.
        for attempt in range(2):
            async with self._connect_lock:
                await self._ensure_connected_locked()
            try:
                return await self._send_once(frame, timeout_s=effective_timeout)
            except ServerRestartedError:
                raise
            except (ConnectionClosed, ConnectionError, OSError):
                await self._teardown_ws(ConnectionError("connection dropped"))
                if attempt == 1 or self._closed:
                    raise
        raise AssertionError("unreachable")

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
        return dict((await self._request(MessageType.CAPABILITIES)).payload)  # type: ignore[return-value]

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
        payload: dict[str, Any] = {
            "sensors": sensor_options(sensors),
            "image_encoding": image_encoding,
            "jpeg_quality": int(jpeg_quality),
            "auto_reset": bool(auto_reset),
            "terminate_on_success": bool(terminate_on_success),
            "force": bool(force),
        }
        if reward_mode is not None:
            payload["reward_mode"] = reward_mode
        if tasks is not None:
            payload["tasks"] = serialize_tasks(tasks)
        if task_name is not None:
            payload["task_name"] = str(task_name)
        if env_cfg_type is not None:
            payload["env_cfg_type"] = str(env_cfg_type)
        if num_envs is not None:
            payload["num_envs"] = int(num_envs)
        if max_steps is not None:
            payload["max_steps"] = serialize_max_steps(max_steps)
        if output_subdir is not None:
            payload["output_subdir"] = str(output_subdir)
        if extra:
            if set(payload).intersection(extra):
                raise ValueError("duplicate session parameters")
            payload.update(extra)

        reply = await self._request(MessageType.CREATE_SESSION, payload)
        result = dict(reply.payload)
        result["sensors"] = SensorConfig(**result["sensors"])
        self.session_id = result["session_id"]
        self._session.create(result)
        self.batch_id = None
        self.task_specs = tuple(clone_data(spec) for spec in result["task_specs"])
        self.action_spec = clone_data(session_action_spec(self.task_specs))
        return result  # type: ignore[return-value]

    async def close_session(self, session_id: str | None = None) -> CloseSessionResult:
        sid = self._resolve_session_id(session_id)
        reply = await self._request(
            MessageType.CLOSE_SESSION, {"session_id": sid}, session_id=sid
        )
        if sid == self.session_id:
            self.session_id = None
            self.batch_id = None
            self._session.end()
            self.action_spec = None
            self.task_specs = ()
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
        payload: dict[str, Any] = {
            "session_id": sid,
            "record_video": bool(record_video),
            "hard_reset": bool(hard_reset),
        }
        if env_ids is not None:
            payload["env_ids"] = [int(i) for i in env_ids]
        if seeds is not None:
            payload["seeds"] = [int(s) for s in seeds]
        if layout_ids is not None:
            payload["layout_ids"] = list(layout_ids)
        if max_steps is not None:
            payload["max_steps"] = serialize_max_steps(max_steps)
        if video_tag is not None:
            payload["video_tag"] = str(video_tag)
        if batch_id is not None:
            payload["batch_id"] = str(batch_id)

        reply = await self._request(
            MessageType.RESET, payload, session_id=sid, batch_id=batch_id
        )
        result = ResetResult(**reply.payload)
        self.batch_id = reply.batch_id
        if sid == self.session_id and self.batch_id is not None:
            # The server owns the frames. Local links fetch a snapshot when they open.
            config = self._session.config
            self._session.current = Episode(
                sid, self.batch_id, result["episode_id"], config, config["num_envs"], {},
            )
        return result

    async def take_action(
        self,
        actions: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionResult:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {"session_id": sid, "actions": actions}
        if env_ids is not None:
            n = self._session.config.get("num_envs") if sid == self.session_id else None
            payload["env_ids"] = action_env_ids(actions, env_ids, n)
        if bid is not None:
            payload["batch_id"] = bid
        reply = await self._request(
            MessageType.TAKE_ACTION, payload, session_id=sid, batch_id=bid
        )
        return TakeActionResult(
            step_counts=reply.payload["step_counts"],
            dones=reply.payload["dones"],
            executed=reply.payload["executed"],
        )

    async def take_action_chunk(
        self,
        action_chunks: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionChunkResult:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {
            "session_id": sid,
            "action_chunks": action_chunks,
        }
        if env_ids is not None:
            n = self._session.config.get("num_envs") if sid == self.session_id else None
            payload["env_ids"] = action_env_ids(action_chunks, env_ids, n)
        if bid is not None:
            payload["batch_id"] = bid
        reply = await self._request(
            MessageType.TAKE_ACTION_CHUNK, payload, session_id=sid, batch_id=bid
        )
        return TakeActionChunkResult(
            step_counts=reply.payload["step_counts"],
            dones=reply.payload["dones"],
            executed_steps=reply.payload["executed_steps"],
            cancelled=reply.payload["cancelled"],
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
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {"session_id": sid}
        if bid is not None:
            payload["batch_id"] = bid
        if env_ids is not None:
            payload["env_ids"] = [int(i) for i in env_ids]
        reply = await self._request(
            MessageType.GET_OBS, payload, session_id=sid, batch_id=bid
        )
        observations = reply.payload["observations"]
        if self.config.decode_images:
            decode_obs_images(observations)
        return GetObsResult(
            observations=observations,
            step_counts=reply.payload["step_counts"],
            dones=reply.payload["dones"],
        )

    async def cancel_chunk(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> CancelChunkResult:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {"session_id": sid}
        if env_ids is not None:
            payload["env_ids"] = [int(i) for i in env_ids]
        if bid is not None:
            payload["batch_id"] = bid
        reply = await self._request(
            MessageType.CANCEL_CHUNK, payload, session_id=sid, batch_id=bid
        )
        return CancelChunkResult(ok=bool(reply.payload["ok"]))

    async def score(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ScoreResult:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {"session_id": sid, "final_check": bool(final_check)}
        if env_ids is not None:
            n = self._session.config.get("num_envs") if sid == self.session_id else None
            payload["env_ids"] = select_env_ids(env_ids, n)
        if bid is not None:
            payload["batch_id"] = bid
        payload = (
            await self._request(MessageType.SCORE, payload, session_id=sid, batch_id=bid)
        ).payload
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
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {"session_id": sid}
        if bid is not None:
            payload["batch_id"] = bid
        payload = (
            await self._request(MessageType.FINISH, payload, session_id=sid, batch_id=bid)
        ).payload
        allowed = {
            key: payload[key]
            for key in (
                "scores",
                "goal_success",
                "dones",
                "step_counts",
                "reward_breakdown",
                "summary",
                "artifacts",
                "video_paths",
            )
            if key in payload
        }
        if sid == self.session_id and (bid is None or bid == self.batch_id):
            self.batch_id = None
            self._session.end()
        return FinishResult(**allowed)

    async def abort(
        self,
        *,
        reason: str = "",
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> AbortResult:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {"session_id": sid, "reason": str(reason)}
        if bid is not None:
            payload["batch_id"] = bid
        res = dict(
            (await self._request(MessageType.ABORT, payload, session_id=sid, batch_id=bid)).payload
        )
        if sid == self.session_id and (bid is None or bid == self.batch_id):
            self.batch_id = None
            self._session.end()
        return res  # type: ignore[return-value]


class RpcEnv:
    """Synchronous WebSocket RPC client implementing :class:`SandboxEnv`.

    Runs :class:`AsyncRpcEnv` on a dedicated background asyncio thread so WS
    heartbeats stay alive during long blocking training or inference steps.
    """

    def __init__(self, config: RpcConfig) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name="robosandbox-rpc-loop", daemon=True
        )
        self._thread.start()
        self._async = AsyncRpcEnv(config)
        self._closed = False

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run(self, coro: Coroutine[Any, Any, T]) -> T:
        if self._closed:
            coro.close()
            raise ConnectionError("RpcEnv is closed")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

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
        if self._closed:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._async.close(), self._loop).result(
                timeout=5.0
            )
        except Exception:
            pass
        self._closed = True
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        self._loop.close()

    def __enter__(self) -> RpcEnv:
        self.connect()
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
