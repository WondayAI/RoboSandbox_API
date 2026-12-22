"""WebSocket binary wire protocol (msgpack + numpy) shared by RPC client and server."""

from __future__ import annotations

import hashlib
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import msgpack
import numpy as np

from robosandbox_api.base_env.protocol import PROTOCOL_VERSION, ErrorCode, SandboxError


def _numpy_encode(obj: Any) -> Any:
    """Wire-compatible numpy encoder matching ``msgpack_numpy.encode`` without external dep."""
    if isinstance(obj, np.ndarray):
        data = obj.data if (obj.flags["C_CONTIGUOUS"] and sys.platform != "darwin") else obj.tobytes()
        return {
            b"nd": True,
            b"type": obj.dtype.str,
            b"kind": b"",
            b"shape": obj.shape,
            b"data": data,
        }
    if isinstance(obj, (np.bool_, np.number)):
        return {
            b"nd": False,
            b"type": obj.dtype.str,
            b"data": obj.tobytes(),
        }
    if isinstance(obj, complex):
        return {b"complex": True, b"data": repr(obj)}
    raise TypeError(f"Object of type {type(obj).__name__} is not msgpack serializable")


class MessageType(str, Enum):
    ISSUE_TOKEN = "issue_token"
    ISSUE_TOKEN_RESULT = "issue_token_result"
    REVOKE_TOKEN = "revoke_token"
    REVOKE_TOKEN_RESULT = "revoke_token_result"
    HELLO = "hello"
    HELLO_ACK = "hello_ack"
    CAPABILITIES = "capabilities"
    CAPABILITIES_RESULT = "capabilities_result"
    GET_DOC = "get_doc"
    GET_DOC_RESULT = "get_doc_result"
    GET_META_INFO = "get_meta_info"
    GET_META_INFO_RESULT = "get_meta_info_result"
    GET_ROBOT_DESCRIPTION = "get_robot_description"
    GET_ROBOT_DESCRIPTION_RESULT = "get_robot_description_result"
    HEALTH = "health"
    HEALTH_RESULT = "health_result"
    CREATE_SESSION = "create_session"
    CREATE_SESSION_RESULT = "create_session_result"
    CLOSE_SESSION = "close_session"
    CLOSE_SESSION_RESULT = "close_session_result"
    RESET = "reset"
    RESET_RESULT = "reset_result"
    TAKE_ACTION = "take_action"
    TAKE_ACTION_RESULT = "take_action_result"
    TAKE_ACTION_CHUNK = "take_action_chunk"
    TAKE_ACTION_CHUNK_RESULT = "take_action_chunk_result"
    CANCEL_CHUNK = "cancel_chunk"
    CANCEL_CHUNK_RESULT = "cancel_chunk_result"
    SESSION_SNAPSHOT = "session_snapshot"
    SESSION_SNAPSHOT_RESULT = "session_snapshot_result"
    GET_OBS = "get_obs"
    GET_OBS_RESULT = "get_obs_result"
    SCORE = "score"
    SCORE_RESULT = "score_result"
    FINISH = "finish"
    FINISH_RESULT = "finish_result"
    ABORT = "abort"
    ABORT_RESULT = "abort_result"
    HEARTBEAT = "heartbeat"
    HEARTBEAT_ACK = "heartbeat_ack"
    CLOSE = "close"
    ERROR = "error"


REQUEST_RESPONSE_PAIRS: dict[str, str] = {
    MessageType.ISSUE_TOKEN.value: MessageType.ISSUE_TOKEN_RESULT.value,
    MessageType.REVOKE_TOKEN.value: MessageType.REVOKE_TOKEN_RESULT.value,
    MessageType.HELLO.value: MessageType.HELLO_ACK.value,
    MessageType.CAPABILITIES.value: MessageType.CAPABILITIES_RESULT.value,
    MessageType.GET_DOC.value: MessageType.GET_DOC_RESULT.value,
    MessageType.GET_META_INFO.value: MessageType.GET_META_INFO_RESULT.value,
    MessageType.GET_ROBOT_DESCRIPTION.value: MessageType.GET_ROBOT_DESCRIPTION_RESULT.value,
    MessageType.HEALTH.value: MessageType.HEALTH_RESULT.value,
    MessageType.CREATE_SESSION.value: MessageType.CREATE_SESSION_RESULT.value,
    MessageType.CLOSE_SESSION.value: MessageType.CLOSE_SESSION_RESULT.value,
    MessageType.RESET.value: MessageType.RESET_RESULT.value,
    MessageType.TAKE_ACTION.value: MessageType.TAKE_ACTION_RESULT.value,
    MessageType.TAKE_ACTION_CHUNK.value: MessageType.TAKE_ACTION_CHUNK_RESULT.value,
    MessageType.CANCEL_CHUNK.value: MessageType.CANCEL_CHUNK_RESULT.value,
    MessageType.SESSION_SNAPSHOT.value: MessageType.SESSION_SNAPSHOT_RESULT.value,
    MessageType.GET_OBS.value: MessageType.GET_OBS_RESULT.value,
    MessageType.SCORE.value: MessageType.SCORE_RESULT.value,
    MessageType.FINISH.value: MessageType.FINISH_RESULT.value,
    MessageType.ABORT.value: MessageType.ABORT_RESULT.value,
    MessageType.HEARTBEAT.value: MessageType.HEARTBEAT_ACK.value,
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_keepalive(
    ping_interval_s: float | None,
    ping_timeout_s: float | None,
) -> tuple[float | None, float | None]:
    if ping_interval_s is not None:
        if (
            isinstance(ping_interval_s, bool)
            or not isinstance(ping_interval_s, (int, float))
            or not math.isfinite(ping_interval_s)
            or ping_interval_s <= 0
        ):
            raise ValueError(
                f"ws_ping_interval_s must be positive finite or None, got {ping_interval_s!r}"
            )
        ping_interval_s = float(ping_interval_s)

    if ping_timeout_s is not None:
        if (
            isinstance(ping_timeout_s, bool)
            or not isinstance(ping_timeout_s, (int, float))
            or not math.isfinite(ping_timeout_s)
            or ping_timeout_s <= 0
        ):
            raise ValueError(
                f"ws_ping_timeout_s must be positive finite or None, got {ping_timeout_s!r}"
            )
        ping_timeout_s = float(ping_timeout_s)

    return ping_interval_s, ping_timeout_s


@dataclass
class RpcFrame:
    """Wire envelope for the SimService binary frame schema."""

    message_type: str
    request_id: str
    session_id: str | None = None
    batch_id: str | None = None
    step: int = 0
    sent_at: str = field(default_factory=utc_now_iso)
    payload: dict[str, Any] = field(default_factory=dict)
    session_generation: str | None = None
    replay_only: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.message_type, Enum):
            self.message_type = str(self.message_type.value)
        if not self.message_type:
            raise SandboxError(ErrorCode.INVALID_FRAME, "message_type must not be empty")
        if not isinstance(self.request_id, str) or not self.request_id:
            raise SandboxError(ErrorCode.INVALID_FRAME, "request_id must not be empty")

    def to_wire_dict(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "message_type": self.message_type,
            "message_id": self.request_id,
            "step": self.step,
            "sent_at": self.sent_at,
            "payload": self.payload,
        }
        if self.session_id is not None:
            wire["session_id"] = self.session_id
        if self.session_generation is not None:
            wire["session_generation"] = self.session_generation
        if self.replay_only:
            wire["replay_only"] = True
        if self.batch_id is not None:
            wire["batch_id"] = self.batch_id
        return wire

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> RpcFrame:
        msg_type = data.get("message_type")
        if msg_type is None or not str(msg_type).strip():
            raise SandboxError(ErrorCode.INVALID_FRAME, "missing message_type")
        message_id = data.get("message_id")
        if message_id is None or not str(message_id).strip():
            raise SandboxError(ErrorCode.INVALID_FRAME, "missing message_id")
        payload = data.get("payload")
        if payload is None:
            payload_dict: dict[str, Any] = {}
        elif isinstance(payload, Mapping):
            payload_dict = dict(payload)
        else:
            raise SandboxError(ErrorCode.INVALID_FRAME, "payload must be a mapping")
        try:
            step = int(data.get("step", 0))
        except (TypeError, ValueError) as exc:
            raise SandboxError(ErrorCode.INVALID_FRAME, f"invalid frame sequence: {exc}") from exc

        sid = data.get("session_id")
        bid = data.get("batch_id")
        return cls(
            message_type=str(msg_type),
            request_id=str(message_id),
            session_id=str(sid) if sid is not None else None,
            session_generation=data.get("session_generation"),
            replay_only=data.get("replay_only") is True,
            batch_id=str(bid) if bid is not None else None,
            step=step,
            sent_at=str(data.get("sent_at") or utc_now_iso()),
            payload=payload_dict,
        )


# Numeric dtype kinds accepted from the wire: bool, signed/unsigned int, float, complex.
WIRE_DTYPE_KINDS = frozenset("biufc")


def _wire_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("ascii")
    if isinstance(value, str):
        return value
    raise TypeError(f"expected str, got {type(value).__name__}")


def _decode_value(obj: dict[Any, Any]) -> Any:
    """Decode msgpack-numpy encoded values without ``pickle`` or object arrays.

    ``msgpack_numpy.decode`` unpickles arrays tagged ``kind=O`` and builds object
    arrays from peer bytes, so a single frame from an unauthenticated peer could
    run code before the server checks its token. Only the numeric layouts that
    :func:`_encode_value` produces are accepted here.
    """
    if b"nd" not in obj:
        if obj.get(b"complex") is True:
            return complex(_wire_text(obj[b"data"]))
        return obj
    try:
        kind = obj.get(b"kind", b"")
        dtype = np.dtype(_wire_text(obj[b"type"]))
        data = obj[b"data"]
        if kind != b"" or dtype.kind not in WIRE_DTYPE_KINDS:
            raise ValueError(f"numpy dtype {dtype.str!r} is not allowed on wire")
        if not isinstance(data, bytes):
            raise ValueError("numpy data must be binary")
        if obj[b"nd"] is True:
            shape = tuple(int(d) for d in obj[b"shape"])
            if any(d < 0 for d in shape):
                raise ValueError(f"negative numpy shape {shape}")
            if len(data) != math.prod(shape) * dtype.itemsize:
                raise ValueError(f"numpy data length {len(data)} does not match shape {shape}")
            return np.frombuffer(data, dtype=dtype).reshape(shape)
        if len(data) != dtype.itemsize:
            raise ValueError(f"numpy scalar data length {len(data)} does not match {dtype.str}")
        return np.frombuffer(data, dtype=dtype)[0]
    except (KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
        raise SandboxError(ErrorCode.INVALID_FRAME, f"invalid numpy value: {exc}") from exc


def _encode_value(obj: Any) -> Any:
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(obj, torch.Tensor):
        tensor = obj.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        obj = tensor.numpy()
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind not in WIRE_DTYPE_KINDS:
        raise SandboxError(
            ErrorCode.INVALID_FRAME,
            f"numpy dtype {obj.dtype.str!r} is not supported on wire (numeric dtypes only)",
        )
    return _numpy_encode(obj)


def encode_frame(frame: RpcFrame) -> bytes:
    """Serialize an RpcFrame to msgpack binary bytes."""
    try:
        return msgpack.packb(
            frame.to_wire_dict(), default=_encode_value, use_bin_type=True
        )
    except SandboxError:
        raise
    except Exception as exc:
        raise SandboxError(ErrorCode.INVALID_FRAME, f"failed to encode frame: {exc}") from exc


def decode_frame(raw: bytes | bytearray | memoryview) -> RpcFrame:
    """Deserialize msgpack binary bytes into an RpcFrame."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise SandboxError(ErrorCode.INVALID_FRAME, "WebSocket message must be binary")
    try:
        decoded = msgpack.unpackb(
            raw, object_hook=_decode_value, raw=False, strict_map_key=False
        )
    except SandboxError:
        raise
    except Exception as exc:
        raise SandboxError(ErrorCode.INVALID_FRAME, f"failed to decode msgpack: {exc}") from exc
    if not isinstance(decoded, Mapping):
        raise SandboxError(ErrorCode.INVALID_FRAME, "wire frame must be a mapping")
    return RpcFrame.from_wire_dict(decoded)


def payload_digest(payload: Mapping[str, Any]) -> bytes:
    """Bind a replay to the original content without retaining action arrays."""
    return hashlib.sha256(msgpack.packb(payload, default=_encode_value, use_bin_type=True)).digest()


__all__ = [
    "MessageType",
    "PROTOCOL_VERSION",
    "REQUEST_RESPONSE_PAIRS",
    "RpcFrame",
    "decode_frame",
    "encode_frame",
    "normalize_keepalive",
    "payload_digest",
    "utc_now_iso",
]
