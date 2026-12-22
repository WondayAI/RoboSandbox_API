"""Structured domain errors and fault attribution for RoboSandbox_API.

Separates infrastructure, simulator, and caller/policy faults so RL trainers
(e.g. Slime / GRPO) and distributed rollout pools never mistake a crashed Pod,
``SlotBusy``, or ``EnvTimeout`` for a zero-reward policy failure.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, TypedDict

FaultOwner = Literal["infra", "sim", "policy"]
VALID_FAULT_OWNERS: tuple[str, ...] = ("infra", "sim", "policy")


class ErrorCode(str, Enum):
    INVALID_FRAME = "invalid_frame"
    UNKNOWN_MESSAGE_TYPE = "unknown_message_type"
    TIMEOUT = "timeout"
    QUEUE_TIMEOUT = "QueueTimeout"
    CONNECT_FAILED = "ConnectFailed"
    CONNECTION_LOST = "ConnectionLost"
    INVALID_PROVIDER_RESULT = "InvalidProviderResult"
    TARGET_NOT_APPLIED = "TargetNotApplied"
    OPERATION_FAILED = "OperationFailed"
    RESET_FAILED = "reset_failed"
    INTERNAL = "internal"

    TASK_NOT_FOUND = "TaskNotFound"
    SESSION_NOT_FOUND = "SessionNotFound"
    SLOT_BUSY = "SlotBusy"
    STALE_EPISODE = "StaleEpisode"
    INVALID_ACTION = "InvalidAction"
    SIMULATOR_CRASHED = "SimulatorCrashed"
    ENV_TIMEOUT = "EnvTimeout"
    CAPACITY_EXCEEDED = "CapacityExceeded"
    UNAUTHORIZED = "Unauthorized"
    UNSUPPORTED_OPERATION = "UnsupportedOperation"


class Diagnostic(TypedDict):
    code: str
    message: str
    details: dict[str, Any]


ErrorSource = Literal["sdk", "provider", "server", "transport", "access"]
WriteState = Literal["unchanged", "pending", "lost"]
request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
error_source: ContextVar[ErrorSource] = ContextVar("error_source", default="sdk")


@dataclass(frozen=True)
class ErrorClassification:
    """Structured fault attribution metadata for RL trainers and eval harnesses."""

    fault_owner: FaultOwner | None
    retryable: bool
    has_valid_reward: bool
    code: ErrorCode | None = None


ERROR_CLASSIFICATION = {
    code: ErrorClassification(owner, retry, valid, code)
    for code, owner, retry, valid in (
        (ErrorCode.INVALID_FRAME, "policy", False, False),
        (ErrorCode.UNKNOWN_MESSAGE_TYPE, "policy", False, False),
        (ErrorCode.TASK_NOT_FOUND, "policy", False, False),
        (ErrorCode.INVALID_ACTION, "policy", False, False),
        (ErrorCode.UNAUTHORIZED, "policy", False, False),
        (ErrorCode.UNSUPPORTED_OPERATION, "policy", False, False),
        (ErrorCode.TIMEOUT, "infra", True, False),
        (ErrorCode.QUEUE_TIMEOUT, "infra", True, False),
        (ErrorCode.CONNECT_FAILED, "infra", True, False),
        (ErrorCode.CONNECTION_LOST, "infra", True, False),
        (ErrorCode.SESSION_NOT_FOUND, "infra", True, False),
        (ErrorCode.SLOT_BUSY, "infra", True, False),
        (ErrorCode.STALE_EPISODE, "infra", True, False),
        (ErrorCode.CAPACITY_EXCEEDED, "infra", False, False),
        (ErrorCode.RESET_FAILED, "sim", True, False),
        (ErrorCode.SIMULATOR_CRASHED, "sim", True, False),
        (ErrorCode.ENV_TIMEOUT, "sim", True, False),
        (ErrorCode.INTERNAL, "sim", True, False),
        (ErrorCode.INVALID_PROVIDER_RESULT, "sim", False, False),
        (ErrorCode.TARGET_NOT_APPLIED, "sim", False, True),
        (ErrorCode.OPERATION_FAILED, None, False, False),
    )
}


def classify_error_code(code: ErrorCode) -> ErrorClassification:
    return ERROR_CLASSIFICATION[code]


class SandboxError(Exception):
    """A failed request. Only write_state describes its effect on the episode."""

    # Local RPC metadata. Provider details never grant replay access.
    pending_action_id: str | None = None

    def __init__(
        self, code: ErrorCode, message: str, *, details: dict[str, Any] | None = None,
        source: ErrorSource | None = None, write_state: WriteState | None = None,
        fault_owner: FaultOwner | None = None, retryable: bool | None = None,
        has_valid_reward: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details) if details is not None else {}
        self.source = error_source.get() if source is None else source
        self.write_state = write_state
        if fault_owner is not None and fault_owner not in VALID_FAULT_OWNERS:
            raise ValueError(f"fault_owner must be one of {VALID_FAULT_OWNERS}, got {fault_owner!r}")
        defaults = classify_error_code(code)
        self.fault_owner = defaults.fault_owner if fault_owner is None else fault_owner
        self.retryable = defaults.retryable if retryable is None else retryable
        self.has_valid_reward = defaults.has_valid_reward if has_valid_reward is None else has_valid_reward
        if self.source == "access":
            self.fault_owner = None
            self.retryable = self.has_valid_reward = False

    @property
    def classification(self) -> ErrorClassification:
        return ErrorClassification(self.fault_owner, self.retryable, self.has_valid_reward, self.code)

    def to_error_payload(self) -> dict[str, Any]:
        payload = dict(code=self.code.value, message=self.message, details=self.details,
                       source=self.source, write_state=self.write_state)
        if self.source != "access":
            payload.update(fault_owner=self.fault_owner, retryable=self.retryable,
                           has_valid_reward=self.has_valid_reward)
        return payload

    @classmethod
    def from_error_payload(cls, payload: Mapping[str, Any]) -> SandboxError:
        fields = dict(payload)
        fields.pop("invalidated", None)
        return cls(ErrorCode(fields.pop("code")), **fields)


class RequestRejected(SandboxError):
    """The entire call was rejected before changing any simulator state."""

    def __init__(self, code: ErrorCode, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(code, message, details=details, write_state="unchanged")


def crashed_slots(result: Mapping[str, Any]) -> list[int]:
    return [
        i for i, entry in enumerate(result.get("reward_breakdown", ()))
        if isinstance(entry, Mapping) and entry.get("terminal_reason") == "sim_crash"
    ]


def raise_for_sim_crash(result: Mapping[str, Any]) -> None:
    """Do not aggregate a simulator failure as a policy outcome."""
    if crashed := crashed_slots(result):
        raise SandboxError(
            ErrorCode.SIMULATOR_CRASHED, f"finish reported sim_crash in slots {crashed}",
            details={"env_ids": crashed}, source="provider", write_state="lost",
        )


class ServerRestartedError(SandboxError):
    """Remote environment restarted mid-session and lost in-memory state."""

    def __init__(self, message: str) -> None:
        super().__init__(ErrorCode.CONNECTION_LOST, message, source="transport", write_state="lost")


class SandboxStartupError(RuntimeError):
    """Managed sandbox (e.g. Docker container) failed to start or become ready."""


def classify_exception(exc: BaseException) -> ErrorClassification:
    """Classify any exception raised during a rollout into structured fault metadata."""
    if isinstance(exc, SandboxError):
        return exc.classification
    if isinstance(exc, (SandboxStartupError, ConnectionError, TimeoutError)):
        return ErrorClassification(fault_owner="infra", retryable=True, has_valid_reward=False)
    return ErrorClassification(fault_owner=None, retryable=False, has_valid_reward=False)


__all__ = [
    "Diagnostic",
    "RequestRejected",
    "ERROR_CLASSIFICATION",
    "ErrorClassification",
    "ErrorCode",
    "SandboxError",
    "SandboxStartupError",
    "ServerRestartedError",
    "classify_error_code",
    "classify_exception",
]
