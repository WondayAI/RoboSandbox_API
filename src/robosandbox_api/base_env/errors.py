"""Structured domain errors and fault attribution for RoboSandbox_API.

Separates infrastructure, simulator, and caller/policy faults so RL trainers
(e.g. Slime / GRPO) and distributed rollout pools never mistake a crashed Pod,
``SlotBusy``, or ``EnvTimeout`` for a zero-reward policy failure.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

FaultOwner = Literal["infra", "sim", "policy"]
VALID_FAULT_OWNERS: tuple[str, ...] = ("infra", "sim", "policy")


class ErrorCode(str, Enum):
    INVALID_FRAME = "invalid_frame"
    UNKNOWN_MESSAGE_TYPE = "unknown_message_type"
    TIMEOUT = "timeout"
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


@dataclass(frozen=True)
class ErrorClassification:
    """Structured fault attribution metadata for RL trainers and eval harnesses."""

    fault_owner: FaultOwner
    retryable: bool
    has_valid_reward: bool
    code: ErrorCode | None = None


ERROR_CLASSIFICATION: dict[ErrorCode, ErrorClassification] = {
    # Caller / policy contract violations (not transient; fix caller/policy)
    ErrorCode.INVALID_FRAME: ErrorClassification(
        fault_owner="policy", retryable=False, has_valid_reward=False, code=ErrorCode.INVALID_FRAME
    ),
    ErrorCode.UNKNOWN_MESSAGE_TYPE: ErrorClassification(
        fault_owner="policy",
        retryable=False,
        has_valid_reward=False,
        code=ErrorCode.UNKNOWN_MESSAGE_TYPE,
    ),
    ErrorCode.TASK_NOT_FOUND: ErrorClassification(
        fault_owner="policy", retryable=False, has_valid_reward=False, code=ErrorCode.TASK_NOT_FOUND
    ),
    ErrorCode.INVALID_ACTION: ErrorClassification(
        fault_owner="policy", retryable=False, has_valid_reward=False, code=ErrorCode.INVALID_ACTION
    ),
    ErrorCode.UNAUTHORIZED: ErrorClassification(
        fault_owner="policy", retryable=False, has_valid_reward=False, code=ErrorCode.UNAUTHORIZED
    ),
    ErrorCode.UNSUPPORTED_OPERATION: ErrorClassification(
        fault_owner="policy",
        retryable=False,
        has_valid_reward=False,
        code=ErrorCode.UNSUPPORTED_OPERATION,
    ),
    # Infrastructure / scheduling / transport / session lifecycle faults
    ErrorCode.TIMEOUT: ErrorClassification(
        fault_owner="infra", retryable=True, has_valid_reward=False, code=ErrorCode.TIMEOUT
    ),
    ErrorCode.SESSION_NOT_FOUND: ErrorClassification(
        fault_owner="infra",
        retryable=True,
        has_valid_reward=False,
        code=ErrorCode.SESSION_NOT_FOUND,
    ),
    ErrorCode.SLOT_BUSY: ErrorClassification(
        fault_owner="infra", retryable=True, has_valid_reward=False, code=ErrorCode.SLOT_BUSY
    ),
    ErrorCode.STALE_EPISODE: ErrorClassification(
        fault_owner="infra", retryable=True, has_valid_reward=False, code=ErrorCode.STALE_EPISODE
    ),
    ErrorCode.CAPACITY_EXCEEDED: ErrorClassification(
        fault_owner="infra",
        retryable=False,
        has_valid_reward=False,
        code=ErrorCode.CAPACITY_EXCEEDED,
    ),
    # Simulator / physics / rendering runtime faults
    ErrorCode.RESET_FAILED: ErrorClassification(
        fault_owner="sim", retryable=True, has_valid_reward=False, code=ErrorCode.RESET_FAILED
    ),
    ErrorCode.SIMULATOR_CRASHED: ErrorClassification(
        fault_owner="sim",
        retryable=True,
        has_valid_reward=False,
        code=ErrorCode.SIMULATOR_CRASHED,
    ),
    ErrorCode.ENV_TIMEOUT: ErrorClassification(
        fault_owner="sim", retryable=True, has_valid_reward=False, code=ErrorCode.ENV_TIMEOUT
    ),
    ErrorCode.INTERNAL: ErrorClassification(
        fault_owner="sim", retryable=True, has_valid_reward=False, code=ErrorCode.INTERNAL
    ),
}


def classify_error_code(code: ErrorCode) -> ErrorClassification:
    """Return the default :class:`ErrorClassification` for an :class:`ErrorCode`."""
    return ERROR_CLASSIFICATION.get(
        code,
        ErrorClassification(
            fault_owner="sim", retryable=True, has_valid_reward=False, code=code
        ),
    )


class SandboxError(Exception):
    """Structured domain error raised across Source, RPC, and Docker providers."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        fault_owner: FaultOwner | None = None,
        retryable: bool | None = None,
        has_valid_reward: bool | None = None,
    ) -> None:
        super().__init__(message)
        default_cls = classify_error_code(code)
        if fault_owner is not None and fault_owner not in VALID_FAULT_OWNERS:
            raise ValueError(
                f"fault_owner must be one of {VALID_FAULT_OWNERS}, got {fault_owner!r}"
            )
        self.code = code
        self.message = message
        self.details = dict(details) if details else {}
        self.fault_owner: FaultOwner = (
            fault_owner if fault_owner is not None else default_cls.fault_owner
        )
        self.retryable: bool = (
            bool(retryable) if retryable is not None else default_cls.retryable
        )
        self.has_valid_reward: bool = (
            bool(has_valid_reward)
            if has_valid_reward is not None
            else default_cls.has_valid_reward
        )

    @property
    def classification(self) -> ErrorClassification:
        return ErrorClassification(
            fault_owner=self.fault_owner,
            retryable=self.retryable,
            has_valid_reward=self.has_valid_reward,
            code=self.code,
        )

    def to_error_payload(self) -> dict[str, Any]:
        """Serialize structured error fields for RPC wire frames and telemetry logs."""
        return {
            "code": self.code.value,
            "message": self.message,
            "details": dict(self.details),
            "fault_owner": self.fault_owner,
            "retryable": self.retryable,
            "has_valid_reward": self.has_valid_reward,
        }


def raise_for_sim_crash(result: Mapping[str, Any]) -> None:
    """Do not aggregate a simulator failure as a policy outcome."""
    crashed = [
        i for i, entry in enumerate(result.get("reward_breakdown", ()))
        if isinstance(entry, Mapping) and entry.get("terminal_reason") == "sim_crash"
    ]
    if crashed:
        raise SandboxError(
            ErrorCode.SIMULATOR_CRASHED, f"finish reported sim_crash in slots {crashed}",
            details={"env_ids": crashed},
        )


class ServerRestartedError(ConnectionError):
    """Remote environment restarted mid-session and lost in-memory state."""


class SandboxStartupError(RuntimeError):
    """Managed sandbox (e.g. Docker container) failed to start or become ready."""


def classify_exception(exc: BaseException) -> ErrorClassification:
    """Classify any exception raised during a rollout into structured fault metadata."""
    if isinstance(exc, SandboxError):
        return exc.classification
    if isinstance(
        exc,
        (
            ServerRestartedError,
            SandboxStartupError,
            ConnectionError,
            TimeoutError,
            OSError,
        ),
    ) or type(exc).__module__.startswith("websockets"):
        return ErrorClassification(
            fault_owner="infra", retryable=True, has_valid_reward=False, code=None
        )
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return ErrorClassification(
            fault_owner="policy", retryable=False, has_valid_reward=False, code=None
        )
    return ErrorClassification(
        fault_owner="sim", retryable=True, has_valid_reward=False, code=None
    )


__all__ = [
    "ERROR_CLASSIFICATION",
    "ErrorClassification",
    "ErrorCode",
    "SandboxError",
    "SandboxStartupError",
    "ServerRestartedError",
    "classify_error_code",
    "classify_exception",
]
