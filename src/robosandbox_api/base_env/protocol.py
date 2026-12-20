"""Synchronous and asynchronous environment contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from robosandbox_api.base_env.errors import (
    ERROR_CLASSIFICATION,
    VALID_FAULT_OWNERS,
    ErrorClassification,
    ErrorCode,
    FaultOwner,
    SandboxError,
    SandboxStartupError,
    ServerRestartedError,
    classify_error_code,
    classify_exception,
)
from robosandbox_api.base_env.observations import SensorConfig
from robosandbox_api.base_env.types import (
    AbortResult,
    ActionType,
    CancelChunkResult,
    Capabilities,
    CloseSessionResult,
    CreateSessionResult,
    FinishResult,
    HealthStatus,
    ImageEncoding,
    GetObsResult,
    ResetResult,
    RewardMode,
    ScoreResult,
    TakeActionChunkResult,
    TakeActionResult,
    TaskSpec,
)
from robosandbox_api.data_format import RobotDescription

# 3.0 carries Robot Data Format v2.0 payloads and adds get_doc / get_robot_description.
PROTOCOL_VERSION = "3.0"


@runtime_checkable
class SandboxEnv(Protocol):
    """Unified synchronous environment interface shared by Source, RPC, and Docker."""

    def health(self) -> HealthStatus: ...

    def capabilities(self) -> Capabilities: ...

    def describe_task(
        self,
        task_name: str,
        env_cfg_type: str | None = None,
        *,
        action_type: ActionType | None = None,
    ) -> TaskSpec: ...

    def get_doc(
        self,
        task_name: str | None = None,
        env_cfg_type: str | None = None,
        *,
        action_type: ActionType | None = None,
    ) -> str: ...

    def get_robot_description(self, env_cfg_type: str | None = None) -> RobotDescription: ...

    def create_session(
        self,
        *,
        tasks: str | Sequence[str] | Mapping[str, int] | None = None,
        task_name: str | None = None,
        env_cfg_type: str | None = None,
        num_envs: int | None = None,
        sensors: SensorConfig | None = None,
        action_type: ActionType = "joint",
        reward_mode: RewardMode | None = None,
        image_encoding: ImageEncoding = "raw",
        jpeg_quality: int = 95,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        auto_reset: bool = False,
        terminate_on_success: bool = False,
        output_subdir: str | None = None,
        force: bool = False,
        extra: Mapping[str, Any] | None = None,
    ) -> CreateSessionResult: ...

    def close_session(self, session_id: str | None = None) -> CloseSessionResult: ...

    def reset(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        seeds: Sequence[int] | None = None,
        layout_ids: Sequence[str | int] | None = None,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        record_video: bool = False,
        hard_reset: bool = False,
        video_tag: str | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ResetResult: ...

    def take_action(
        self,
        actions: Any,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionResult: ...

    def take_action_chunk(
        self,
        action_chunks: Any,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionChunkResult: ...

    def cancel_chunk(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> CancelChunkResult: ...

    def get_obs(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> GetObsResult: ...

    def score(
        self,
        *,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ScoreResult: ...

    def finish(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> FinishResult: ...

    def abort(
        self,
        *,
        reason: str = "",
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> AbortResult: ...

    def close(self) -> None: ...

    def __enter__(self) -> SandboxEnv: ...

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...


@runtime_checkable
class AsyncSandboxEnv(Protocol):
    """Unified asynchronous environment interface for async RL/inference consumers."""

    async def health(self) -> HealthStatus: ...

    async def capabilities(self) -> Capabilities: ...

    async def describe_task(
        self,
        task_name: str,
        env_cfg_type: str | None = None,
        *,
        action_type: ActionType | None = None,
    ) -> TaskSpec: ...

    async def get_doc(
        self,
        task_name: str | None = None,
        env_cfg_type: str | None = None,
        *,
        action_type: ActionType | None = None,
    ) -> str: ...

    async def get_robot_description(self, env_cfg_type: str | None = None) -> RobotDescription: ...

    async def create_session(
        self,
        *,
        tasks: str | Sequence[str] | Mapping[str, int] | None = None,
        task_name: str | None = None,
        env_cfg_type: str | None = None,
        num_envs: int | None = None,
        sensors: SensorConfig | None = None,
        action_type: ActionType = "joint",
        reward_mode: RewardMode | None = None,
        image_encoding: ImageEncoding = "raw",
        jpeg_quality: int = 95,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        auto_reset: bool = False,
        terminate_on_success: bool = False,
        output_subdir: str | None = None,
        force: bool = False,
        extra: Mapping[str, Any] | None = None,
    ) -> CreateSessionResult: ...

    async def close_session(self, session_id: str | None = None) -> CloseSessionResult: ...

    async def reset(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        seeds: Sequence[int] | None = None,
        layout_ids: Sequence[str | int] | None = None,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        record_video: bool = False,
        hard_reset: bool = False,
        video_tag: str | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ResetResult: ...

    async def take_action(
        self,
        actions: Any,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionResult: ...

    async def take_action_chunk(
        self,
        action_chunks: Any,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionChunkResult: ...

    async def cancel_chunk(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> CancelChunkResult: ...

    async def get_obs(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> GetObsResult: ...

    async def score(
        self,
        *,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ScoreResult: ...

    async def finish(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> FinishResult: ...

    async def abort(
        self,
        *,
        reason: str = "",
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> AbortResult: ...

    async def close(self) -> None: ...

    async def __aenter__(self) -> AsyncSandboxEnv: ...

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...


__all__ = [
    "AsyncSandboxEnv",
    "ERROR_CLASSIFICATION",
    "ErrorClassification",
    "ErrorCode",
    "FaultOwner",
    "PROTOCOL_VERSION",
    "SandboxEnv",
    "SandboxError",
    "SandboxStartupError",
    "ServerRestartedError",
    "VALID_FAULT_OWNERS",
    "classify_error_code",
    "classify_exception",
]
