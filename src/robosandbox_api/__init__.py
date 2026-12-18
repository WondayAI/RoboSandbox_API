"""RoboSandbox_API: Stateless robot environment API.

Unifies three peer environment providers behind one :class:`SandboxEnv` protocol:
1. Source Adapter (``BaseEnv``) — direct Python import, zero RPC/Docker overhead.
2. Remote RPC Service (``connect_rpc`` / ``serve``) — service-only WebSocket endpoint.
3. Docker Sandbox (``DockerConfig`` / ``start_docker`` / ``open_docker``) — stateful container launch.
"""

from __future__ import annotations

from typing import Any

from robosandbox_api.base_env.protocol import (
    ERROR_CLASSIFICATION,
    PROTOCOL_VERSION,
    AsyncSandboxEnv,
    ErrorClassification,
    ErrorCode,
    SandboxEnv,
    SandboxError,
    SandboxStartupError,
    ServerRestartedError,
    classify_error_code,
    classify_exception,
)
from robosandbox_api.base_env.source import BaseEnv, open_source
from robosandbox_api.base_env.observations import SensorConfig
from robosandbox_api.base_env.data_format import (
    action_dim,
    check_action,
    field_spec,
    flatten_action,
    get_field,
    gripper_spec,
    hold_action,
    iter_fields,
    joint_spec,
    part_kind,
    pose_spec,
    unflatten_action,
)
from robosandbox_api.base_env.describe import parse_urdf, render_doc, robot_description
from robosandbox_api.base_env.types import (
    DATA_FORMAT_VERSION,
    VALID_FAULT_OWNERS,
    AbortResult,
    Action,
    ActionFieldSpec,
    ActionMode,
    ActionSpec,
    ActionType,
    CameraFrame,
    CameraSpec,
    CancelChunkResult,
    Capabilities,
    CloseSessionResult,
    ControlMapping,
    CreateSessionResult,
    DataSource,
    EpisodeMetadata,
    FaultOwner,
    FieldSpec,
    FinishResult,
    FinishSummary,
    HealthStatus,
    ImageEncoding,
    Observation,
    ObserveResult,
    PartSpec,
    PrivilegedInfo,
    ResetResult,
    RewardBreakdown,
    RewardMode,
    RobotDescription,
    RobotSpec,
    ScoreResult,
    StateSpec,
    StepChunkResult,
    StepResult,
    TaskSpec,
    TerminalReason,
    TimeInfo,
    UrdfInfo,
    clone_data,
    decode_obs_images,
    decode_rgb_jpeg,
    encode_rgb_jpeg,
)

__all__ = [
    "open_source",
    "SensorConfig",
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
    # Robot Data Format v2.0 contracts, helpers & image helpers
    "DATA_FORMAT_VERSION",
    "AbortResult",
    "Action",
    "ActionFieldSpec",
    "ActionMode",
    "ActionSpec",
    "ActionType",
    "CameraFrame",
    "CameraSpec",
    "CancelChunkResult",
    "Capabilities",
    "CloseSessionResult",
    "ControlMapping",
    "CreateSessionResult",
    "DataSource",
    "EpisodeMetadata",
    "FieldSpec",
    "FinishResult",
    "FinishSummary",
    "HealthStatus",
    "ImageEncoding",
    "Observation",
    "ObserveResult",
    "PartSpec",
    "PrivilegedInfo",
    "ResetResult",
    "RewardBreakdown",
    "RewardMode",
    "RobotDescription",
    "RobotSpec",
    "ScoreResult",
    "StateSpec",
    "StepChunkResult",
    "StepResult",
    "TaskSpec",
    "TerminalReason",
    "TimeInfo",
    "UrdfInfo",
    "action_dim",
    "check_action",
    "clone_data",
    "decode_obs_images",
    "decode_rgb_jpeg",
    "encode_rgb_jpeg",
    "field_spec",
    "flatten_action",
    "get_field",
    "gripper_spec",
    "hold_action",
    "iter_fields",
    "joint_spec",
    "parse_urdf",
    "part_kind",
    "pose_spec",
    "render_doc",
    "robot_description",
    "unflatten_action",
    # Peer 1: Source Adapter
    "BaseEnv",
    # Peer 2: Remote RPC (lazy-loaded; requires [rpc] extra)
    "AsyncPodPool",
    "AsyncRpcEnv",
    "MainThreadDispatcher",
    "PodSlot",
    "PoolStats",
    "RolloutOutcome",
    "RpcConfig",
    "RpcEnv",
    "RpcEnvServer",
    "ServerConfig",
    "SimEnvHandler",
    "connect_rpc",
    "connect_rpc_async",
    "serve",
    "statefulset_pod_urls",
    # Peer 3: Docker Sandbox (lazy-loaded; uses host docker CLI + [rpc] extra)
    "DockerConfig",
    "DockerSandbox",
    "STANDARD_CONTAINER_ENV_KEYS",
    "build_container_env",
    "open_docker",
    "open_docker_async",
    "start_docker",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AsyncPodPool": ("robosandbox_api.base_env.rpc.pool", "AsyncPodPool"),
    "PodSlot": ("robosandbox_api.base_env.rpc.pool", "PodSlot"),
    "PoolStats": ("robosandbox_api.base_env.rpc.pool", "PoolStats"),
    "RolloutOutcome": ("robosandbox_api.base_env.rpc.pool", "RolloutOutcome"),
    "statefulset_pod_urls": ("robosandbox_api.base_env.rpc.pool", "statefulset_pod_urls"),
    "AsyncRpcEnv": ("robosandbox_api.base_env.rpc.client", "AsyncRpcEnv"),
    "RpcConfig": ("robosandbox_api.base_env.rpc.client", "RpcConfig"),
    "RpcEnv": ("robosandbox_api.base_env.rpc.client", "RpcEnv"),
    "connect_rpc": ("robosandbox_api.base_env.rpc.client", "connect_rpc"),
    "connect_rpc_async": ("robosandbox_api.base_env.rpc.client", "connect_rpc_async"),
    "MainThreadDispatcher": ("robosandbox_api.base_env.rpc.server", "MainThreadDispatcher"),
    "RpcEnvServer": ("robosandbox_api.base_env.rpc.server", "RpcEnvServer"),
    "ServerConfig": ("robosandbox_api.base_env.rpc.server", "ServerConfig"),
    "SimEnvHandler": ("robosandbox_api.base_env.rpc.server", "SimEnvHandler"),
    "serve": ("robosandbox_api.base_env.rpc.server", "serve"),
    "DockerConfig": ("robosandbox_api.base_env.docker", "DockerConfig"),
    "DockerSandbox": ("robosandbox_api.base_env.docker", "DockerSandbox"),
    "STANDARD_CONTAINER_ENV_KEYS": ("robosandbox_api.base_env.docker", "STANDARD_CONTAINER_ENV_KEYS"),
    "build_container_env": ("robosandbox_api.base_env.docker", "build_container_env"),
    "open_docker": ("robosandbox_api.base_env.docker", "open_docker"),
    "open_docker_async": ("robosandbox_api.base_env.docker", "open_docker_async"),
    "start_docker": ("robosandbox_api.base_env.docker", "start_docker"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'robosandbox_api' has no attribute {name!r}")
    module_name, attr_name = target
    import importlib

    return getattr(importlib.import_module(module_name), attr_name)


def _create_session_authority():
    # Assemble the optional sharing service only when a user first delegates.
    from .access.grants import Grants
    return Grants()
