"""Data contracts, type definitions, and standard RGB JPEG helpers."""

from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any, Literal, TypedDict

import numpy as np

ImageEncoding = Literal["raw", "jpeg"]
RewardMode = Literal["progress_delta", "progress", "sparse"]
ActionType = Literal["joint", "ee"]
FaultOwner = Literal["infra", "sim", "policy"]
VALID_FAULT_OWNERS: tuple[str, ...] = ("infra", "sim", "policy")
TerminalReason = Literal[
    "success",
    "timeout",
    "unstable",
    "violation",
    "failed",
    "finished",
    "aborted",
    "sim_crash",
]


class CameraFrame(TypedDict, total=False):
    color: np.ndarray
    depth: np.ndarray | None
    intrinsics: np.ndarray | None
    extrinsics: np.ndarray | None
    distortion: np.ndarray | None
    timestamp_ns: int


class Observation(TypedDict, total=False):
    data_format_version: str
    env_idx: int
    task_name: str
    step: int
    timestamp_ns: int
    instruction: str
    vision: dict[str, CameraFrame]
    state: dict[str, Any]
    extra_info: dict[str, Any]


class HealthStatus(TypedDict, total=False):
    ok: bool
    ready: bool
    status: str
    active_session_id: str | None
    details: dict[str, Any]
    server_instance_id: str
    protocol_version: str
    uptime_s: float


class Capabilities(TypedDict, total=False):
    api_version: str
    protocol_version: str
    server_instance_id: str
    task_ids: list[str]
    available_env_cfgs: list[str]
    default_env_cfg_type: str | None
    reset_mode: str
    max_slots: int
    supports_heterogeneous_tasks: bool
    supports_independent_reset: bool
    supports_auto_reset: bool
    supports_partial_score: bool
    supports_action_chunk: bool
    supports_observe: bool
    supports_cancel_chunk: bool
    supports_depth: bool
    supports_camera_meta: bool
    supports_video_recording: bool
    supports_seed_layout: bool
    supported_reward_modes: list[str]
    supported_image_encodings: list[str]
    preloaded_task: str | None
    active_session_id: str | None


class _FieldSpec(TypedDict, total=False):
    dtype: str
    semantic: str
    unit: str
    frame: str
    representation: str
    bounds: list[float] | tuple[float, float] | None


class ActionFieldSpec(_FieldSpec, total=False):
    dim: int


class ObservationFieldSpec(_FieldSpec, total=False):
    """A provider's description of one observation field.

    Set privileged=True to withhold a reading from session links. False
    confirms that the deployed robot can supply the reading, subject to
    the field allowlist and the examiner's sensor grant.
    """

    shape: list[int]
    privileged: bool


class ObservationSchema(TypedDict, total=False):
    """Optional per-slot descriptions, keyed like Observation.state and .vision."""

    state: dict[str, ObservationFieldSpec]
    vision: dict[str, dict[str, ObservationFieldSpec]]


class ActionSchema(TypedDict, total=False):
    action_type: ActionType
    keys: dict[str, int]
    fields: dict[str, ActionFieldSpec]
    total_dim: int
    accepts_flat_vector: bool


class TaskSpec(TypedDict, total=False):
    task_id: str
    task_name: str
    instruction: str
    max_steps: int
    embodiment: str
    robot: str
    is_mobile: bool
    control_hz: float
    cameras: list[str]
    action_keys: dict[str, int]
    action_schema: ActionSchema
    observation_schema: ObservationSchema
    action_schemas: dict[str, ActionSchema]
    action_space: dict[str, Any]
    has_articulation: bool
    metadata: dict[str, Any]


class RewardBreakdown(TypedDict, total=False):
    total: float
    progress: float
    success: bool
    goal_success: bool
    task_name: str
    mode: str
    terminal_reason: TerminalReason | None


class CreateSessionResult(TypedDict, total=False):
    sensors: dict[str, bool]
    session_id: str
    task_names: list[str]
    num_envs: int
    is_heterogeneous: bool
    is_mobile: bool
    action_type: ActionType
    action_schema: ActionSchema
    task_spec: TaskSpec
    task_specs: list[TaskSpec]
    max_steps_per_env: list[int]
    auto_reset: bool
    terminate_on_success: bool
    supports_independent_reset: bool
    latency_ms: float


class CloseSessionResult(TypedDict, total=False):
    ok: bool
    session_id: str


class ResetResult(TypedDict, total=False):
    episode_id: str
    session_id: str
    batch_id: str
    is_partial: bool
    env_ids: list[int]
    task_names: list[str]
    max_steps_per_env: list[int]
    seeds: list[int]
    instructions: list[str]
    observations: list[Observation]
    infos: list[dict[str, Any]]
    latency_ms: float


class StepResult(TypedDict, total=False):
    session_id: str
    batch_id: str
    task_names: list[str]
    step_counts: list[int]
    observations: list[Observation]
    rewards: list[float]
    terminated: list[bool]
    truncated: list[bool]
    dones: list[bool]
    terminal_reasons: list[TerminalReason | None]
    reward_breakdown: list[RewardBreakdown]
    infos: list[dict[str, Any]]
    latency_ms: float


class StepChunkResult(StepResult, total=False):
    executed_steps: list[int]
    chunk_rewards: list[float]
    cancelled: bool
    intermediate_observations: list[list[Observation]]


class CancelChunkResult(TypedDict, total=False):
    ok: bool
    cancelled: bool
    session_id: str
    batch_id: str | None


class ObserveResult(TypedDict, total=False):
    session_id: str
    batch_id: str | None
    env_ids: list[int]
    task_names: list[str]
    step_counts: list[int]
    dones: list[bool]
    observations: list[Observation]
    timestamp_ns: int
    latency_ms: float


class ScoreResult(TypedDict, total=False):
    session_id: str
    batch_id: str
    final_check: bool
    scores: list[float]
    goal_success: list[bool]
    dones: list[bool]
    step_counts: list[int]
    terminal_reasons: list[TerminalReason | None]
    reward_breakdown: list[RewardBreakdown]


class FinishSummary(TypedDict, total=False):
    num_envs: int
    mean_score: float
    success_rate: float
    by_task: dict[str, dict[str, Any]]


class FinishResult(ScoreResult, total=False):
    summary: FinishSummary
    artifacts: dict[str, Any]
    video_paths: list[str]


class AbortResult(TypedDict, total=False):
    ok: bool
    aborted_batch_id: str | None
    terminal_reason: TerminalReason
    reason: str


def build_action_schema(
    action_type: ActionType,
    keys: Mapping[str, int],
    *,
    fields: Mapping[str, ActionFieldSpec] | None = None,
    accepts_flat_vector: bool = False,
) -> ActionSchema:
    """Build a canonical, self-describing :class:`ActionSchema` for one ``action_type``."""
    if action_type not in ("joint", "ee"):
        raise ValueError(f"action_type must be 'joint' or 'ee', got {action_type!r}")
    clean_keys: dict[str, int] = {}
    clean_fields: dict[str, ActionFieldSpec] = {}
    for raw_key, raw_dim in keys.items():
        key = str(raw_key)
        dim = int(raw_dim)
        if dim <= 0:
            raise ValueError(f"action key {key!r} must have positive dim, got {dim}")
        clean_keys[key] = dim
        field_spec: ActionFieldSpec = {"dim": dim}
        if fields and key in fields:
            field_spec.update(dict(fields[key]))  # type: ignore[typeddict-item]
            field_spec["dim"] = dim
        clean_fields[key] = field_spec
    return {
        "action_type": action_type,
        "keys": clean_keys,
        "fields": clean_fields,
        "total_dim": sum(clean_keys.values()),
        "accepts_flat_vector": bool(accepts_flat_vector),
    }


def clone_data(value: Any) -> Any:
    """Deep-clone nested containers and numpy arrays to prevent state aliasing."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {k: clone_data(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clone_data(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_data(v) for v in value)
    return value


def encode_rgb_jpeg(image: np.ndarray, quality: int = 95) -> bytes:
    """Encode an HWC uint8 RGB ndarray into standard RGB JPEG bytes."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"expected RGB uint8 array of shape (H, W, 3), got {type(image).__name__} "
            f"{getattr(image, 'shape', None)}"
        )
    if image.dtype != np.uint8:
        raise ValueError(f"expected uint8 image dtype, got {image.dtype}")

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(image, mode="RGB").save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def decode_rgb_jpeg(data: bytes | bytearray | memoryview) -> np.ndarray:
    """Decode standard RGB JPEG bytes into an HWC uint8 RGB ndarray."""
    from PIL import Image

    with Image.open(io.BytesIO(bytes(data))) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def decode_obs_images(obs_or_list: Any) -> Any:
    """Decode JPEG-encoded camera color buffers to RGB uint8 arrays in place.

    Raw uint8 ndarrays pass through untouched with zero copy.
    """
    if isinstance(obs_or_list, list):
        for item in obs_or_list:
            decode_obs_images(item)
        return obs_or_list
    if not isinstance(obs_or_list, Mapping):
        return obs_or_list

    vision = obs_or_list.get("vision")
    if not isinstance(vision, Mapping):
        return obs_or_list

    for cam_data in vision.values():
        if not isinstance(cam_data, dict):
            continue
        color = cam_data.get("color")
        if isinstance(color, (bytes, bytearray, memoryview)):
            cam_data["color"] = decode_rgb_jpeg(color)
    return obs_or_list
