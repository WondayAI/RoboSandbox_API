"""Data contracts, type definitions, and standard RGB JPEG helpers.

Observations, actions and their descriptions follow Robot Data Format v2.0.
One observation or action covers one slot at one instant, so the time axis of
a recording is omitted. Parts that a robot does not have are left out.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any, Literal, TypedDict

import numpy as np

DATA_FORMAT_VERSION = "v2.0"

ImageEncoding = Literal["raw", "jpeg"]
RewardMode = Literal["progress_delta", "progress", "sparse"]
ActionType = Literal["joint", "ee"]
ActionMode = Literal["absolute", "delta", "velocity"]
DataSource = Literal["measured", "estimated", "commanded", "ground_truth"]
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

# ---------------------------------------------------------------------------
# One frame of one slot
# ---------------------------------------------------------------------------


class TimeInfo(TypedDict, total=False):
    """``time/``. ``timestamp_ns`` is required. The simulator fields are optional."""

    timestamp_ns: int
    action_timestamp_ns: int
    sim_step: int
    sim_time_s: float


class CameraFrame(TypedDict, total=False):
    """``vision/{cam_name}/`` for a camera or a visuotactile sensor.

    ``color`` is uint8 RGB ``[H, W, 3]`` (or JPEG bytes), ``depth`` float32 meters
    and ``approximate_depth`` uint16 millimeters. ``intrinsics`` is the 3x3 pinhole
    matrix. ``extrinsics`` is the 4x4 camera pose ``T_env_cam`` (or in the
    camera's declared ``extrinsics_frame``) with OpenCV axes: x right, y down,
    z forward.
    """

    timestamp_ns: int
    color: np.ndarray | bytes
    depth: np.ndarray
    approximate_depth: np.ndarray
    intrinsics: np.ndarray
    extrinsics: np.ndarray
    displacement_px: np.ndarray
    indentation: np.ndarray


class PrivilegedVision(TypedDict, total=False):
    gt_depth: np.ndarray


class PrivilegedInfo(TypedDict, total=False):
    """``privileged_info/``: simulator truth. Session links never receive it."""

    vision: dict[str, PrivilegedVision]
    object_ids: list[str]
    object_poses: np.ndarray


# ``state/{part}/{field}``, for example ``obs["state"]["left_arm"]["joint_state"]``.
PartState = dict[str, Any]
# ``action/{part}/{field}``, for example ``{"left_ee": {"joint_state": [1.0]}}``.
PartAction = dict[str, Any]
Action = dict[str, PartAction]


class Observation(TypedDict, total=False):
    """One slot at one instant. Static descriptions live in ``TaskSpec.metadata``."""

    data_format_version: str
    instruction: str
    time: TimeInfo
    vision: dict[str, CameraFrame]
    state: dict[str, PartState]
    privileged_info: PrivilegedInfo
    extensions: dict[str, Any]


# ---------------------------------------------------------------------------
# Static descriptions (``metadata/`` of a recording)
# ---------------------------------------------------------------------------


class FieldSpec(TypedDict, total=False):
    """Describes one ``state/{part}/{field}`` or ``action/{part}/{field}`` value.

    ``shape`` excludes the slot and time axes. ``names`` labels the components
    of a vector in order, for example joint names. ``bounds`` is ``[low, high]``
    for every component or ``[[low...], [high...]]`` per component. ``source``
    records where a reading comes from. ``privileged=True`` or
    ``source="ground_truth"`` keeps a reading away from session links.
    """

    shape: list[int]
    dtype: str
    unit: str
    frame: str
    source: DataSource
    names: list[str]
    bounds: list[float] | list[list[float]]
    description: str
    privileged: bool


class ActionFieldSpec(FieldSpec, total=False):
    """An action field also states whether it is an absolute target, a delta or a velocity."""

    mode: ActionMode


# ``state_spec[part][field]`` and ``action_spec[part][field]`` mirror the data paths.
StateSpec = dict[str, dict[str, FieldSpec]]
ActionSpec = dict[str, dict[str, ActionFieldSpec]]


class PartSpec(TypedDict, total=False):
    """One robot part. ``joint_names`` lists its physical joints in order."""

    kind: str
    joint_names: list[str]
    base_link: str
    ee_link: str
    tcp_link: str


class RobotSpec(TypedDict, total=False):
    """Morphology, parts, joint order and the link that defines the ``base`` frame."""

    name: str
    embodiment: str
    is_mobile: bool
    base_link: str
    parts: dict[str, PartSpec]


class CameraSpec(TypedDict, total=False):
    """``metadata/camera_spec/{cam_name}``. ``extrinsics_frame`` defaults to ``env``."""

    sensor_type: Literal["camera", "visuotactile"]
    shape: list[int]
    mount_link: str
    extrinsics_frame: str
    distortion_model: str
    distortion_coefficients: list[float]
    reference_color: np.ndarray


class EpisodeMetadata(TypedDict, total=False):
    """``metadata/``: static configuration shared by every frame of an episode."""

    frequency_hz: float
    physics_dt_s: float
    decimation: int
    robot_spec: RobotSpec
    state_spec: StateSpec
    action_spec: ActionSpec
    camera_spec: dict[str, CameraSpec]


class UrdfJoint(TypedDict, total=False):
    name: str
    type: str
    parent: str
    child: str
    axis: list[float]
    origin_xyz: list[float]
    origin_rpy: list[float]
    limit: dict[str, float]
    mimic: dict[str, Any]


class UrdfInfo(TypedDict, total=False):
    """Parsed URDF structure. ``file`` is a bare file name, never a host path."""

    file: str
    robot_name: str
    root_link: str
    links: list[str]
    joints: list[UrdfJoint]


class ControlMapping(TypedDict, total=False):
    """Relates one data field to the robot.

    ``path`` names the field under ``state/`` and ``action/``. Component ``i``
    of a vector is labeled ``names[i]``. ``joints`` lists the part's physical
    joints that a joint-space field measures or drives, so a one-value gripper
    opening can drive two finger joints. A pose field refers to ``link`` in
    ``frame`` instead.
    """

    path: str
    part: str
    field: str
    in_state: bool
    in_action: bool
    names: list[str]
    joints: list[str]
    link: str
    frame: str
    unit: str
    mode: ActionMode


class RobotDescription(TypedDict, total=False):
    """Returned by ``get_robot_description()``. ``urdf`` is present when the provider can parse one."""

    name: str
    embodiment: str
    is_mobile: bool
    base_link: str
    parts: dict[str, PartSpec]
    camera_links: dict[str, str]
    control_mapping: list[ControlMapping]
    urdf: UrdfInfo


class TaskSpec(TypedDict, total=False):
    """Static description of one slot. ``metadata.action_spec`` describes ``action_type``."""

    data_format_version: str
    task_id: str
    task_name: str
    instruction: str
    max_steps: int
    action_type: ActionType
    action_types: list[ActionType]
    metadata: EpisodeMetadata
    extensions: dict[str, Any]


# ---------------------------------------------------------------------------
# API results
# ---------------------------------------------------------------------------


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
    backend: str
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
    action_type: ActionType
    action_spec: ActionSpec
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
