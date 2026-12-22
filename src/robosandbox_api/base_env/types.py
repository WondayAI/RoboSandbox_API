"""Request and result types of the environment API, plus JPEG and copy helpers.

Frames, specs and robot descriptions follow Robot Data Format v2.0 and are
defined in :mod:`robosandbox_api.data_format`.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any, Literal, TypedDict

import numpy as np

from ..data_format.types import EpisodeMetadata, Observation
from .errors import Diagnostic
from .observations import SensorConfig

ImageEncoding = Literal["raw", "jpeg"]
RewardMode = Literal["progress_delta", "progress", "sparse"]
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


class TaskSpec(TypedDict, total=False):
    """Static description of one slot, including its ``metadata.action_spec``.

    ``bench_name`` and ``env_cfg_type`` identify the benchmark and the resolved
    environment configuration. Session links can read both without extensions.
    """

    data_format_version: str
    bench_name: str
    env_cfg_type: str
    task_id: str
    task_name: str
    instruction: str
    max_steps: int
    metadata: EpisodeMetadata
    extensions: dict[str, Any]


# Kept as a named alias at the API layer so callers can annotate the result of
# ``get_meta_info`` without importing the data-format module directly.
MetadataInfo = EpisodeMetadata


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
    supports_independent_step: bool
    supports_auto_reset: bool
    supports_partial_score: bool
    supports_action_chunk: bool
    supports_get_obs: bool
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


class CreateSessionResult(TypedDict):
    session_id: str
    num_envs: int

    task_specs: list[TaskSpec]

    sensors: SensorConfig
    auto_reset: bool
    terminate_on_success: bool
    max_steps_per_env: list[int]


class CloseSessionResult(TypedDict, total=False):
    ok: bool
    session_id: str


class ResetResult(TypedDict):
    episode_id: str
    is_partial: bool
    max_steps_per_env: list[int]
    seeds: list[int]


class _ActionFeedback(TypedDict, total=False):
    info: list[Diagnostic]


class TakeActionResult(_ActionFeedback):
    step_counts: list[int]
    dones: list[bool]
    executed: list[bool]


class TakeActionChunkResult(_ActionFeedback):
    step_counts: list[int]
    dones: list[bool]
    executed_steps: list[int]
    cancelled: bool


class CancelChunkResult(TypedDict):
    ok: bool


class GetObsResult(TypedDict):
    observations: list[Observation]
    step_counts: list[int]
    dones: list[bool]


class ScoreResult(TypedDict):
    scores: list[float]
    goal_success: list[bool]
    dones: list[bool]
    step_counts: list[int]
    reward_breakdown: list[RewardBreakdown]


class _SummaryFields(TypedDict):
    num_envs: int
    mean_score: float
    success_rate: float


class FinishSummary(_SummaryFields, total=False):
    valid_count: int
    invalid_env_ids: list[int]
    by_task: dict[str, dict[str, Any]]


class _FinalScore(ScoreResult):
    summary: FinishSummary


class FinishResult(_FinalScore, total=False):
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
