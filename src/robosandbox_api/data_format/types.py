"""Typed views of Robot Data Format v2.0 frames, specs and robot descriptions.

An observation or action covers one slot at one instant, so the time axis of
a recording is omitted. Parts that a robot does not have are left out.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

import numpy as np

ActionMode = Literal["absolute", "delta", "velocity"]
DataSource = Literal["measured", "estimated", "commanded", "ground_truth"]
SensorType = Literal["camera", "visuotactile"]

# ---------------------------------------------------------------------------
# Frames: one slot at one instant
# ---------------------------------------------------------------------------


class TimeInfo(TypedDict, total=False):
    """``time/``. ``timestamp_ns`` is required; simulators add the other fields."""

    timestamp_ns: int
    action_timestamp_ns: int
    sim_step: int
    sim_time_s: float


class CameraFrame(TypedDict, total=False):
    """``vision/{cam_name}/`` of a camera or a visuotactile sensor.

    ``color`` is uint8 RGB ``[H, W, 3]``, or JPEG bytes before decoding.
    ``depth`` is float32 in m and ``approximate_depth`` uint16 in mm.
    ``intrinsics`` is the 3x3 pinhole matrix. ``extrinsics`` is the 4x4 camera
    pose in the robot's ``base`` frame, ``T_base_cam``, with OpenCV axes: x
    right, y down, z forward. A camera whose ``camera_spec`` names a
    ``reference_link`` reports its pose relative to that link instead.
    Visuotactile sensors add ``displacement_px`` float32 ``[H, W, 2]`` in pixels
    and ``indentation`` float32 ``[H, W]`` in m.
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
    """``privileged_info/vision/{cam_name}/``."""

    gt_depth: np.ndarray


class PrivilegedInfo(TypedDict, total=False):
    """``privileged_info/``: simulator truth that session links never receive.

    ``object_poses`` is ``[N, 7]`` in ``env``, in the order of ``object_ids``.
    """

    vision: dict[str, PrivilegedVision]
    object_ids: list[str]
    object_poses: np.ndarray


# ``state/{part}/{field}``, for example ``obs["state"]["left_arm"]["joint_state"]``.
PartState = dict[str, Any]
# One slot's action maps parts to fields: ``{"left_ee": {"joint_state": [1.0]}}``.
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
# Specs: ``metadata/`` of an episode
# ---------------------------------------------------------------------------


class FieldSpec(TypedDict, total=False):
    """Describes one ``state/{part}/{field}`` or ``action/{part}/{field}`` value.

    ``shape`` excludes the slot and time axes. ``names`` labels the components
    of a vector in order, for example joint names. ``bounds`` is ``[low, high]``
    for every component or ``[[low...], [high...]]`` per component. A value in
    the ``base`` frame is measured from ``robot_spec.base_link``, or from
    ``reference_link`` when the field names one, such as an arm's own base.
    ``source`` records where a reading comes from. ``privileged=True`` or
    ``source="ground_truth"`` keeps a reading away from session links.
    """

    shape: list[int]
    dtype: str
    unit: str
    frame: str
    reference_link: str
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
    """One robot part. ``joint_names`` lists its physical joints in order.

    An arm's ``joint_dim`` gives its joint-space width even in pose control.
    An end effector's ``control_dim`` counts independent control values, so a
    gripper with two coupled fingers can have a single opening command.
    """

    kind: str
    joint_names: list[str]
    joint_dim: int
    control_dim: int
    base_link: str
    ee_link: str
    tcp_link: str


class RobotSpec(TypedDict, total=False):
    """``metadata/robot_spec``: morphology, parts, joint order and reference links.

    ``base_link`` anchors the ``base`` frame. A robot made of separately mounted
    parts, such as two arms on a table, has no common base and uses ``env``.
    """

    name: str
    embodiment: str
    is_mobile: bool
    base_link: str
    parts: dict[str, PartSpec]


class CameraSpec(TypedDict, total=False):
    """``metadata/camera_spec/{cam_name}/``. ``shape`` is ``[H, W, C]``.

    ``extrinsics`` is relative to ``reference_link`` when it is given and to
    ``robot_spec.base_link`` otherwise. ``reference_color`` is a visuotactile
    sensor's image without contact.
    """

    sensor_type: SensorType
    shape: list[int]
    mount_link: str
    reference_link: str
    reference_color: np.ndarray
    distortion_model: str
    distortion_coefficients: list[float]


class EpisodeMetadata(TypedDict, total=False):
    """``metadata/``: static configuration shared by every frame of an episode."""

    frequency_hz: float
    physics_dt_s: float
    decimation: int
    robot_spec: RobotSpec
    state_spec: StateSpec
    action_spec: ActionSpec
    camera_spec: dict[str, CameraSpec]


# ---------------------------------------------------------------------------
# Robot descriptions: ``get_robot_description()``
# ---------------------------------------------------------------------------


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
    ``frame`` instead, measured from ``reference_link`` when the field names one.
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
    reference_link: str
    unit: str
    mode: ActionMode


class RobotDescription(TypedDict, total=False):
    """Returned by ``get_robot_description()``.

    ``urdf`` is present when the provider can parse one.
    """

    name: str
    embodiment: str
    is_mobile: bool
    base_link: str
    parts: dict[str, PartSpec]
    camera_links: dict[str, str]
    control_mapping: list[ControlMapping]
    urdf: UrdfInfo
