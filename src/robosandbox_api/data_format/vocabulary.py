"""Names defined by Robot Data Format v2.0: parts, fields, frames, modes and sources.

``state_spec`` and ``action_spec`` use only these part and field names, and a
session link never delivers any other state.
"""

from __future__ import annotations

from .types import ActionMode, DataSource

DATA_FORMAT_VERSION = "v2.0"

# ``pose`` = ``[x, y, z, qw, qx, qy, qz]`` with translation in m.
POSE_NAMES = ("x", "y", "z", "qw", "qx", "qy", "qz")
POSE_DIM = len(POSE_NAMES)

# ``env`` is fixed to the task scene. ``odom`` is anchored at the first base
# pose, and the other frames move with the robot.
FRAMES = ("env", "odom", "base", "heading", "ee", "tcp", "camera")
ROBOT_FRAMES = frozenset(FRAMES) - {"env"}

ACTION_MODES: tuple[ActionMode, ...] = ("absolute", "delta", "velocity")
DATA_SOURCES: tuple[DataSource, ...] = ("measured", "estimated", "commanded", "ground_truth")

# ---------------------------------------------------------------------------
# Parts and fields
# ---------------------------------------------------------------------------

SIDES = ("left_", "right_")
_SIDE_OPTIONAL = frozenset({"arm", "ee"})
_SIDE_REQUIRED = frozenset({"leg", "foot"})
_UNSIDED = frozenset({"base", "torso", "head"})

STATE_FIELDS: dict[str, frozenset[str]] = {
    "arm": frozenset(
        {"joint_state", "joint_vel", "joint_effort", "ee_pose", "tcp_pose", "ee_wrench"}
    ),
    "ee": frozenset(
        {"joint_state", "joint_vel", "joint_pos", "fingertip_pose", "contact", "normal_force"}
    ),
    "base": frozenset({"pose", "twist"}),
    "torso": frozenset({"joint_state", "pose", "lift", "pitch"}),
    "head": frozenset({"joint_state", "pose"}),
    "leg": frozenset({"joint_state"}),
    "foot": frozenset({"ee_pose", "contact"}),
}
ACTION_FIELDS: dict[str, frozenset[str]] = {
    "arm": frozenset({"joint_state", "ee_pose", "tcp_pose"}),
    "ee": frozenset({"joint_state"}),
    "base": frozenset({"pose", "twist"}),
    "torso": frozenset({"joint_state", "pose", "lift", "pitch"}),
    "head": frozenset({"joint_state", "pose"}),
    "leg": frozenset({"joint_state"}),
    "foot": frozenset({"ee_pose"}),
}
# Fields indexed by the part's ``joint_names``. ``ee/joint_pos`` lists the M
# physical joints of a hand instead, which can differ from its control joints.
JOINT_FIELDS = frozenset({"joint_state", "joint_vel", "joint_effort"})
POSE_FIELDS = frozenset({"ee_pose", "tcp_pose", "pose", "fingertip_pose"})

TIME_FIELDS = frozenset({"timestamp_ns", "action_timestamp_ns", "sim_step", "sim_time_s"})
DEPTH_FIELDS = frozenset({"depth", "approximate_depth"})
CALIBRATION_FIELDS = frozenset({"intrinsics", "extrinsics"})
CAMERA_FIELDS = frozenset(
    {"timestamp_ns", "color", "displacement_px", "indentation"} | DEPTH_FIELDS | CALIBRATION_FIELDS
)


def part_kind(part: str) -> str | None:
    """Return ``arm`` for ``left_arm``, ``leg`` for ``right_leg``, ``None`` if unknown."""
    for side in SIDES:
        if part.startswith(side):
            kind = part[len(side):]
            return kind if kind in _SIDE_OPTIONAL | _SIDE_REQUIRED else None
    return part if part in _SIDE_OPTIONAL | _UNSIDED else None


def is_state_field(part: str, field: str) -> bool:
    kind = part_kind(part)
    return kind is not None and field in STATE_FIELDS[kind]


def is_action_field(part: str, field: str) -> bool:
    kind = part_kind(part)
    return kind is not None and field in ACTION_FIELDS[kind]


def default_frame(part: str, field: str) -> str | None:
    """The frame of a field whose spec names none: ``base`` for part poses, ``odom`` for
    ``base/pose`` and the base axes for ``base/twist``."""
    if part_kind(part) == "base":
        return {"pose": "odom", "twist": "base"}.get(field)
    return "base" if field in POSE_FIELDS else None
