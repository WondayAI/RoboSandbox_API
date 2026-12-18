"""Robot Data Format v2.0 vocabulary and helpers for specs, actions and observations.

Parts and fields follow the data paths: ``state/left_arm/joint_state`` is
``obs["state"]["left_arm"]["joint_state"]`` and is described by
``state_spec["left_arm"]["joint_state"]``. Providers use the builders to
declare fields and :func:`check_action` to validate a slot's action. Consumers
use :func:`hold_action`, :func:`flatten_action` and :func:`unflatten_action`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from math import prod
from typing import Any

import numpy as np

from .errors import ErrorCode, SandboxError
from .types import Action, ActionFieldSpec, ActionMode, ActionSpec, DataSource

POSE_DIM = 7  # [x, y, z, qw, qx, qy, qz]
TWIST_DIM = 6  # [vx, vy, vz, wx, wy, wz]
WRENCH_DIM = 6  # [fx, fy, fz, tx, ty, tz]

# Frames a field can declare. Robot part poses default to ``base``,
# ``base/pose`` to ``odom``, ``base/twist`` to the base axes and
# ``locomotion`` commands to ``heading``.
FRAMES = ("env", "odom", "base", "heading", "ee", "tcp", "camera")
ACTION_MODES: tuple[ActionMode, ...] = ("absolute", "delta", "velocity")
DATA_SOURCES: tuple[DataSource, ...] = ("measured", "estimated", "commanded", "ground_truth")

_SIDED = ("arm", "ee")  # optional left_/right_ prefix
_SIDE_ONLY = ("leg", "foot")  # left_/right_ prefix required
_SINGLE = ("base", "torso", "head", "locomotion")

STATE_FIELDS: dict[str, frozenset[str]] = {
    "arm": frozenset({"joint_state", "joint_vel", "joint_effort", "ee_pose", "tcp_pose", "ee_wrench"}),
    "ee": frozenset({"joint_state", "joint_vel", "joint_pos", "fingertip_pose", "contact", "normal_force"}),
    "base": frozenset({"pose", "twist"}),
    "torso": frozenset({"joint_state", "pose", "lift", "pitch"}),
    "head": frozenset({"joint_state", "pose"}),
    "leg": frozenset({"joint_state"}),
    "foot": frozenset({"ee_pose", "contact"}),
    "locomotion": frozenset({"pelvis_height", "gait_mode"}),
}
ACTION_FIELDS: dict[str, frozenset[str]] = {
    "arm": frozenset({"joint_state", "ee_pose", "tcp_pose"}),
    "ee": frozenset({"joint_state"}),
    "base": frozenset({"pose", "twist"}),
    "torso": frozenset({"joint_state", "pose", "lift", "pitch"}),
    "head": frozenset({"joint_state", "pose"}),
    "leg": frozenset({"joint_state"}),
    "foot": frozenset({"ee_pose"}),
    "locomotion": frozenset({"velocity", "pelvis_height", "body_rpy", "gait_mode"}),
}
TIME_FIELDS = frozenset({"timestamp_ns", "action_timestamp_ns", "sim_step", "sim_time_s"})
CAMERA_FIELDS = frozenset(
    {
        "timestamp_ns",
        "color",
        "depth",
        "approximate_depth",
        "intrinsics",
        "extrinsics",
        "displacement_px",
        "indentation",
    }
)
POSE_FIELDS = frozenset({"ee_pose", "tcp_pose", "pose", "fingertip_pose"})


def part_kind(part: str) -> str | None:
    """Return ``arm`` for ``left_arm``, ``leg`` for ``right_leg`` and ``None`` for an unknown part."""
    for side in ("left_", "right_"):
        if part.startswith(side):
            kind = part[len(side):]
            return kind if kind in _SIDED or kind in _SIDE_ONLY else None
    return part if part in _SIDED or part in _SINGLE else None


def is_state_field(part: str, field: str) -> bool:
    kind = part_kind(part)
    return kind is not None and field in STATE_FIELDS[kind]


def is_action_field(part: str, field: str) -> bool:
    kind = part_kind(part)
    return kind is not None and field in ACTION_FIELDS[kind]


# ---------------------------------------------------------------------------
# Builders for providers
# ---------------------------------------------------------------------------


def field_spec(
    shape: int | Sequence[int],
    *,
    dtype: str = "float64",
    unit: str | None = None,
    frame: str | None = None,
    source: DataSource | None = None,
    names: Sequence[str] | None = None,
    bounds: Sequence[float] | Sequence[Sequence[float]] | None = None,
    description: str | None = None,
    privileged: bool | None = None,
    mode: ActionMode | None = None,
) -> ActionFieldSpec:
    """Build a field description, omitting attributes that are not given."""
    dims = [int(shape)] if isinstance(shape, (int, np.integer)) else [int(d) for d in shape]
    if not dims or any(d <= 0 for d in dims):
        raise ValueError(f"field shape must contain positive dimensions, got {shape!r}")
    if mode is not None and mode not in ACTION_MODES:
        raise ValueError(f"mode must be one of {ACTION_MODES}, got {mode!r}")
    if source is not None and source not in DATA_SOURCES:
        raise ValueError(f"source must be one of {DATA_SOURCES}, got {source!r}")
    if names is not None and len(names) != prod(dims):
        raise ValueError(f"{len(names)} names do not match shape {dims}")
    spec: dict[str, Any] = {"shape": dims, "dtype": dtype}
    optional = {
        "unit": unit,
        "frame": frame,
        "source": source,
        "names": list(names) if names is not None else None,
        "bounds": _list(bounds) if bounds is not None else None,
        "description": description,
        "privileged": privileged,
        "mode": mode,
    }
    spec.update({k: v for k, v in optional.items() if v is not None})
    return spec  # type: ignore[return-value]


def joint_spec(
    names: Sequence[str],
    *,
    unit: str = "rad",
    source: DataSource | None = None,
    bounds: Sequence[float] | Sequence[Sequence[float]] | None = None,
    mode: ActionMode | None = None,
    description: str | None = None,
) -> ActionFieldSpec:
    """A ``joint_state`` vector in the order of ``names``."""
    return field_spec(
        len(names), unit=unit, source=source, names=names, bounds=bounds, mode=mode,
        description=description,
    )


def pose_spec(
    frame: str,
    *,
    source: DataSource | None = None,
    mode: ActionMode | None = None,
    description: str | None = None,
) -> ActionFieldSpec:
    """A ``[x, y, z, qw, qx, qy, qz]`` pose with translation in meters."""
    return field_spec(
        POSE_DIM, unit="m", frame=frame, source=source, mode=mode,
        names=("x", "y", "z", "qw", "qx", "qy", "qz"), description=description,
    )


def gripper_spec(
    *,
    source: DataSource | None = None,
    mode: ActionMode | None = None,
    description: str = "Gripper opening: 0 closed, 1 fully open.",
) -> ActionFieldSpec:
    """A one-value gripper ``joint_state`` normalized to ``[0, 1]``."""
    return field_spec(
        1, unit="normalized", bounds=(0.0, 1.0), source=source, mode=mode,
        names=("opening",), description=description,
    )


def iter_fields(spec: Mapping[str, Mapping[str, Any]] | None) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    """Yield ``(part, field, field_spec)`` in declaration order."""
    for part, fields in (spec or {}).items():
        if isinstance(fields, Mapping):
            for name, field in fields.items():
                if isinstance(field, Mapping):
                    yield str(part), str(name), field


def field_size(field: Mapping[str, Any]) -> int:
    shape = field.get("shape") or [1]
    return int(prod(int(d) for d in shape))


def action_dim(action_spec: ActionSpec) -> int:
    """Number of values in one flattened action."""
    return sum(field_size(f) for _, _, f in iter_fields(action_spec))


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


def _invalid(message: str) -> SandboxError:
    return SandboxError(ErrorCode.INVALID_ACTION, message)


def _as_array(path: str, value: Any, field: Mapping[str, Any]) -> np.ndarray:
    dtype = np.int64 if str(field.get("dtype", "float64")).startswith("int") else np.float64
    try:
        array = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _invalid(f"action/{path} must be numeric: {exc}") from None
    shape = tuple(int(d) for d in (field.get("shape") or [array.size]))
    if array.size != prod(shape):
        raise _invalid(f"action/{path} expects shape {list(shape)}, got {list(array.shape)}")
    array = array.reshape(shape)
    if dtype is np.float64 and not np.isfinite(array).all():
        raise _invalid(f"action/{path} contains NaN or Inf")
    return array


def check_action(action: Any, action_spec: ActionSpec) -> dict[str, dict[str, np.ndarray]]:
    """Validate one slot's action against its spec and return arrays in spec order.

    Every declared field is required. Unknown parts or fields, wrong sizes and
    non-finite values raise ``INVALID_ACTION``. Bounds are left to the provider.
    """
    if not isinstance(action, Mapping):
        raise _invalid(f"an action maps parts to fields, got {type(action).__name__}")
    for part, fields in action.items():
        if not isinstance(fields, Mapping):
            raise _invalid(f"action/{part} must map field names to values")
    unknown = [
        f"{part}/{name}"
        for part, fields in action.items()
        for name in fields
        if name not in (action_spec.get(part) or {})
    ]
    if unknown:
        raise _invalid(f"unexpected action fields {unknown}; expected {spec_paths(action_spec)}")
    result: dict[str, dict[str, np.ndarray]] = {}
    for part, name, field in iter_fields(action_spec):
        fields = action.get(part)
        if not isinstance(fields, Mapping) or name not in fields:
            raise _invalid(f"missing action/{part}/{name}")
        result.setdefault(part, {})[name] = _as_array(f"{part}/{name}", fields[name], field)
    return result


def spec_paths(spec: Mapping[str, Mapping[str, Any]] | None) -> list[str]:
    return [f"{part}/{name}" for part, name, _ in iter_fields(spec)]


def flatten_action(action: Mapping[str, Any], action_spec: ActionSpec) -> np.ndarray:
    """Concatenate one action into a ``float64`` vector in spec order."""
    checked = check_action(action, action_spec)
    parts = [checked[p][n].reshape(-1) for p, n, _ in iter_fields(action_spec)]
    return np.concatenate(parts).astype(np.float64) if parts else np.zeros(0)


def unflatten_action(vector: Any, action_spec: ActionSpec) -> Action:
    """Split a vector of length :func:`action_dim` into an action in spec order."""
    flat = np.asarray(vector, dtype=np.float64).reshape(-1)
    expected = action_dim(action_spec)
    if flat.size != expected:
        raise _invalid(f"flat action expects {expected} values, got {flat.size}")
    action: Action = {}
    offset = 0
    for part, name, field in iter_fields(action_spec):
        size = field_size(field)
        shape = [int(d) for d in field.get("shape") or [size]]
        action.setdefault(part, {})[name] = flat[offset : offset + size].reshape(shape).copy()
        offset += size
    return action


def hold_action(observation: Mapping[str, Any], action_spec: ActionSpec) -> Action:
    """Build an action that keeps the robot where it is.

    Absolute targets copy the matching ``state/{part}/{field}`` reading.
    Delta and velocity fields are zero. Raises ``ValueError`` when an absolute
    field has no reading of the same size.
    """
    state = observation.get("state") or {}
    action: Action = {}
    for part, name, field in iter_fields(action_spec):
        size = field_size(field)
        shape = [int(d) for d in field.get("shape") or [size]]
        if field.get("mode", "absolute") != "absolute":
            value = np.zeros(shape)
        else:
            reading = (state.get(part) or {}).get(name)
            if reading is None or np.asarray(reading).size != size:
                raise ValueError(
                    f"no state/{part}/{name} reading of size {size}; supply an absolute target"
                )
            value = np.asarray(reading, dtype=np.float64).reshape(shape).copy()
        action.setdefault(part, {})[name] = value
    return action


def get_field(data: Mapping[str, Any], path: str) -> Any:
    """Read a ``/``-separated path such as ``state/left_arm/joint_state``; ``None`` if absent."""
    node: Any = data
    for key in path.strip("/").split("/"):
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node


def _list(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_list(v) for v in value]
    return float(value) if isinstance(value, (int, float, np.number)) else value


__all__ = [
    "ACTION_FIELDS",
    "ACTION_MODES",
    "CAMERA_FIELDS",
    "DATA_SOURCES",
    "FRAMES",
    "POSE_DIM",
    "POSE_FIELDS",
    "STATE_FIELDS",
    "TIME_FIELDS",
    "TWIST_DIM",
    "WRENCH_DIM",
    "action_dim",
    "check_action",
    "field_size",
    "field_spec",
    "flatten_action",
    "get_field",
    "gripper_spec",
    "hold_action",
    "is_action_field",
    "is_state_field",
    "iter_fields",
    "joint_spec",
    "part_kind",
    "pose_spec",
    "spec_paths",
    "unflatten_action",
]
