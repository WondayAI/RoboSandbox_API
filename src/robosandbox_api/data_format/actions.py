"""Check, flatten and construct actions.

One slot's action maps parts to fields, for example
``{"left_arm": {"joint_state": [...]}, "left_ee": {"joint_state": [1.0]}}``,
and holds every field of the slot's ``action_spec``. Action values are float64.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..base_env.errors import ErrorCode, SandboxError
from .specs import field_shape, field_size, iter_fields, spec_paths
from .types import Action, ActionSpec
from .vocabulary import POSE_DIM, POSE_FIELDS, is_action_field, part_kind


def check_action_spec(action_spec: Any) -> None:
    """Raise ``ValueError`` unless ``action_spec`` maps format action paths to field specs.

    A session link must be able to send every declared field, so unlike
    ``state_spec`` an ``action_spec`` cannot declare names outside the format.
    """
    if not isinstance(action_spec, Mapping):
        raise ValueError(f"action_spec must map parts to fields, got {type(action_spec).__name__}")
    invalid: list[str] = []
    for part, fields in action_spec.items():
        if part_kind(str(part)) is None or not isinstance(fields, Mapping):
            invalid.append(str(part))
            continue
        invalid.extend(
            f"{part}/{name}"
            for name, field in fields.items()
            if not (is_action_field(str(part), str(name)) and isinstance(field, Mapping))
        )
    if invalid:
        raise ValueError(f"action_spec declares paths outside Robot Data Format v2.0: {invalid}")


def check_action(action: Any, action_spec: ActionSpec) -> dict[str, dict[str, np.ndarray]]:
    """Validate one slot's action and return its values as float64 arrays in spec order.

    Every declared field is required. Unknown parts or fields, wrong sizes and
    non-finite values raise ``INVALID_ACTION``. Bounds are left to the provider.
    """
    if not isinstance(action, Mapping):
        raise _invalid(f"an action maps parts to fields, got {type(action).__name__}")
    for part, fields in action.items():
        if not isinstance(fields, Mapping):
            raise _invalid(f"action/{part} must map field names to values")
    unknown = [str(part) for part in action if part not in action_spec]
    unknown += [
        f"{part}/{name}"
        for part, fields in action.items()
        if part in action_spec
        for name in fields
        if name not in action_spec[part]
    ]
    if unknown:
        raise _invalid(f"unexpected action paths {unknown}; expected {spec_paths(action_spec)}")
    checked: dict[str, dict[str, np.ndarray]] = {}
    for part, name, field in iter_fields(action_spec):
        if name not in (action.get(part) or {}):
            raise _invalid(f"missing action/{part}/{name}")
        checked.setdefault(part, {})[name] = _values(f"{part}/{name}", action[part][name], field)
    return checked


def action_dim(action_spec: ActionSpec) -> int:
    """Number of values in one flattened action."""
    return sum(field_size(field) for _, _, field in iter_fields(action_spec))


def flatten_action(action: Mapping[str, Any], action_spec: ActionSpec) -> np.ndarray:
    """Concatenate one action into a float64 vector in spec order."""
    checked = check_action(action, action_spec)
    values = [checked[part][name].reshape(-1) for part, name, _ in iter_fields(action_spec)]
    return np.concatenate(values) if values else np.zeros(0)


def unflatten_action(vector: Any, action_spec: ActionSpec) -> Action:
    """Split a vector of :func:`action_dim` values into an action in spec order."""
    flat = np.asarray(vector, dtype=np.float64).reshape(-1)
    expected = action_dim(action_spec)
    if flat.size != expected:
        raise _invalid(f"flat action expects {expected} values, got {flat.size}")
    action: Action = {}
    offset = 0
    for part, name, field in iter_fields(action_spec):
        size = field_size(field)
        values = flat[offset:offset + size].reshape(field_shape(field))
        action.setdefault(part, {})[name] = values.copy()
        offset += size
    return action


def hold_action(
    observation: Mapping[str, Any], action_spec: ActionSpec, *, fill_missing: bool = False
) -> Action:
    """Build an action that keeps the robot where it is.

    Absolute targets copy the reading at the same ``state/{part}/{field}`` path.
    Delta and velocity fields are zero, and a pose increment keeps the identity
    rotation. A missing reading raises ``ValueError``. With ``fill_missing=True``
    it becomes a zero target with an identity rotation instead.
    """
    state = observation.get("state") or {}
    action: Action = {}
    for part, name, field in iter_fields(action_spec):
        shape, size = field_shape(field), field_size(field)
        absolute = field.get("mode", "absolute") == "absolute"
        reading = (state.get(part) or {}).get(name)
        if absolute and reading is not None and np.size(reading) == size:
            value = np.asarray(reading, dtype=np.float64).reshape(shape).copy()
        elif absolute and not fill_missing:
            raise ValueError(
                f"no state/{part}/{name} reading of size {size}; supply an absolute target"
            )
        else:
            value = np.zeros(shape)
            if field.get("mode") != "velocity" and name in POSE_FIELDS and size == POSE_DIM:
                value.reshape(-1)[3] = 1.0  # qw of [x, y, z, qw, qx, qy, qz]
        action.setdefault(part, {})[name] = value
    return action


def _invalid(message: str) -> SandboxError:
    return SandboxError(ErrorCode.INVALID_ACTION, message)


def _values(path: str, value: Any, field: Mapping[str, Any]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _invalid(f"action/{path} must be numeric: {exc}") from None
    shape = field_shape(field)
    if array.size != field_size(field):
        raise _invalid(f"action/{path} expects shape {shape}, got {list(array.shape)}")
    if not np.isfinite(array).all():
        raise _invalid(f"action/{path} contains NaN or Inf")
    return array.reshape(shape)
