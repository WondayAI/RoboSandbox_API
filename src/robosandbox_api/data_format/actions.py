"""Check, flatten and construct actions.

One slot's action maps parts to fields, for example
``{"left_arm": {"joint_state": [...]}, "left_ee": {"joint_state": [1.0]}}``.
Every part declared in ``action_spec`` is required; mutually exclusive control
fields on the same part (such as ``joint_state`` and ``ee_pose``) require
providing exactly one. Action values are float64.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from ..base_env.errors import ErrorCode, RequestRejected
from .specs import field_shape, field_size, spec_paths
from .types import Action, ActionSpec
from .vocabulary import ACTION_MODES, POSE_DIM, POSE_FIELDS, is_action_field, part_kind

# Alternative control representations for the same part; at most one may be sent.
_EXCLUSIVE_ACTION_FIELDS = frozenset({"joint_state", "ee_pose", "tcp_pose", "pose", "twist"})
_DEFAULT_FIELD_ORDER = ("joint_state", "ee_pose", "tcp_pose", "pose", "twist")


def _default_part_fields(
    fields: Mapping[str, Mapping[str, Any]],
    state_part: Mapping[str, Any] | None = None,
) -> list[tuple[str, Mapping[str, Any]]]:
    """Select the canonical field(s) for one part when multiple alternatives exist."""
    exclusive = [name for name in fields if name in _EXCLUSIVE_ACTION_FIELDS]
    if not exclusive:
        return list(fields.items())
    ordered = [name for name in _DEFAULT_FIELD_ORDER if name in exclusive]
    ordered += [name for name in exclusive if name not in ordered]
    if isinstance(state_part, Mapping):
        for name in ordered:
            reading = state_part.get(name)
            if reading is not None and np.size(reading) == field_size(fields[name]):
                return [(name, fields[name])]
        for name in ordered:
            if fields[name].get("mode", "absolute") != "absolute":
                return [(name, fields[name])]
    chosen = ordered[0]
    return [(chosen, fields[chosen])]


def _default_action_fields(
    action_spec: ActionSpec,
    state: Mapping[str, Any] | None = None,
) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    """Yield ``(part, field, spec)`` using the default representation per part."""
    for part, fields in action_spec.items():
        if not isinstance(fields, Mapping):
            continue
        state_part = state.get(part) if isinstance(state, Mapping) else None
        for name, field in _default_part_fields(fields, state_part):
            yield part, name, field


def _action_mode(field: Mapping[str, Any]) -> str:
    mode = field.get("mode", "absolute")
    if mode not in ACTION_MODES:
        raise ValueError(f"Invalid action mode: {mode!r}")
    return mode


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
        for name, field in fields.items():
            if not (is_action_field(str(part), str(name)) and isinstance(field, Mapping)):
                invalid.append(f"{part}/{name}")
            else:
                _action_mode(field)
    if invalid:
        raise ValueError(f"action_spec declares paths outside Robot Data Format v2.0: {invalid}")


def check_action(action: Any, action_spec: ActionSpec) -> dict[str, dict[str, np.ndarray]]:
    """Validate one slot's action and return its values as float64 arrays in spec order.

    Every declared part is required. Within a part, mutually exclusive control
    fields (such as ``joint_state`` and ``ee_pose``) require providing exactly
    one; providing more than one raises ``INVALID_ACTION``. Unknown parts or
    fields, wrong sizes and non-finite values raise ``INVALID_ACTION``. Bounds
    are left to the provider.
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
    for part, fields in action_spec.items():
        if not isinstance(fields, Mapping) or not fields:
            continue
        given = action.get(part) or {}
        exclusive = [name for name in fields if name in _EXCLUSIVE_ACTION_FIELDS]
        other = [name for name in fields if name not in _EXCLUSIVE_ACTION_FIELDS]
        given_exclusive = [name for name in exclusive if name in given]
        given_other = [name for name in other if name in given]

        if exclusive and not other:
            if len(given_exclusive) == 0:
                if len(exclusive) == 1:
                    raise _invalid(f"missing action/{part}/{exclusive[0]}")
                raise _invalid(
                    f"missing action/{part}: provide exactly one of {exclusive}"
                )
            if len(given_exclusive) > 1:
                raise _invalid(
                    f"conflicting action/{part} fields {given_exclusive}: "
                    "mutually exclusive, provide only one"
                )
            selected = given_exclusive
        elif other and not exclusive:
            for name in other:
                if name not in given:
                    raise _invalid(f"missing action/{part}/{name}")
            selected = other
        else:
            if given_exclusive and given_other:
                raise _invalid(
                    f"conflicting action/{part} fields {given_exclusive + given_other}: "
                    "cannot combine mutually exclusive fields with auxiliary fields"
                )
            if len(given_exclusive) > 1:
                raise _invalid(
                    f"conflicting action/{part} fields {given_exclusive}: "
                    "mutually exclusive, provide only one"
                )
            if len(given_exclusive) == 1:
                selected = given_exclusive
            else:
                for name in other:
                    if name not in given:
                        raise _invalid(
                            f"missing action/{part}: provide one of {exclusive} or all of {other}"
                        )
                selected = other

        for name in selected:
            checked.setdefault(part, {})[name] = _values(f"{part}/{name}", given[name], fields[name])
    return checked


def action_dim(action_spec: ActionSpec) -> int:
    """Number of values in one flattened action using each part's default field."""
    return sum(field_size(field) for _, _, field in _default_action_fields(action_spec))


def flatten_action(action: Mapping[str, Any], action_spec: ActionSpec) -> np.ndarray:
    """Concatenate one action into a float64 vector in spec order."""
    checked = check_action(action, action_spec)
    values = [
        value.reshape(-1)
        for fields in checked.values()
        for value in fields.values()
    ]
    return np.concatenate(values) if values else np.zeros(0)


def unflatten_action(vector: Any, action_spec: ActionSpec) -> Action:
    """Split a vector of :func:`action_dim` values into an action in spec order."""
    flat = np.asarray(vector, dtype=np.float64).reshape(-1)
    expected = action_dim(action_spec)
    if flat.size != expected:
        raise _invalid(f"flat action expects {expected} values, got {flat.size}")
    action: Action = {}
    offset = 0
    for part, name, field in _default_action_fields(action_spec):
        size = field_size(field)
        values = flat[offset:offset + size].reshape(field_shape(field))
        action.setdefault(part, {})[name] = values.copy()
        offset += size
    return action


def hold_action(
    observation: Mapping[str, Any], action_spec: ActionSpec, *, fill_missing: bool = False
) -> Action:
    """Build an action that keeps the robot where it is.

    When a part accepts multiple mutually exclusive control fields, ``joint_state``
    is preferred by default (falling back to another declared field present in
    ``observation['state']``). Absolute targets copy the reading at the same
    ``state/{part}/{field}`` path. Delta and velocity fields are zero, and a
    pose increment keeps the identity rotation. A missing reading raises
    ``ValueError``. With ``fill_missing=True`` it becomes a zero target with an
    identity rotation instead.
    """
    state = observation.get("state") or {}
    action: Action = {}
    for part, name, field in _default_action_fields(action_spec, state):
        shape, size = field_shape(field), field_size(field)
        absolute = _action_mode(field) == "absolute"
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


def _invalid(message: str) -> RequestRejected:
    return RequestRejected(ErrorCode.INVALID_ACTION, message)


def _values(path: str, value: Any, field: Mapping[str, Any]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _invalid(f"action/{path} must be numeric: {exc}") from exc
    shape = field_shape(field)
    if array.size != field_size(field):
        raise RequestRejected(
            ErrorCode.INVALID_ACTION, f"action/{path} expects shape {shape}, got {list(array.shape)}",
            details={"path": path, "expected_shape": list(shape), "actual_shape": list(array.shape)},
        )
    if not np.isfinite(array).all():
        raise _invalid(f"action/{path} contains NaN or Inf")
    return array.reshape(shape)
