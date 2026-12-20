"""Translate partial model commands into a full action for one environment slot."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from robosandbox_api import hold_action, iter_fields, part_kind
from robosandbox_api.data_format.actions import _EXCLUSIVE_ACTION_FIELDS, _default_part_fields

_POSES = frozenset({"ee_pose", "tcp_pose", "pose"})


def _vector(path: str, value: Any, size: int) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path} expects numeric floats: {exc}") from exc
    if array.size != size:
        raise ValueError(f"{path} expects {size} floats, got {array.size}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{path} contains non-finite values.")
    return array.copy()


def _given(name: str, values: Any, action_spec: Mapping[str, Any]) -> dict[tuple[str, str], Any]:
    if values is None:
        return {}
    if not isinstance(values, Mapping) or not all(isinstance(v, Mapping) for v in values.values()):
        raise TypeError(f'{name} must map parts to fields, e.g. {{"left_arm": {{"joint_state": [...]}}}}.')
    given = {(str(part), str(field)): value for part, fields in values.items() for field, value in fields.items()}
    unknown = [f"{part}/{field}" for part, field in given if field not in (action_spec.get(part) or {})]
    if unknown:
        valid = [f"{part}/{field}" for part, field, _ in iter_fields(action_spec)]
        raise ValueError(f"Unknown {name} paths {unknown}. Valid paths are {valid}.")
    return given


def _selected_fields(
    part: str,
    fields: Mapping[str, Any],
    chosen: set[str],
    state_part: Mapping[str, Any] | None,
    preferred_exclusive: str | None = None,
) -> list[tuple[str, Mapping[str, Any]]]:
    if not chosen:
        if preferred_exclusive and preferred_exclusive in fields:
            return [(preferred_exclusive, fields[preferred_exclusive])]
        return _default_part_fields(fields, state_part)
    exclusive = [name for name in fields if name in _EXCLUSIVE_ACTION_FIELDS]
    given_exclusive = [name for name in exclusive if name in chosen]
    other = [name for name in fields if name not in _EXCLUSIVE_ACTION_FIELDS]
    given_other = [name for name in other if name in chosen]
    if len(given_exclusive) > 1 or (given_exclusive and given_other):
        raise ValueError(
            f"Conflicting action fields for {part}: {sorted(chosen)} are mutually exclusive."
        )
    if given_exclusive:
        name = given_exclusive[0]
        return [(name, fields[name])]
    return [(name, fields[name]) for name in other]


def make_action(obs, action_spec, *, action=None, delta=None) -> dict[str, dict[str, np.ndarray]]:
    """Fill each part of ``action_spec`` (defaulting to hold), then add deltas.

    An absolute field without a target holds its ``state`` reading. When a part
    declares mutually exclusive control fields, the caller's chosen field is
    used; an unspecified sibling part of the same kind (e.g. the other arm)
    matches that field when available, otherwise defaults to ``hold_action``.
    Delta and velocity fields default to no motion, and a pose increment to the
    identity rotation.
    """
    if not action_spec:
        raise ValueError("The task declares no action fields.")
    targets = _given("action", action, action_spec)
    deltas = _given("delta", delta, action_spec)
    state = obs.get("state") or {}
    # If one arm is commanded with ee_pose, hold an unspecified sibling arm in ee_pose too.
    kind_choice: dict[str, str] = {}
    for p, name in (*targets, *deltas):
        kind = part_kind(p)
        if kind and name in _EXCLUSIVE_ACTION_FIELDS:
            kind_choice.setdefault(kind, name)
    result: dict[str, dict[str, np.ndarray]] = {}
    for part, fields in action_spec.items():
        if not isinstance(fields, Mapping):
            continue
        chosen = {name for p, name in (*targets, *deltas) if p == part}
        state_part = state.get(part) if isinstance(state, Mapping) else None
        preferred = kind_choice.get(part_kind(part) or "")
        for name, field in _selected_fields(part, fields, chosen, state_part, preferred):
            path = f"{part}/{name}"
            shape = [int(d) for d in field.get("shape") or [1]]
            size = int(np.prod(shape))
            absolute = field.get("mode", "absolute") == "absolute"
            if (part, name) in targets:
                current = targets[(part, name)]
            elif not absolute:
                # Zero motion: a pose increment keeps the identity rotation.
                current = hold_action({}, {part: {name: field}}, fill_missing=True)[part][name]
            elif (state.get(part) or {}).get(name) is not None:
                current = state[part][name]
            else:
                raise ValueError(f"No reading for {path}. Supply an absolute target for it.")
            vector = _vector(path, current, size)
            if (part, name) in deltas:
                vector += _vector(path, deltas[(part, name)], size)
            if absolute and name in _POSES and size == 7:
                norm = float(np.linalg.norm(vector[3:]))
                if norm < 1e-6:
                    raise ValueError(f"Invalid quaternion in {path}.")
                vector[3:] /= norm
            result.setdefault(part, {})[name] = vector.reshape(shape)
    return result
