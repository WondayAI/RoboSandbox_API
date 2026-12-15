"""Translate partial model commands into a full action for one environment slot."""

from collections.abc import Mapping
from typing import Any

import numpy as np


def _vector(key: str, value: Any, dim: int) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Key {key!r} expects numeric floats: {exc}") from exc
    if array.size != dim:
        raise ValueError(f"Key {key!r} expects {dim} floats, got {array.size}.")
    if not np.isfinite(array).all():
        raise ValueError(f"Key {key!r} contains non-finite values.")
    return array.copy()


def make_action(obs, schema, *, action=None, delta=None) -> dict[str, np.ndarray]:
    """Hold unspecified positions, stop the mobile base and apply absolute targets then deltas."""
    keys = schema.get("keys", {})
    if not keys:
        raise ValueError("No controllable keys in the task's action schema.")
    for name, values in (("action", action), ("delta", delta)):
        if values is None:
            continue
        if not isinstance(values, Mapping):
            raise TypeError(f"{name} must be a dictionary.")
        for key in values:
            if key not in keys:
                raise ValueError(f"Unknown {name} key {key!r}. Valid keys are {sorted(keys)}.")

    state = obs.get("state", {})
    groups = (obs.get("metadata") or {}).get("robot_spec", {}).get("joint_groups", {})
    targets = {}
    for key, dim in keys.items():
        field = schema.get("fields", {}).get(key, {})
        if action is not None and key in action:
            current = action[key]
        elif key == "base_twist_b":
            current = np.zeros(dim, dtype=np.float32)
        elif key in state:
            current = state[key]
        elif key.endswith("_hand_joints") and "joint_pos" in state:
            indices = groups.get(key.removesuffix("_hand_joints"), [])
            current = np.asarray(state["joint_pos"])[list(indices)]
        else:
            raise ValueError(f"No reading for {key!r}. Supply an absolute target for this key.")
        vector = _vector(key, current, dim)
        if delta is not None and key in delta:
            vector += _vector(key, delta[key], dim)
        if dim == 7 and (
            key.endswith("ee_pose")
            or field.get("representation")
            in (
                "xyz_wxyz",
                "xyz_xyzw",
                "pos_quat_wxyz",
            )
        ):
            norm = float(np.linalg.norm(vector[3:]))
            if norm < 1e-6:
                raise ValueError(f"Invalid quaternion in {key!r}.")
            vector[3:] /= norm
        targets[key] = vector
    return targets
