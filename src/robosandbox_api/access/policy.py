"""The one public data contract shared by local links and server-side dispatch."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..base_env.types import clone_data

OPERATIONS = frozenset({"observe", "step", "step_chunk", "cancel_chunk"})
_CAMERA = {"color", "timestamp_ns", "width", "height"}
_CALIBRATION = {
    "intrinsics",
    "intrinsic_matrix",
    "intrinsic",
    "extrinsics",
    "extrinsic",
    "extrinsic_matrix",
    "extrinsic_base_matrix",
    "distortion",
    "distortion_coefficients",
}
# These readings represent on-board sensors and estimators. The simulator's
# base_pose_env and wheel_slip_ratio both depend on ground truth.
_MOBILE_STATE = {
    "base_twist_b",
    "base_velocity",
    "base_lin_vel_b",
    "base_ang_vel_b",
    "odom_pose",
    "odom_fused_pose",
    "wheel_pos",
    "wheel_vel",
}
_MOBILE_INDICATORS = _MOBILE_STATE | {"base_pose_env", "wheel_slip_ratio"}
_STATE = _MOBILE_STATE | {
    "joint_pos",
    "joint_vel",
    "left_ee_aperture",
    "right_ee_aperture",
    "left_ee_hand_joints",
    "right_ee_hand_joints",
    "left_base_ee_pose",
    "right_base_ee_pose",
    "left_hand_joints",
    "right_hand_joints",
    "q",
    "qpos",
    "qvel",
    "joint_positions",
    "joint_velocities",
    "joint_state",
    "ee_pose",
    "gripper",
    "proprioception",
    "base_pose",
    "arm_joint_state",
    "ee_joint_state",
    "left_arm_joint_state",
    "right_arm_joint_state",
    "left_ee_joint_state",
    "right_ee_joint_state",
    "left_ee_pose",
    "right_ee_pose",
    "head_joint_state",
    "waist_joint_state",
    "torso_joint_state",
}
# On a moving base these transforms can reveal the simulator's absolute
# base pose when combined with forward kinematics or camera calibration.
_MOBILE_TRANSFORMS = {
    "ee_pose",
    "left_ee_pose",
    "right_ee_pose",
    "extrinsic",
    "extrinsics",
    "extrinsic_matrix",
}


def _leaf(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return all(_leaf(item) for item in value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value.dtype.kind in "biufc"
    return value is None or isinstance(value, (bool, int, float, str, bytes))


def _fields(data, names):
    if not isinstance(data, Mapping):
        return {}
    return {k: v for k, v in data.items() if k in names and _leaf(v)}


def _schema(schema):
    result = _fields(schema, {"action_type", "total_dim", "accepts_flat_vector"})
    if isinstance(schema, Mapping):
        result["keys"] = {k: v for k, v in schema.get("keys", {}).items() if type(v) is int}
        result["fields"] = {
            k: _fields(v, {"dim", "dtype", "semantic", "unit", "frame", "representation", "bounds"})
            for k, v in schema.get("fields", {}).items()
            if k in result["keys"]
        }
    return result


def _observation_fields(declared, visible):
    """Only describe values present in this slot's already filtered observation."""
    if not isinstance(declared, Mapping):
        return {}
    fields = {}
    for key, value in visible.items():
        field = declared.get(key)
        if value is None or not isinstance(field, Mapping):
            continue
        public = {
            k: field[k]
            for k in ("dtype", "semantic", "unit", "frame", "representation")
            if isinstance(field.get(k), str)
        }
        shape = field.get("shape")
        if isinstance(shape, (list, tuple)) and all(type(n) is int and n >= 0 for n in shape):
            public["shape"] = list(shape)
        bounds = field.get("bounds")
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(
            type(n) in (int, float) for n in bounds
        ):
            public["bounds"] = list(bounds)
        if public:
            fields[key] = public
    return fields


def _spec(spec, observation):
    result = _fields(
        spec,
        {
            "task_id",
            "task_name",
            "instruction",
            "max_steps",
            "embodiment",
            "robot",
            "is_mobile",
            "control_hz",
            "cameras",
        },
    )
    if "action_schema" in spec:
        result["action_schema"] = _schema(spec["action_schema"])
        result["action_keys"] = result["action_schema"].get("keys", {})
    schema = spec.get("observation_schema")
    if isinstance(schema, Mapping):
        public = {}
        if "state" in schema:
            public["state"] = _observation_fields(schema["state"], observation.get("state", {}))
        vision = schema.get("vision")
        if isinstance(vision, Mapping):
            public["vision"] = {
                name: fields
                for name, camera in observation.get("vision", {}).items()
                if (fields := _observation_fields(vision.get(name), camera))
            }
        result["observation_schema"] = public
    return result


def _visible(key, field, mobile):
    if not isinstance(field, Mapping):
        return False
    if "privileged" in field:
        # Only a trusted provider can identify a real-world estimate.
        # This flag can never admit a key outside the allowlist.
        return field["privileged"] is False
    if key == "base_pose" or (mobile and key in _MOBILE_TRANSFORMS):
        return field.get("frame") in ("base", "base_link", "robot_base", "body", "odom")
    return True


def _readings(data, names, declared, mobile):
    return {
        key: value
        for key, value in _fields(data, names).items()
        if _visible(key, declared.get(key, {}), mobile)
    }


class ObservationPolicy:
    """Use each slot's sensor declarations across all frames of one link."""

    def __init__(self, config):
        self.specs = config.get("task_specs") or ()
        self.default_spec = config.get("task_spec") or {}
        self.mobile = config.get("is_mobile")
        self.mobile_slots: set[int] = set()

    def observation(self, slot, obs, sensors):
        if self.specs and not 0 <= slot < len(self.specs):
            # Never apply another slot's visibility declarations.
            return {}
        spec = self.specs[slot] if self.specs else self.default_spec
        schema = spec.get("observation_schema") or {}
        mobile = spec.get("is_mobile", self.mobile)
        if mobile is None:
            # Some backends omit is_mobile and send sparse terminal frames.
            # Once a slot reports a chassis, keep protecting its world poses.
            for state in (schema.get("state"), obs.get("state")):
                if isinstance(state, Mapping) and not _MOBILE_INDICATORS.isdisjoint(state):
                    self.mobile_slots.add(slot)
                    break
            mobile = slot in self.mobile_slots
        return _observation(obs, sensors, schema, mobile)


def _observation(obs, sensors, schema, mobile):
    result = _fields(
        obs, {"data_format_version", "env_idx", "task_name", "step", "timestamp_ns", "instruction"}
    )
    result["state"] = _readings(obs.get("state"), _STATE, schema.get("state", {}), mobile)
    camera_fields = _CAMERA | (_CALIBRATION if sensors["calibration"] else set())
    if sensors["depth"]:
        camera_fields = camera_fields | {"depth"}

    def cameras(frames):
        vision = schema.get("vision", {})
        return {
            name: _readings(data, camera_fields, vision.get(name, {}), mobile)
            for name, data in frames.items()
        }

    result["vision"] = cameras(obs.get("vision", {}))
    metadata = obs.get("metadata") or {}
    public = {}
    if type(metadata.get("frequency_hz")) in (int, float):
        public["frequency_hz"] = metadata["frequency_hz"]
    for name in ("robot_spec", "action_spec"):
        section = metadata.get(name)
        if isinstance(section, Mapping):
            names = section.get("joint_names")
            if isinstance(names, (list, tuple)) and all(isinstance(k, str) for k in names):
                public[name] = {"joint_names": names}
    camera_spec = metadata.get("camera_spec")
    if isinstance(camera_spec, Mapping):
        public["camera_spec"] = cameras(camera_spec)
    if public:
        result["metadata"] = public
    return result


def public_result(
    data: Mapping[str, Any], sensors: dict[str, bool], policy: ObservationPolicy | None = None
) -> dict[str, Any]:
    """Allowlist every level, including chunk frames and terminal snapshots."""
    policy = policy or ObservationPolicy({})
    env_ids = data.get("env_ids")

    def project(i, obs):
        # Subset observations can arrive in a different order from task_specs.
        slot = env_ids[i] if env_ids is not None else obs.get("env_idx", i)
        return policy.observation(slot, obs, sensors)

    result = _fields(
        data,
        {
            "task_names",
            "instructions",
            "env_ids",
            "step_counts",
            "dones",
            "executed_steps",
            "cancelled",
            "ok",
            "timestamp_ns",
        },
    )
    if "observations" in data:
        result["observations"] = [project(i, o) for i, o in enumerate(data["observations"])]
    if "intermediate_observations" in data:
        result["intermediate_observations"] = [
            [project(i, o) for i, o in enumerate(batch)]
            for batch in data["intermediate_observations"]
        ]
    if "infos" in data:
        result["infos"] = [
            {"final_observation": project(i, info["final_observation"])}
            if isinstance(info, Mapping) and isinstance(info.get("final_observation"), Mapping)
            else {}
            for i, info in enumerate(data["infos"])
        ]
    return clone_data(result)


def initial_data(snapshot, config, sensors, policy=None):
    result = public_result(snapshot, sensors, policy or ObservationPolicy(config))
    result["action_type"] = config.get("action_type")
    result["action_schema"] = (
        _schema(config["action_schema"]) if config.get("action_schema") else None
    )
    observations = result["observations"]
    result["task_specs"] = [
        _spec(spec, observations[i] if i < len(observations) else {})
        for i, spec in enumerate(config.get("task_specs", []))
    ]
    result.setdefault("task_names", list(config.get("task_names", [])))
    result.setdefault("instructions", [o.get("instruction", "") for o in result["observations"]])
    return result
