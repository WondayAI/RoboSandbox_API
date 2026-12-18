"""The one public data contract shared by local links and server-side dispatch.

A link receives Robot Data Format v2.0 frames reduced to what a deployed robot
could report at decision time:

- ``state/{part}/{field}`` only when the slot's ``state_spec`` declares it with a
  standard part and field name, it is not ``privileged`` and its ``source`` is
  not ``ground_truth``. On a mobile robot, poses in a frame fixed to the scene
  (``env`` or ``world``) would reveal the base pose and are withheld.
- ``vision/{cam}`` color, timestamps and tactile fields, plus depth and
  calibration when the examiner grants those sensors.
- ``time/``, ``instruction`` and ``data_format_version``.

``privileged_info/``, ``extensions/``, rewards, scores and success flags never
reach a link.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..base_env.data_format import TIME_FIELDS, is_action_field, is_state_field, iter_fields
from ..base_env.types import clone_data

OPERATIONS = frozenset({"observe", "step", "step_chunk", "cancel_chunk"})
_CAMERA = frozenset({"color", "timestamp_ns", "displacement_px", "indentation"})
_DEPTH = frozenset({"depth", "approximate_depth"})
_CALIBRATION = frozenset({"intrinsics", "extrinsics"})
# Frames that move with the robot, or odometry anchored at its first pose.
_ROBOT_FRAMES = frozenset({"base", "heading", "ee", "tcp", "camera", "odom"})
_FIELD_ATTRS = ("shape", "dtype", "unit", "frame", "source", "names", "bounds", "description", "mode")
_PART_ATTRS = ("kind", "joint_names", "base_link", "ee_link", "tcp_link")
_MOBILE_PARTS = frozenset({"base", "locomotion"})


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


def _public_field(field: Mapping[str, Any]) -> dict[str, Any]:
    return {k: clone_data(field[k]) for k in _FIELD_ATTRS if k in field and _leaf(field[k])}


def _robot_frame(frame: Any) -> bool:
    return isinstance(frame, str) and frame in _ROBOT_FRAMES


def _state_visible(part: str, name: str, field: Any, mobile: bool) -> bool:
    if not is_state_field(part, name) or not isinstance(field, Mapping):
        return False
    if field.get("privileged") is True or field.get("source") == "ground_truth":
        return False
    frame = field.get("frame")
    return not (mobile and frame is not None and not _robot_frame(frame))


def _extrinsics_visible(camera: Mapping[str, Any], mobile: bool) -> bool:
    return not mobile or _robot_frame(camera.get("extrinsics_frame", "env"))


class ObservationPolicy:
    """Apply each slot's declarations to every frame of one link."""

    def __init__(self, config):
        self.specs = config.get("task_specs") or ()
        self.default_spec = config.get("task_spec") or {}
        self.mobile_slots: set[int] = set()

    def spec(self, slot):
        if self.specs:
            # Never apply another slot's declarations.
            return self.specs[slot] if 0 <= slot < len(self.specs) else None
        return self.default_spec

    def mobile(self, slot, spec, obs=None):
        robot = ((spec.get("metadata") or {}).get("robot_spec")) or {}
        if "is_mobile" in robot:
            return bool(robot["is_mobile"])
        # Without a declaration, a chassis reading marks the slot as mobile for good.
        state_spec = (spec.get("metadata") or {}).get("state_spec") or {}
        for state in (state_spec, (obs or {}).get("state")):
            if isinstance(state, Mapping) and not _MOBILE_PARTS.isdisjoint(state):
                self.mobile_slots.add(slot)
        return slot in self.mobile_slots

    def observation(self, slot, obs, sensors):
        spec = self.spec(slot)
        if spec is None:
            return {}
        return _observation(obs, sensors, spec, self.mobile(slot, spec, obs))


def _observation(obs, sensors, spec, mobile):
    metadata = spec.get("metadata") or {}
    state_spec = metadata.get("state_spec") or {}
    cameras = metadata.get("camera_spec") or {}
    result = _fields(obs, {"data_format_version", "instruction"})
    result["time"] = _fields(obs.get("time"), TIME_FIELDS)
    state = {}
    for part, values in (obs.get("state") or {}).items():
        if not isinstance(values, Mapping):
            continue
        declared = state_spec.get(part) or {}
        visible = {
            name: value
            for name, value in _fields(values, set(values)).items()
            if _state_visible(part, name, declared.get(name), mobile)
        }
        if visible:
            state[part] = visible
    result["state"] = state

    camera_fields = set(_CAMERA)
    if sensors["depth"]:
        camera_fields |= _DEPTH
    vision = {}
    for name, frame in (obs.get("vision") or {}).items():
        allowed = set(camera_fields)
        if sensors["calibration"]:
            allowed.add("intrinsics")
            if _extrinsics_visible(cameras.get(name) or {}, mobile):
                allowed.add("extrinsics")
        vision[name] = _fields(frame, allowed)
    result["vision"] = vision
    return result


def _public_action_spec(spec) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for part, name, field in iter_fields(spec):
        if is_action_field(part, name):
            result.setdefault(part, {})[name] = _public_field(field)
    return result


def _public_spec(spec, observation, sensors, mobile):
    """Describe this slot's task with the same reductions as its frames."""
    result = _fields(
        spec,
        {"data_format_version", "task_id", "task_name", "instruction", "max_steps", "action_type"},
    )
    if isinstance(spec.get("action_types"), (list, tuple)):
        result["action_types"] = [t for t in spec["action_types"] if isinstance(t, str)]
    metadata = spec.get("metadata") or {}
    public = _fields(metadata, {"frequency_hz", "physics_dt_s", "decimation"})

    robot = metadata.get("robot_spec")
    if isinstance(robot, Mapping):
        public_robot = _fields(robot, {"name", "embodiment", "is_mobile", "base_link"})
        parts = robot.get("parts")
        if isinstance(parts, Mapping):
            public_robot["parts"] = {
                str(name): _fields(part, _PART_ATTRS)
                for name, part in parts.items()
                if isinstance(part, Mapping)
            }
        public["robot_spec"] = public_robot

    public["state_spec"] = {}
    for part, name, field in iter_fields(metadata.get("state_spec")):
        if _state_visible(part, name, field, mobile):
            public["state_spec"].setdefault(part, {})[name] = _public_field(field)
    public["action_spec"] = _public_action_spec(metadata.get("action_spec"))

    cameras = metadata.get("camera_spec") or {}
    visible = observation.get("vision") or {}
    camera_attrs = {"sensor_type", "shape", "mount_link"}
    if sensors["calibration"]:
        camera_attrs |= {"distortion_model", "distortion_coefficients"}
    public["camera_spec"] = {}
    for name in visible:
        camera = cameras.get(name)
        if isinstance(camera, Mapping):
            entry = _fields(camera, camera_attrs)
            if "extrinsics" in visible[name] and "extrinsics_frame" in camera:
                entry["extrinsics_frame"] = camera["extrinsics_frame"]
            public["camera_spec"][name] = entry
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
        slot = env_ids[i] if env_ids is not None else i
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
    policy = policy or ObservationPolicy(config)
    result = public_result(snapshot, sensors, policy)
    observations = result["observations"]
    specs = []
    for slot, spec in enumerate(config.get("task_specs", [])):
        observation = observations[slot] if slot < len(observations) else {}
        specs.append(_public_spec(spec, observation, sensors, policy.mobile(slot, spec)))
    result["task_specs"] = specs
    result["action_type"] = config.get("action_type")
    action_spec = (
        specs[0]["metadata"]["action_spec"] if specs else _public_action_spec(config.get("action_spec"))
    )
    result["action_spec"] = action_spec or None
    result.setdefault("task_names", list(config.get("task_names", [])))
    result.setdefault("instructions", [o.get("instruction", "") for o in result["observations"]])
    return result
