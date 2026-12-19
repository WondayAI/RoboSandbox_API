"""The one public data contract shared by local links and server-side dispatch.

A link receives Robot Data Format v2.0 frames reduced to what a deployed robot
could report at decision time:

- ``state/{part}/{field}`` only when the slot's ``state_spec`` declares it with a
  standard part and field name, it is not ``privileged`` and its ``source`` is
  not ``ground_truth``. On a mobile robot, a reading measured from the scene
  would reveal the base pose and is withheld. That includes the ``env`` frame
  and a ``reference_link`` or robot ``base_link`` of ``env``. A pose without a
  ``frame`` is in its default frame, such as ``base``.
- ``vision/{cam}`` color, timestamps and tactile fields, plus depth and
  calibration when the examiner grants those sensors. The links of a mobile
  robot receive ``intrinsics`` without ``extrinsics``, because the pose of a
  scene camera relative to the moving base would reveal the base's motion.
- ``time/``, ``instruction`` and ``data_format_version``.

``privileged_info/``, ``extensions/``, rewards, scores and success flags never
reach a link.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..base_env.session import session_action_spec, session_task_specs
from ..base_env.types import clone_data
from ..data_format import (
    CALIBRATION_FIELDS,
    CAMERA_FIELDS,
    DEPTH_FIELDS,
    ROBOT_FRAMES,
    TIME_FIELDS,
    default_frame,
    is_action_field,
    is_state_field,
    iter_fields,
)

OPERATIONS = frozenset({"observe", "step", "step_chunk", "cancel_chunk"})

_FRAME_KEYS = frozenset({"data_format_version", "instruction"})
_CAMERA_FIELDS = CAMERA_FIELDS - DEPTH_FIELDS - CALIBRATION_FIELDS
_TASK_KEYS = frozenset(
    {"data_format_version", "task_id", "task_name", "instruction", "max_steps", "action_type"}
)
_TIMING_KEYS = frozenset({"frequency_hz", "physics_dt_s", "decimation"})
_ROBOT_KEYS = frozenset({"name", "embodiment", "is_mobile", "base_link"})
_PART_KEYS = frozenset({"kind", "joint_names", "base_link", "ee_link", "tcp_link"})
_FIELD_KEYS = (
    "shape", "dtype", "unit", "frame", "reference_link", "source", "names", "bounds",
    "description", "mode",
)
_CAMERA_KEYS = frozenset(
    {"sensor_type", "shape", "mount_link", "reference_link", "reference_color"}
)
_DISTORTION_KEYS = frozenset({"distortion_model", "distortion_coefficients"})
_RESULT_KEYS = frozenset({
    "task_names", "instructions", "env_ids", "step_counts", "dones", "executed_steps",
    "cancelled", "ok", "timestamp_ns",
})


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
        metadata = spec.get("metadata") or {}
        robot = metadata.get("robot_spec") or {}
        if "is_mobile" in robot:
            return bool(robot["is_mobile"])
        # Without a declaration, a chassis in the specs or a reading marks the slot as
        # mobile for good.
        parts = (metadata.get("state_spec"), metadata.get("action_spec"), (obs or {}).get("state"))
        if any(isinstance(declared, Mapping) and "base" in declared for declared in parts):
            self.mobile_slots.add(slot)
        return slot in self.mobile_slots

    def observation(self, slot, obs, sensors):
        spec = self.spec(slot)
        if spec is None:
            return {}
        return _observation(obs, sensors, spec, self.mobile(slot, spec, obs))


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

    result = _leaves(data, _RESULT_KEYS)
    if "observations" in data:
        result["observations"] = [project(i, obs) for i, obs in enumerate(data["observations"])]
    if "intermediate_observations" in data:
        result["intermediate_observations"] = [
            [project(i, obs) for i, obs in enumerate(batch)]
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
    """The snapshot a link starts from, with each slot's public ``TaskSpec``."""
    policy = policy or ObservationPolicy(config)
    result = public_result(snapshot, sensors, policy)
    observations = result["observations"]
    specs = [
        _public_spec(spec, observations[slot] if slot < len(observations) else {}, sensors,
                     policy.mobile(slot, spec))
        for slot, spec in enumerate(session_task_specs(config))
    ]
    result["task_specs"] = specs
    result["action_type"] = config.get("action_type")
    result["action_spec"] = session_action_spec(specs)
    result.setdefault("task_names", list(config.get("task_names", [])))
    result.setdefault("instructions", [obs.get("instruction", "") for obs in observations])
    return result


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def _observation(obs, sensors, spec, mobile):
    state_spec = (spec.get("metadata") or {}).get("state_spec") or {}
    base_link = _base_link(spec)
    result = _leaves(obs, _FRAME_KEYS)
    result["time"] = _leaves(obs.get("time"), TIME_FIELDS)
    result["state"] = {}
    for part, values in (obs.get("state") or {}).items():
        if not isinstance(values, Mapping):
            continue
        declared = state_spec.get(part) or {}
        visible = {
            name: value
            for name, value in _leaves(values, set(values)).items()
            if _state_visible(part, name, declared.get(name), mobile, base_link)
        }
        if visible:
            result["state"][part] = visible
    camera_fields = _camera_fields(sensors, mobile)
    result["vision"] = {
        name: _leaves(frame, camera_fields) for name, frame in (obs.get("vision") or {}).items()
    }
    return result


def _state_visible(part: str, name: str, field: Any, mobile: bool, base_link: Any) -> bool:
    if not is_state_field(part, name) or not isinstance(field, Mapping):
        return False
    if field.get("privileged") is True or field.get("source") == "ground_truth":
        return False
    if not mobile:
        return True
    frame = field.get("frame")
    if _unset(frame):
        frame = default_frame(part, name)
    if frame is not None and not (isinstance(frame, str) and frame in ROBOT_FRAMES):
        return False
    # A ``base`` value is measured from the robot's base link unless it names its own.
    # A value measured from the scene, or from a link that is not a name, is withheld.
    anchor = field.get("reference_link")
    if _unset(anchor):
        anchor = base_link if frame == "base" else None
    return anchor is None or (isinstance(anchor, str) and anchor != "env")


def _unset(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value)


def _base_link(spec: Mapping[str, Any]) -> Any:
    robot = (spec.get("metadata") or {}).get("robot_spec")
    return robot.get("base_link") if isinstance(robot, Mapping) else None


def _camera_fields(sensors: Mapping[str, bool], mobile: bool) -> frozenset[str]:
    fields = set(_CAMERA_FIELDS)
    if sensors["depth"]:
        fields |= DEPTH_FIELDS
    if sensors["calibration"]:
        fields |= CALIBRATION_FIELDS if not mobile else {"intrinsics"}
    return frozenset(fields)


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


def _public_spec(spec, observation, sensors, mobile):
    """Describe this slot's task with the same reductions as its frames."""
    result = _leaves(spec, _TASK_KEYS)
    if isinstance(spec.get("action_types"), (list, tuple)):
        result["action_types"] = [mode for mode in spec["action_types"] if isinstance(mode, str)]
    metadata = spec.get("metadata") or {}
    public = _leaves(metadata, _TIMING_KEYS)

    robot = metadata.get("robot_spec")
    if isinstance(robot, Mapping):
        public["robot_spec"] = _leaves(robot, _ROBOT_KEYS)
        if isinstance(robot.get("parts"), Mapping):
            public["robot_spec"]["parts"] = {
                str(name): _leaves(part, _PART_KEYS)
                for name, part in robot["parts"].items()
                if isinstance(part, Mapping)
            }

    public["state_spec"] = {}
    base_link = _base_link(spec)
    for part, name, field in iter_fields(metadata.get("state_spec")):
        if _state_visible(part, name, field, mobile, base_link):
            public["state_spec"].setdefault(part, {})[name] = _public_field(field)
    public["action_spec"] = _public_action_spec(metadata.get("action_spec"))

    cameras = metadata.get("camera_spec") or {}
    camera_keys = _CAMERA_KEYS | _DISTORTION_KEYS if sensors["calibration"] else _CAMERA_KEYS
    public["camera_spec"] = {
        name: _leaves(cameras[name], camera_keys)
        for name in observation.get("vision") or {}
        if isinstance(cameras.get(name), Mapping)
    }
    result["metadata"] = public
    return result


def _public_action_spec(spec) -> dict[str, dict[str, Any]]:
    public: dict[str, dict[str, Any]] = {}
    for part, name, field in iter_fields(spec):
        if is_action_field(part, name):
            public.setdefault(part, {})[name] = _public_field(field)
    return public


def _public_field(field: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: clone_data(field[key]) for key in _FIELD_KEYS if key in field and _is_leaf(field[key])
    }


# ---------------------------------------------------------------------------
# Plain values
# ---------------------------------------------------------------------------


def _leaves(data, keys) -> dict[str, Any]:
    """The entries of ``data`` named in ``keys`` that hold plain values."""
    if not isinstance(data, Mapping):
        return {}
    return {key: value for key, value in data.items() if key in keys and _is_leaf(value)}


def _is_leaf(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return all(_is_leaf(item) for item in value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value.dtype.kind in "biufc"
    return value is None or isinstance(value, (bool, int, float, str, bytes))
