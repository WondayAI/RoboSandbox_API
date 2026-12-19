"""Read the WonderSim dialect of Robot Data Format v2.0.

WonderSim runs as a low-level handler behind ``RpcEnvServer``, which converts
its task descriptions and frames with these functions so that clients, session
links and generated documents all read the format:

- ``metadata.action_spec`` may nest the per-part fields under ``parts`` beside
  controller settings, and it declares the fields of every ``action_type``.
  The task's ``action_schema["keys"]`` lists the fields of the requested
  ``action_type`` in flat-vector order, and only those fields are kept.
- Units ``m+wxyz`` and ``normalized_0_1`` become ``m`` and ``normalized``, and
  a ``[7]`` pose gains the component names ``x, y, z, qw, qx, qy, qz``. Sources
  ``simulation``, ``simulation_estimated`` and ``simulation_gt`` become
  ``measured``, ``estimated`` and ``ground_truth``.
- The task's top-level ``is_mobile`` becomes ``robot_spec.is_mobile`` unless
  ``robot_spec`` declares it.
- The task's ``metadata.control_mapping`` is removed, because
  ``get_robot_description()`` derives the mapping from the converted specs.
- Each frame repeats the task's ``metadata`` with the same names. Its
  ``action_spec`` and ``control_mapping`` cover every control mode, so they are
  removed, and ``task_specs`` describes the session's actions.
- Each frame's ``metadata`` also says how its camera ``extrinsics`` were
  measured. They are kept, with OpenCV axes, only when they are measured from
  the camera's ``reference_link`` or else from ``robot_spec.base_link``.

Data already in the format passes through unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .specs import field_size
from .vocabulary import POSE_DIM, POSE_NAMES

_UNITS = {"m+wxyz": "m", "normalized_0_1": "normalized"}
_SOURCES = {
    "simulation": "measured",
    "simulation_estimated": "estimated",
    "simulation_gt": "ground_truth",
}
# The keys of a format field. WonderSim's ``action_schema`` fields add their own.
_FIELD_KEYS = (
    "shape", "dtype", "unit", "frame", "reference_link", "source", "names", "bounds",
    "description", "privileged", "mode",
)
# A frame's copies of the session's action fields and control mapping.
_SESSION_KEYS = frozenset({"action_spec", "control_mapping"})
# Right-multiplying a camera pose by this flips its y and z axes: OpenGL to OpenCV.
_CV_FROM_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def normalize_task_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a ``TaskSpec`` whose ``metadata`` specs follow the format.

    A slot without ``metadata`` takes its action fields from its ``action_schema``.
    """
    result = dict(spec)
    given = spec.get("metadata")
    metadata = (
        {key: value for key, value in given.items() if key != "control_mapping"}
        if isinstance(given, Mapping)
        else {}
    )
    if isinstance(metadata.get("state_spec"), Mapping):
        metadata["state_spec"] = _vocabulary(metadata["state_spec"])
    if isinstance(spec.get("is_mobile"), (bool, np.bool_)):
        robot = metadata.get("robot_spec")
        robot = robot if isinstance(robot, Mapping) else {}
        metadata["robot_spec"] = {"is_mobile": bool(spec["is_mobile"]), **robot}
    action_spec = _action_spec(metadata.get("action_spec"), spec.get("action_schema"))
    if action_spec is not None:
        metadata["action_spec"] = action_spec
    if metadata or isinstance(given, Mapping):
        result["metadata"] = metadata
    return result


def normalize_frames(result: dict[str, Any]) -> dict[str, Any]:
    """Put the frames of a reset, step or observe result into the format.

    Converted frames are copies. ``result`` itself is updated and returned.
    """
    if isinstance(result.get("observations"), (list, tuple)):
        result["observations"] = [_frame(obs) for obs in result["observations"]]
    if isinstance(result.get("intermediate_observations"), (list, tuple)):
        result["intermediate_observations"] = [
            [_frame(obs) for obs in batch] if isinstance(batch, (list, tuple)) else batch
            for batch in result["intermediate_observations"]
        ]
    if isinstance(result.get("infos"), (list, tuple)):
        result["infos"] = [
            {**info, "final_observation": _frame(info["final_observation"])}
            if isinstance(info, Mapping) and isinstance(info.get("final_observation"), Mapping)
            else info
            for info in result["infos"]
        ]
    return result


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


def _action_spec(spec: Any, schema: Any) -> dict[str, Any] | None:
    keys = schema.get("keys") if isinstance(schema, Mapping) else None
    if not isinstance(spec, Mapping) and not isinstance(keys, Mapping):
        return None
    declared = spec if isinstance(spec, Mapping) else {}
    if "parts" in declared or "control_mode" in declared:
        declared = declared.get("parts") or {}
    if not isinstance(keys, Mapping):
        return _vocabulary(declared)
    schema_fields = schema.get("fields") or {}
    result: dict[str, dict[str, Any]] = {}
    for path, size in keys.items():
        part, _, name = str(path).partition("/")
        fields = declared.get(part)
        given = fields.get(name) if isinstance(fields, Mapping) else None
        result.setdefault(part, {})[name] = _action_field(
            name, int(size), schema_fields.get(path) or {}, given
        )
    return result


def _action_field(
    name: str, size: int, schema_field: Mapping[str, Any], given: Any
) -> dict[str, Any]:
    """The declared field when its size matches the schema, else one built from the schema."""
    if isinstance(given, Mapping) and field_size(given) == size:
        field = {key: given[key] for key in _FIELD_KEYS if key in given}
    else:
        field = {"shape": [size]}
    for key in ("unit", "frame", "bounds"):
        if key not in field and key in schema_field:
            field[key] = schema_field[key]
    field.setdefault("dtype", "float64")
    field.setdefault("mode", "velocity" if name == "twist" else "absolute")
    return _field(field)


def _vocabulary(tree: Any) -> Any:
    """``tree`` with the format's units and sources in every field it declares."""
    if not isinstance(tree, Mapping):
        return tree
    return _field({key: _vocabulary(value) for key, value in tree.items()})


def _field(field: Any) -> Any:
    if not isinstance(field, Mapping):
        return field
    result = dict(field)
    unit, source = result.get("unit"), result.get("source")
    if isinstance(unit, str) and unit in _UNITS:
        result["unit"] = _UNITS[unit]
        if unit == "m+wxyz" and list(result.get("shape") or ()) == [POSE_DIM]:
            result.setdefault("names", list(POSE_NAMES))
    if isinstance(source, str) and source in _SOURCES:
        result["source"] = _SOURCES[source]
    return result


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def _frame(obs: Any) -> Any:
    metadata = obs.get("metadata") if isinstance(obs, Mapping) else None
    if not isinstance(metadata, Mapping):
        return obs
    metadata = {key: value for key, value in metadata.items() if key not in _SESSION_KEYS}
    if isinstance(metadata.get("state_spec"), Mapping):
        metadata["state_spec"] = _vocabulary(metadata["state_spec"])
    frame = {**obs, "metadata": metadata}
    if isinstance(obs.get("vision"), Mapping):
        frame["vision"] = _calibrated(obs["vision"], metadata)
    return frame


def _calibrated(vision: Mapping[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    """The cameras with ``extrinsics`` as the format defines them.

    ``metadata`` is the frame's converted copy. Its camera declarations are
    updated to match. In a frame that declares its cameras, extrinsics without
    a declaration are dropped.
    """
    cameras = dict(vision)
    state_spec = metadata.get("state_spec")
    declared = state_spec.get("vision") if isinstance(state_spec, Mapping) else None
    if not isinstance(declared, Mapping):
        return cameras
    robot, camera_specs = metadata.get("robot_spec"), metadata.get("camera_spec")
    base_link = robot.get("base_link") if isinstance(robot, Mapping) else None
    specs = dict(declared)
    for name, camera in vision.items():
        if not isinstance(camera, Mapping) or "extrinsics" not in camera:
            continue
        spec = declared.get(name) if isinstance(declared.get(name), Mapping) else {}
        camera_spec = camera_specs.get(name) if isinstance(camera_specs, Mapping) else None
        reference = camera_spec.get("reference_link") if isinstance(camera_spec, Mapping) else None
        convention = _convention(spec.get("extrinsics"), _link(reference, base_link), base_link)
        if convention == "opengl":
            pose = np.asarray(camera["extrinsics"], dtype=np.float64) @ _CV_FROM_GL
            cameras[name] = {**camera, "extrinsics": pose}
            specs[name] = {**spec, "extrinsics": {**spec["extrinsics"], "convention": "opencv"}}
        elif convention != "opencv":
            cameras[name] = {key: value for key, value in camera.items() if key != "extrinsics"}
            if spec:
                specs[name] = {key: value for key, value in spec.items() if key != "extrinsics"}
    metadata["state_spec"] = {**state_spec, "vision": specs}
    return cameras


def _convention(extrinsics: Any, reference: Any, base_link: Any) -> Any:
    """The axes of ``extrinsics`` declared as measured from ``reference``, else ``None``."""
    if not isinstance(extrinsics, Mapping):
        return None
    frame = extrinsics.get("frame")
    if frame not in ("env", "base"):
        return None
    measured_from = "env" if frame == "env" else _link(extrinsics.get("reference_link"), base_link)
    return extrinsics.get("convention") if measured_from == reference else None


def _link(value: Any, default: Any) -> Any:
    """A declared link, or ``default`` when it is absent or empty."""
    return default if value is None or (isinstance(value, str) and not value) else value
