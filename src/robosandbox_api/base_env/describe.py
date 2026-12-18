"""Robot descriptions, URDF summaries and the text returned by ``get_doc()``."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .data_format import POSE_FIELDS, field_size, iter_fields
from .types import (
    DATA_FORMAT_VERSION,
    ControlMapping,
    RobotDescription,
    TaskSpec,
    UrdfInfo,
    clone_data,
)

_JOINT_FIELDS = frozenset({"joint_state", "joint_vel", "joint_effort", "joint_pos"})
_POSE_LINKS = {"ee_pose": "ee_link", "tcp_pose": "tcp_link", "fingertip_pose": "ee_link"}

# (name, signature, capability flag or None, summary). The first two rows are
# the observation and action calls that higher-level tools call get_obs and
# take_action.
OPERATIONS: tuple[tuple[str, str, str | None, str], ...] = (
    ("observe", "observe(env_ids=None)", "supports_observe",
     "get_obs: read the latest observations without advancing the simulation"),
    ("step", "step(actions)", None,
     "take_action: apply one action per slot and return the next observations"),
    ("step_chunk", "step_chunk(action_chunks, return_intermediate_obs=False)",
     "supports_action_chunk", "apply K actions per slot in one call"),
    ("cancel_chunk", "cancel_chunk()", "supports_cancel_chunk",
     "stop a running step_chunk at the next step boundary"),
    ("get_obs", "get_obs(env_ids=None)", None,
     "copy the observations already delivered to this link"),
    ("get_doc", "get_doc()", None, "this document"),
    ("get_robot_description", "get_robot_description()", None,
     "robot name, links, cameras, control mapping and parsed URDF"),
    ("capabilities", "capabilities()", None, "tasks and supported features"),
    ("describe_task", "describe_task(task_name, env_cfg_type=None, *, action_type=None)", None,
     "static TaskSpec with metadata (robot_spec, state_spec, action_spec, camera_spec)"),
    ("create_session", "create_session(tasks=..., env_cfg_type=None, num_envs=None, action_type='joint', ...)",
     None, "reserve slots"),
    ("reset", "reset(env_ids=None, seeds=None, layout_ids=None, max_steps=None)", None,
     "start an attempt in every slot or in the selected slots"),
    ("score", "score(final_check=False)", None, "read scores without ending the batch"),
    ("finish", "finish()", None, "end the batch and return the final scores"),
    ("abort", "abort(reason='')", None, "end the batch without a score"),
    ("close_session", "close_session()", None, "release the slots"),
)
ENV_OPERATIONS = tuple(name for name, *_ in OPERATIONS if name != "get_obs")
LINK_OPERATIONS = (
    "get_obs", "observe", "step", "step_chunk", "cancel_chunk", "get_doc", "get_robot_description",
)


# ---------------------------------------------------------------------------
# Robot description
# ---------------------------------------------------------------------------


def control_mapping(
    robot_spec: Mapping[str, Any] | None,
    state_spec: Mapping[str, Any] | None,
    action_spec: Mapping[str, Any] | None,
) -> list[ControlMapping]:
    """One entry per field path, action fields first, in declaration order."""
    parts = (robot_spec or {}).get("parts") or {}
    state_paths = {(p, n): f for p, n, f in iter_fields(state_spec)}
    action_paths = {(p, n): f for p, n, f in iter_fields(action_spec)}
    order = list(action_paths) + [key for key in state_paths if key not in action_paths]
    rows: list[ControlMapping] = []
    for part, name in order:
        field = action_paths.get((part, name)) or state_paths[(part, name)]
        part_spec = parts.get(part) or {}
        row: dict[str, Any] = {
            "path": f"{part}/{name}",
            "part": part,
            "field": name,
            "in_state": (part, name) in state_paths,
            "in_action": (part, name) in action_paths,
        }
        if field.get("names"):
            row["names"] = list(field["names"])
        if name in _JOINT_FIELDS and part_spec.get("joint_names"):
            row["joints"] = list(part_spec["joint_names"])
        if name in POSE_FIELDS:
            link = part_spec.get(_POSE_LINKS.get(name, "base_link"))
            if link:
                row["link"] = link
        for key in ("frame", "unit"):
            if field.get(key):
                row[key] = field[key]
        if (part, name) in action_paths:
            row["mode"] = action_paths[(part, name)].get("mode", "absolute")
        rows.append(row)  # type: ignore[arg-type]
    return rows


def robot_description(spec: Mapping[str, Any] | None, *, urdf: UrdfInfo | None = None) -> RobotDescription:
    """Assemble ``get_robot_description()`` from one slot's ``TaskSpec``."""
    metadata = (spec or {}).get("metadata") or {}
    robot = metadata.get("robot_spec") or {}
    result: dict[str, Any] = {
        key: clone_data(robot[key])
        for key in ("name", "embodiment", "is_mobile", "base_link", "parts")
        if key in robot
    }
    cameras = metadata.get("camera_spec") or {}
    result["camera_links"] = {
        str(name): str(camera["mount_link"])
        for name, camera in cameras.items()
        if isinstance(camera, Mapping) and camera.get("mount_link")
    }
    result["control_mapping"] = control_mapping(
        robot, metadata.get("state_spec"), metadata.get("action_spec")
    )
    if urdf:
        result["urdf"] = clone_data(dict(urdf))
    return result  # type: ignore[return-value]


def _floats(text: str | None, default: str) -> list[float]:
    return [float(v) for v in (text or default).split()]


def parse_urdf(path: str | os.PathLike[str]) -> UrdfInfo:
    """Summarize links, joints, limits and mimic relations of a trusted URDF file."""
    source = Path(path)
    root = ET.parse(source).getroot()
    links = [str(link.get("name")) for link in root.findall("link")]
    joints: list[dict[str, Any]] = []
    children: set[str] = set()
    for node in root.findall("joint"):
        parent, child = node.find("parent"), node.find("child")
        joint: dict[str, Any] = {
            "name": str(node.get("name")),
            "type": str(node.get("type")),
            "parent": str(parent.get("link")) if parent is not None else "",
            "child": str(child.get("link")) if child is not None else "",
        }
        children.add(joint["child"])
        axis, origin = node.find("axis"), node.find("origin")
        if axis is not None:
            joint["axis"] = _floats(axis.get("xyz"), "1 0 0")
        if origin is not None:
            joint["origin_xyz"] = _floats(origin.get("xyz"), "0 0 0")
            joint["origin_rpy"] = _floats(origin.get("rpy"), "0 0 0")
        limit = node.find("limit")
        if limit is not None:
            joint["limit"] = {
                key: float(limit.get(key))  # type: ignore[arg-type]
                for key in ("lower", "upper", "effort", "velocity")
                if limit.get(key) is not None
            }
        mimic = node.find("mimic")
        if mimic is not None:
            joint["mimic"] = {
                "joint": str(mimic.get("joint")),
                "multiplier": float(mimic.get("multiplier", 1.0)),
                "offset": float(mimic.get("offset", 0.0)),
            }
        joints.append(joint)
    roots = [link for link in links if link not in children]
    info: dict[str, Any] = {"file": source.name, "links": links, "joints": joints}
    if root.get("name"):
        info["robot_name"] = str(root.get("name"))
    if roots:
        info["root_link"] = roots[0]
    return info  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# get_doc()
# ---------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt(v) for v in value) + "]"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _bounds(field: Mapping[str, Any]) -> str:
    bounds = field.get("bounds")
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        return "-"
    if all(isinstance(b, (list, tuple)) for b in bounds):
        return "per component: low " + _fmt(bounds[0]) + ", high " + _fmt(bounds[1])
    return _fmt(list(bounds))


def _field_notes(field: Mapping[str, Any]) -> str:
    notes = []
    if field.get("names"):
        notes.append("components " + ", ".join(map(str, field["names"])))
    if field.get("description"):
        notes.append(str(field["description"]))
    return "; ".join(notes) or "-"


def _state_rows(spec: Mapping[str, Any]) -> list[str]:
    rows = []
    for part, name, field in iter_fields(spec):
        rows.append(
            f"| `state/{part}/{name}` | {_fmt(field.get('shape'))} | {_fmt(field.get('dtype'))} "
            f"| {_fmt(field.get('unit'))} | {_fmt(field.get('frame'))} | {_fmt(field.get('source'))} "
            f"| {_field_notes(field)} |"
        )
    return rows


def _action_rows(spec: Mapping[str, Any]) -> list[str]:
    rows = []
    for part, name, field in iter_fields(spec):
        rows.append(
            f"| `action/{part}/{name}` | {_fmt(field.get('shape'))} | {_fmt(field.get('unit'))} "
            f"| {_fmt(field.get('frame'))} | {field.get('mode', 'absolute')} | {_bounds(field)} "
            f"| {_field_notes(field)} |"
        )
    return rows


def _example_action(spec: Mapping[str, Any]) -> str:
    example: dict[str, dict[str, Any]] = {}
    for part, name, field in iter_fields(spec):
        values = [0.0] * field_size(field)
        if name in POSE_FIELDS and len(values) == 7 and field.get("mode", "absolute") == "absolute":
            values[3] = 1.0  # identity rotation
        example.setdefault(part, {})[name] = values
    return json.dumps(example)


def _camera_rows(cameras: Mapping[str, Any], capabilities: Mapping[str, Any]) -> list[str]:
    rows = []
    for camera, info in cameras.items():
        info = info if isinstance(info, Mapping) else {}
        shape = info.get("shape")
        fields = [f"`color` uint8 {_fmt(shape)} RGB"]
        if capabilities.get("supports_depth"):
            fields.append("`depth` float32 [H, W] m when the depth sensor is enabled")
        if capabilities.get("supports_camera_meta"):
            frame = info.get("extrinsics_frame", "env")
            fields.append(
                f"`intrinsics` [3, 3] and `extrinsics` [4, 4] (camera pose in `{frame}`) "
                "when calibration is enabled"
            )
        rows.append(
            f"| `vision/{camera}` | {_fmt(info.get('sensor_type', 'camera'))} | "
            f"{_fmt(info.get('mount_link'))} | " + "; ".join(fields) + " |"
        )
    return rows


def _robot_section(robot: Mapping[str, Any]) -> list[str]:
    lines = ["## Robot", ""]
    mobility = "mobile base" if robot.get("is_mobile") else "fixed base"
    lines.append(
        f"`{_fmt(robot.get('name'))}`: {_fmt(robot.get('embodiment'))}, {mobility}. "
        f"Base link `{_fmt(robot.get('base_link'))}` defines the `base` frame."
    )
    parts = robot.get("parts") or {}
    if parts:
        lines += ["", "| Part | Kind | Joints in order | Base link | EE link | TCP link |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for name, part in parts.items():
            lines.append(
                f"| `{name}` | {_fmt(part.get('kind'))} | {_fmt(part.get('joint_names'))} "
                f"| {_fmt(part.get('base_link'))} | {_fmt(part.get('ee_link'))} "
                f"| {_fmt(part.get('tcp_link'))} |"
            )
    mapping = robot.get("control_mapping") or []
    if mapping:
        lines += ["", "Control mapping. Component `i` of a vector belongs to `names[i]`.", "",
                  "| Path | In state | In action | Components | Joints | Link and frame |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for row in mapping:
            link = f"{row['link']} in {row.get('frame', '-')}" if row.get("link") else "-"
            lines.append(
                f"| `{row['path']}` | {'yes' if row.get('in_state') else 'no'} "
                f"| {'yes' if row.get('in_action') else 'no'} | {_fmt(row.get('names'))} "
                f"| {_fmt(row.get('joints'))} | {link} |"
            )
    urdf = robot.get("urdf") or {}
    if urdf:
        movable = [j for j in urdf.get("joints", []) if j.get("type") not in ("fixed", None)]
        lines += ["", f"URDF `{_fmt(urdf.get('file'))}`: root link `{_fmt(urdf.get('root_link'))}`, "
                  f"{len(urdf.get('links', []))} links, {len(movable)} movable joints."]
        if movable:
            lines += ["", "| Joint | Type | Parent → child | Limits | Mimics |",
                      "| --- | --- | --- | --- | --- |"]
            for joint in movable:
                limit = joint.get("limit") or {}
                limits = ", ".join(f"{k} {_fmt(v)}" for k, v in limit.items()) or "-"
                mimic = joint.get("mimic", {}).get("joint", "-") if joint.get("mimic") else "-"
                lines.append(
                    f"| `{joint['name']}` | {joint.get('type')} | {joint.get('parent')} → "
                    f"{joint.get('child')} | {limits} | {mimic} |"
                )
    return lines


def _task_section(
    spec: Mapping[str, Any], capabilities: Mapping[str, Any], allowed: Sequence[str]
) -> list[str]:
    metadata = spec.get("metadata") or {}
    name = spec.get("task_name") or spec.get("task_id") or "task"
    lines = [f"## Task `{name}`", ""]
    if spec.get("instruction"):
        lines.append(f"Instruction: {spec['instruction']}")
    timing = []
    if metadata.get("frequency_hz"):
        timing.append(f"{_fmt(float(metadata['frequency_hz']))} Hz control")
    if metadata.get("physics_dt_s"):
        timing.append(f"physics step {_fmt(float(metadata['physics_dt_s']))} s")
    if metadata.get("decimation"):
        timing.append(f"{metadata['decimation']} physics steps per control step")
    if spec.get("max_steps"):
        timing.append(f"budget {spec['max_steps']} steps")
    if timing:
        lines.append("Timing: " + ", ".join(timing) + ".")
    modes = spec.get("action_types") or []
    if spec.get("action_type"):
        others = [m for m in modes if m != spec["action_type"]]
        alt = (
            f" Other modes for `create_session(action_type=...)`: {', '.join(others)}."
            if others and "create_session" in allowed
            else ""
        )
        lines.append(f"Control mode `{spec['action_type']}`.{alt}")

    calls = [f"`{name}()`" for name in ("reset", "get_obs", "observe", "step") if name in allowed]
    calls = ", ".join(calls[:-1]) + f" and {calls[-1]}" if len(calls) > 1 else "".join(calls)
    lines += ["", "### Observation", "",
              f"{calls} return observations, one per slot. "
              f"Each frame has `data_format_version` (`{DATA_FORMAT_VERSION}`), `instruction`, "
              "`time/timestamp_ns` and optionally `time/action_timestamp_ns`, `time/sim_step` and "
              "`time/sim_time_s`.", ""]
    state_rows = _state_rows(metadata.get("state_spec") or {})
    if state_rows:
        lines += ["| Path | Shape | Dtype | Unit | Frame | Source | Notes |",
                  "| --- | --- | --- | --- | --- | --- | --- |", *state_rows]
    cameras = metadata.get("camera_spec") or {}
    if cameras:
        lines += ["", "| Camera | Sensor | Mount link | Fields |", "| --- | --- | --- | --- |",
                  *_camera_rows(cameras, capabilities)]

    action_spec = metadata.get("action_spec") or {}
    lines += ["", "### Action", ""]
    if action_spec:
        dim = sum(field_size(f) for _, _, f in iter_fields(action_spec))
        lines += [
            "Send one action per slot: `step([action_slot0, action_slot1, ...])`. "
            "Every field below is required. `mode` says whether a value is an absolute target, "
            f"a change from the current value or a velocity. Flattened in this order the action has {dim} values.",
            "",
            "| Path | Shape | Unit | Frame | Mode | Bounds | Notes |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            *_action_rows(action_spec),
            "",
            "Example structure for one slot:",
            "",
            "```json",
            _example_action(action_spec),
            "```",
        ]
    else:
        lines.append("This task declares no action fields.")
    return lines


def render_doc(
    *,
    capabilities: Mapping[str, Any] | None = None,
    task_specs: Sequence[Mapping[str, Any]] = (),
    robot: Mapping[str, Any] | None = None,
    operations: Sequence[str] | None = None,
    notes: str = "",
) -> str:
    """Render the observation and action formats and the available calls as Markdown."""
    caps = dict(capabilities or {})
    title = caps.get("backend") or "RoboSandbox"
    lines = [f"# {title} environment", "",
             f"Robot Data Format {DATA_FORMAT_VERSION}. Units are SI unless a field says otherwise."]
    if caps.get("task_ids") and not task_specs:
        lines += ["", "Tasks: " + ", ".join(f"`{t}`" for t in caps["task_ids"]) + "."]

    allowed = ENV_OPERATIONS if operations is None else tuple(operations)
    for spec in distinct_specs(task_specs):
        lines += [""] + _task_section(spec, caps, allowed)

    if robot:
        lines += [""] + _robot_section(robot)

    lines += ["", "## Calls", "", "| Call | Available | Purpose |", "| --- | --- | --- |"]
    for name, signature, flag, summary in OPERATIONS:
        if name not in allowed:
            continue
        if flag is None:
            available = "yes"
        elif operations is not None:
            # A link does not see the provider's capabilities.
            available = "if supported"
        else:
            available = "yes" if caps.get(flag) else "no"
        lines.append(f"| `{signature}` | {available} | {summary} |")
    bullets = []
    if operations is None:
        if caps.get("supports_seed_layout"):
            bullets.append("- `reset(seeds=..., layout_ids=...)` selects the scene of each slot.")
        if caps.get("supports_independent_reset"):
            bullets.append("- `reset(env_ids=[...])` restarts only the selected slots.")
        if caps.get("max_slots"):
            bullets.append(f"- A session holds up to {caps['max_slots']} slots.")
    if bullets:
        lines += ["", *bullets]

    lines += [
        "",
        "## Conventions",
        "",
        "- `pose` = `[x, y, z, qw, qx, qy, qz]`, translation in m. `twist` = `[vx, vy, vz, wx, wy, wz]`. "
        "`wrench` = `[fx, fy, fz, tx, ty, tz]`.",
        "- Frames: `env` is the task's fixed origin, `odom` is fixed at the first base pose, `base` moves "
        "with the robot and `heading` follows only its yaw. Part poses default to `base`, `base/pose` to "
        "`odom`, `base/twist` to the base axes and `locomotion` to `heading`. Each field states its frame.",
        "- Camera `extrinsics` is the camera pose in its stated frame, with the OpenCV axes of "
        "`intrinsics`: x right, y down, z forward.",
        "- Gripper `joint_state`: 0 closed, 1 fully open. Dexterous hand `joint_state`: rad.",
    ]
    if notes.strip():
        lines += ["", "## Notes", "", notes.strip()]
    return "\n".join(lines) + "\n"


def distinct_specs(specs: Sequence[Mapping[str, Any]]) -> list[TaskSpec]:
    """Keep the first spec of each task and control mode, in slot order."""
    seen: set[str] = set()
    result = []
    for spec in specs:
        key = json.dumps([spec.get("task_name"), spec.get("action_type")], default=str)
        if key not in seen:
            seen.add(key)
            result.append(spec)  # type: ignore[arg-type]
    return result


__all__ = [
    "ENV_OPERATIONS",
    "LINK_OPERATIONS",
    "OPERATIONS",
    "control_mapping",
    "distinct_specs",
    "parse_urdf",
    "render_doc",
    "robot_description",
]
