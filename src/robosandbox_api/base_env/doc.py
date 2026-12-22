"""The Markdown text returned by ``get_doc()``.

The document describes each task's observation and action formats from its
``TaskSpec``, the robot from ``get_robot_description()`` and the calls the
reader may make. A session link documents only what it can see and call.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ..data_format import DATA_FORMAT_VERSION, action_dim, hold_action, iter_fields
from .types import TaskSpec

# (name, signature, capability flag or None, purpose). ``get_obs`` and
# ``take_action`` are the observation and action calls exposed to consumers.
OPERATIONS: tuple[tuple[str, str, str | None, str], ...] = (
    ("get_obs", "get_obs(*, env_ids=None)", None,
     "read `observations`, `step_counts` and `dones` in requested ID order without advancing"),
    ("take_action", "take_action(actions, env_ids=None)", None,
     "apply one action per ID and return `step_counts`, `dones` and `executed` for all slots in session order, plus optional `info` diagnostics"),
    ("take_action_chunk", "take_action_chunk(action_chunks, env_ids=None)",
     "supports_action_chunk", "run one action sequence per ID and report `executed_steps`, "
     "`step_counts`, `dones` and one `cancelled` flag for all slots in session order, plus optional `info` diagnostics"),
    ("recover_action", "recover_action(request_id)", None,
     "query an outstanding RPC action on this link without executing it again"),
    ("cancel_chunk", "cancel_chunk(*, env_ids=None)", "supports_cancel_chunk",
     "request a stop for selected slots at the next chunk step boundary"),
    ("get_doc", "get_doc()", None,
     "document the active session or list available tasks"),
    ("get_meta_info", "get_meta_info(env_ids=None)", None,
     "static metadata for the selected active session slots"),
    ("get_robot_description", "get_robot_description(env_ids=None)", None,
     "robot parts, cameras, control mapping and optional parsed URDFs for selected slots"),
    ("capabilities", "capabilities()", None, "tasks and supported features"),
    ("create_session",
     "create_session(*, tasks=..., env_cfg_type=None, num_envs=None, ...)",
     None, "reserve slots"),
    ("reset", "reset(*, env_ids=None, seeds=None, layout_ids=None, max_steps=None, ...)", None,
     "start an attempt, then read initial frames with get_obs()"),
    ("score", "score(*, env_ids=None, final_check=False)", None, "read scores without ending the batch"),
    ("finish", "finish()", None, "end the batch and return the final scores"),
    ("abort", "abort(*, reason='')", None, "end the batch without a score"),
    ("close_session", "close_session(session_id=None)", None, "release the slots"),
)
ENV_OPERATIONS = tuple(name for name, *_ in OPERATIONS if name != "recover_action")
LINK_OPERATIONS = (
    "get_obs", "take_action", "take_action_chunk", "recover_action", "cancel_chunk", "get_doc",
    "get_meta_info", "get_robot_description",
)

_CONVENTIONS = (
    "- `pose` = `[x, y, z, qw, qx, qy, qz]` with translation in m. `twist` = "
    "`[vx, vy, vz, wx, wy, wz]`. `wrench` = `[fx, fy, fz, tx, ty, tz]`.",
    "- Frames: `env` is the task's fixed origin, `odom` is fixed at the first base pose, `base` "
    "moves with the robot and `heading` follows only its yaw. Part poses default to `base`, "
    "`base/pose` to `odom` and `base/twist` to the base axes. Each field states its frame. A "
    "`base` value is measured from the robot's base link, or from the reference link shown in "
    "parentheses.",
    "- Camera `extrinsics` is the camera pose in the `base` frame, `T_base_cam`, or relative to "
    "the camera's reference link, with the OpenCV axes of `intrinsics`: x right, y down, z "
    "forward.",
    "- Gripper `joint_state`: 0 closed, 1 fully open. Dexterous hand `joint_state`: rad.",
)


def render_doc(
    *,
    capabilities: Mapping[str, Any] | None = None,
    task_specs: Sequence[Mapping[str, Any]] = (),
    robot: Mapping[str, Any] | None = None,
    operations: Sequence[str] | None = None,
    notes: str = "",
) -> str:
    """Render the observation and action formats and the available calls as Markdown.

    ``operations`` limits the calls to those of a session link. Without it the
    document covers the whole environment and its capabilities.
    """
    caps = dict(capabilities or {})
    allowed = ENV_OPERATIONS if operations is None else tuple(operations)
    lines = [
        f"# {caps.get('backend') or 'RoboSandbox'} environment",
        "",
        f"Robot Data Format {DATA_FORMAT_VERSION}. Units are SI unless a field says otherwise.",
    ]
    if caps.get("task_ids") and not task_specs:
        lines += ["", "Tasks: " + ", ".join(f"`{task}`" for task in caps["task_ids"]) + "."]
    for spec in distinct_specs(task_specs):
        lines += ["", *_task_section(spec, caps, allowed)]
    if robot:
        lines += ["", *_robot_section(robot)]
    lines += ["", *_calls_section(caps, allowed, link=operations is not None)]
    lines += ["", "## Conventions", "", *_CONVENTIONS]
    if notes.strip():
        lines += ["", "## Notes", "", notes.strip()]
    return "\n".join(lines) + "\n"


def distinct_specs(specs: Sequence[Mapping[str, Any]]) -> list[TaskSpec]:
    """Keep the first spec of each task, in slot order."""
    seen: set[str] = set()
    distinct = []
    for spec in specs:
        key = json.dumps([spec.get("task_name"), spec.get("env_cfg_type")], default=str)
        if key not in seen:
            seen.add(key)
            distinct.append(spec)
    return distinct  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _task_section(
    spec: Mapping[str, Any], caps: Mapping[str, Any], allowed: Sequence[str]
) -> list[str]:
    metadata = spec.get("metadata") or {}
    lines = [f"## Task `{spec.get('task_name') or spec.get('task_id') or 'task'}`", ""]
    for key in ("bench_name", "env_cfg_type"):
        if spec.get(key):
            lines.append(f"`{key}` = `{spec[key]}`.")
    if spec.get("instruction"):
        lines.append(f"Instruction: {spec['instruction']}")
    timing = _timing(metadata, spec.get("max_steps"))
    if timing:
        lines.append("Timing: " + ", ".join(timing) + ".")
    return [
        *lines,
        "",
        *_observation_section(metadata, caps, allowed),
        "",
        *_action_section(metadata.get("action_spec") or {}),
    ]


def _observation_section(
    metadata: Mapping[str, Any], caps: Mapping[str, Any], allowed: Sequence[str]
) -> list[str]:
    read = "Read fresh frames with `get_obs()`. " if "get_obs" in allowed else ""
    lines = [
        "### Observation",
        "",
        f"{read}Each frame has "
        f"`data_format_version` (`{DATA_FORMAT_VERSION}`) and `time/timestamp_ns`. Optional fields include "
        "`instruction`, `time/action_timestamp_ns`, `time/sim_step` and `time/sim_time_s`.",
    ]
    state_spec = metadata.get("state_spec") or {}
    if state_spec:
        header = ("Path", "Shape", "Dtype", "Unit", "Frame", "Source", "Notes")
        rows = [
            (f"`state/{part}/{name}`", field.get("shape"), field.get("dtype"), field.get("unit"),
             _frame(field), field.get("source"), _notes(field))
            for part, name, field in iter_fields(state_spec)
        ]
        lines += ["", *_table(header, rows)]
    cameras = metadata.get("camera_spec") or {}
    if cameras:
        header = ("Camera", "Sensor", "Mount link", "Fields")
        robot = metadata.get("robot_spec") or {}
        mobile = robot.get("is_mobile", "base" in state_spec or "base" in (metadata.get("action_spec") or {}))
        mobile_link = "create_session" not in allowed and mobile
        rows = [
            _camera_row(name, camera, caps, mobile_link=mobile_link) for name, camera in cameras.items()
        ]
        lines += ["", *_table(header, rows)]
    return lines


def _action_section(action_spec: Mapping[str, Any]) -> list[str]:
    lines = ["### Action", ""]
    if not action_spec:
        return [*lines, "This task declares no action fields."]
    header = ("Path", "Shape", "Unit", "Frame", "Mode", "Bounds", "Notes")
    rows = [
        (f"`action/{part}/{name}`", field.get("shape"), field.get("unit"), _frame(field),
         field.get("mode", "absolute"), _bounds(field), _notes(field))
        for part, name, field in iter_fields(action_spec)
    ]
    example = {
        part: {name: value.reshape(-1).tolist() for name, value in fields.items()}
        for part, fields in hold_action({}, action_spec, fill_missing=True).items()
    }
    return [
        *lines,
        "Every declared part is required. Within a part, mutually exclusive control fields "
        "(such as `joint_state` and `ee_pose`) require providing exactly one. `mode` says whether "
        "a value is an absolute target, a change from the current value or a velocity. Flattened "
        f"with each part's default field, the action has {action_dim(action_spec)} values.",
        "",
        *_table(header, rows),
        "",
        "Example structure for one slot:",
        "",
        "```json",
        json.dumps(example),
        "```",
    ]


def _robot_section(robot: Mapping[str, Any]) -> list[str]:
    mobility = "mobile base" if robot.get("is_mobile") else "fixed base"
    base = robot.get("base_link")
    anchor = (
        "Its parts are mounted separately, so the `base` frame is the `env` origin."
        if base == "env"
        else f"Base link `{_fmt(base)}` defines the `base` frame."
    )
    lines = [
        "## Robot",
        "",
        f"`{_fmt(robot.get('name'))}`: {_fmt(robot.get('embodiment'))}, {mobility}. {anchor}",
    ]
    parts = robot.get("parts") or {}
    if parts:
        header = (
            "Part", "Kind", "`joint_dim`", "`control_dim`", "Joints in order", "Base link", "EE link", "TCP link",
        )
        rows = [
            (f"`{name}`", part.get("kind"), part.get("joint_dim"), part.get("control_dim"),
             part.get("joint_names"), part.get("base_link"), part.get("ee_link"), part.get("tcp_link"))
            for name, part in parts.items()
        ]
        lines += [
            "",
            "`joint_dim` counts arm joints even in pose control. `control_dim` counts independent "
            "end-effector commands. Coupled fingers can share one command.",
            "",
            *_table(header, rows),
        ]
    mapping = robot.get("control_mapping") or []
    if mapping:
        header = ("Path", "In state", "In action", "Components", "Joints", "Link and frame")
        rows = [
            (f"`{row['path']}`", _yes(row.get("in_state")), _yes(row.get("in_action")),
             row.get("names"), row.get("joints"), _link(row))
            for row in mapping
        ]
        lines += [
            "",
            "Control mapping. Component `i` of a vector belongs to `names[i]`.",
            "",
            *_table(header, rows),
        ]
    urdf = robot.get("urdf") or {}
    if urdf:
        joints = urdf.get("joints") or []
        movable = [joint for joint in joints if joint.get("type") not in ("fixed", None)]
        lines += [
            "",
            f"URDF `{_fmt(urdf.get('file'))}`: root link `{_fmt(urdf.get('root_link'))}`, "
            f"{len(urdf.get('links') or [])} links, {len(movable)} movable joints.",
        ]
        if movable:
            header = ("Joint", "Type", "Parent → child", "Limits", "Mimics")
            rows = [
                (f"`{joint['name']}`", joint.get("type"),
                 f"{joint.get('parent')} → {joint.get('child')}", _limits(joint),
                 (joint.get("mimic") or {}).get("joint"))
                for joint in movable
            ]
            lines += ["", *_table(header, rows)]
    return lines


def _calls_section(caps: Mapping[str, Any], allowed: Sequence[str], *, link: bool) -> list[str]:
    rows = []
    for name, signature, flag, purpose in OPERATIONS:
        if name not in allowed:
            continue
        if link:
            if name in ("get_obs", "cancel_chunk"):
                signature = f"{name}(env_ids=None)"
            elif name == "get_doc":
                signature, purpose = "get_doc()", "document this link's public fields and calls"
            elif name == "get_robot_description":
                signature = "get_robot_description(env_ids=None)"
                purpose = "robot parts, cameras and control mappings from selected public specs"
        rows.append((f"`{signature}`", _availability(flag, caps, link), purpose))
    lines = ["## Calls", "", *_table(("Call", "Available", "Purpose"), rows)]
    if "get_obs" in allowed and "take_action" in allowed:
        lines += [
            "",
            "Use `take_action(actions)` for all slots in session order. To skip finished slots, pass "
            "the remaining IDs to `get_obs(env_ids=ids)` and `take_action(actions, env_ids=ids)`. "
            "Frame `i` and action `i` correspond to `ids[i]`. Read the action result at slot `ids[i]`. "
            "Use distinct integer IDs. Stop when none remain.",
        ]
    if link:
        if "get_obs" in allowed:
            lines += [
                "",
                "`initial_obs()` copies the frames from when you joined. For portability, send all "
                "`active_env_ids` on each step. Only providers with independent stepping can leave a "
                "running slot idle. Read `task_specs[slot]` for each slot's public fields. "
                "`action_spec` describes slot 0.",
            ]
        return lines
    bullets = []
    if caps.get("supports_seed_layout"):
        bullets.append("- `reset(seeds=...)` selects a seed per slot. Layout replay depends on the adapter.")
    if caps.get("supports_independent_reset"):
        bullets.append("- `reset(env_ids=[...])` restarts only the selected slots.")
    if caps.get("supports_independent_step"):
        bullets.append("- `supports_independent_step` is enabled. `take_action` can advance a subset of running slots.")
    else:
        bullets.append("- Include every unfinished slot when calling `take_action`.")
    if caps.get("max_slots"):
        bullets.append(f"- A session holds up to {caps['max_slots']} slots.")
    return [*lines, "", *bullets] if bullets else lines


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------


def _availability(flag: str | None, caps: Mapping[str, Any], link: bool) -> str:
    if flag is None:
        return "yes"
    if link:
        # A link does not see the provider's capabilities.
        return "if supported"
    return _yes(caps.get(flag))


def _camera_row(name: str, camera: Any, caps: Mapping[str, Any], *, mobile_link: bool) -> tuple[Any, ...]:
    camera = camera if isinstance(camera, Mapping) else {}
    fields = [f"`color` uint8 {_fmt(camera.get('shape'))} RGB"]
    if caps.get("supports_depth"):
        fields.append("`depth` float32 [H, W] m when the depth sensor is enabled")
    if caps.get("supports_camera_meta") and mobile_link:
        fields.append("`intrinsics` [3, 3] when calibration is granted. Mobile links omit camera poses")
    elif caps.get("supports_camera_meta"):
        reference = camera.get("reference_link")
        pose = f"pose relative to `{reference}`" if reference else "`T_base_cam`"
        fields.append(f"`intrinsics` [3, 3] and `extrinsics` [4, 4] ({pose}) when calibration is enabled")
    sensor = camera.get("sensor_type", "camera")
    return (f"`vision/{name}`", sensor, camera.get("mount_link"), "; ".join(fields))


def _timing(metadata: Mapping[str, Any], max_steps: Any) -> list[str]:
    timing = []
    if metadata.get("frequency_hz"):
        timing.append(f"{_fmt(float(metadata['frequency_hz']))} Hz control")
    if metadata.get("physics_dt_s"):
        timing.append(f"physics step {_fmt(float(metadata['physics_dt_s']))} s")
    if metadata.get("decimation"):
        timing.append(f"{metadata['decimation']} physics steps per control step")
    if max_steps:
        timing.append(f"task spec budget {max_steps} steps")
    return timing


def _bounds(field: Mapping[str, Any]) -> str:
    bounds = field.get("bounds")
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        return "-"
    if all(isinstance(bound, (list, tuple)) for bound in bounds):
        return f"per component: low {_fmt(bounds[0])}, high {_fmt(bounds[1])}"
    return _fmt(list(bounds))


def _notes(field: Mapping[str, Any]) -> str:
    notes = []
    if field.get("names"):
        notes.append("components " + ", ".join(map(str, field["names"])))
    if field.get("description"):
        notes.append(str(field["description"]))
    return "; ".join(notes) or "-"


def _limits(joint: Mapping[str, Any]) -> str:
    return ", ".join(f"{key} {_fmt(value)}" for key, value in (joint.get("limit") or {}).items())


def _frame(field: Mapping[str, Any]) -> str | None:
    """The field's frame and, in parentheses, the link it is measured from if not the base link."""
    frame, reference = field.get("frame"), field.get("reference_link")
    return f"{frame or 'base'} ({reference})" if reference else frame


def _link(row: Mapping[str, Any]) -> str:
    return f"{row['link']} in {_frame(row) or '-'}" if row.get("link") else "-"


def _yes(flag: Any) -> str:
    return "yes" if flag else "no"


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    """A Markdown table whose empty cells read ``-``."""
    return [_row(header), _row(["---"] * len(header)), *(_row(row) for row in rows)]


def _row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join(_fmt(cell) for cell in cells) + " |"


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt(item) for item in value) + "]"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)
