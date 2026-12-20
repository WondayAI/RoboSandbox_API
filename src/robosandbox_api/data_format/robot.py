"""Describe a slot's robot: parts, camera links, control mapping and URDF summary.

``get_robot_description()`` combines the slot's ``robot_spec``, ``state_spec``,
``action_spec`` and ``camera_spec`` so a policy can tell which joint or link
each vector component refers to.
"""

from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .specs import iter_fields
from .types import ControlMapping, RobotDescription, UrdfInfo
from .vocabulary import JOINT_FIELDS, part_kind

# The ``robot_spec`` part links whose pose each field reports, first present
# wins: a torso or head ``pose`` is its end link and a base ``pose`` its base link.
_POSE_LINKS = {
    "pose": ("ee_link", "base_link"),
    "ee_pose": ("ee_link",),
    "tcp_pose": ("tcp_link",),
}
_ROBOT_KEYS = ("name", "embodiment", "is_mobile", "base_link", "parts")
_WIDTH_KEYS = {"arm": "joint_dim", "ee": "control_dim"}


def robot_description(
    spec: Mapping[str, Any] | None, *, urdf: UrdfInfo | None = None
) -> RobotDescription:
    """Assemble ``get_robot_description()`` from one slot's ``TaskSpec``."""
    metadata = (spec or {}).get("metadata") or {}
    robot = metadata.get("robot_spec") or {}
    description: dict[str, Any] = {
        key: copy.deepcopy(robot[key]) for key in _ROBOT_KEYS if key in robot
    }
    # Older providers may only declare joint widths on the field. Prefer the
    # command vector over the reading. Coupled joints can share one command.
    for fields in (metadata.get("action_spec"), metadata.get("state_spec")):
        for part, name, field in iter_fields(fields):
            width_key = _WIDTH_KEYS.get(part_kind(part))
            if name != "joint_state" or width_key is None:
                continue
            shape = field.get("shape")
            if (
                isinstance(shape, (list, tuple)) and len(shape) == 1
                and type(shape[0]) is int and shape[0] > 0
            ):
                part_spec = description.setdefault("parts", {}).setdefault(part, {})
                part_spec.setdefault(width_key, shape[0])
    description["camera_links"] = {
        str(name): str(camera["mount_link"])
        for name, camera in (metadata.get("camera_spec") or {}).items()
        if isinstance(camera, Mapping) and camera.get("mount_link")
    }
    description["control_mapping"] = control_mapping(
        robot, metadata.get("state_spec"), metadata.get("action_spec")
    )
    if urdf:
        description["urdf"] = copy.deepcopy(dict(urdf))
    return description  # type: ignore[return-value]


def control_mapping(
    robot_spec: Mapping[str, Any] | None,
    state_spec: Mapping[str, Any] | None,
    action_spec: Mapping[str, Any] | None,
) -> list[ControlMapping]:
    """One row per field path, action fields first, each in declaration order."""
    parts = (robot_spec or {}).get("parts") or {}
    state = {(part, name): field for part, name, field in iter_fields(state_spec)}
    action = {(part, name): field for part, name, field in iter_fields(action_spec)}
    rows: list[ControlMapping] = []
    for key in [*action, *(key for key in state if key not in action)]:
        part, name = key
        field = action[key] if key in action else state[key]
        part_spec = parts.get(part) or {}
        row: dict[str, Any] = {
            "path": f"{part}/{name}",
            "part": part,
            "field": name,
            "in_state": key in state,
            "in_action": key in action,
        }
        if field.get("names"):
            row["names"] = list(field["names"])
        if name in JOINT_FIELDS and part_spec.get("joint_names"):
            row["joints"] = list(part_spec["joint_names"])
        link = next((part_spec[k] for k in _POSE_LINKS.get(name, ()) if part_spec.get(k)), None)
        if link:
            row["link"] = link
        row.update(
            {attr: field[attr] for attr in ("frame", "reference_link", "unit") if field.get(attr)}
        )
        if key in action:
            row["mode"] = field.get("mode", "absolute")
        rows.append(row)  # type: ignore[arg-type]
    return rows


def parse_urdf(path: str | os.PathLike[str]) -> UrdfInfo:
    """Summarize the links, joints, limits and mimic relations of a trusted URDF file."""
    source = Path(path)
    root = ET.parse(source).getroot()
    links = [str(link.get("name")) for link in root.findall("link")]
    joints = [_urdf_joint(node) for node in root.findall("joint")]
    children = {joint["child"] for joint in joints}
    info: dict[str, Any] = {"file": source.name, "links": links, "joints": joints}
    if root.get("name"):
        info["robot_name"] = str(root.get("name"))
    roots = [link for link in links if link not in children]
    if roots:
        info["root_link"] = roots[0]
    return info  # type: ignore[return-value]


def _urdf_joint(node: ET.Element) -> dict[str, Any]:
    parent, child = node.find("parent"), node.find("child")
    joint: dict[str, Any] = {
        "name": str(node.get("name")),
        "type": str(node.get("type")),
        "parent": str(parent.get("link")) if parent is not None else "",
        "child": str(child.get("link")) if child is not None else "",
    }
    axis, origin, limit, mimic = (node.find(tag) for tag in ("axis", "origin", "limit", "mimic"))
    if axis is not None:
        joint["axis"] = _floats(axis.get("xyz"), "1 0 0")
    if origin is not None:
        joint["origin_xyz"] = _floats(origin.get("xyz"), "0 0 0")
        joint["origin_rpy"] = _floats(origin.get("rpy"), "0 0 0")
    if limit is not None:
        joint["limit"] = {
            key: float(limit.get(key))  # type: ignore[arg-type]
            for key in ("lower", "upper", "effort", "velocity")
            if limit.get(key) is not None
        }
    if mimic is not None:
        joint["mimic"] = {
            "joint": str(mimic.get("joint")),
            "multiplier": float(mimic.get("multiplier", 1.0)),
            "offset": float(mimic.get("offset", 0.0)),
        }
    return joint


def _floats(text: str | None, default: str) -> list[float]:
    return [float(value) for value in (text or default).split()]
