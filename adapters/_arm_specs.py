"""Robot Data Format v2.0 descriptions shared by the RoboTwin and RoboDojo adapters.

Both simulators drive one or two arms, each ending in a gripper or a hand. One
arm uses the parts ``arm`` and ``ee``. Two arms use ``left_arm``, ``left_ee``,
``right_arm`` and ``right_ee``. A gripper reports one opening value in
``[0, 1]``, where 0 is closed and 1 is fully open. A hand reports joint angles.
Poses are in the ``base`` frame of ``robot_spec.base_link``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from robosandbox_api import (
    ActionSpec,
    ActionType,
    DataSource,
    FieldSpec,
    RobotSpec,
    StateSpec,
    field_spec,
    gripper_spec,
    joint_spec,
    pose_spec,
)

ACTION_TYPES: tuple[ActionType, ...] = ("joint", "ee")


@dataclass(frozen=True)
class Arm:
    """One arm and its end effector. Names are empty when the robot assets are absent."""

    arm: str
    ee: str
    dof: int
    ee_dof: int = 1
    joint_names: tuple[str, ...] = ()
    ee_joint_names: tuple[str, ...] = ()
    base_link: str = ""
    ee_link: str = ""

    @property
    def hand(self) -> bool:
        return self.ee_dof > 1


def arm_parts(count: int) -> list[tuple[str, str]]:
    """Part names for one or two arms, left first."""
    if count == 1:
        return [("arm", "ee")]
    if count == 2:
        return [("left_arm", "left_ee"), ("right_arm", "right_ee")]
    raise ValueError(f"expected one or two arms, got {count}")


def _arm_joints(arm: Arm, **kwargs: Any) -> FieldSpec:
    if len(arm.joint_names) == arm.dof:
        return joint_spec(arm.joint_names, **kwargs)
    return field_spec(arm.dof, unit="rad", **kwargs)


def _ee_joints(arm: Arm, **kwargs: Any) -> FieldSpec:
    if not arm.hand:
        return gripper_spec(**kwargs)
    names = arm.ee_joint_names if len(arm.ee_joint_names) == arm.ee_dof else None
    return field_spec(arm.ee_dof, unit="rad", names=names, **kwargs)


def robot_spec(
    name: str, embodiment: str, arms: Sequence[Arm], *, base_link: str | None
) -> RobotSpec:
    """Describe fixed-base arms. Each arm part names its own base and end links.

    ``base_link`` anchors the ``base`` frame: the robot's root link, ``env`` for
    separately mounted arms, or ``None`` when the assets that name it are absent.
    """
    parts: dict[str, Any] = {}
    for arm in arms:
        part: dict[str, Any] = {"kind": "arm"}
        if arm.joint_names:
            part["joint_names"] = list(arm.joint_names)
        if arm.base_link:
            part["base_link"] = arm.base_link
        if arm.ee_link:
            part["ee_link"] = arm.ee_link
        parts[arm.arm] = part
        ee: dict[str, Any] = {"kind": "hand" if arm.hand else "gripper"}
        if arm.ee_joint_names:
            ee["joint_names"] = list(arm.ee_joint_names)
        parts[arm.ee] = ee
    spec: dict[str, Any] = {"name": name, "embodiment": embodiment, "is_mobile": False}
    if base_link:
        spec["base_link"] = base_link
    spec["parts"] = parts
    return spec  # type: ignore[return-value]


def state_spec(
    arms: Sequence[Arm],
    *,
    joints: bool = True,
    poses: bool = True,
    joint_source: DataSource = "measured",
    ee_source: DataSource = "measured",
) -> StateSpec:
    """Joint readings and end-effector poses, both optional as in the simulator config."""
    spec: dict[str, dict[str, Any]] = {}
    for arm in arms:
        if joints:
            spec.setdefault(arm.arm, {})["joint_state"] = _arm_joints(arm, source=joint_source)
        if poses:
            spec.setdefault(arm.arm, {})["ee_pose"] = pose_spec("base", source="estimated")
        if joints:
            spec[arm.ee] = {"joint_state": _ee_joints(arm, source=ee_source)}
    return spec  # type: ignore[return-value]


def action_spec(arms: Sequence[Arm], action_type: ActionType) -> ActionSpec:
    """Absolute arm targets in joint space or as end-effector poses, plus end-effector targets."""
    spec: dict[str, dict[str, Any]] = {}
    for arm in arms:
        if action_type == "ee":
            spec[arm.arm] = {"ee_pose": pose_spec("base", mode="absolute")}
        else:
            spec[arm.arm] = {"joint_state": _arm_joints(arm, mode="absolute")}
        spec[arm.ee] = {"joint_state": _ee_joints(arm, mode="absolute")}
    return spec  # type: ignore[return-value]
