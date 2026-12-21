"""Robot Data Format v2.0 helpers, robot descriptions and get_doc() over every provider."""

from __future__ import annotations

import numpy as np
import pytest

from robosandbox_api import (
    ErrorCode,
    SandboxError,
    SensorConfig,
    action_dim,
    check_action,
    check_action_spec,
    field_spec,
    flatten_action,
    get_field,
    gripper_spec,
    hold_action,
    joint_spec,
    parse_urdf,
    part_kind,
    pose_spec,
    render_doc,
    robot_description,
    unflatten_action,
)
from robosandbox_api.access import exam_view
from robosandbox_api.data_format import is_action_field, is_state_field, spec_paths
from tests.fake_env import FakeRobotEnv

JOINTS = [f"joint{i}" for i in range(1, 7)]
SPEC = {
    "left_arm": {"joint_state": joint_spec(JOINTS, mode="absolute")},
    "left_ee": {"joint_state": gripper_spec(mode="absolute")},
    "base": {"twist": field_spec(3, frame="base", mode="velocity")},
}
ACTION = {
    "left_arm": {"joint_state": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]},
    "left_ee": {"joint_state": [1.0]},
    "base": {"twist": [0.2, 0.0, 0.1]},
}

URDF = """<robot name="demo">
  <link name="base_link"/><link name="link1"/><link name="finger_a"/><link name="finger_b"/>
  <link name="camera_link"/>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="2"/>
  </joint>
  <joint name="finger_a_joint" type="prismatic">
    <parent link="link1"/><child link="finger_a"/><limit lower="0" upper="0.04"/>
  </joint>
  <joint name="finger_b_joint" type="prismatic">
    <parent link="link1"/><child link="finger_b"/><limit lower="0" upper="0.04"/>
    <mimic joint="finger_a_joint" multiplier="-1"/>
  </joint>
  <joint name="camera_mount" type="fixed"><parent link="link1"/><child link="camera_link"/></joint>
</robot>
"""


def _invalid(action, spec=SPEC):
    with pytest.raises(SandboxError) as err:
        check_action(action, spec)
    assert err.value.code is ErrorCode.INVALID_ACTION
    return err.value.message


def test_check_action_requires_every_declared_field_by_path():
    checked = check_action(ACTION, SPEC)
    assert checked["left_arm"]["joint_state"].dtype == np.float64
    assert checked["left_arm"]["joint_state"].shape == (6,)

    assert "missing action/left_ee/joint_state" in _invalid({**ACTION, "left_ee": {}})
    assert "left_arm/ee_pose" in _invalid({**ACTION, "left_arm": {**ACTION["left_arm"], "ee_pose": [0] * 7}})
    assert "maps parts to fields" in _invalid(np.zeros(10))
    assert "must map field names" in _invalid({"left_arm_joint_state": [0.0] * 6})
    assert "unexpected action paths ['wheel']" in _invalid({**ACTION, "wheel": {}})
    assert "expects shape [6]" in _invalid({**ACTION, "left_arm": {"joint_state": [0.0] * 7}})
    assert "NaN or Inf" in _invalid({**ACTION, "left_ee": {"joint_state": [float("nan")]}})
    assert "must be numeric" in _invalid({**ACTION, "left_ee": {"joint_state": ["open"]}})


def test_flat_vectors_and_hold_actions_follow_spec_order():
    assert action_dim(SPEC) == 10
    flat = flatten_action(ACTION, SPEC)
    np.testing.assert_allclose(flat, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0, 0.2, 0.0, 0.1])
    restored = unflatten_action(flat, SPEC)
    for part, fields in ACTION.items():
        for name, value in fields.items():
            np.testing.assert_allclose(restored[part][name], value)
    with pytest.raises(SandboxError):
        unflatten_action(flat[:-1], SPEC)

    obs = {"state": {"left_arm": {"joint_state": np.arange(6.0)}, "left_ee": {"joint_state": [0.5]},
                     "base": {"twist": [0.4, 0.0, 0.0]}}}
    hold = hold_action(obs, SPEC)
    np.testing.assert_allclose(hold["left_arm"]["joint_state"], np.arange(6.0))
    np.testing.assert_allclose(hold["left_ee"]["joint_state"], [0.5])
    # A velocity command of zero stops the base instead of repeating its reading.
    np.testing.assert_allclose(hold["base"]["twist"], [0.0, 0.0, 0.0])
    check_action(hold, SPEC)
    # A pose increment that changes nothing still carries a valid unit quaternion.
    increment = hold_action(obs, {"base": {"pose": pose_spec("odom", mode="delta")}})
    np.testing.assert_allclose(increment["base"]["pose"], [0, 0, 0, 1, 0, 0, 0])
    with pytest.raises(ValueError, match="state/left_ee/joint_state"):
        hold_action({"state": {"left_arm": obs["state"]["left_arm"]}}, SPEC)
    assert get_field(obs, "state/left_ee/joint_state") == [0.5]
    assert get_field(obs, "state/right_ee/joint_state") is None


def test_vocabulary_and_field_builders():
    assert [part_kind(p) for p in ("arm", "left_arm", "right_ee", "left_leg", "leg", "base", "left_base")] == [
        "arm", "arm", "ee", "leg", None, "base", None,
    ]
    assert is_state_field("left_ee", "fingertip_pose") and not is_action_field("left_ee", "fingertip_pose")
    assert is_state_field("left_foot", "contact") and not is_action_field("left_foot", "contact")
    assert not is_action_field("locomotion", "velocity") and not is_state_field("object", "pose")

    # An action spec may declare only action fields of the format, each with a field spec.
    check_action_spec(SPEC)
    for bad, path in (
        ({"locomotion": {"velocity": field_spec(3, mode="velocity")}}, "locomotion"),
        ({"locomotion": {}}, "locomotion"),
        ({"left_ee": {"fingertip_pose": pose_spec("base")}}, "left_ee/fingertip_pose"),
        ({"control_mode": "joint", "parts": SPEC}, "control_mode"),
        ({"left_arm": {"joint_state": 6}}, "left_arm/joint_state"),
    ):
        with pytest.raises(ValueError, match=path):
            check_action_spec(bad)

    pose = pose_spec("odom", source="estimated")
    assert pose == {
        "shape": [7], "dtype": "float64", "unit": "m", "frame": "odom", "source": "estimated",
        "names": ["x", "y", "z", "qw", "qx", "qy", "qz"],
    }
    assert pose_spec("base", reference_link="left_base")["reference_link"] == "left_base"
    assert gripper_spec()["bounds"] == [0.0, 1.0]
    for bad in ({"names": ["a"]}, {"mode": "relative"}, {"source": "simulated"}):
        with pytest.raises(ValueError):
            field_spec(2, **bad)


def test_urdf_summary_and_robot_description(tmp_path):
    path = tmp_path / "demo.urdf"
    path.write_text(URDF)
    urdf = parse_urdf(path)
    assert (urdf["file"], urdf["robot_name"], urdf["root_link"]) == ("demo.urdf", "demo", "base_link")
    joints = {joint["name"]: joint for joint in urdf["joints"]}
    assert joints["joint1"]["limit"] == {"lower": -3.14, "upper": 3.14, "effort": 10.0, "velocity": 2.0}
    assert joints["joint1"]["axis"] == [0.0, 0.0, 1.0]
    assert joints["finger_b_joint"]["mimic"] == {"joint": "finger_a_joint", "multiplier": -1.0, "offset": 0.0}

    spec = {
        "task_name": "reach",
        "metadata": {
            "robot_spec": {
                "name": "demo", "embodiment": "single_arm", "is_mobile": True,
                "base_link": "base_link",
                "parts": {
                    "arm": {
                        "kind": "arm", "joint_names": ["joint1"], "base_link": "arm_base",
                        "ee_link": "link1",
                    },
                    "ee": {"kind": "gripper", "joint_names": ["finger_a_joint"]},
                    "head": {"kind": "head", "ee_link": "camera_link"},
                    "base": {"kind": "base", "base_link": "base_link"},
                },
            },
            "state_spec": {
                "arm": {"joint_state": joint_spec(["joint1"], source="measured")},
                "head": {"pose": pose_spec("base", source="estimated")},
                "base": {"pose": pose_spec("odom", source="estimated")},
            },
            "action_spec": {
                "arm": {"ee_pose": pose_spec("base", reference_link="arm_base", mode="absolute")},
                "ee": {"joint_state": gripper_spec(mode="absolute")},
            },
            "camera_spec": {"cam_wrist": {"sensor_type": "camera", "mount_link": "camera_link"}},
        },
    }
    robot = robot_description(spec, urdf=urdf)
    assert robot["camera_links"] == {"cam_wrist": "camera_link"}
    rows = {row["path"]: row for row in robot["control_mapping"]}
    assert list(rows) == [
        "arm/ee_pose", "ee/joint_state", "arm/joint_state", "head/pose", "base/pose",
    ]
    assert rows["arm/ee_pose"]["link"] == "link1" and rows["arm/ee_pose"]["frame"] == "base"
    assert rows["arm/ee_pose"]["reference_link"] == "arm_base"
    assert rows["ee/joint_state"]["joints"] == ["finger_a_joint"]
    assert rows["arm/joint_state"] | {"in_action": False} == rows["arm/joint_state"]
    # A head pose is its end link; the chassis pose is the base link.
    assert rows["head/pose"]["link"] == "camera_link" and rows["base/pose"]["link"] == "base_link"

    doc = render_doc(task_specs=[spec], robot=robot)
    assert "| `action/arm/ee_pose` | [7] | m | base (arm_base) | absolute |" in doc
    assert (
        "| `arm/ee_pose` | no | yes | [x, y, z, qw, qx, qy, qz] | - | link1 in base (arm_base) |"
    ) in doc
    assert "the action has 8 values" in doc
    assert "| `finger_b_joint` | prismatic | link1 → finger_b | lower 0, upper 0.04 | finger_a_joint |" in doc
    assert "camera_mount" not in doc


def test_source_and_link_describe_only_what_each_caller_may_use():
    with FakeRobotEnv() as env:
        listing = env.get_doc()
        assert "Tasks: `align_blocks`, `cover_blocks`." in listing
        with pytest.raises(SandboxError) as exc:
            env.get_robot_description()
        assert exc.value.code is ErrorCode.SESSION_NOT_FOUND

        env.create_session(tasks=["align_blocks", "cover_blocks"], sensors=SensorConfig(calibration=True))
        doc = env.get_doc()
        assert "## Task `align_blocks`" in doc and "## Task `cover_blocks`" in doc
        assert "mutually exclusive control fields" in doc
        assert "`reset(env_ids=[...])` restarts only the selected slots." in doc
        assert "| `take_action(actions, env_ids=None)` | yes |" in doc
        assert "| `get_obs(*, env_ids=None)` | yes |" in doc
        assert env.get_robot_description()[0]["name"] == "arx_x5"
        assert env.get_robot_description()[0]["control_mapping"][0]["path"] == "left_arm/joint_state"
        assert env.get_robot_description(env_ids=[1])[0]["name"] == "arx_x5"
        for bad_slot in (-1, 2, True):
            with pytest.raises(SandboxError) as exc:
                env.get_robot_description(env_ids=[bad_slot])
            assert exc.value.code is ErrorCode.INVALID_ACTION

        env.reset()
        with exam_view(env=env) as view:
            link_doc = view.get_doc()
            # The link was granted no calibration, so its camera rows offer none.
            for hidden in ("create_session", "reset(", "finish(", "`intrinsics` [3, 3]"):
                assert hidden not in link_doc
            assert "| `get_obs(env_ids=None)` | yes |" in link_doc
            assert "| `take_action(actions, env_ids=None)` | yes |" in link_doc
            assert "| `get_robot_description(env_ids=None)` | yes |" in link_doc
            assert "`active_env_ids`" in link_doc and "`active_env_ids()`" not in link_doc
        with exam_view(env=env, sensors=SensorConfig(calibration=True)) as view:
            assert "`intrinsics` [3, 3] and `extrinsics` [4, 4] (`T_base_cam`" in view.get_doc()
            robot = view.get_robot_description(env_ids=[1])[0]
            assert [row["path"] for row in robot["control_mapping"]] == [
                "left_arm/joint_state", "left_arm/ee_pose", "right_arm/joint_state", "right_arm/ee_pose",
            ]


def test_unknown_action_mode_never_becomes_a_zero_hold():
    spec = {"arm": {"joint_state": {"shape": [1], "mode": "absolut"}}}
    with pytest.raises(ValueError, match="mode"):
        hold_action({"state": {"arm": {"joint_state": [0.5]}}}, spec)
    with pytest.raises(ValueError, match="mode"):
        check_action_spec(spec)
