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
from robosandbox_api.data_format.normalize import normalize_frames, normalize_task_spec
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
        assert env.get_robot_description()["name"] == "arx_x5"
        assert env.get_robot_description()["control_mapping"][0]["path"] == "left_arm/joint_state"
        assert env.get_robot_description(slot=1)["name"] == "arx_x5"
        for bad_slot in (-1, 2, True):
            with pytest.raises(SandboxError) as exc:
                env.get_robot_description(slot=bad_slot)
            assert exc.value.code is ErrorCode.INVALID_FRAME

        env.reset()
        with exam_view(env=env) as view:
            link_doc = view.get_doc()
            # The link was granted no calibration, so its camera rows offer none.
            for hidden in ("create_session", "reset(", "finish(", "`intrinsics` [3, 3]"):
                assert hidden not in link_doc
            assert "| `get_obs(env_ids=None)` | yes |" in link_doc
            assert "| `take_action(actions, env_ids=None)` | yes |" in link_doc
            assert "| `get_robot_description(slot=0)` | yes |" in link_doc
            assert "`active_env_ids`" in link_doc and "`active_env_ids()`" not in link_doc
        with exam_view(env=env, sensors=SensorConfig(calibration=True)) as view:
            assert "`intrinsics` [3, 3] and `extrinsics` [4, 4] (`T_base_cam`" in view.get_doc()
            robot = view.get_robot_description(slot=1)
            assert [row["path"] for row in robot["control_mapping"]] == [
                "left_arm/joint_state", "left_arm/ee_pose", "right_arm/joint_state", "right_arm/ee_pose",
            ]



# WonderSim's dialect: every action field of the robot, the schema of the requested
# action_type, its own unit and source names, and per-frame camera metadata.
POSE = ["x", "y", "z", "qw", "qx", "qy", "qz"]


def _declared(size, unit, **extra):
    """A field as WonderSim declares it."""
    return {"shape": [size], "dtype": "float64", "unit": unit, "mode": "absolute", **extra}


WONDERSIM_PARTS = {
    "left_arm": {
        "joint_state": _declared(2, "rad", frame="base", names=["j1", "j2"]),
        "ee_pose": _declared(7, "m+wxyz", frame="base", reference_link="left_base"),
        "tcp_pose": _declared(7, "m+wxyz", frame="base"),
    },
    "left_ee": {"joint_state": _declared(1, "normalized_0_1", frame="base")},
    "torso": {"joint_state": _declared(1, "m", names=["lift"])},
    "base": {"twist": _declared(3, "m/s+rad/s", frame="base", mode="velocity")},
}
SCHEMA_FIELDS = {
    "left_arm/joint_state": {"dim": 2, "dtype": "float32", "unit": "rad/m"},
    "left_arm/ee_pose": {
        "dim": 7, "dtype": "float32", "semantic": "end_effector_pose", "unit": "m+wxyz",
        "frame": "base", "representation": "pos_quat_wxyz",
    },
    "left_ee/joint_state": {
        "dim": 1, "dtype": "float32", "unit": "normalized_0_1", "bounds": [0.0, 1.0],
    },
    "torso/joint_state": {"dim": 2, "dtype": "float32", "unit": "rad/m"},
    "base/twist": {"dim": 3, "dtype": "float32", "unit": "m/s+rad/s", "frame": "base"},
}


def _schema(*paths):
    """The action_schema of one action_type whose fields are ``paths`` in flat-vector order."""
    return {
        "keys": {path: SCHEMA_FIELDS[path]["dim"] for path in paths},
        "fields": {path: SCHEMA_FIELDS[path] for path in paths},
    }


def test_wondersim_specs_become_the_session_action_fields():
    state = {
        "left_arm": {"ee_pose": {"shape": [7], "unit": "m+wxyz", "source": "simulation"}},
        "base": {"pose": {"shape": [7], "unit": "m+wxyz", "source": "simulation_gt"}},
    }
    # TaskSpec with the union of fields beside the schema of the requested mode.
    ee_paths = ["left_arm/ee_pose", "left_ee/joint_state", "base/twist"]
    described = normalize_task_spec({
        "metadata": {
            "state_spec": state,
            "action_spec": WONDERSIM_PARTS,
            "control_mapping": {"left_arm/tcp_pose": {"in_action": True, "unit": "m+wxyz"}},
        },
        "action_schema": _schema(*ee_paths),
    })
    metadata = described["metadata"]
    # get_robot_description() derives the control mapping from the converted specs.
    assert set(metadata) == {"state_spec", "action_spec"}
    assert spec_paths(metadata["action_spec"]) == ee_paths
    assert metadata["action_spec"]["left_arm"]["ee_pose"] == {
        "shape": [7], "dtype": "float64", "unit": "m", "frame": "base",
        "reference_link": "left_base", "mode": "absolute", "names": POSE,
    }
    assert metadata["action_spec"]["left_ee"]["joint_state"] == {
        "shape": [1], "dtype": "float64", "unit": "normalized", "frame": "base",
        "mode": "absolute", "bounds": [0.0, 1.0],
    }
    assert metadata["action_spec"]["base"]["twist"] == WONDERSIM_PARTS["base"]["twist"]
    assert metadata["state_spec"]["left_arm"]["ee_pose"] == {
        "shape": [7], "unit": "m", "source": "measured", "names": POSE,
    }
    assert metadata["state_spec"]["base"]["pose"]["source"] == "ground_truth"
    assert described["action_schema"] == _schema(*ee_paths)

    # create_session: the fields sit under "parts" beside controller settings.
    joint_paths = ["left_arm/joint_state", "left_ee/joint_state", "torso/joint_state"]
    wrapper = {"control_mode": "joint", "joint_groups": {"arm": [0, 1]}, "parts": WONDERSIM_PARTS}
    joint = normalize_task_spec({
        "metadata": {"action_spec": wrapper}, "action_schema": _schema(*joint_paths),
    })["metadata"]["action_spec"]
    check_action_spec(joint)
    assert spec_paths(joint) == joint_paths
    assert joint["left_arm"]["joint_state"]["names"] == ["j1", "j2"]
    # The schema sets the size, so a declaration of another size is not the action field.
    assert joint["torso"]["joint_state"] == {
        "shape": [2], "dtype": "float64", "unit": "rad/m", "mode": "absolute",
    }

    # Legacy assets declare no parts, so the schema describes each field.
    legacy = normalize_task_spec({
        "metadata": {"action_spec": {"control_mode": "joint"}},
        "action_schema": _schema("left_arm/ee_pose"),
    })["metadata"]["action_spec"]
    assert legacy == {"left_arm": {"ee_pose": {
        "shape": [7], "dtype": "float64", "unit": "m", "frame": "base", "mode": "absolute",
        "names": POSE,
    }}}
    # So does a slot that WonderSim could not describe, and its robot keeps its mobility.
    bare = normalize_task_spec({
        "task_name": "t", "is_mobile": True, "action_schema": _schema("left_arm/ee_pose"),
    })
    assert bare["metadata"] == {"robot_spec": {"is_mobile": True}, "action_spec": legacy}
    assert normalize_task_spec({"task_name": "t"}) == {"task_name": "t"}
    declared = {"robot_spec": {"name": "r", "is_mobile": False}}
    assert normalize_task_spec({"is_mobile": True, "metadata": declared})["metadata"] == declared

    # Specs already in the format pass through unchanged.
    with FakeRobotEnv() as env:
        spec = env._build_task_spec("align_blocks")
    assert normalize_task_spec(spec) == spec


def test_wondersim_frames_report_extrinsics_like_the_format():
    pose = np.array([
        [0.0, -1.0, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0],
    ])

    def frame(extrinsics, base_link="base_link"):
        return {
            "state": {},
            "vision": {"cam_head": {"extrinsics": pose.copy()}},
            "metadata": {
                "robot_spec": {"base_link": base_link},
                "state_spec": {"vision": {"cam_head": {"extrinsics": extrinsics}}},
            },
        }

    legacy = frame({"frame": "base", "convention": "opengl"})
    scene = frame({"frame": "env", "convention": "opencv"})
    shared = frame({"frame": "env", "convention": "opencv"}, base_link="env")
    plain = {"state": {}, "vision": {"cam_head": {"extrinsics": pose}}}
    result = normalize_frames({
        "observations": [legacy, scene, shared, plain],
        "infos": [{"final_observation": legacy, "seed": 1}, {}],
    })
    converted, dropped, kept, untouched = result["observations"]
    # OpenGL looks along -z with y up; OpenCV looks along +z with y down.
    opencv = converted["vision"]["cam_head"]["extrinsics"]
    np.testing.assert_allclose(opencv[:3, :3], pose[:3, :3] @ np.diag([1.0, -1.0, -1.0]))
    np.testing.assert_allclose(opencv[:3, 3], pose[:3, 3])
    declared = converted["metadata"]["state_spec"]["vision"]["cam_head"]["extrinsics"]
    assert declared == {"frame": "base", "convention": "opencv"}
    # The handler's frame is left as it was.
    assert legacy["metadata"]["state_spec"]["vision"]["cam_head"]["extrinsics"] == {
        "frame": "base", "convention": "opengl",
    }
    np.testing.assert_array_equal(legacy["vision"]["cam_head"]["extrinsics"], pose)
    # A pose from the scene origin is not a base-frame pose unless the base is the scene.
    assert "extrinsics" not in dropped["vision"]["cam_head"]
    assert "extrinsics" not in dropped["metadata"]["state_spec"]["vision"]["cam_head"]
    np.testing.assert_array_equal(kept["vision"]["cam_head"]["extrinsics"], pose)
    assert kept["metadata"] == shared["metadata"]
    assert untouched is plain
    final = result["infos"][0]["final_observation"]
    np.testing.assert_allclose(final["vision"]["cam_head"]["extrinsics"], opencv)
    assert result["infos"][0]["seed"] == 1 and result["infos"][1] == {}


def test_wondersim_extrinsics_must_come_from_the_link_the_camera_names():
    # Two separately mounted arms: the base frame is the scene, and each wrist camera is
    # measured from its arm's base link when that arm's pose is known.
    declared = {
        "cam_head": ({"frame": "env", "convention": "opencv"}, None),
        "cam_left_wrist": ({"frame": "env", "convention": "opencv"}, "left_base"),
        "cam_right_wrist": (
            {"frame": "base", "reference_link": "right_base", "convention": "opencv"},
            "right_base",
        ),
        "cam_chest": ({"frame": "base", "convention": "opencv"}, "chest_link"),
        "cam_top": ({"frame": "base"}, None),
        "cam_third_view": (None, None),
    }
    obs = {
        "vision": {name: {"extrinsics": np.eye(4)} for name in declared},
        "metadata": {
            "robot_spec": {"base_link": "env"},
            "camera_spec": {
                name: {"reference_link": link} if link else {}
                for name, (_, link) in declared.items()
            },
            "state_spec": {"vision": {
                name: {"extrinsics": extrinsics} if extrinsics else {"color": {}}
                for name, (extrinsics, _) in declared.items()
            }},
        },
    }
    frame = normalize_frames({"observations": [obs]})["observations"][0]
    calibrated = {name for name, camera in frame["vision"].items() if "extrinsics" in camera}
    # A scene pose of a camera that names its own link, a scene pose labeled with that
    # link, and a pose of unknown axes or origin are not the format's extrinsics.
    assert calibrated == {"cam_head", "cam_right_wrist"}
    vision = frame["metadata"]["state_spec"]["vision"]
    assert {name for name, spec in vision.items() if "extrinsics" in spec} == calibrated


def test_wondersim_frame_metadata_uses_the_format_names():
    obs = {
        "state": {"left_arm": {"ee_pose": np.zeros(7)}},
        "metadata": {
            "robot_spec": {"base_link": "base_link"},
            "state_spec": {
                "left_arm": {"ee_pose": {"shape": [7], "unit": "m+wxyz", "source": "simulation"}},
                "vision": {"cam_head": {"depth": {"unit": "m", "source": "simulation_estimated"}}},
                "privileged_info": {"object_poses": {"unit": "m+wxyz", "source": "simulation_gt"}},
            },
            "action_spec": {"control_mode": "joint", "parts": WONDERSIM_PARTS},
            "control_mapping": {"left_arm/ee_pose": {"in_action": True, "unit": "m+wxyz"}},
            "camera_links": {"cam_head": "head_link"},
        },
    }
    # Frames without cameras carry the same metadata.
    frame = normalize_frames({"observations": [obs]})["observations"][0]
    metadata = frame["metadata"]
    state = metadata["state_spec"]
    assert state["left_arm"]["ee_pose"] == {
        "shape": [7], "unit": "m", "source": "measured", "names": POSE,
    }
    assert state["vision"]["cam_head"]["depth"]["source"] == "estimated"
    assert state["privileged_info"]["object_poses"]["source"] == "ground_truth"
    # The session's action fields and control mapping are described once, by the task.
    assert set(metadata) == {"robot_spec", "state_spec", "camera_links"}
    assert obs["metadata"]["state_spec"]["left_arm"]["ee_pose"]["unit"] == "m+wxyz"
