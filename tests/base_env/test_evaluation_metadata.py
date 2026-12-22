"""Public per-slot policy configuration without simulator assets or model weights."""

from types import SimpleNamespace

import pytest

from adapters.robodojo.env import RoboDojoEnv
from adapters.robotwin.env import RoboTwinEnv
from robosandbox_api.access import link_session
from robosandbox_api.data_format import field_spec, pose_spec, robot_description
from tests.fake_env import FakeRobotEnv


def test_robodojo_describes_control_widths_even_without_joint_readings(dojo_cpu):
    with RoboDojoEnv() as env:
        env.create_session(tasks="align_blocks")
        native = env.env
        native.eval_cfg.observation.robot.joint_states = False
        native.robot_action_dim_info = {"arm_dim": [6], "ee_dim": [1]}
        native.robot_manager.robot_list = [SimpleNamespace(
            type="target", arm_name="arm", gripper_name="ee", arm_joints_name=[], default_root_pos=[0, 0, 0],
            gripper_joints_name=["finger1", "finger2"], base_link="base_link", ee_link_name="tip", urdf_path="",
        )]
        spec = env._task_spec(native.bundle)
    assert spec["bench_name"] == "RoboDojo" and spec["env_cfg_type"] == "arx_x5"
    assert "joint_state" not in spec["metadata"]["state_spec"]["arm"]
    assert spec["metadata"]["action_spec"]["arm"]["ee_pose"]["shape"] == [7]
    parts = robot_description(spec)["parts"]
    assert parts["arm"]["joint_dim"] == 6
    assert parts["ee"]["joint_names"] == ["finger1", "finger2"]
    assert parts["ee"]["control_dim"] == 1


@pytest.mark.parametrize(("requested", "expected", "width"), [
    (None, "aloha_agilex", 6),
    ("aloha-agilex", "aloha_agilex", 6),
    ("aloha_agilex", "aloha_agilex", 6),
    ("franka", "franka", 7),
])
def test_robotwin_reports_resolved_config_and_both_arms(tmp_path, requested, expected, width):
    cfg = tmp_path / "env_cfg/task_config"
    cfg.mkdir(parents=True)
    (cfg / "_eval_step_limit.yml").write_text("beat_block_hammer: 400")
    (cfg / "_camera_config.yml").write_text("D435: {h: 240, w: 320}")
    (cfg / "_embodiment_config.yml").write_text(
        "aloha-agilex: {file_path: robot}\nfranka: {file_path: franka}"
    )
    (cfg / "demo_clean.yml").write_text(
        "embodiment: [aloha-agilex]\ncamera: {head_camera_type: D435}"
    )
    (cfg.parent / "robot").mkdir()
    (cfg.parent / "robot/_robot_info.json").write_text(
        '{"aloha_agilex": {"arm_dim": [6, 6]}, "franka": {"arm_dim": [7, 7]}}'
    )
    with RoboTwinEnv(repo_root=tmp_path, assets_root=tmp_path) as env:
        spec = env._build_task_spec("beat_block_hammer", requested)
        parts = env._on_get_robot_description(spec, requested)["parts"]
    assert spec["bench_name"] == "RoboTwin" and spec["env_cfg_type"] == expected
    for side in ("left", "right"):
        assert parts[f"{side}_arm"]["joint_dim"] == width
        assert parts[f"{side}_ee"]["control_dim"] == 1


def test_link_exposes_only_public_evaluation_metadata_per_slot():
    class Provider(FakeRobotEnv):
        def _build_task_spec(self, task_name, *args, **kwargs):
            spec = super()._build_task_spec(task_name, *args, **kwargs)
            spec.update(
                bench_name="RoboDojo", env_cfg_type="arx_x5", seed=9, score=1,
                extensions={"private": "secret"},
            )
            parts = spec["metadata"]["robot_spec"]["parts"]
            parts["right_arm"].update(joint_dim=6, score=1)
            parts["right_ee"] = {"kind": "hand", "control_dim": 12, "extensions": {"seed": 1}}
            return spec

    with Provider() as owner:
        owner.create_session(tasks=["align_blocks", "cover_blocks"])
        owner.reset()
        with link_session(env=owner) as link:
            for slot, task in enumerate(("align_blocks", "cover_blocks")):
                spec = link.task_specs[slot]
                assert (spec["bench_name"], spec["task_name"]) == ("RoboDojo", task)
                assert spec["env_cfg_type"] == "arx_x5"
                assert {"seed", "score", "extensions"}.isdisjoint(spec)
                parts = link.get_robot_description(env_ids=[slot])[0]["parts"]
                assert parts["left_arm"]["joint_dim"] == 6
                assert parts["right_arm"]["joint_dim"] == 6
                assert "score" not in parts["right_arm"]
                assert parts["right_ee"] == {"kind": "hand", "control_dim": 12}


def test_legacy_joint_shape_fallback_uses_controls_and_does_not_mutate_specs():
    original = {
        "left_arm": {"kind": "arm", "joint_names": ["j1"]},
        "left_ee": {"kind": "gripper", "joint_names": ["f1", "f2"]},
        "right_arm": {"kind": "arm", "joint_names": ["j1"]},
    }
    metadata = {
        "robot_spec": {"parts": original},
        "action_spec": {
            "left_arm": {"ee_pose": pose_spec("base")},
            "left_ee": {"joint_state": field_spec(1)},
        },
        "state_spec": {
            "left_arm": {"joint_state": field_spec(6)},
            "left_ee": {"joint_state": field_spec(2)},
            "right_ee": {"joint_state": field_spec(12)},
        },
    }
    parts = robot_description({"metadata": metadata})["parts"]
    assert parts["left_arm"]["joint_dim"] == 6
    assert parts["left_ee"]["control_dim"] == 1
    assert parts["right_ee"]["control_dim"] == 12
    assert "joint_dim" not in parts["right_arm"]
    assert "joint_dim" not in original["left_arm"] and "right_ee" not in original
