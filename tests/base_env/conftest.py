"""Run RoboDojo's actual EvalEnv on CPU with stand-ins for Isaac and assets."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml


class _Task:
    def __init__(self, config, app):
        self.bundle = config
        self.num_envs = n = config.sim.scene.num_envs
        self.dt = config.sim.dt
        self.env_seed_list = [0] * n
        self.step_lim = 200
        self.interact = config.eval_cfg.task_name == "imitate_sorting_sequence"
        self.sim = SimpleNamespace(_sim_step_counter=0)
        self.sim.unwrapped = self.sim
        self.contact_monitor = None
        self.scene_manager = Mock()
        layout = self.scene_manager.layout_manager
        layout.layout_valid = [True] * n
        layout.check_layout_stability.return_value = (True, [])
        self.scene_manager.env_origins = np.array([[7.0 * i, 0, 0] for i in range(n)])
        self.camera_manager = Mock()
        self.camera_manager.camera_names = [["cam_head"] for _ in range(n)]
        self.camera_manager.cameras = [[Mock()] for _ in range(n)]
        for i, (camera,) in enumerate(self.camera_manager.cameras):
            camera.get_world_pose.return_value = (self.scene_manager.env_origins[i] + [1, 2, 3], [1, 0, 0, 0])
        self.robot_manager = Mock()
        self.robot_manager.robot_list = [
            SimpleNamespace(type="target", arm_name=f"{side}_arm", gripper_name=f"{side}_ee",
                            ee_type="gripper", gripper_move={"sign": 1, "mimic": [0, -1, 0]}, gripper_scale=[0, 1])
            for side in ("left", "right")
        ]
        robot_dir = app / "Robots/x5"
        path = robot_dir / "robot_config.yml"
        info = yaml.safe_load(path.read_text()) if path.is_file() else {}
        for side, robot, mount in zip(("left", "right"), self.robot_manager.robot_list, config.robot.robots):
            robot.default_root_pos = mount.default_root_pos
            robot.arm_joints_name = info.get("arm_joints_name", [])
            robot.gripper_joints_name = info.get("gripper_joints_name", [])
            robot.base_link = "base_link" if info else ""
            robot.ee_link_name = info.get("ee_link", "")
            robot.urdf_path = str(robot_dir / info["urdf_path"]) if info else ""
            config.camera[f"cam_{side}_wrist"] = {"camera": {"type": "d435"}}
            if info:
                config.camera[f"cam_{side}_wrist"].camera.mount_link = "robot0/" + info["camera"][0]["link"]
        if self.interact:
            self.robot_manager.robot_list.append(SimpleNamespace(
                type="support", arm_name="support_arm0", gripper_name="support_ee0"))
        self.robot_manager.process_name.side_effect = lambda part: part + "_joint_state"
        self.robot_manager.get_joint.return_value = [np.zeros(6)] * n
        self.controls = self.robot_manager.control_manager
        self.controls.get_last_commanded_gripper.return_value = 0.0
        self.controls.get_empty.side_effect = lambda env_idx_list: [] if self.queue else env_idx_list
        self.controls.push.side_effect = lambda ids, seqs: setattr(self, "queue", list(seqs[0]))
        self.controls.pop.side_effect = lambda ids: self.queue.pop(0)
        self.reward_manager = Mock()
        self.reward_manager.get_reward.side_effect = lambda final_check, env_idx_list: [
            float(step >= 2) for step in self.take_action_cnt]
        self.reward_manager.get_score.side_effect = lambda reward_lst: [min(100, step * 50) for step in self.take_action_cnt]
        self.run_reward = Mock()
        self.get_score = Mock()
        self.query_support_arm_traj = Mock()
        self.check_support_arm_stable = Mock()
        self.reward_action_context = Mock(return_value=nullcontext())
        self.render = Mock()
        self.closed = False

    def sim_step(self, render=True):
        self.sim._sim_step_counter += 1

    def reset(self, seed, options=None):
        self.native_seeds = list(seed)
        self.support_arm_action = [[] for _ in seed]
        self.obs_manager.instruction = [f"Complete {self.task_name}"] * self.num_envs
        self.obs_manager.detailed_instruction = ["Line the blocks up along the table edge."] * self.num_envs
        self.obs_manager.get_obs.side_effect = lambda env_idx_list=(): {i: self.frame(i) for i in env_idx_list}

    def step(self, meta_control_list):
        pass

    def close(self):
        self.closed = True

    def frame(self, idx):
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        rgb[:, :8, 0] = 210
        rgb[:, 8:, 2] = 190
        camera = {"color": rgb, "shape": rgb.shape}
        vision = self.eval_cfg.observation.vision
        if vision.depth:
            camera["depth"] = np.full((16, 16), 2.0, dtype=np.float32)
        if vision.intrinsic_matrix:
            camera["intrinsic_matrix"] = np.eye(3)
        return {
            "instruction": self.obs_manager.instruction[idx],
            "extra_info": {"detailed_instruction": self.obs_manager.detailed_instruction[idx]},
            "vision": {"cam_head": camera},
            "state": {
                "left_arm_joint_state": np.full(6, self.take_action_cnt[idx], dtype=np.float32),
                "left_ee_pose": np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
                "left_ee_joint_state": [0.5],
                "right_arm_joint_state": np.zeros(6, dtype=np.float32),
                "right_ee_pose": np.array([-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
                "right_ee_joint_state": [0.5],
                "support_ee0_joint_state": [0.0],
            },
        }


@pytest.fixture
def dojo_cpu(monkeypatch):
    from adapters.robodojo.env import DEFAULT_ROBODOJO_ROOT, RoboDojoEnv

    monkeypatch.syspath_prepend(str(DEFAULT_ROBODOJO_ROOT))
    monkeypatch.setenv("ROBODOJO_RUN_ID", "sandbox-test")
    monkeypatch.setattr(RoboDojoEnv, "_launch", lambda self: self.assets)
    from env_cfg.camera.template import D435, GEMINI_345LG
    seeds = Mock()
    seeds.return_value.get_seed_scene_info.side_effect = lambda index: {"layout": index}
    for name, module in {
        "env.camera_manager.camera_manager": SimpleNamespace(REAL_MAP={"d435": D435, "Gemini_345Lg": GEMINI_345LG}),
        "env.observation_manager.obs_manager": SimpleNamespace(ObsManager=lambda **kw: Mock(collect_interval=10)),
        "env.seed_manager.seed_manager": SimpleNamespace(SeedManager=seeds),
        "task.RoboDojo.task_registry": SimpleNamespace(load_task_class=lambda name: (name, _Task)),
        "utils.cluttered_generator": SimpleNamespace(UnStableError=type("UnStableError", (Exception,), {})),
        "src.vlm_rubric.result_store": Mock(resume_simulator_details=Mock(return_value={})),
        "transforms3d": SimpleNamespace(),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return seeds
