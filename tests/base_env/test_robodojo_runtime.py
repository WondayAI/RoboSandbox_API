"""Exercise the native adapter logic on CPU, substituting only the simulator imports."""

import signal
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from adapters.robodojo.env import DEFAULT_ROBODOJO_ROOT, RoboDojoEnv, _build_native_robodojo_runtime
from robosandbox_api import ErrorCode, SandboxError
from robosandbox_api.access import link_session


class _Task:
    def __init__(self, config, app):
        self.num_envs = 2
        self.dt = 0.004
        self.env_seed_list = [0, 0]
        self.interact = True
        self.sim_config = SimpleNamespace(decimation=1)
        self.scene_manager = Mock()
        layout = self.scene_manager.layout_manager
        layout.layout_valid = [True, True]
        layout.check_layout_stability.return_value = (True, [])
        self.robot_manager = Mock()
        self.robot_manager.robot_list = [
            SimpleNamespace(type="target", arm_name="arm", gripper_name="ee", ee_type="hand"),
            SimpleNamespace(type="support"),
        ]
        self.robot_manager.process_name.side_effect = lambda part: part + "_joint_state"
        self.robot_manager.get_joint.return_value = [np.zeros(6)] * 2
        self.reward_manager = Mock()
        self.reward_manager.get_reward.return_value = [0.0, 0.0]
        self.reward_manager.get_score.return_value = [0.0, 0.0]
        self.query_support_arm_traj = Mock()
        self.check_support_arm_stable = Mock()
        self.reward_action_context = Mock(return_value=nullcontext())
        self.render = Mock()
        self.sim_step = Mock()

    def reset(self, seed):
        self.native_seeds = list(seed)
        self.support_arm_action = [[], []]

    def step(self, meta_control_list):
        pass


class RoboDojoRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.seeds = Mock()
        self.seeds.return_value.get_seed_scene_info.side_effect = lambda index: {"layout": index}
        obs = Mock(collect_interval=2, collect_extrinsic_matrix=False)
        obs.get_obs.return_value = [{}, {}]
        modules = {
            "env.observation_manager.obs_manager": SimpleNamespace(ObsManager=Mock(return_value=obs)),
            "env.seed_manager.seed_manager": SimpleNamespace(SeedManager=self.seeds),
            "task.RoboDojo.task_registry": SimpleNamespace(load_task_class=lambda name: (name, _Task)),
        }
        with patch.dict(sys.modules, modules):
            self.runtime = _build_native_robodojo_runtime(
                Path.cwd(), "imitate_sorting_sequence", SimpleNamespace(eval_cfg={}), None
            )
        self.layout = self.runtime.scene_manager.layout_manager
        self.controls = self.runtime.robot_manager.control_manager
        self.controls.get_empty.side_effect = [[], [], [1]]
        self.action = {"arm": {"joint_state": np.ones(6)}, "ee": {"joint_state": [0.5]}}

    def test_seed_group_selects_layout_directory_and_indices_seed_the_native_task(self):
        rt = self.runtime
        rt.reset_batch([7, 7], layout_ids=[3, 4])
        self.assertEqual(self.seeds.call_args.args[0]["seed"], 7)
        self.assertEqual(rt.eval_seed, 7)
        self.assertEqual(rt.native_seeds, [3, 4])
        self.assertEqual(rt.end_flag, [False, False])
        self.layout.set_saved_layout.assert_has_calls([call(0, {"layout": 3}), call(1, {"layout": 4})])
        rt.reset_batch([7, 7], layout_ids=[5, 6])
        self.assertEqual(rt.native_seeds, [5, 6])
        self.seeds.return_value.init_eval.assert_called_once()

    def test_seed_only_reset_loads_saved_layouts_instead_of_empty_scenes(self):
        self.runtime.reset_batch([2, 5])
        self.assertTrue(self.layout.replay)
        self.assertEqual(self.runtime.eval_seed, 0)
        self.layout.set_saved_layout.assert_has_calls([call(0, {"layout": 2}), call(1, {"layout": 5})])

    def test_inconsistent_trajectory_groups_or_missing_layout_fail_before_reset(self):
        with self.assertRaises(SandboxError):
            self.runtime.reset_batch([0, 1], layout_ids=[0, 1])
        self.seeds.return_value.get_seed_scene_info.side_effect = [{"layout": 0}, None]
        with self.assertRaises(SandboxError) as error:
            self.runtime.reset_batch([0, 0], layout_ids=[0, 1])
        self.assertIs(error.exception.code, ErrorCode.RESET_FAILED)
        self.layout.set_saved_layout.assert_not_called()
        self.assertFalse(hasattr(self.runtime, "native_seeds"))

    def test_all_unstable_layouts_rejected_before_reward(self):
        for layouts, status in (([0, 1], (False, [])), ([4, None], (False, [0]))):
            self.layout.check_layout_stability.return_value = status
            with self.subTest(layouts=layouts), self.assertRaises(SandboxError) as error:
                self.runtime.reset_batch([0, 0], layout_ids=layouts)
            self.assertIs(error.exception.code, ErrorCode.RESET_FAILED)
            self.assertEqual(error.exception.details["unstable_envs"], [0, 1])
        self.runtime.reward_manager.init_state.assert_not_called()
        self.runtime.query_support_arm_traj.assert_not_called()
        self.layout.check_layout_stability.return_value = (True, [])
        self.runtime.reset_batch([0, 0], layout_ids=[5, None])
        self.runtime.query_support_arm_traj.assert_called_once_with(env_idx=0)
        self.assertEqual(self.runtime.success, [True, False])

    def test_native_warmup_precedes_initial_poses_rewards_and_support_motion(self):
        rt = self.runtime
        rt.run_reward = Mock()
        rt.get_score = Mock()
        rt.contact_monitor = Mock()
        history = Mock()
        for name, fn in (
            ("render", rt.render), ("step", rt.sim_step),
            ("capture", rt.obs_manager.render_for_capture), ("obs", rt.obs_manager.get_obs),
            ("clear", rt.contact_monitor.clear_buffers), ("origin", rt.robot_manager.set_origin_endpose),
            ("init", rt.robot_manager.set_robot_init_state), ("reward", rt.reward_manager.init_state),
            ("rules", rt.run_reward), ("score", rt.get_score), ("support", rt.query_support_arm_traj),
        ):
            history.attach_mock(fn, name)
        frames = rt.reset_batch([0, 0], layout_ids=[0, 1])
        expected = [call.render()] * 10
        for i in range(200):
            expected.append(call.step())
            if i % 5 == 0:
                expected.extend((call.capture(), call.obs()))
        expected.extend((
            call.clear(), call.origin(), call.init(), call.reward(), call.rules(), call.score(),
            call.support(env_idx=0), call.support(env_idx=1), call.capture(), call.obs(env_idx_list=[0, 1]),
        ))
        self.assertEqual(history.mock_calls, expected)
        self.assertEqual([f["sim_step"] for f in frames], [0, 0])

    def test_support_queue_follows_active_slot_and_physics_frames(self):
        rt = self.runtime

        def enqueue(env_idx):
            if not rt.support_arm_action[env_idx]:
                rt.support_arm_action[env_idx] = [{"support": 10 * env_idx + i} for i in range(3)]

        rt.query_support_arm_traj.side_effect = enqueue
        rt.reset_batch([0, 0], layout_ids=[0, 1])
        rt.step_batch([self.action], [1])
        ids, sequences = self.controls.push.call_args.args
        self.assertEqual(ids, [1])
        self.assertEqual([frame["support"] for frame in sequences[0]], [10, 11])
        self.assertEqual(rt.support_arm_action[1], [{"support": 12}])
        self.assertEqual(len(rt.support_arm_action[0]), 3)
        self.assertEqual(rt.query_support_arm_traj.call_args_list,
                         [call(env_idx=0), call(env_idx=1), call(env_idx=1)])
        rt.check_support_arm_stable.assert_called_once_with(env_idx=1)
        rt.reset_batch([0, 0], layout_ids=[2, 3])
        self.assertEqual(rt.support_arm_action[1], [{"support": 10}, {"support": 11}, {"support": 12}])

    def _open_adapter(self):
        # Use the native runtime with the first target of the checked dual-arm config.
        rt = self.runtime
        rt.robot_manager.robot_list[0].arm_name = "left_arm"
        rt.robot_manager.robot_list[0].gripper_name = "left_ee"
        env = RoboDojoEnv(native_factory=lambda *_: rt)
        self.addCleanup(env.close)
        env.create_session(tasks="imitate_sorting_sequence", num_envs=2, max_steps=2)
        self.dual = {f"{side}_{part}": target for side in ("left", "right")
                     for part, target in self.action.items()}
        self.controls.get_empty.side_effect = [[], [], [0]] * 4
        return env

    def test_unstable_layout_excluded_from_first_prediction_and_valid_only_mean(self):
        env = self._open_adapter()
        self.runtime.obs_manager.get_obs.return_value = {
            0: {"instruction": "invalid"}, 1: {"instruction": "healthy"}
        }
        self.layout.check_layout_stability.return_value = (True, [0])
        env.reset(seeds=[7, 7], layout_ids=[4, 5])
        self.runtime.query_support_arm_traj.assert_called_once_with(env_idx=1)
        self.runtime.reward_manager.get_reward.return_value = [1.0, 0.0]
        self.runtime.reward_manager.get_score.return_value = [100, 40]
        with link_session(env=env) as link:
            self.assertEqual(link.active_env_ids, [1])
            obs = link.get_obs(env_ids=link.active_env_ids)["observations"]
            self.assertEqual([o["instruction"] for o in obs], ["healthy"])
            result = link.take_action_chunk([[self.dual, self.dual]], env_ids=[1])
            self.assertTrue(link.is_done)
            self.assertEqual(result["executed_steps"], [0, 2])
        report = env.finish()
        self.assertEqual(report["dones"], [True, True])
        self.assertEqual(report["scores"], [0.0, 0.4])
        self.assertEqual(report["summary"]["invalid_env_ids"], [0])
        self.assertEqual(report["summary"]["mean_score"], 0.4)
        self.assertEqual(report["summary"]["by_task"]["imitate_sorting_sequence"]["count"], 1)
        self.assertEqual(report["summary"]["success_rate"], 0.0)
        self.runtime.reward_manager.get_reward.assert_called_with(final_check=True, env_idx_list=[1])
        self.layout.check_layout_stability.return_value = (True, [])
        env.reset(seeds=[7, 7], layout_ids=[6, 7])
        with link_session(env=env) as link:
            self.assertEqual(link.active_env_ids, [0, 1])

    def test_padding_and_layout_valid_flag_exclude_inactive_slots(self):
        env = self._open_adapter()
        env.reset(seeds=[7, 7], layout_ids=[9, None])
        self.assertEqual(self.runtime.native_seeds, [9, 9])
        self.assertEqual(self.runtime.end_flag, [False, True])
        self.assertEqual(env.get_obs()["dones"], [False, True])
        self.assertEqual(env.finish()["summary"]["invalid_env_ids"], [1])
        self.layout.layout_valid = [False, True]
        env.reset(seeds=[7, 7], layout_ids=[10, 11])
        self.assertEqual(env.get_obs()["dones"], [True, False])
        with self.assertRaises(SandboxError):
            env.reset(seeds=[7, 7], layout_ids=[None, None])

    def test_failed_support_motion_ends_only_bad_slot_and_clears_prior_progress(self):
        env = self._open_adapter()
        rt = self.runtime
        env.reset(seeds=[0, 0], layout_ids=[0, 1])
        rt.reward_manager.get_reward.return_value = [1.0, 1.0]
        rt.reward_manager.get_score.return_value = [100.0, 100.0]
        rt.check_support_arm_stable.side_effect = lambda env_idx: rt.mark_env_unstable(1) if env_idx == 1 else None
        with link_session(env=env) as link:
            first = link.take_action([self.dual, self.dual])
            self.assertEqual(first["executed"], [True, True])
            self.assertEqual(link.active_env_ids, [0])
            self.assertEqual(env.score()["scores"], [1.0, 0.0])
            rt.reward_manager.get_reward.assert_called_with(final_check=False, env_idx_list=[0])
            link.take_action([self.dual], env_ids=[0])
            self.assertTrue(link.is_done)
        self.assertEqual(self.controls.push.call_args.args[0], [0])
        report = env.finish()
        self.assertEqual(report["step_counts"], [2, 1])
        self.assertEqual(report["scores"], [1.0, 0.0])
        self.assertEqual(report["goal_success"], [True, False])
        self.assertEqual(report["summary"]["invalid_env_ids"], [1])
        self.assertEqual(report["summary"]["success_rate"], 1.0)
        # The only valid slot succeeded during step 1. No late terminal checks.
        rt.reward_manager.get_reward.assert_called_once_with(final_check=False, env_idx_list=[0])

    def test_native_failure_cannot_turn_into_a_late_invalid_sample(self):
        env = self._open_adapter()
        rt = self.runtime
        env.reset(seeds=[0, 0], layout_ids=[0, 1])
        rt.reward_manager.step.side_effect = lambda env_idx_list: rt.success.__setitem__(0, False)
        rt.reward_manager.get_score.return_value = [0, 5]
        with link_session(env=env) as link:
            link.take_action([self.dual, self.dual])
            self.assertEqual(link.active_env_ids, [0, 1])
            self.assertEqual(rt.end_flag, [True, False])
            rt.reward_manager.get_reward.assert_called_with(final_check=True, env_idx_list=[0])
            rt.support_arm_action[0] = [{"support": 5}]
            rt.check_support_arm_stable.reset_mock()
            rt.check_support_arm_stable.side_effect = lambda env_idx: rt.mark_env_unstable(0) if env_idx == 0 else None
            rt.reward_manager.get_score.return_value = [70, 5]
            link.take_action([self.dual, self.dual])
            self.assertTrue(link.is_done)
        rt.check_support_arm_stable.assert_called_once_with(env_idx=1)
        self.assertEqual(rt.support_arm_action[0], [{"support": 5}])
        report = env.finish()
        self.assertEqual(report["scores"], [0.0, 0.05])
        self.assertEqual(report["step_counts"], [2, 2])
        self.assertEqual(report["summary"]["invalid_env_ids"], [])
        self.assertEqual(report["summary"]["mean_score"], 0.025)
        self.assertEqual(report["summary"]["valid_count"], 2)

    def test_success_freezes_score_and_progress_but_keeps_public_horizon(self):
        env = self._open_adapter()
        rt = self.runtime
        env.reset(seeds=[0, 0], layout_ids=[0, 1])
        rt.reward_manager.get_reward.return_value = [1.0, 0.0]
        rt.reward_manager.get_score.return_value = [100.0, 40.0]
        env.take_action([self.dual, self.dual])
        self.assertEqual(rt.end_flag, [True, False])
        rt.reward_manager.get_reward.return_value = [0.0, 0.0]
        rt.reward_manager.get_score.return_value = [40.0, 40.0]
        env.take_action([self.dual, self.dual])
        report = env.finish()
        self.assertEqual(report["scores"], [1.0, 0.4])
        self.assertEqual(report["reward_breakdown"][0]["progress"], 1.0)
        self.assertEqual(report["step_counts"], [2, 2])
        rt.reward_manager.step.assert_called_with(env_idx_list=[1])
        env.reset(seeds=[0, 0], layout_ids=[2, 3])
        self.assertEqual(rt.end_flag, [False, False])
        self.assertEqual(env.score()["scores"], [0.0, 0.0])

    def test_final_checks_win_over_provisional_reward_at_step_limit(self):
        env = self._open_adapter()
        env.reset(seeds=[0, 0], layout_ids=[0, 1])
        self.runtime.reward_manager.get_reward.side_effect = [[0, 0], [1, 0], [0, 1]]
        env.take_action_chunk([[self.dual] * 2] * 2)
        self.assertEqual(env.finish()["scores"], [0.0, 1.0])
        self.assertEqual(self.runtime.reward_manager.get_reward.call_count, 3)

    def test_owner_final_check_mid_trial_does_not_freeze_unsuccessful_slots(self):
        env = self._open_adapter()
        env.reset(seeds=[0, 0], layout_ids=[0, 1])
        self.assertEqual(env.score(final_check=True)["scores"], [0.0, 0.0])
        self.runtime.reward_manager.get_reward.return_value = [1.0, 1.0]
        env.take_action([self.dual] * 2)
        self.assertEqual(env.score()["scores"], [1.0, 1.0])

    def test_bad_later_chunk_action_rejected_before_motion(self):
        env = self._open_adapter()
        env.reset(seeds=[0, 0], layout_ids=[0, 1])
        for bad in ({"bad": {}}, {**self.dual, "right_ee": {"joint_state": [np.nan]}}):
            with self.assertRaises(SandboxError) as error:
                env.take_action_chunk([[self.dual, self.dual], [self.dual, bad]])
            self.assertIs(error.exception.code, ErrorCode.INVALID_ACTION)
            self.assertEqual(env.get_obs()["step_counts"], [0, 0])
            self.controls.push.assert_not_called()

    def test_gripper_interpolates_command_or_first_measurement_and_clamps_mimic(self):
        rt = self.runtime
        robot = rt.robot_manager.robot_list[0]
        robot.ee_type = "gripper"
        robot.gripper_scale = [0.0, 1.0]
        robot.gripper_move = {"mimic": ["finger", -2.0, 0.1]}
        rt.obs_manager.collect_interval = 10
        rt.robot_manager.get_end_effector_real_val.return_value = {1: [0.0]}
        for commanded, target in [(None, 1.0), (0.5, -0.2)]:
            self.controls.get_last_commanded_gripper.return_value = commanded
            seq = rt._build_control_seq({"ee_joint_state": {"position": [target, 0.0]}}, 1)
            self.controls.get_last_commanded_gripper.assert_called_with(1, "ee_joint_state")
            expected = np.clip(np.r_[np.linspace(commanded or 0.0, target, 10)[1:], target], 0.0, 1.0)
            positions = np.array([frame["ee_joint_state"]["position"] for frame in seq])
            np.testing.assert_allclose(positions[:, 0], expected)
            np.testing.assert_allclose(positions[:, 1], -2.0 * expected + 0.1)
        rt.robot_manager.get_end_effector_real_val.assert_called_once_with(robot, env_idx_list=[1])

    def test_layout_inventory_matches_native_filename_filter_and_task_budget(self):
        with tempfile.TemporaryDirectory() as root:
            repo, assets = Path(root), Path(root) / "external"
            for name in ("env_cfg", "task"):
                (repo / name).symlink_to(DEFAULT_ROBODOJO_ROOT / name, target_is_directory=True)
            folder = assets / "Eval_Layout/RoboDojo/arx_x5/7"
            folder.mkdir(parents=True)
            for name in ("stack_bowls_01", "stack_bowls_45", "stack_bowls_bad", "stack_bowls_random_0"):
                (folder / (name + ".json")).touch()
            with RoboDojoEnv(repo_root=repo, native_evaluation=True, assets_root=assets) as env:
                with self.assertRaisesRegex(ValueError, "ROBODOJO_ASSETS_ROOT"):
                    env.evaluation_limits("stack_bowls", "arx_x5", 7)
                (repo / "Assets").symlink_to(assets, target_is_directory=True)
                self.assertEqual(env.evaluation_limits("stack_bowls", "arx_x5", 7), (25, 2))
                self.assertEqual(env.evaluation_limits("align_blocks", "arx_x5", 7), (50, 0))
                with self.assertRaises(FileNotFoundError):
                    env.evaluation_limits("stack_bowls", "arx_x5", 8)

    def _monitored_adapter(self):
        env = self._open_adapter()
        monitor = Mock()
        monitor.is_fatal.return_value = False
        monitor.get_broken_envs.return_value = set()
        env._physx_monitor = monitor
        env._native_evaluation = True
        rt = self.runtime
        rt.close = Mock()
        rt.check_physics = env._check_physics
        rt.robot_manager.get_real_endpose.return_value = {}
        for robot in rt.robot_manager.robot_list:
            robot.delta_matrix = np.eye(3)
        return env, monitor

    def test_physx_flags_active_slots_and_allows_retry_without_credit(self):
        env, monitor = self._monitored_adapter()
        env.reset(seeds=[0, 0], layout_ids=[0, None])
        rt = self.runtime
        rt.close.assert_not_called()
        monitor.get_broken_envs.return_value = {1, 9}
        env.take_action([self.dual], env_ids=[0])
        monitor.get_broken_envs.return_value = {0, 1, 9}
        with link_session(env=env) as link:
            with self.assertRaises(SandboxError) as error:
                link.take_action([self.dual], env_ids=[0])
            self.assertIs(error.exception.code, ErrorCode.SIMULATOR_CRASHED)
        self.assertEqual(env.consume_physx_error(), {"physx_broken_envs": [0], "unstable_envs": [1]})
        self.assertIsNone(env.consume_physx_error())
        env.abort()
        monitor.get_broken_envs.return_value = set()
        env.reset(seeds=[0, 0], layout_ids=[2, 3])
        rt.close.assert_called_once_with()
        self.assertEqual(monitor.reset.call_count, 2)
        self.assertEqual(env.get_obs()["step_counts"], [0, 0])
        self.assertEqual(env.get_obs()["dones"], [False, False])

    def test_mixed_fault_preserves_previously_excluded_layout(self):
        env, monitor = self._monitored_adapter()
        self.layout.check_layout_stability.return_value = (True, [0])
        env.reset(seeds=[0, 0], layout_ids=[7, 8])
        monitor.get_broken_envs.return_value = {0, 1}
        with self.assertRaises(SandboxError) as error:
            env.take_action([self.dual], env_ids=[1])
        self.assertEqual(error.exception.details, {"physx_broken_envs": [1], "unstable_envs": [0]})
        self.assertEqual(env.consume_physx_error(), error.exception.details)

    def test_physx_fatal_beats_broken_slot_on_setup_error(self):
        env, monitor = self._monitored_adapter()
        monitor.is_fatal.return_value = True
        monitor.get_broken_envs.return_value = {0}
        self.runtime.reset = Mock(side_effect=RuntimeError("GPU gone"))
        with self.assertRaises(SandboxError) as error:
            env.reset(seeds=[0, 0], layout_ids=[0, 1])
        self.assertIs(error.exception.code, ErrorCode.SIMULATOR_CRASHED)
        self.assertEqual(error.exception.details, {"physx_fatal": True})
        self.assertEqual(env.consume_physx_error(), {"physx_fatal": True})
        app = env._owned_app = Mock()
        # The supervisor replaces the process, so touching Kit is unsafe.
        env.close_session()
        env.close()
        self.runtime.close.assert_not_called()
        app.close.assert_not_called()
        monitor.restore_stdio.assert_called_once_with()
        monitor.shutdown.assert_called_once_with()

    def test_nonfinite_endpose_stops_before_reward_and_capture(self):
        env, monitor = self._monitored_adapter()
        env.reset(seeds=[0, 0], layout_ids=[0, 1])
        rt = self.runtime
        rt.obs_manager.get_obs.reset_mock()
        rt.robot_manager.get_real_endpose.return_value = {
            0: np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            1: np.full(7, np.nan),
        }
        with self.assertRaises(SandboxError) as error:
            env.take_action([self.dual, self.dual])
        self.assertIs(error.exception.code, ErrorCode.SIMULATOR_CRASHED)
        self.assertEqual(error.exception.details, {"physx_broken_envs": [1]})
        monitor.add_broken_envs.assert_called_once_with({1})
        rt.obs_manager.get_obs.assert_not_called()
        rt.reward_manager.step.assert_not_called()

    def test_nonfinite_initial_pose_stops_before_native_origin_conversion(self):
        env, monitor = self._monitored_adapter()
        rt = self.runtime
        rt.robot_manager.get_real_endpose.return_value = {0: np.full(7, np.nan)}
        with self.assertRaises(SandboxError) as error:
            env.reset(seeds=[0, 0], layout_ids=[0, 1])
        self.assertEqual(error.exception.details, {"physx_broken_envs": [0]})
        rt.robot_manager.set_origin_endpose.assert_not_called()
        monitor.add_broken_envs.assert_called_once_with({0})

    def test_bad_rotation_conversion_counts_as_broken_before_capture(self):
        env, monitor = self._monitored_adapter()
        env.reset(seeds=[0, 0], layout_ids=[0, 1])
        rt = self.runtime
        rt.robot_manager.get_real_endpose.return_value = {0: np.ones(7)}
        rt.robot_manager.robot_list[0].delta_matrix = np.eye(4)
        with self.assertRaises(SandboxError) as error:
            env.take_action([self.dual, self.dual])
        self.assertEqual(error.exception.details, {"physx_broken_envs": [0]})
        monitor.add_broken_envs.assert_called_once_with({0})

    def test_native_launcher_enables_camera_synchronization_and_restores_signal(self):
        def launch(**kwargs):
            self.assertEqual(kwargs["kit_args"], "--zero-delay")
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            return SimpleNamespace(app=Mock())

        modules = {
            "env.camera_manager.capture.render_sync": SimpleNamespace(zero_delay_kit_args=lambda: "--zero-delay"),
            "isaaclab.app": SimpleNamespace(AppLauncher=launch),
        }
        handler = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, handler)
        with patch.dict(sys.modules, modules), RoboDojoEnv(native_evaluation=True) as env:
            env._ensure_isaac_app()
            self.assertIs(signal.getsignal(signal.SIGTERM), handler)

    def test_native_evaluation_unsolved_ik_does_not_suppress_gripper(self):
        rt = self.runtime
        rt.native_evaluation = True
        rt.reset_batch([0, 0], layout_ids=[0, 1])
        rt.robot_manager.solve_ik.return_value = {"status": "Fail"}
        rt.step_batch([{**self.action, "arm": {"ee_pose": np.zeros(7)}}], [1])
        _, sequences = self.controls.push.call_args.args
        self.assertNotIn("arm_joint_state", sequences[0][0])
        self.assertEqual(sequences[0][0]["ee_joint_state"]["position"], [0.5])

    def test_all_failed_support_motions_yield_no_valid_trials(self):
        env = self._open_adapter()
        rt = self.runtime
        env.reset(seeds=[0, 0], layout_ids=[0, 1])
        rt.check_support_arm_stable.side_effect = rt.mark_env_unstable
        result = env.take_action([self.dual, self.dual])
        self.assertEqual(result["dones"], [True, True])
        report = env.finish()
        self.assertEqual(report["summary"]["invalid_env_ids"], [0, 1])
        self.assertEqual(report["summary"]["valid_count"], 0)
        rt.reward_manager.get_reward.assert_not_called()

    def test_random_task_uses_native_scene_limit_for_session_and_sim(self):
        seen = []

        def factory(task, bundle, params):
            seen.append((bundle["sim"]["scene"]["num_envs"], bundle["sim"]["seed"],
                         bundle["eval_cfg"]["num_envs"], params["num_envs"]))
            return self.runtime

        with RoboDojoEnv(native_factory=factory) as env:
            self.assertEqual(env.num_envs_limit("stack_bowls"), 10)
            self.assertEqual(env.num_envs_limit("stack_bowls_random", "arx_x5"), 5)
            session = env.create_session(tasks="stack_bowls_random", num_envs=9)
            self.assertEqual(session["num_envs"], 5)
            self.assertEqual(len(session["task_specs"]), 5)
            self.assertEqual(seen, [(5, [0] * 5, 5, 5)])
            with patch.object(env, "_load_config", return_value=({}, {"scene": {"clutter_env_limit": 3}})):
                self.assertEqual(env.num_envs_limit("stack_bowls_random"), 3)

    def test_failed_ik_in_last_slot_does_not_commit_any_motion(self):
        rt = self.runtime
        rt.reset_batch([0, 0], layout_ids=[0, 1])
        rt.sim_step.reset_mock()
        rt.support_arm_action[1] = [{"support": 1}]
        pose = {**self.action, "arm": {"ee_pose": np.zeros(7)}}
        for result in ({"status": "Fail"}, {"status": "Success", "joint_value": np.full(6, np.nan)}):
            with self.subTest(result=result):
                rt.robot_manager.solve_ik.return_value = result
                with self.assertRaises(SandboxError) as error:
                    rt.step_batch([self.action, pose], [1, 0])
                self.assertIs(error.exception.code, ErrorCode.INVALID_ACTION)
                self.assertEqual(error.exception.details, {"env_idx": 0, "arm": "arm"})
        self.controls.push.assert_not_called()
        rt.sim_step.assert_not_called()
        self.assertEqual(rt.support_arm_action[1], [{"support": 1}])

    def test_noninteractive_ik_success_sends_joint_targets(self):
        rt = self.runtime
        rt.interact = False
        rt.reset_batch([4, 7], layout_ids=[1, 0])
        rt.robot_manager.solve_ik.return_value = {"status": "Success", "joint_value": np.ones(6)}
        rt.step_batch([{**self.action, "arm": {"ee_pose": np.zeros(7)}}], [1])
        _, sequences = self.controls.push.call_args.args
        self.assertEqual(sequences[0][-1]["arm_joint_state"]["position"], [1.0] * 6)
        rt.query_support_arm_traj.assert_not_called()
        rt.check_support_arm_stable.assert_not_called()
