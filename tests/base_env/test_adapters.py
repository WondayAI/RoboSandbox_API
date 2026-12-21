"""Tests for RoboTwin and RoboDojo submodule adapters (real configs + native fakes + RPC + isolation)."""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from adapters.robodojo import RoboDojoEnv, robodojo_obs_to_v2
from adapters.robotwin import RoboTwinEnv, action_to_robotwin_flat
from robosandbox_api import (
    SensorConfig,
    ErrorCode,
    SandboxEnv,
    SandboxError,
    action_dim,
    connect_rpc_async,
    hold_action,
    iter_fields,
)
from robosandbox_api.access import exam_view, issue_token_async, exam_view_async
from robosandbox_api.base_env.rpc import RpcEnvServer, ServerConfig


# ---------------------------------------------------------------------------
# Realistic native simulator test doubles (mirroring exact upstream methods)
# ---------------------------------------------------------------------------


def _joint_action(left_gripper: float = 1.0, right_gripper: float = 0.0) -> dict[str, Any]:
    """A two-arm ``joint`` action in Robot Data Format v2.0."""
    return {
        "left_arm": {"joint_state": np.zeros(6)},
        "left_ee": {"joint_state": [left_gripper]},
        "right_arm": {"joint_state": np.zeros(6)},
        "right_ee": {"joint_state": [right_gripper]},
    }

# RoboTwin reports world-to-camera OpenCV extrinsics: a quarter turn about z, then [1, 2, 3].
_WORLD_TO_CAM = np.array([[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.0, 3.0]])
# RoboTwin's default root pose of a one-body robot: 0.65 m toward -y, a quarter turn about z,
# with the quaternion left unnormalized as in its embodiment configs.
_ROOT_POSE = [0.0, -0.65, 0.0, 1.0, 0.0, 0.0, 1.0]


class UnStableError(RuntimeError):
    """Test double matching RoboTwin's UnStableError exception class name."""


class _FakeNativeRoboTwinTask:
    """Mimics third_party/RoboTwin/envs/_base_task.py surface including privileged hooks."""

    def __init__(
        self,
        task_name: str,
        *,
        step_delay_s: float = 0.0,
        force_mismatch_ep_num: int | None = None,
        raise_unstable: bool = False,
    ) -> None:
        self.task_name = task_name
        self.step_delay_s = step_delay_s
        self.force_mismatch_ep_num = force_mismatch_ep_num
        self.raise_unstable = raise_unstable
        self.eval_success = False
        self.take_action_cnt = 0
        self.ep_num: int | None = None
        self.closed = False
        self.close_env_calls: list[bool] = []
        self.setup_demo_calls: list[dict[str, Any]] = []
        self.custom_instruction: str | None = None
        self.last_action: np.ndarray | None = None
        self.last_action_type: str | None = None
        self.substeps_per_action: list[int] = []
        self._secret_oracle_actors = ["privileged_actor_handle"]

    def setup_demo(self, *, now_ep_num: int, seed: int, is_test: bool, **kwargs: Any) -> None:
        self.setup_demo_calls.append(
            {"now_ep_num": now_ep_num, "seed": seed, "is_test": is_test, "kwargs": kwargs}
        )
        if self.raise_unstable:
            raise UnStableError("object fell off table")
        self.ep_num = (
            self.force_mismatch_ep_num
            if self.force_mismatch_ep_num is not None
            else now_ep_num
        )
        self.eval_success = False
        self.take_action_cnt = 0
        self.substeps_per_action = []
        # Native setup loads the robot, whose root stays where its config places it.
        origin = SimpleNamespace(p=np.array(_ROOT_POSE[:3]), q=np.array(_ROOT_POSE[3:]))
        self.robot = SimpleNamespace(left_entity_origion_pose=origin)

    def set_instruction(self, text: str) -> None:
        self.custom_instruction = text

    def get_instruction(self) -> str:
        return self.custom_instruction or f"Use the hammer on the block ({self.task_name})"

    def play_once(self) -> str:
        return "PRIVILEGED_EXPERT_TRAJECTORY"

    def get_obs(self) -> dict[str, Any]:
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        rgb[:, :8, 0] = 220  # Distinct red band for RGB preservation check
        rgb[:, 8:, 2] = 180
        depth = np.full((16, 16), 1250.0)  # millimeters, as native get_depth()
        intr = np.eye(3)
        extr = _WORLD_TO_CAM.copy()
        cam_payload = {
            "rgb": rgb,
            "depth": depth,
            "intrinsic_cv": intr,
            "extrinsic_cv": extr,
        }
        return {
            "observation": {
                "head_camera": dict(cam_payload),
                "left_camera": dict(cam_payload),
                "right_camera": dict(cam_payload),
            },
            "joint_action": {
                "left_arm": np.full(6, float(self.take_action_cnt), dtype=np.float32),
                "left_gripper": 0.8,
                "right_arm": np.zeros(6, dtype=np.float32),
                "right_gripper": 0.2,
            },
            "endpose": {
                "left_endpose": np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "right_endpose": np.array([-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            },
        }

    SUBSTEPS = 4

    def take_action(self, flat_action: np.ndarray, action_type: str = "qpos") -> None:
        # Mirrors native take_action: refuse actions at the step limit or after a
        # success, check success after every sub-step and stop at the first one.
        if self.take_action_cnt == getattr(self, "step_lim", None) or self.eval_success:
            return
        if self.step_delay_s > 0:
            time.sleep(self.step_delay_s)
        self.last_action = np.asarray(flat_action, dtype=np.float32)
        self.last_action_type = action_type
        self.take_action_cnt += 1
        self.substeps_per_action.append(0)
        for _ in range(self.SUBSTEPS):
            self.substeps_per_action[-1] += 1
            if self.check_success():
                self.eval_success = True
                return

    def check_success(self) -> bool:
        # The task completes midway through the second action and stays complete.
        return self.take_action_cnt > 2 or (
            self.take_action_cnt == 2
            and bool(self.substeps_per_action)
            and self.substeps_per_action[-1] >= 2
        )

    def close_env(self, clear_cache: bool = False) -> None:
        self.closed = True
        self.close_env_calls.append(bool(clear_cache))


class _FakeNativeRoboDojoRuntime:
    """Mimics RoboDojo TaskEnv + ObsManager + RewardManager runtime."""

    def __init__(self, task_name: str, num_envs: int, *, step_delay_s: float = 0.0) -> None:
        self.task_name = task_name
        self.num_envs = num_envs
        self.step_delay_s = step_delay_s
        self.steps = [0] * num_envs
        self.closed = False
        self.last_seeds: list[int] | None = None
        self.last_layout_ids: list[str | int] | None = None
        self._secret_physx_prim = "privileged_physx_prim"

    def _frame(self, idx: int) -> dict[str, Any]:
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        rgb[:, :8, 0] = 210
        rgb[:, 8:, 2] = 190
        return {
            "data_format_version": "v1.0",
            "instruction": f"Complete {self.task_name}",
            "extra_info": {"detailed_instruction": "Line the blocks up along the table edge."},
            "sim_step": 10 * self.steps[idx],
            "vision": {
                "cam_head": {
                    "color": rgb,
                    "shape": rgb.shape,
                    "depth": np.full((16, 16), 2.0, dtype=np.float32),
                    "intrinsic_matrix": np.eye(3),
                    "extrinsic_matrix": np.eye(4),
                }
            },
            "state": {
                "left_arm_joint_state": np.full(6, float(self.steps[idx]), dtype=np.float32),
                "left_ee_pose": np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
                "left_ee_joint_state": [0.5],
                "right_arm_joint_state": np.zeros(6, dtype=np.float32),
                "right_ee_pose": np.array([-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
                "right_ee_joint_state": [0.5],
                "support_ee0_joint_state": [0.0],
            },
        }

    def reset_batch(
        self, seeds: list[int], layout_ids: list[str | int] | None = None
    ) -> list[dict[str, Any]]:
        self.last_seeds = list(seeds)
        self.last_layout_ids = list(layout_ids) if layout_ids is not None else None
        self.steps = [0] * self.num_envs
        return [self._frame(i) for i in range(self.num_envs)]

    def step_batch(
        self, actions: list[dict[str, dict[str, np.ndarray]]], active_ids: list[int]
    ) -> tuple[list[dict[str, Any]], list[float], list[float]]:
        self.last_actions = actions
        if self.step_delay_s > 0:
            time.sleep(self.step_delay_s)
        for idx in active_ids:
            self.steps[idx] += 1
        rewards = [1.0 if self.steps[i] >= 2 else 0.0 for i in range(self.num_envs)]
        progress = [min(1.0, self.steps[i] * 0.5) for i in range(self.num_envs)]
        return [self._frame(i) for i in range(self.num_envs)], rewards, progress

    def evaluate_final(self, env_ids: list[int]) -> tuple[list[float], list[float]]:
        rewards = [1.0 if self.steps[i] >= 2 else 0.0 for i in env_ids]
        progress = [min(1.0, self.steps[i] * 0.5) for i in env_ids]
        return rewards, progress

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# RoboTwin adapter tests (backed by real third_party/RoboTwin YAML configs)
# ---------------------------------------------------------------------------


class _EvaluationTwin(_FakeNativeRoboTwinTask):
    """Exercise the native expert/setup lifecycle without loading SAPIEN."""

    def setup_demo(self, **kwargs: Any) -> None:
        super().setup_demo(**kwargs)
        self.closed = False
        self.plan_success = True
        self.expert = False
        self.custom_instruction = None
        self.seed = kwargs["seed"]
        if self.seed == 12 or (self.seed == 16 and len(self.setup_demo_calls) == 6):
            raise UnStableError("unstable scene")

    def play_once(self) -> dict[str, Any]:
        self.expert = True
        if self.seed == 13:
            raise RuntimeError("expert failed")
        self.plan_success = self.seed != 14
        return {"info": {"{A}": "020_hammer/base0", "{a}": "left"}}

    def check_success(self) -> bool:
        if self.expert:
            return self.seed != 15
        return super().check_success()

    def get_obs(self) -> dict[str, Any]:
        assert not self.expert and not self.closed
        return super().get_obs()


@pytest.mark.parametrize("config,split", [("demo_clean", "seen"), ("demo_randomized", "unseen")])
def test_robotwin_native_evaluation_selects_replayable_seeds_and_scene_prompts(config, split) -> None:
    import random
    import runpy

    native = _EvaluationTwin("beat_block_hammer")
    with RoboTwinEnv(
        task_config=config, native_evaluation=True, native_num_episodes=2, native_factory=lambda _: native,
    ) as env:
        env.create_session(tasks=native.task_name, terminate_on_success=True)
        generator = env._repo_root / "description" / "utils" / "generate_episode_instructions.py"
        generate = runpy.run_path(str(generator))["generate_episode_descriptions"]
        for episode, seed in enumerate([17, 18]):
            result = env.reset(seeds=[12] if not episode else None)
            assert result["seeds"] == [seed]
            assert native.ep_num == episode
            expected = generate(native.task_name, [{"{A}": "020_hammer/base0", "{a}": "left"}], 2, seed=seed)
            text = random.Random(f"{seed}:select").choice(expected[0][split])
            assert env.get_obs()["observations"][0]["instruction"] == native.custom_instruction == text
            assert env.take_action([_joint_action()])["dones"] == [False]
            assert env.get_obs()["observations"][0]["instruction"] == text
            assert env.take_action([_joint_action()])["dones"] == [True]
            assert env.finish()["scores"] == [1.0]
        assert [c["seed"] for c in native.setup_demo_calls] == [12, 13, 14, 15, 16, 16, 17, 17, 18, 18]
        assert all(c["kwargs"]["eval_mode"] for c in native.setup_demo_calls)
        assert [c["now_ep_num"] for c in native.setup_demo_calls] == [0] * 8 + [1] * 2
    assert len(native.close_env_calls) == len(native.setup_demo_calls)


def test_robotwin_native_evaluation_bounds_expert_retries() -> None:
    native = _FakeNativeRoboTwinTask("beat_block_hammer", raise_unstable=True)
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name, terminate_on_success=True)
        with pytest.raises(SandboxError, match="exhausted") as err:
            env.reset(seeds=[51])
        assert err.value.code is ErrorCode.RESET_FAILED
        assert [c["seed"] for c in native.setup_demo_calls] == list(range(51, 101))
    assert len(native.close_env_calls) == 50


@pytest.mark.parametrize("failures", [1, 5])
def test_robotwin_native_evaluation_limits_first_frame_retries(failures: int) -> None:
    native = _EvaluationTwin("beat_block_hammer")
    get_obs = native.get_obs

    def capture() -> dict[str, Any]:
        if native.seed < 17 + failures:
            raise RuntimeError("renderer failed")
        return get_obs()

    native.get_obs = capture  # type: ignore[method-assign]
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name)
        if failures == 1:
            assert env.reset(seeds=[17])["seeds"] == [18]
        else:
            with pytest.raises(SandboxError, match="5 consecutive"):
                env.reset(seeds=[17])
            assert native.closed
            assert native.seed == 21
        assert native.ep_num == 0


def test_robotwin_native_evaluation_falls_back_to_task_name_without_candidates() -> None:
    native = _EvaluationTwin("beat_block_hammer")
    native.play_once = lambda: {"info": {"{unknown}": "bad"}}  # type: ignore[method-assign]
    native.check_success = lambda: True  # type: ignore[method-assign]
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name, terminate_on_success=True)
        env.reset(seeds=[17])
        assert native.custom_instruction == native.task_name
        assert env.get_obs()["observations"][0]["instruction"] == native.task_name


@pytest.mark.parametrize("config", ["demo_clean", "demo_randomized"])
@pytest.mark.parametrize("profile", ["arx_x5", "ARX-X5", "aloha_agilex"])
def test_robotwin_native_profile_does_not_replace_task_embodiment(config, profile) -> None:
    native = _EvaluationTwin("beat_block_hammer")
    with RoboTwinEnv(task_config=config, native_evaluation=True, native_factory=lambda _: native) as env:
        spec = env.create_session(tasks=native.task_name, env_cfg_type=profile)["task_specs"][0]
        assert spec["env_cfg_type"] == "aloha_agilex"
        assert spec["metadata"]["requested_profile"] == profile.lower().replace("-", "_")
        assert spec["metadata"]["robot_spec"]["name"] == "aloha-agilex"
        assert env.get_robot_description()[0]["name"] == "aloha-agilex"
        env.reset(seeds=[17])
        assert [c["kwargs"]["embodiment"] for c in native.setup_demo_calls] == [["aloha-agilex"]] * 2


@pytest.mark.parametrize("profile", ["franka", "missing_robot", "../arx_x5"])
def test_robotwin_native_profile_must_match_arm_and_gripper_sizes(profile) -> None:
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: pytest.fail("unexpected launch")) as env:
        with pytest.raises(SandboxError) as err:
            env.create_session(tasks="beat_block_hammer", env_cfg_type=profile)
        assert err.value.code is ErrorCode.INVALID_FRAME


def test_robotwin_native_expert_search_interrupts_before_next_seed() -> None:
    native = _EvaluationTwin("beat_block_hammer")

    def stop():
        if native.expert:
            raise InterruptedError("cancelled")

    native.expert = False
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native, check_stop=stop) as env:
        env.create_session(tasks=native.task_name)
        with pytest.raises(InterruptedError, match="cancelled"):
            env.reset(seeds=[14])
        assert [c["seed"] for c in native.setup_demo_calls] == [14]
        assert native.closed


def test_robotwin_native_first_action_failure_aborts_and_reuses_episode_number() -> None:
    native = _EvaluationTwin("beat_block_hammer")
    original = native.take_action

    def fail_first(*args):
        if native.seed == 17:
            raise RuntimeError("simulator unavailable")
        original(*args)

    native.take_action = fail_first
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name, max_steps=2)
        env.reset(seeds=[17])
        with pytest.raises(SandboxError) as err:
            env.take_action([_joint_action()])
        assert err.value.code is ErrorCode.SIMULATOR_CRASHED
        assert err.value.details == {"retry_seed": True}
        assert native.closed and native.close_env_calls[-1]
        env.abort()
        assert env.consume_retry_seed() == 17
        assert env.consume_retry_seed() is None
        assert env.reset()["seeds"] == [18]
        assert native.ep_num == 0
        env.take_action_chunk([[_joint_action()] * 2])
        assert env.finish()["scores"] == [1.0]
        env.reset()
        assert native.ep_num == 1


def test_robotwin_native_capture_and_first_action_share_retry_cap() -> None:
    native = _EvaluationTwin("beat_block_hammer")
    original = native.get_obs

    def capture():
        if native.seed < 21:
            raise RuntimeError("camera error")
        return original()

    def fail(*args):
        raise RuntimeError("simulator failure")

    native.get_obs = capture
    native.take_action = fail
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name)
        assert env.reset(seeds=[17])["seeds"] == [21]
        with pytest.raises(SandboxError, match="5 consecutive") as err:
            env.take_action([_joint_action()])
        assert not err.value.retryable
        assert env.consume_retry_seed() is None


@pytest.mark.asyncio
async def test_robotwin_native_retry_is_confirmed_by_owner_over_rpc() -> None:
    from robosandbox_api.access import link_session_async, revoke_token_async

    native = _EvaluationTwin("beat_block_hammer")
    original = native.take_action

    def fail(*args):
        raise RuntimeError("first motion fault")

    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        server = RpcEnvServer(env, ServerConfig(host="127.0.0.1", port=0, auth_token="ctrl"))
        await server.start()
        try:
            async with connect_rpc_async(server.url, auth_token="ctrl") as owner:
                session = await owner.create_session(
                    tasks=native.task_name, env_cfg_type="arx_x5", max_steps=2,
                )
                assert session["task_specs"][0]["metadata"]["requested_profile"] == "arx_x5"
                await owner.reset(seeds=[17])
                native.take_action = fail
                grant = await issue_token_async(owner)
                async with await link_session_async(auth=grant) as link:
                    with pytest.raises(SandboxError) as err:
                        await link.take_action([_joint_action()])
                    assert err.value.code is ErrorCode.SIMULATOR_CRASHED
                    assert not err.value.details
                await revoke_token_async(owner, grant.grant_id)
                assert env.consume_retry_seed() == 17
                await owner.abort()
                native.take_action = original
                await owner.reset(seeds=[18])
                async with await link_session_async(auth=await issue_token_async(owner)) as link:
                    await link.take_action_chunk([[_joint_action()] * 2])
                assert (await owner.finish())["scores"] == [1.0]
                assert native.ep_num == 0
        finally:
            await server.stop()


@pytest.mark.parametrize("failure_step,expected", [(2, 0.0), (3, 1.0)])
def test_robotwin_native_rollout_fault_keeps_verdict_and_public_horizon(failure_step, expected) -> None:
    native = _EvaluationTwin("beat_block_hammer")
    original = native.take_action
    calls = []

    def fail(*args):
        calls.append(native.take_action_cnt)
        if len(calls) == failure_step:
            raise RuntimeError("scene failed")
        original(*args)

    native.take_action = fail
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name, max_steps=4)
        env.reset(seeds=[17])
        env.take_action_chunk([[_joint_action()] * 4])
        report = env.finish()
        assert len(calls) == failure_step
        assert native.closed
        assert report["scores"] == [expected]
        assert report["step_counts"] == [4]
        assert env.consume_retry_seed() is None


def test_robotwin_native_success_survives_a_fault_in_the_same_motion() -> None:
    native = _EvaluationTwin("beat_block_hammer")

    def act(*args):
        native.take_action_cnt = 3
        assert not native.check_success()  # Hidden until the owner asks for the score.
        raise RuntimeError("physics failed after the winning substep")

    native.take_action = act
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name, max_steps=3)
        env.reset(seeds=[17])
        env.take_action_chunk([[_joint_action()] * 3])
        assert env.consume_retry_seed() is None
        assert env.finish()["scores"] == [1.0]


@pytest.mark.parametrize("max_steps", [1, 3])
def test_robotwin_native_does_not_require_a_terminal_frame(max_steps) -> None:
    native = _EvaluationTwin("beat_block_hammer")
    original = native.get_obs
    reads = []

    def capture():
        reads.append(native.take_action_cnt)
        if native.take_action_cnt:
            raise RuntimeError("renderer failed")
        return original()

    native.get_obs = capture
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name, max_steps=max_steps)
        env.reset(seeds=[17])
        invalid = _joint_action()
        invalid["left_arm"]["joint_state"][0] = np.nan
        with pytest.raises(SandboxError) as err:
            env.take_action([invalid])
        assert err.value.code is ErrorCode.INVALID_ACTION
        assert env.consume_retry_seed() is None
        env.take_action_chunk([[_joint_action()] * max_steps])
        assert reads == ([0] if max_steps == 1 else [0, 1])
        assert env.finish()["scores"] == [0.0]


def test_robotwin_native_evaluation_uses_rollout_verdict_only() -> None:
    native = _EvaluationTwin("beat_block_hammer")
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name, terminate_on_success=True, max_steps=1)
        env.reset(seeds=[17])
        assert env.take_action([_joint_action()])["dones"] == [True]
        assert not native.eval_success
        native.check_success = lambda: True  # type: ignore[method-assign]
        assert env.finish()["scores"] == [0.0]


def test_robotwin_native_evaluation_fixed_length_exam_hides_success() -> None:
    from robosandbox_api.access import link_session

    native = _EvaluationTwin("beat_block_hammer")
    with RoboTwinEnv(native_evaluation=True, native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name, env_cfg_type="arx_x5", max_steps=3)
        env.reset(seeds=[17])
        with link_session(env=env) as link:
            assert link.instructions == (native.custom_instruction,)
            assert link.initial_obs()[0]["instruction"] == native.custom_instruction
            for step in (1, 2, 3):
                result = link.take_action([_joint_action()])
                assert result["dones"] == [step == 3]
                assert result["executed"] == [True]
                assert not {"goal_success", "scores", "rewards"} & result.keys()
        assert native.substeps_per_action == [native.SUBSTEPS] * 3
        assert env.finish()["scores"] == [1.0]


def test_robotwin_missing_embodiment_fails_before_simulator_import(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2] / "third_party" / "RoboTwin"
    (tmp_path / "env_cfg").symlink_to(root / "env_cfg", target_is_directory=True)
    with RoboTwinEnv(repo_root=tmp_path, native_evaluation=True) as env:
        with pytest.raises(FileNotFoundError, match="assets/embodiments/aloha-agilex/config.yml"):
            env.create_session(tasks="beat_block_hammer", env_cfg_type="arx_x5")


def test_robotwin_chunk_validates_all_arm_pairs_before_the_first_step() -> None:
    native = _FakeNativeRoboTwinTask("beat_block_hammer")
    with RoboTwinEnv(native_factory=lambda _: native) as env:
        env.create_session(tasks=native.task_name)
        env.reset(seeds=[17])
        mixed = _joint_action()
        mixed["right_arm"] = {"ee_pose": [0, 0, 0, 1, 0, 0, 0]}
        with pytest.raises(SandboxError, match="same control field"):
            env.take_action_chunk([[_joint_action(), mixed]])
        assert native.take_action_cnt == 0
        assert env.get_obs()["step_counts"] == [0]


@pytest.mark.parametrize("requested", ["ARX-X5", "arx_x5", "ARX_X5", "ArX-x5"])
def test_robotwin_resolves_embodiment_aliases_before_native_setup(requested: str) -> None:
    native = _FakeNativeRoboTwinTask("beat_block_hammer")
    with RoboTwinEnv(native_factory=lambda _: native) as env:
        session = env.create_session(tasks=native.task_name, env_cfg_type=requested)
        spec = session["task_specs"][0]
        assert spec["env_cfg_type"] == "arx_x5"
        assert spec["metadata"]["robot_spec"]["name"] == "ARX-X5"
        # The checkout's arx_x5.yml maps to dual_x5 even without simulator assets.
        assert action_dim(spec["metadata"]["action_spec"]) == 14
        assert env.get_robot_description()[0]["name"] == "ARX-X5"
        env.reset(seeds=[42])
        assert native.setup_demo_calls[0]["kwargs"]["embodiment"] == ["ARX-X5"]


def test_robotwin_rejects_unknown_robot_before_native_setup() -> None:
    with RoboTwinEnv(native_factory=lambda _: pytest.fail("unexpected native launch")) as env:
        with pytest.raises(SandboxError, match="missing_robot") as err:
            env.create_session(tasks="beat_block_hammer", env_cfg_type="missing_robot")
        assert err.value.code is ErrorCode.INVALID_FRAME


def test_robotwin_real_submodule_discovery_and_lifecycle() -> None:
    created: list[_FakeNativeRoboTwinTask] = []

    def _factory(task_name: str) -> _FakeNativeRoboTwinTask:
        inst = _FakeNativeRoboTwinTask(task_name)
        created.append(inst)
        return inst

    with RoboTwinEnv(native_factory=_factory) as env:
        assert isinstance(env, SandboxEnv)
        caps = env.capabilities()
        assert caps["backend"] == "robotwin"
        assert caps["max_slots"] == 1
        assert caps["supports_heterogeneous_tasks"] is False
        assert caps["supports_independent_reset"] is False
        assert "beat_block_hammer" in caps["task_ids"]
        assert len(caps["task_ids"]) >= 40

        spec = env._build_task_spec("beat_block_hammer")
        assert spec["data_format_version"] == "v2.0"
        assert spec["max_steps"] == 400
        meta = spec["metadata"]
        assert list(meta["camera_spec"]) == ["cam_head", "cam_left_wrist", "cam_right_wrist"]
        assert meta["camera_spec"]["cam_head"]["shape"] == [240, 320, 3]  # D435 in demo_clean
        assert meta["robot_spec"]["name"] == "aloha-agilex"
        assert "action_type" not in spec
        assert action_dim(meta["action_spec"]) == 14
        ee_pose = meta["action_spec"]["left_arm"]["ee_pose"]
        assert ee_pose["frame"] == "base" and ee_pose["mode"] == "absolute"
        assert ee_pose["names"] == ["x", "y", "z", "qw", "qx", "qy", "qz"]
        state = meta["state_spec"]
        assert state["left_arm"]["joint_state"]["unit"] == "rad"
        assert state["left_arm"]["joint_state"]["source"] == "commanded"
        assert state["left_ee"]["joint_state"]["bounds"] == [0.0, 1.0]
        assert state["left_arm"]["ee_pose"]["frame"] == "base"
        # One body: the base is its URDF root link, which needs the robot assets.
        assert "base_link" not in meta["robot_spec"]

        # Reject multi-slot / heterogeneous requests honestly.
        with pytest.raises(SandboxError) as cap_err:
            env.create_session(tasks="beat_block_hammer", num_envs=2)
        assert cap_err.value.code is ErrorCode.CAPACITY_EXCEEDED

        with pytest.raises(SandboxError) as het_err:
            env.create_session(tasks={"beat_block_hammer": 1, "click_bell": 1})
        assert het_err.value.code is ErrorCode.UNSUPPORTED_OPERATION

        # Single-slot train lifecycle.
        sess = env.create_session(tasks="beat_block_hammer", terminate_on_success=True)
        assert sess["num_envs"] == 1
        rst = env.reset(seeds=[42])
        assert rst["seeds"] == [42]
        obs0 = env.get_obs()["observations"][0]
        assert set(obs0["vision"].keys()) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
        assert obs0["state"]["left_arm"]["joint_state"].shape == (6,)
        assert obs0["state"]["left_arm"]["ee_pose"].shape == (7,)
        assert obs0["state"]["right_ee"]["joint_state"].tolist() == [0.2]
        assert sorted(obs0["time"]) == ["timestamp_ns"]
        for part, name, field in iter_fields(state):
            value = obs0["state"][part][name]
            assert field["shape"] == list(value.shape)
            assert field["dtype"] == str(value.dtype)
        # Holding still is an absolute target equal to the current readings.
        action_spec = sess["task_specs"][0]["metadata"]["action_spec"]
        assert hold_action(obs0, action_spec)["left_ee"]["joint_state"].tolist() == [0.8]

        res1 = env.take_action([_joint_action(left_gripper=1.0, right_gripper=0.0)])
        assert res1["step_counts"] == [1]
        assert res1["dones"] == [False]
        assert created[0].last_action_type == "qpos"
        # Native order: left arm, left gripper, right arm, right gripper.
        assert created[0].last_action is not None and created[0].last_action.shape == (14,)
        assert created[0].last_action[6] == 1.0 and created[0].last_action[13] == 0.0
        assert "action_timestamp_ns" in env.get_obs()["observations"][0]["time"]
        act = _joint_action()

        res2 = env.take_action([act])
        assert res2["dones"] == [True]
        assert res2["executed"] == [True]
        assert env.take_action([None]) == {"step_counts": [2], "dones": [True], "executed": [False]}

        fin = env.finish()
        assert fin["scores"] == [1.0]
        assert fin["summary"]["success_rate"] == 1.0
        assert created[0].step_lim == 400

        # abort() must clear stale observations so get_obs() cannot return pre-abort frames.
        env.reset(seeds=[43])
        env.abort(reason="cancelled")
        with pytest.raises(SandboxError) as stale:
            env.get_obs()
        assert stale.value.code is ErrorCode.STALE_EPISODE

    assert created[0].closed is True


def test_robotwin_isolation_blocks_native_env_and_privileged_methods() -> None:
    with RoboTwinEnv(native_factory=lambda name: _FakeNativeRoboTwinTask(name)) as env:
        env.create_session(tasks="beat_block_hammer")
        env.reset(seeds=[1])
        view = exam_view(env=env)

        # Policy cannot reach _native_env, play_once, check_success, finish, or reset.
        for secret in ("_native_env", "play_once", "check_success", "_secret_oracle_actors"):
            with pytest.raises(AttributeError):
                getattr(view, secret)
        for forbidden in ("reset", "score", "finish", "create_session"):
            assert not hasattr(view, forbidden)

        step_res = view.take_action([_joint_action()])
        assert "rewards" not in step_res
        assert "reward_breakdown" not in step_res


def test_robotwin_action_validation_rejects_bad_fields_flat_vectors_and_nan() -> None:
    with RoboTwinEnv(native_factory=lambda name: _FakeNativeRoboTwinTask(name)) as env:
        spec = env._build_task_spec("beat_block_hammer")["metadata"]["action_spec"]

    pose = [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]
    ee_action = {
        "left_arm": {"ee_pose": pose},
        "left_ee": {"joint_state": [0.5]},
        "right_arm": {"ee_pose": pose},
        "right_ee": {"joint_state": [0.25]},
    }
    flat, native_type = action_to_robotwin_flat(ee_action, spec)
    assert native_type == "ee"
    assert flat.dtype == np.float32 and flat.shape == (16,)
    assert flat[7] == 0.5 and flat[15] == 0.25

    joint_flat, joint_native_type = action_to_robotwin_flat(_joint_action(), spec)
    assert joint_native_type == "qpos" and joint_flat.shape == (14,)

    bad_actions = [
        {"left_arm": {"joint_state": np.zeros(6)}},  # missing parts
        {**_joint_action(), "left_arm": {"joint_state": np.zeros(5)}},  # wrong size
        {**_joint_action(), "left_arm": {"ee_pose": pose}},  # mismatched arm control fields
        {**_joint_action(), "left_arm": {"joint_state": np.zeros(6), "ee_pose": pose}},  # mutually exclusive
        np.zeros(14),  # flat vectors are no longer accepted
    ]
    nan_action = _joint_action()
    nan_action["left_arm"]["joint_state"][0] = np.nan
    for bad in [*bad_actions, nan_action]:
        with pytest.raises(SandboxError) as err:
            action_to_robotwin_flat(bad, spec)
        assert err.value.code is ErrorCode.INVALID_ACTION


def test_robotwin_one_body_robot_reports_and_takes_poses_in_its_base_frame() -> None:
    created: list[_FakeNativeRoboTwinTask] = []

    def _factory(task_name: str) -> _FakeNativeRoboTwinTask:
        created.append(_FakeNativeRoboTwinTask(task_name))
        return created[-1]

    with RoboTwinEnv(native_factory=_factory) as env:
        env.create_session(tasks="beat_block_hammer", sensors=SensorConfig(calibration=True))
        env.reset(seeds=[7])
        obs = env.get_obs()["observations"][0]
        # The native left end pose [0.1, 0.2, 0.3] with no rotation, seen from the root.
        half = np.sqrt(0.5)
        expected = [0.85, -0.1, 0.3, half, 0.0, 0.0, -half]
        np.testing.assert_allclose(obs["state"]["left_arm"]["ee_pose"], expected, atol=1e-12)
        # The camera's world pose is rotation W.T at [-2, 1, -3]; the root undoes its own turn.
        base_from_world = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        extrinsics = obs["vision"]["cam_head"]["extrinsics"]
        np.testing.assert_allclose(
            extrinsics[:3, :3], base_from_world @ _WORLD_TO_CAM[:, :3].T, atol=1e-12
        )
        np.testing.assert_allclose(extrinsics[:3, 3], [1.65, 2.0, -3.0], atol=1e-12)

        # Readings sent back as targets reach native planning as the same world poses.
        ee_hold = {
            "left_arm": {"ee_pose": obs["state"]["left_arm"]["ee_pose"]},
            "left_ee": {"joint_state": obs["state"]["left_ee"]["joint_state"]},
            "right_arm": {"ee_pose": obs["state"]["right_arm"]["ee_pose"]},
            "right_ee": {"joint_state": obs["state"]["right_ee"]["joint_state"]},
        }
        env.take_action([ee_hold])
        assert created[-1].last_action_type == "ee"
        sent = created[-1].last_action
        np.testing.assert_allclose(sent[:7], [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(sent[8:15], [-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], atol=1e-6)


# ---------------------------------------------------------------------------
# RoboDojo adapter tests (backed by real third_party/RoboDojo YAML configs)
# ---------------------------------------------------------------------------


def test_robodojo_real_submodule_discovery_and_batched_lifecycle() -> None:
    created: list[_FakeNativeRoboDojoRuntime] = []

    def _factory(task_name: str, bundle: dict[str, Any], params: dict[str, Any]) -> _FakeNativeRoboDojoRuntime:
        rt = _FakeNativeRoboDojoRuntime(task_name, int(bundle["sim"]["scene"]["num_envs"]))
        created.append(rt)
        return rt

    with RoboDojoEnv(native_factory=_factory) as env:
        assert isinstance(env, SandboxEnv)
        caps = env.capabilities()
        assert caps["backend"] == "robodojo"
        assert caps["max_slots"] == 10
        assert caps["supports_heterogeneous_tasks"] is False
        assert caps["supports_independent_reset"] is False
        assert "align_blocks" in caps["task_ids"]
        assert len(caps["task_ids"]) >= 40

        spec = env._build_task_spec("align_blocks", env_cfg_type="arx_x5")
        meta = spec["metadata"]
        assert meta["robot_spec"]["name"] == "dual_x5"
        assert meta["robot_spec"]["is_mobile"] is False
        assert list(meta["robot_spec"]["parts"]) == ["left_arm", "left_ee", "right_arm", "right_ee"]
        # 25 Hz control with 0.004 s physics steps: ten physics steps per action.
        assert meta["frequency_hz"] == pytest.approx(25.0)
        assert meta["physics_dt_s"] == pytest.approx(0.004)
        assert meta["decimation"] == 10
        assert list(meta["camera_spec"]) == ["cam_head", "cam_left_wrist", "cam_right_wrist"]
        assert meta["camera_spec"]["cam_head"]["shape"] == [480, 640, 3]
        assert spec["extensions"] == {"env_cfg_type": "arx_x5", "has_articulation": False}
        assert "action_type" not in spec
        assert action_dim(meta["action_spec"]) == 14
        assert meta["action_spec"]["left_arm"]["ee_pose"]["frame"] == "base"
        # Two separately mounted arms: poses are measured from the slot's scene origin.
        assert meta["robot_spec"]["base_link"] == "env"
        state = meta["state_spec"]
        assert state["left_arm"]["joint_state"]["shape"] == [6]
        assert state["left_arm"]["ee_pose"]["frame"] == "base"
        assert state["left_ee"]["joint_state"]["source"] == "commanded"

        # Reject heterogeneous session & partial reset honestly.
        with pytest.raises(SandboxError) as het_err:
            env.create_session(tasks={"align_blocks": 1, "cover_blocks": 1})
        assert het_err.value.code is ErrorCode.UNSUPPORTED_OPERATION

        sess = env.create_session(
            tasks="align_blocks",
            env_cfg_type="arx_x5",
            num_envs=2,
            terminate_on_success=True,
            reward_mode="progress_delta",
        )
        assert sess["num_envs"] == 2

        with pytest.raises(SandboxError) as pr_err:
            env.reset(env_ids=[0], seeds=[1])
        assert pr_err.value.code is ErrorCode.UNSUPPORTED_OPERATION

        rst = env.reset(seeds=[10, 11])
        assert rst["seeds"] == [10, 11]
        observations = env.get_obs()["observations"]
        assert len(observations) == 2
        assert observations[0]["time"]["sim_step"] == 0

        res1 = env.take_action([
            hold_action(obs, spec["metadata"]["action_spec"])
            for obs, spec in zip(observations, sess["task_specs"])
        ])
        assert res1["step_counts"] == [1, 1]
        assert res1["executed"] == [True, True]
        assert env.score()["scores"] == [0.5, 0.5]
        assert res1["dones"] == [False, False]
        sent = created[0].last_actions[0]
        assert sent["left_ee"]["joint_state"].tolist() == [0.5]
        assert sent["right_arm"]["joint_state"].shape == (6,)
        assert env.get_obs()["observations"][0]["time"]["sim_time_s"] == pytest.approx(0.04)

        res2 = env.take_action([_joint_action()] * 2)
        assert res2["executed"] == [True, True]
        assert res2["dones"] == [True, True]

        fin = env.finish()
        assert fin["scores"] == [1.0, 1.0]
        assert fin["summary"]["success_rate"] == 1.0

        # abort() must clear stale observations so get_obs() raises STALE_EPISODE.
        env.reset(seeds=[12, 13])
        env.abort(reason="cancelled")
        with pytest.raises(SandboxError) as stale:
            env.get_obs()
        assert stale.value.code is ErrorCode.STALE_EPISODE

    assert created[0].closed is True


def test_robodojo_routes_subset_and_reordered_env_ids() -> None:
    runtime = _FakeNativeRoboDojoRuntime("align_blocks", 2)
    with RoboDojoEnv(native_factory=lambda *_: runtime) as env:
        env.create_session(tasks="align_blocks", num_envs=2, max_steps=3)
        env.reset(seeds=[10, 11])
        first = env.take_action([_joint_action(0.3)], env_ids=[1])
        assert first["executed"] == [False, True]
        assert first["step_counts"] == [0, 1]
        assert runtime.steps == [0, 1]

        with exam_view(env=env) as view:
            result = view.take_action([_joint_action(0.2), _joint_action(0.8)], env_ids=[1, 0])
            assert result["executed"] == [True, True]
            assert view.step_counts == [1, 2]
            assert [act["left_ee"]["joint_state"][0] for act in runtime.last_actions] == [0.2, 0.8]


def test_robodojo_action_validation_and_session_link_isolation() -> None:
    with RoboDojoEnv(
        native_factory=lambda name, bundle, params: _FakeNativeRoboDojoRuntime(
            name, int(bundle["sim"]["scene"]["num_envs"])
        )
    ) as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset(seeds=[0, 1])
        short_arm = {**_joint_action(), "right_arm": {"joint_state": np.zeros(5)}}
        conflicting = {
            **_joint_action(),
            "left_arm": {
                "joint_state": np.zeros(6),
                "ee_pose": [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
            },
        }
        for bad in (np.zeros((2, 14)), [_joint_action(), short_arm], [_joint_action(), conflicting], [_joint_action()]):
            with pytest.raises(SandboxError) as err:
                env.take_action(bad)
            assert err.value.code is ErrorCode.INVALID_ACTION

        proxy = exam_view(env=env)
        step_res = proxy.take_action([_joint_action()] * 2)
        assert "rewards" not in step_res
        assert "reward_breakdown" not in step_res

        with pytest.raises(AttributeError):
            getattr(proxy, "_native_env")
        assert not hasattr(proxy, "finish")


@pytest.mark.asyncio
async def test_both_adapters_serve_over_rpc_with_session_link_isolation() -> None:
    """Verify either submodule adapter becomes a session-aware RPC server in 1 line."""
    dojo = RoboDojoEnv(
        native_factory=lambda name, bundle, params: _FakeNativeRoboDojoRuntime(
            name, int(bundle["sim"]["scene"]["num_envs"])
        )
    )
    server = RpcEnvServer(
        dojo,
        ServerConfig(
            host="127.0.0.1",
            port=0,
            auth_token="examiner-tok",
        ),
    )
    await server.start()
    try:
        async with (
            connect_rpc_async(server.url, auth_token="examiner-tok") as examiner,
        ):
            await examiner.create_session(
                tasks="align_blocks",
                env_cfg_type="arx_x5",
                num_envs=2,
                image_encoding="jpeg",
            )
            await examiner.reset(seeds=[1, 2])
            # JPEG automatically decoded to RGB uint8 ndarray over RPC.
            img = (await examiner.get_obs())["observations"][0]["vision"]["cam_head"]["color"]
            assert isinstance(img, np.ndarray) and img.shape == (16, 16, 3)
            assert img[:, :5, 0].mean() > 170

            examinee = await exam_view_async(auth=await issue_token_async(examiner))
            step_res = await examinee.take_action([_joint_action()] * 2)
            assert "rewards" not in step_res
            assert "reward_breakdown" not in step_res

            assert not hasattr(examinee, "finish")
            await examinee.close()

            report = await examiner.finish()
            assert report["step_counts"] == [1, 1]
    finally:
        await server.stop()
        dojo.close()


def test_robotwin_multi_reset_cleanup_seed_validation_modes_and_cancel(tmp_path: Path) -> None:
    """Verify RoboTwin leak fix, exact seed check, sensor options, and cancel_chunk."""
    with pytest.raises(FileNotFoundError):
        RoboTwinEnv(assets_root=tmp_path / "does_not_exist")

    created: list[_FakeNativeRoboTwinTask] = []

    def _factory(task_name: str) -> _FakeNativeRoboTwinTask:
        inst = _FakeNativeRoboTwinTask(task_name, step_delay_s=0.06)
        created.append(inst)
        return inst

    with RoboTwinEnv(assets_root=tmp_path, native_factory=_factory) as env:
        caps = env.capabilities()
        assert caps["supports_depth"] is True
        assert caps["supports_camera_meta"] is True

        # Default session omits optional sensors.
        env.create_session(tasks="beat_block_hammer")
        rst0 = env.reset(seeds=[101])
        native = created[0]
        assert native.close_env_calls == []
        assert native.setup_demo_calls[0]["now_ep_num"] == 101
        assert native.setup_demo_calls[0]["seed"] == 101
        assert native.setup_demo_calls[0]["kwargs"]["data_type"]["depth"] is False
        assert rst0["seeds"] == [101]
        head0 = env.get_obs()["observations"][0]["vision"]["cam_head"]
        assert "depth" not in head0
        assert "intrinsics" not in head0 and "extrinsics" not in head0

        # Subsequent resets close previous SAPIEN scene and clear cache every clear_cache_freq=5.
        for seed in (102, 103, 104, 105, 106):
            env.reset(seeds=[seed])
        assert native.close_env_calls == [False, False, False, False, True]

        fin = env.finish()
        assert set(fin) == {
            "scores", "goal_success", "dones", "step_counts", "reward_breakdown", "summary",
        }

        # terminate_on_success=True validates supported reward_mode and still strips depth/calibration.
        with pytest.raises(SandboxError) as bad_rm:
            env.create_session(
                tasks="beat_block_hammer",
                terminate_on_success=True,
                reward_mode="progress_delta",
                force=True,
            )
        assert bad_rm.value.code is ErrorCode.UNSUPPORTED_OPERATION

        env.create_session(tasks="beat_block_hammer", terminate_on_success=True, force=True)
        env.reset(seeds=[150])
        head_train = env.get_obs()["observations"][0]["vision"]["cam_head"]
        assert "depth" not in head_train
        assert "intrinsics" not in head_train and "extrinsics" not in head_train

        # sensors=SensorConfig(calibration=True, depth=True) enables depth + camera_meta + cancel_chunk mid-flight.
        env.create_session(
            tasks="beat_block_hammer",
            sensors=SensorConfig(calibration=True, depth=True),
            max_steps=20,
            force=True,
        )
        env.reset(seeds=[200])
        assert created[-1].setup_demo_calls[0]["kwargs"]["data_type"]["depth"] is True
        head_priv = env.get_obs()["observations"][0]["vision"]["cam_head"]
        # Native millimeters become float32 meters.
        assert head_priv["depth"].dtype == np.float32
        np.testing.assert_allclose(head_priv["depth"], 1.25)
        assert head_priv["intrinsics"].shape == (3, 3)
        # The camera pose in the robot's base frame; values are checked in the base-frame test.
        assert head_priv["extrinsics"].shape == (4, 4)
        np.testing.assert_allclose(head_priv["extrinsics"][3], [0.0, 0.0, 0.0, 1.0])
        assert isinstance(head_priv["timestamp_ns"], int)

        # Override eval_success threshold by giving 8-step chunk and cancelling after 1st step.
        created[-1].eval_success = False
        created[-1].take_action = lambda act, action_type="qpos": (  # type: ignore[method-assign]
            time.sleep(0.06),
            setattr(created[-1], "take_action_cnt", created[-1].take_action_cnt + 1),
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(env.take_action_chunk, [[_joint_action()] * 8])
            time.sleep(0.04)
            env.cancel_chunk()
            chunk_res = fut.result(timeout=5.0)
        assert set(chunk_res) == {"step_counts", "dones", "executed_steps", "cancelled"}
        assert chunk_res["cancelled"] is True
        assert 1 <= chunk_res["executed_steps"][0] < 8

    # Seed mismatch and UnStableError both clean up and raise RESET_FAILED.
    with RoboTwinEnv(
        native_factory=lambda name: _FakeNativeRoboTwinTask(name, force_mismatch_ep_num=999)
    ) as mismatch_env:
        mismatch_env.create_session(tasks="beat_block_hammer")
        with pytest.raises(SandboxError) as mismatch_err:
            mismatch_env.reset(seeds=[7])
        assert mismatch_err.value.code is ErrorCode.RESET_FAILED

    with RoboTwinEnv(
        native_factory=lambda name: _FakeNativeRoboTwinTask(name, raise_unstable=True)
    ) as unstable_env:
        unstable_env.create_session(tasks="beat_block_hammer")
        with pytest.raises(SandboxError) as unstable_err:
            unstable_env.reset(seeds=[7])
        assert unstable_err.value.code is ErrorCode.RESET_FAILED


def test_robodojo_layout_ids_sensor_options_and_cancel() -> None:
    """Verify RoboDojo layout_ids pass-through, optional sensor capture, and cancel_chunk."""
    created: list[_FakeNativeRoboDojoRuntime] = []
    seen_bundles: list[dict[str, Any]] = []

    def _factory(task_name: str, bundle: dict[str, Any], params: dict[str, Any]) -> _FakeNativeRoboDojoRuntime:
        seen_bundles.append(bundle)
        rt = _FakeNativeRoboDojoRuntime(
            task_name, int(bundle["sim"]["scene"]["num_envs"]), step_delay_s=0.06
        )
        created.append(rt)
        return rt

    with RoboDojoEnv(native_factory=_factory) as env:
        caps = env.capabilities()
        assert caps["supports_depth"] is True
        assert caps["supports_camera_meta"] is True

        # Early termination is independent of depth and calibration capture.
        for early_stop in (False, True):
            env.create_session(tasks="align_blocks", num_envs=2, terminate_on_success=early_stop, force=True)
            vis = seen_bundles[-1]["eval_cfg"]["observation"]["vision"]
            assert vis["depth"] is False
            assert vis["approximate_depth"] is False
            assert vis["intrinsic_matrix"] is False
            assert vis["extrinsic_matrix"] is False
            env.reset(seeds=[0, 0])
            head_rgb = env.get_obs()["observations"][0]["vision"]["cam_head"]
            assert "depth" not in head_rgb
            assert "intrinsics" not in head_rgb and "extrinsics" not in head_rgb

        # Enable depth and calibration explicitly and replay the requested layouts.
        env.create_session(
            tasks="align_blocks",
            num_envs=2,
            sensors=SensorConfig(calibration=True, depth=True),
            max_steps=20,
            force=True,
        )
        vis1 = seen_bundles[-1]["eval_cfg"]["observation"]["vision"]
        assert vis1["depth"] is True
        assert vis1["intrinsic_matrix"] is True
        assert vis1["extrinsic_matrix"] is True

        rst = env.reset(seeds=[0, 0], layout_ids=[3, 7])
        rt = created[-1]
        assert rt.last_seeds == [0, 0]
        assert rt.last_layout_ids == [3, 7]
        assert set(rst) == {"episode_id", "is_partial", "max_steps_per_env", "seeds"}
        assert rst["seeds"] == [0, 0] and rst["max_steps_per_env"] == [20, 20]

        head = env.get_obs()["observations"][0]["vision"]["cam_head"]
        assert isinstance(head["depth"], np.ndarray)
        assert head["intrinsics"].shape == (3, 3)
        assert head["extrinsics"].shape == (4, 4)

        # Cancel mid-flight chunk on RoboDojo.
        env.reset(seeds=[1, 1], layout_ids=[0, 1])
        # Keep steps from auto-succeeding at step 2 so chunk runs long enough to cancel.
        rt.step_batch = lambda act, ids: (  # type: ignore[method-assign]
            time.sleep(0.06),
            ([rt._frame(i) for i in range(rt.num_envs)], [0.0, 0.0], [0.0, 0.0]),
        )[1]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(env.take_action_chunk, [[_joint_action()] * 8] * 2)
            time.sleep(0.04)
            env.cancel_chunk()
            chunk_res = fut.result(timeout=5.0)
        assert set(chunk_res) == {"step_counts", "dones", "executed_steps", "cancelled"}
        assert chunk_res["cancelled"] is True
        assert 1 <= chunk_res["executed_steps"][0] < 8



# ---------------------------------------------------------------------------
# Eval surface: success stays hidden until the step limit (terminate_on_success)
# ---------------------------------------------------------------------------

_OUTCOME_FIELDS = {"rewards","reward_breakdown","terminated","truncated","terminal_reasons"}

def _robotwin_eval_episode(
    *, terminate_on_success: bool | None
) -> tuple[list[bool], list[dict[str, Any]], _FakeNativeRoboTwinTask, dict[str, Any]]:
    created: list[_FakeNativeRoboTwinTask] = []

    def _factory(task_name: str) -> _FakeNativeRoboTwinTask:
        created.append(_FakeNativeRoboTwinTask(task_name))
        return created[-1]

    with RoboTwinEnv(native_factory=_factory) as env:
        sess = env.create_session(
            tasks="beat_block_hammer",
            max_steps=4,
            terminate_on_success=terminate_on_success,
        )
        assert sess["terminate_on_success"] is bool(terminate_on_success)
        env.reset(seeds=[1])
        view = env if terminate_on_success else exam_view(env=env)
        dones: list[bool] = []
        public: list[dict[str, Any]] = []
        while not dones or not dones[-1]:
            res = view.take_action([_joint_action()])
            dones.append(res["dones"][0])
            public.extend([res, view.get_obs()])
        return dones, public, created[0], env.finish()


def test_robotwin_eval_runs_to_step_limit_without_revealing_success() -> None:
    dones, public, native, fin = _robotwin_eval_episode(terminate_on_success=None)
    # The fake task succeeds midway through action 2; eval keeps running to the limit.
    assert dones == [False, False, False, True]
    for payload in public:
        assert not _OUTCOME_FIELDS & set(payload)
        assert all(set(info) <= {"final_observation"} for info in payload.get("infos", []))
    # No action is cut short by the native success check.
    assert native.substeps_per_action == [4, 4, 4, 4]
    assert native.eval_success is False
    assert fin["goal_success"] == [True]
    assert fin["step_counts"] == [4]


def test_robotwin_owner_can_terminate_on_success() -> None:
    dones, _, native, fin = _robotwin_eval_episode(terminate_on_success=True)
    assert dones == [False, True]
    assert native.substeps_per_action == [4, 2]
    assert fin["goal_success"] == [True]


def test_robotwin_explicit_early_stop() -> None:
    with RoboTwinEnv(native_factory=lambda name: _FakeNativeRoboTwinTask(name)) as env:
        sess = env.create_session(tasks="beat_block_hammer", terminate_on_success=True, max_steps=4)
        assert sess["terminate_on_success"] is True
        env.reset(seeds=[1])
        first = env.take_action([_joint_action()])
        second = env.take_action([_joint_action()])
        assert first["dones"] == [False]
        assert second["dones"] == [True]
        assert second["executed"] == [True]
        score = env.score()
        assert set(score) == {"scores", "goal_success", "dones", "step_counts", "reward_breakdown"}
        assert score["goal_success"] == [True] and score["dones"] == [True]


@pytest.mark.asyncio
async def test_robodojo_exam_link_over_rpc_sees_schema_but_not_success() -> None:
    dojo = RoboDojoEnv(
        native_factory=lambda name, bundle, params: _FakeNativeRoboDojoRuntime(
            name, int(bundle["sim"]["scene"]["num_envs"])
        )
    )
    server = RpcEnvServer(
        dojo,
        ServerConfig(host="127.0.0.1", port=0, auth_token="ctrl"),
    )
    await server.start()
    try:
        async with (
            connect_rpc_async(server.url, auth_token="ctrl") as examiner,
        ):
            for bad in ("../arx_x5", "missing_robot"):
                with pytest.raises(SandboxError) as exc:
                    await examiner.create_session(
                        tasks="align_blocks", env_cfg_type=bad, num_envs=2, max_steps=4
                    )
                assert exc.value.code is ErrorCode.INVALID_FRAME

            sess = await examiner.create_session(
                tasks="align_blocks", env_cfg_type="arx_x5", num_envs=2, max_steps=4
            )
            spec = sess["task_specs"][0]

            await examiner.reset(seeds=[1, 2])
            examinee = await exam_view_async(auth=await issue_token_async(examiner))
            assert examinee.action_spec == spec["metadata"]["action_spec"]
            dones: list[list[bool]] = []
            for _ in range(4):
                res = await examinee.take_action([_joint_action()] * 2)
                obs = await examinee.get_obs()
                for payload in (res, obs):
                    assert not _OUTCOME_FIELDS & set(payload)
                assert obs["dones"] == res["dones"]
                dones.append(res["dones"])
            # The fake runtime reports success from step 2 on.
            assert dones == [[False, False]] * 3 + [[True, True]]
            await examinee.close()
            report = await examiner.finish()
            assert report["goal_success"] == [True, True]
    finally:
        await server.stop()
        dojo.close()


# ---------------------------------------------------------------------------
# Robot Data Format v2.0 conversion, robot description and get_doc
# ---------------------------------------------------------------------------


def test_robodojo_native_frame_converts_to_data_format_v2() -> None:
    native = _FakeNativeRoboDojoRuntime("align_blocks", 1)._frame(0)
    native["state"]["ee_pose"] = np.zeros(7)  # one-arm key
    obs = robodojo_obs_to_v2(
        native,
        task_name="align_blocks",
        include_depth=True,
        include_calibration=True,
        physics_dt_s=0.004,
        action_timestamp_ns=123,
    )
    assert obs["data_format_version"] == "v2.0"
    assert set(obs["state"]) == {"arm", "left_arm", "left_ee", "right_arm", "right_ee"}
    assert set(obs["state"]["left_arm"]) == {"joint_state", "ee_pose"}
    assert obs["state"]["left_ee"]["joint_state"].tolist() == [0.5]
    assert obs["state"]["arm"]["ee_pose"].shape == (7,)
    assert set(obs["vision"]["cam_head"]) == {"timestamp_ns", "color", "depth", "intrinsics", "extrinsics"}
    assert obs["time"]["action_timestamp_ns"] == 123
    assert obs["time"]["sim_step"] == 0 and obs["time"]["sim_time_s"] == 0.0
    assert obs["extensions"] == {"detailed_instruction": "Line the blocks up along the table edge."}

    without_sensors = robodojo_obs_to_v2(native, task_name="align_blocks")
    assert set(without_sensors["vision"]["cam_head"]) == {"timestamp_ns", "color"}


def test_robodojo_serve_script_keeps_native_env_package_importable(tmp_path: Path) -> None:
    # RoboDojo's ``env`` is a namespace package. Running serve.py puts the adapter
    # directory first on sys.path, where adapters/robodojo/env.py would shadow it.
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "global_configs.py").write_text("ASSETS_PATH = 'native'\n")
    serve = Path(__file__).resolve().parents[2] / "adapters" / "robodojo" / "serve.py"
    code = (
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(serve.parent)!r})\n"
        f"runpy.run_path({str(serve)!r}, run_name='serve')\n"
        "import env.global_configs\n"
        "print(env.global_configs.ASSETS_PATH)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.stdout.strip() == "native", result.stderr


def test_robodojo_link_frames_keep_declared_state_and_drop_extensions() -> None:
    with RoboDojoEnv(
        native_factory=lambda name, bundle, params: _FakeNativeRoboDojoRuntime(
            name, int(bundle["sim"]["scene"]["num_envs"])
        )
    ) as env:
        env.create_session(tasks="align_blocks", num_envs=1, sensors=SensorConfig(calibration=True))
        env.reset(seeds=[0])
        examiner_obs = env.get_obs()["observations"][0]
        assert "extensions" in examiner_obs
        link_obs = exam_view(env=env, sensors=SensorConfig(calibration=True)).get_obs()["observations"][0]
        assert set(link_obs) == {"data_format_version", "instruction", "time", "state", "vision"}
        assert {p: sorted(f) for p, f in link_obs["state"].items()} == {
            "left_arm": ["ee_pose", "joint_state"],
            "left_ee": ["joint_state"],
            "right_arm": ["ee_pose", "joint_state"],
            "right_ee": ["joint_state"],
        }
        assert set(link_obs["vision"]["cam_head"]) == {"timestamp_ns", "color", "intrinsics", "extrinsics"}


_URDF = """<robot name="x5">
  <link name="base_link"/><link name="link1"/><link name="link6"/>
  <joint name="joint1" type="revolute"><parent link="base_link"/><child link="link1"/>
    <axis xyz="0 0 1"/><limit lower="-3.1" upper="3.1" effort="10" velocity="3"/></joint>
  <joint name="joint6" type="revolute"><parent link="link1"/><child link="link6"/></joint>
</robot>
"""


def _x5_assets(root: Path) -> Path:
    robot = root / "Robots" / "x5"
    robot.mkdir(parents=True)
    (robot / "x5.urdf").write_text(_URDF)
    (robot / "robot_config.yml").write_text(
        "urdf_path: x5.urdf\n"
        "ee_link: link6\n"
        "arm_joints_name: [joint1, joint2, joint3, joint4, joint5, joint6]\n"
        "gripper_joints_name: [joint7, joint8]\n"
        "camera:\n"
        "  - {name: cam_wrist, link: camera_link, type: d435}\n"
    )
    return root


def test_robodojo_robot_description_and_doc_use_installed_robot_assets(tmp_path: Path) -> None:
    def factory(name: str, bundle: dict[str, Any], params: dict[str, Any]) -> _FakeNativeRoboDojoRuntime:
        return _FakeNativeRoboDojoRuntime(name, int(bundle["sim"]["scene"]["num_envs"]))

    with RoboDojoEnv(native_factory=factory) as bare:
        # Without assets the description stays truthful: no joint names, links or URDF.
        bare.create_session(tasks="align_blocks", num_envs=1)
        robot = bare.get_robot_description()[0]
        assert "urdf" not in robot and robot["camera_links"] == {}
        assert "joint_names" not in robot["parts"]["left_arm"]

    with RoboDojoEnv(assets_root=_x5_assets(tmp_path), native_factory=factory) as env:
        sess = env.create_session(tasks="align_blocks", num_envs=2)
        spec = sess["task_specs"][0]
        left = spec["metadata"]["robot_spec"]["parts"]["left_arm"]
        assert left == {
            "kind": "arm",
            "joint_dim": 6,
            "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            "base_link": "base_link",
            "ee_link": "link6",
        }
        assert spec["metadata"]["robot_spec"]["parts"]["left_ee"]["joint_names"] == ["joint7", "joint8"]
        assert spec["metadata"]["camera_spec"]["cam_right_wrist"] == {
            "sensor_type": "camera",
            "shape": [480, 640, 3],
            "mount_link": "camera_link",
        }

        robot = env.get_robot_description()[0]
        assert robot["name"] == "dual_x5" and robot["is_mobile"] is False
        assert robot["camera_links"] == {"cam_left_wrist": "camera_link", "cam_right_wrist": "camera_link"}
        assert robot["urdf"]["file"] == "x5.urdf" and robot["urdf"]["root_link"] == "base_link"
        assert robot["urdf"]["joints"][0]["limit"]["upper"] == 3.1
        mapping = {row["path"]: row for row in robot["control_mapping"]}
        assert list(mapping)[:6] == [
            "left_arm/joint_state", "left_arm/ee_pose", "left_ee/joint_state",
            "right_arm/joint_state", "right_arm/ee_pose", "right_ee/joint_state",
        ]
        assert mapping["left_arm/joint_state"]["joints"][0] == "joint1"
        assert mapping["left_ee/joint_state"]["names"] == ["opening"]
        assert mapping["left_ee/joint_state"]["joints"] == ["joint7", "joint8"]
        assert mapping["left_arm/ee_pose"]["link"] == "link6" and mapping["left_arm/ee_pose"]["in_action"] is True

        doc = env.get_doc()
        for text in ("# RoboDojo Environment API Reference", "`left_arm/joint_state`", "## 4. Control & Execution Semantics", "inverse kinematics"):
            assert text in doc
        env.reset(seeds=[0, 1])
        link_doc = exam_view(env=env).get_doc()
        assert "`left_arm/joint_state`" in link_doc and "reset(" not in link_doc


def test_robotwin_robot_description_and_doc_without_assets() -> None:
    with RoboTwinEnv(native_factory=lambda name: _FakeNativeRoboTwinTask(name)) as env:
        env.create_session(tasks="beat_block_hammer")
        robot = env.get_robot_description()[0]
        assert robot["name"] == "aloha-agilex" and "urdf" not in robot
        paths = [row["path"] for row in robot["control_mapping"]]
        assert paths[:6] == [
            "left_arm/joint_state", "left_arm/ee_pose", "left_ee/joint_state",
            "right_arm/joint_state", "right_arm/ee_pose", "right_ee/joint_state",
        ]
        doc = env.get_doc()
        assert "`left_arm/ee_pose`" in doc and "motion planning" in doc
