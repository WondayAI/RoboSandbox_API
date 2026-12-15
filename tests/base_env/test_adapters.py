"""Tests for RoboTwin and RoboDojo submodule adapters (real configs + native fakes + RPC + isolation)."""

from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from adapters.robodojo import RoboDojoEnv, normalize_robodojo_action
from adapters.robotwin import RoboTwinEnv, action_to_robotwin_flat
from robosandbox_api import (
    SensorConfig,
    ErrorCode,
    SandboxEnv,
    SandboxError,
    connect_rpc_async,
)
from robosandbox_api.access import exam_view, issue_token_async, exam_view_async
from robosandbox_api.base_env.rpc import RpcEnvServer, ServerConfig


# ---------------------------------------------------------------------------
# Realistic native simulator test doubles (mirroring exact upstream methods)
# ---------------------------------------------------------------------------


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
        depth = np.full((16, 16), 1.25, dtype=np.float32)
        intr = np.eye(3, dtype=np.float32)
        extr = np.eye(4, dtype=np.float32)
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
            "instruction": f"Complete {self.task_name}",
            "vision": {
                "cam_head": {
                    "color": rgb,
                    "depth": np.full((16, 16), 2.0, dtype=np.float32),
                    "intrinsics": np.eye(3, dtype=np.float32),
                    "extrinsics": np.eye(4, dtype=np.float32),
                }
            },
            "state": {
                "left_arm_joint_state": np.full(6, float(self.steps[idx]), dtype=np.float32),
                "left_ee_joint_state": np.array([0.5], dtype=np.float32),
                "right_arm_joint_state": np.zeros(6, dtype=np.float32),
                "right_ee_joint_state": np.array([0.5], dtype=np.float32),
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
        self, action_dicts: list[dict[str, np.ndarray]], active_ids: list[int], action_type: str
    ) -> tuple[list[dict[str, Any]], list[float], list[float]]:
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

        spec = env.describe_task("beat_block_hammer")
        assert spec["max_steps"] == 400
        assert spec["cameras"] == ["cam_head", "cam_left_wrist", "cam_right_wrist"]
        assert spec["action_schema"]["action_type"] == "joint"
        assert spec["action_schema"]["total_dim"] == 14
        ee_spec = env.describe_task("beat_block_hammer", action_type="ee")
        assert ee_spec["action_schema"]["action_type"] == "ee"
        assert ee_spec["action_schema"]["total_dim"] == 16
        assert ee_spec["action_schema"]["fields"]["left_ee_pose"]["representation"] == "xyz_wxyz"
        state = spec["observation_schema"]["state"]
        assert state == ee_spec["observation_schema"]["state"]
        assert state["left_arm_joint_state"]["unit"] == "rad"
        assert state["left_ee_joint_state"]["bounds"] == [0.0, 1.0]
        assert state["left_ee_pose"]["frame"] == "world"

        # Reject multi-slot / heterogeneous requests honestly.
        with pytest.raises(SandboxError) as cap_err:
            env.create_session(tasks="beat_block_hammer", num_envs=2)
        assert cap_err.value.code is ErrorCode.CAPACITY_EXCEEDED

        with pytest.raises(SandboxError) as het_err:
            env.create_session(tasks={"beat_block_hammer": 1, "click_bell": 1})
        assert het_err.value.code is ErrorCode.UNSUPPORTED_OPERATION

        # Single-slot train lifecycle.
        sess = env.create_session(tasks="beat_block_hammer", terminate_on_success=True, action_type="joint")
        assert sess["num_envs"] == 1
        rst = env.reset(seeds=[42])
        obs0 = rst["observations"][0]
        assert set(obs0["vision"].keys()) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
        assert obs0["state"]["left_arm_joint_state"].shape == (6,)
        assert obs0["state"]["left_ee_pose"].shape == (7,)
        for key, value in obs0["state"].items():
            assert state[key]["shape"] == list(value.shape)
            assert state[key]["dtype"] == str(value.dtype)

        act = {
            "left_arm_joint_state": np.zeros(6, dtype=np.float32),
            "left_ee_joint_state": np.array([1.0], dtype=np.float32),
            "right_arm_joint_state": np.zeros(6, dtype=np.float32),
            "right_ee_joint_state": np.array([0.0], dtype=np.float32),
        }
        res1 = env.step([act])
        assert res1["step_counts"] == [1]
        assert res1["dones"] == [False]
        assert created[0].last_action_type == "qpos"
        assert created[0].last_action is not None and created[0].last_action.shape == (14,)

        res2 = env.step([act])
        assert res2["dones"] == [True]
        assert res2["rewards"] == [1.0]

        fin = env.finish()
        assert fin["scores"] == [1.0]
        assert fin["summary"]["success_rate"] == 1.0
        assert created[0].step_lim == 400

        # abort() must clear stale observations so observe() cannot return pre-abort frames.
        env.reset(seeds=[43])
        env.abort(reason="cancelled")
        with pytest.raises(SandboxError) as stale:
            env.observe()
        assert stale.value.code is ErrorCode.STALE_EPISODE

    assert created[0].closed is True


def test_robotwin_isolation_blocks_native_env_and_privileged_methods() -> None:
    with RoboTwinEnv(native_factory=lambda name: _FakeNativeRoboTwinTask(name)) as env:
        env.create_session(tasks="beat_block_hammer", action_type="joint")
        env.reset(seeds=[1])
        view = exam_view(env=env)

        # Policy cannot reach _native_env, play_once, check_success, finish, or reset.
        for secret in ("_native_env", "play_once", "check_success", "_secret_oracle_actors"):
            with pytest.raises(AttributeError):
                getattr(view, secret)
        for forbidden in ("reset", "score", "finish", "create_session"):
            assert not hasattr(view, forbidden)

        step_res = view.step([np.zeros(14, dtype=np.float32)])
        assert "rewards" not in step_res
        assert "reward_breakdown" not in step_res


def test_robotwin_action_validation_rejects_bad_keys_and_nan() -> None:
    with pytest.raises(SandboxError) as e1:
        action_to_robotwin_flat({"left_arm_joint_state": np.zeros(6)}, action_type="joint")
    assert e1.value.code is ErrorCode.INVALID_ACTION

    bad = np.zeros(14, dtype=np.float32)
    bad[0] = np.nan
    with pytest.raises(SandboxError) as e2:
        action_to_robotwin_flat(bad, action_type="joint")
    assert e2.value.code is ErrorCode.INVALID_ACTION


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

        spec = env.describe_task("align_blocks", env_cfg_type="arx_x5")
        assert spec["robot"] == "dual_x5"
        assert spec["action_space"] == {"arm_dim": [6, 6], "ee_dim": [1, 1]}
        assert spec["action_schema"]["action_type"] == "joint"
        assert spec["action_schema"]["total_dim"] == 14
        ee_spec = env.describe_task("align_blocks", env_cfg_type="arx_x5", action_type="ee")
        assert ee_spec["action_schema"]["action_type"] == "ee"
        assert ee_spec["action_schema"]["total_dim"] == 16
        assert ee_spec["action_schema"]["fields"]["left_ee_pose"]["representation"] == "xyz_wxyz"
        state = spec["observation_schema"]["state"]
        assert state == ee_spec["observation_schema"]["state"]
        assert state["left_arm_joint_state"]["shape"] == [6]
        assert state["left_ee_pose"]["frame"] == "env_origin"
        assert state["left_ee_pose"]["dtype"] == "float32"
        assert ee_spec["action_schema"]["fields"]["left_ee_pose"]["dtype"] == "float64"
        assert ee_spec["action_schema"]["fields"]["left_ee_pose"]["frame"] == "env_origin"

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
        assert len(rst["observations"]) == 2

        # Flat 14D vector actions are unpacked cleanly via robot_dims.
        res1 = env.step(np.zeros((2, 14), dtype=np.float32))
        assert res1["step_counts"] == [1, 1]
        assert res1["rewards"] == [0.5, 0.5]
        assert res1["dones"] == [False, False]

        res2 = env.step(np.zeros((2, 14), dtype=np.float32))
        assert res2["rewards"] == [0.5, 0.5]
        assert res2["dones"] == [True, True]

        fin = env.finish()
        assert fin["scores"] == [1.0, 1.0]
        assert fin["summary"]["success_rate"] == 1.0

        # abort() must clear stale observations so observe() raises STALE_EPISODE.
        env.reset(seeds=[12, 13])
        env.abort(reason="cancelled")
        with pytest.raises(SandboxError) as stale:
            env.observe()
        assert stale.value.code is ErrorCode.STALE_EPISODE

    assert created[0].closed is True


def test_robodojo_action_validation_and_session_link_isolation() -> None:
    with pytest.raises(SandboxError) as bad_dim:
        normalize_robodojo_action(
            np.zeros(10), action_type="joint", robot_dims={"arm_dim": [6, 6], "ee_dim": [1, 1]}
        )
    assert bad_dim.value.code is ErrorCode.INVALID_ACTION

    with RoboDojoEnv(
        native_factory=lambda name, bundle, params: _FakeNativeRoboDojoRuntime(
            name, int(bundle["sim"]["scene"]["num_envs"])
        )
    ) as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset(seeds=[0, 1])
        proxy = exam_view(env=env)

        step_res = proxy.step(np.zeros((2, 14), dtype=np.float32))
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
            rst = await examiner.reset(seeds=[1, 2])
            # JPEG automatically decoded to RGB uint8 ndarray over RPC.
            img = rst["observations"][0]["vision"]["cam_head"]["color"]
            assert isinstance(img, np.ndarray) and img.shape == (16, 16, 3)
            assert img[:, :5, 0].mean() > 170

            examinee = await exam_view_async(auth=await issue_token_async(examiner))
            step_res = await examinee.step(
                np.zeros((2, 14), dtype=np.float32)
            )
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
        assert rst0["infos"][0]["actual_seed"] == 101
        head0 = rst0["observations"][0]["vision"]["cam_head"]
        assert head0["depth"] is None
        assert "intrinsics" not in head0 and "extrinsics" not in head0

        # Subsequent resets close previous SAPIEN scene and clear cache every clear_cache_freq=5.
        for seed in (102, 103, 104, 105, 106):
            env.reset(seeds=[seed])
        assert native.close_env_calls == [False, False, False, False, True]

        fin = env.finish()
        assert fin["actual_seed"] == 106
        assert fin["step_lim"] == 400
        assert fin["take_action_cnt"] == 0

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
        rst_train = env.reset(seeds=[150])
        head_train = rst_train["observations"][0]["vision"]["cam_head"]
        assert head_train["depth"] is None
        assert "intrinsics" not in head_train and "extrinsics" not in head_train

        # sensors=SensorConfig(calibration=True, depth=True) enables depth + camera_meta + cancel_chunk mid-flight.
        env.create_session(
            tasks="beat_block_hammer",
            sensors=SensorConfig(calibration=True, depth=True),
            max_steps=20,
            force=True,
        )
        rst_priv = env.reset(seeds=[200])
        assert created[-1].setup_demo_calls[0]["kwargs"]["data_type"]["depth"] is True
        head_priv = rst_priv["observations"][0]["vision"]["cam_head"]
        assert isinstance(head_priv["depth"], np.ndarray)
        assert head_priv["intrinsics"].shape == (3, 3)
        assert head_priv["extrinsics"].shape == (4, 4)
        assert isinstance(head_priv["timestamp_ns"], int)

        # Override eval_success threshold by giving 8-step chunk and cancelling after 1st step.
        created[-1].eval_success = False
        created[-1].take_action = lambda act, action_type="qpos": (  # type: ignore[method-assign]
            time.sleep(0.06),
            setattr(created[-1], "take_action_cnt", created[-1].take_action_cnt + 1),
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(env.step_chunk, [[np.zeros(14, dtype=np.float32)] * 8])
            time.sleep(0.04)
            env.cancel_chunk()
            chunk_res = fut.result(timeout=5.0)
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
            rst_rgb = env.reset(seeds=[0, 0])
            head_rgb = rst_rgb["observations"][0]["vision"]["cam_head"]
            assert head_rgb["depth"] is None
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
        assert rst["layout_ids"] == [3, 7]
        assert rst["infos"] == [{"layout_id": 3}, {"layout_id": 7}]

        head = rst["observations"][0]["vision"]["cam_head"]
        assert isinstance(head["depth"], np.ndarray)
        assert head["intrinsics"].shape == (3, 3)
        assert head["extrinsics"].shape == (4, 4)

        # Cancel mid-flight chunk on RoboDojo.
        env.reset(seeds=[1, 1], layout_ids=[0, 1])
        # Keep steps from auto-succeeding at step 2 so chunk runs long enough to cancel.
        rt.step_batch = lambda act, ids, at: (  # type: ignore[method-assign]
            time.sleep(0.06),
            ([rt._frame(i) for i in range(rt.num_envs)], [0.0, 0.0], [0.0, 0.0]),
        )[1]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(env.step_chunk, np.zeros((2, 8, 14), dtype=np.float32))
            time.sleep(0.04)
            env.cancel_chunk()
            chunk_res = fut.result(timeout=5.0)
        assert chunk_res["cancelled"] is True
        assert 1 <= chunk_res["executed_steps"][0] < 8



# ---------------------------------------------------------------------------
# Eval surface: success stays hidden until the step limit (terminate_on_success)
# ---------------------------------------------------------------------------

_OUTCOME_FIELDS = {"rewards","chunk_rewards","reward_breakdown","terminated","truncated","terminal_reasons"}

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
            res = view.step([np.zeros(14, dtype=np.float32)])
            dones.append(res["dones"][0])
            public.extend([res, view.observe()])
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
        first = env.step([np.zeros(14, dtype=np.float32)])
        second = env.step([np.zeros(14, dtype=np.float32)])
        assert first["dones"] == [False]
        assert second["dones"] == [True]
        assert second["terminated"] == [True] and second["terminal_reasons"] == ["success"]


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
            sess = await examiner.create_session(
                tasks="align_blocks", env_cfg_type="arx_x5", num_envs=2, max_steps=4
            )
            spec = await examiner.describe_task("align_blocks", env_cfg_type="arx_x5")
            assert spec["action_schema"] == sess["action_schema"]
            for bad in ("../arx_x5", "missing_robot"):
                with pytest.raises(SandboxError) as exc:
                    await examiner.describe_task("align_blocks", env_cfg_type=bad)
                assert exc.value.code is ErrorCode.INVALID_FRAME

            await examiner.reset(seeds=[1, 2])
            examinee = await exam_view_async(auth=await issue_token_async(examiner))
            assert examinee.action_schema == spec["action_schema"]
            dones: list[list[bool]] = []
            for _ in range(4):
                res = await examinee.step(
                    np.zeros((2, 14), dtype=np.float32)
                )
                obs = await examinee.observe()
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
