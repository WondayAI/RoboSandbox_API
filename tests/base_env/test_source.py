"""Tests for Peer Provider 1 (Source Adapter), RGB codecs, and isolation facades."""

from __future__ import annotations

import concurrent.futures
import time

import numpy as np
import pytest

from robosandbox_api import (
    DATA_FORMAT_VERSION,
    BaseEnv,
    CreateSessionResult,
    ErrorCode,
    GetObsResult,
    ResetResult,
    SandboxEnv,
    SandboxError,
    SensorConfig,
    TakeActionChunkResult,
    TakeActionResult,
    action_dim,
    decode_obs_images,
    decode_rgb_jpeg,
    encode_rgb_jpeg,
    field_spec,
    joint_spec,
)
from robosandbox_api.access import exam_view
from robosandbox_api.base_env.session import (
    session_action_spec,
    session_task_specs,
)
from tests.fake_env import FakeRobotEnv


def test_source_env_control_lifecycle_heterogeneous_and_partial_reset() -> None:
    with FakeRobotEnv() as env:
        assert isinstance(env, SandboxEnv)
        caps = env.capabilities()
        assert caps["supports_heterogeneous_tasks"] is True
        spec = env.describe_task("align_blocks", env_cfg_type="arx_x5")
        assert spec["metadata"]["robot_spec"]["name"] == "arx_x5"

        sess = env.create_session(
            tasks={"align_blocks": 1, "cover_blocks": 1},
            env_cfg_type="arx_x5",
            terminate_on_success=True,
            max_steps=3,
        )
        assert set(sess) == CreateSessionResult.__required_keys__ == {
            "session_id", "num_envs", "task_specs", "sensors",
            "auto_reset", "terminate_on_success", "max_steps_per_env",
        }
        assert not CreateSessionResult.__optional_keys__
        assert sess["session_id"] == env.session_id
        assert sess["num_envs"] == 2
        assert [spec["task_name"] for spec in sess["task_specs"]] == ["align_blocks", "cover_blocks"]
        assert sess["sensors"] == SensorConfig()
        assert sess["auto_reset"] is False and sess["terminate_on_success"] is True
        assert sess["max_steps_per_env"] == [3, 3]

        rst = env.reset(seeds=[10, 20])
        assert set(rst) == ResetResult.__required_keys__ == {
            "episode_id", "is_partial", "max_steps_per_env", "seeds",
        }
        assert not ResetResult.__optional_keys__
        assert rst["is_partial"] is False
        assert rst["max_steps_per_env"] == [3, 3] and rst["seeds"] == [10, 20]
        initial = env.get_obs()
        assert set(initial) == GetObsResult.__required_keys__ == {"observations", "step_counts", "dones"}
        assert not GetObsResult.__optional_keys__
        assert len(initial["observations"]) == 2
        assert initial["step_counts"] == [0, 0] and initial["dones"] == [False, False]

        res = env.take_action([{"a": 1}, {"a": 2}])
        assert set(res) == TakeActionResult.__required_keys__ == {"step_counts", "dones", "executed"}
        assert not TakeActionResult.__optional_keys__
        assert res == {"step_counts": [1, 1], "dones": [False, False], "executed": [True, True]}

        chunk_res = env.take_action_chunk([[{"a": 1}, {"a": 1}], [{"a": 2}, {"a": 2}]])
        assert set(chunk_res) == TakeActionChunkResult.__required_keys__ == {
            "step_counts", "dones", "executed_steps", "cancelled",
        }
        assert not TakeActionChunkResult.__optional_keys__
        assert chunk_res == {
            "step_counts": [3, 3], "dones": [True, True], "executed_steps": [2, 2], "cancelled": False,
        }

        # Partial slot reset leaves slot 1 untouched.
        pr = env.reset(env_ids=[0], seeds=[99])
        assert pr["is_partial"] is True
        assert set(pr) == ResetResult.__required_keys__
        assert pr["episode_id"] != rst["episode_id"]
        assert pr["max_steps_per_env"] == [3] and pr["seeds"] == [99]
        assert len(env.get_obs(env_ids=[0])["observations"]) == 1
        snap = env.get_obs(env_ids=[1, 0])
        assert set(snap) == GetObsResult.__required_keys__
        assert snap["step_counts"] == [3, 0] and snap["dones"] == [True, False]
        assert [obs["time"]["sim_step"] for obs in snap["observations"]] == [3, 0]

        fin = env.finish()
        assert fin["scores"] == [0.0, 1.0]


def test_take_action_chunk_counts_only_actions_executed_by_each_slot():
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2, max_steps=2)
        env.reset()
        env.take_action([{}, {}])
        env.reset(env_ids=[1])
        assert env.take_action_chunk([[{}] * 3, [{}] * 3]) == {
            "step_counts": [2, 2], "dones": [True, True], "executed_steps": [1, 2], "cancelled": False,
        }
        assert env.take_action_chunk([[None], [None]]) == {
            "step_counts": [2, 2], "dones": [True, True], "executed_steps": [0, 0], "cancelled": False,
        }
        assert env.step_call_count == 3


def test_cancel_chunk_can_target_one_slot():
    with FakeRobotEnv(step_delay_s=0.03) as env:
        env.create_session(tasks="align_blocks", num_envs=2, max_steps=10)
        env.reset()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(env.take_action_chunk, [[{}] * 4, [{}] * 4])
            time.sleep(0.01)
            assert env.cancel_chunk(env_ids=[0]) == {"ok": True}
            result = future.result(timeout=2.0)
        assert result["cancelled"] is True
        assert 0 <= result["executed_steps"][0] < 4
        assert result["executed_steps"][1] == 4
        assert env.get_obs()["step_counts"] == result["step_counts"]
        assert env.cancel_chunk() == {"ok": True}
        assert env.take_action([{}, {}])["executed"] == [True, True]


def test_step_distinguishes_a_final_action_from_a_skipped_slot():
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2, max_steps=1)
        env.reset()
        assert env.take_action([{}, {}])["executed"] == [True, True]
        env.reset(env_ids=[0])
        result = env.take_action([{}, None])
        assert result == {"step_counts": [1, 1], "dones": [True, True], "executed": [True, False]}
        result["step_counts"][0] = 42
        assert env.take_action([None, None]) == {
            "step_counts": [1, 1], "dones": [True, True], "executed": [False, False],
        }


@pytest.mark.parametrize("frames", [{}, {"observations": None}, {"observations": []}])
def test_step_without_frames_keeps_the_cached_observation(frames):
    class StatusOnlyEnv(FakeRobotEnv):
        _on_get_obs = BaseEnv._on_get_obs

        def _on_take_action(self, *args, **kwargs):
            result = super()._on_take_action(*args, **kwargs)
            return {"step_counts": result["step_counts"], "dones": result["dones"], **frames}

    with StatusOnlyEnv() as env:
        env.create_session(tasks="align_blocks", max_steps=2)
        env.reset()
        for count in (1, 2):
            result = env.take_action([{}])
            assert result == {"step_counts": [count], "dones": [count == 2], "executed": [True]}
        cached = env.get_obs()
        assert cached["observations"][0]["time"]["sim_step"] == 0
        assert cached["step_counts"] == [2] and cached["dones"] == [True]


def test_step_detects_execution_when_provider_reuses_its_counters():
    class ReusingEnv(FakeRobotEnv):
        def _on_take_action(self, *args, **kwargs):
            result = super()._on_take_action(*args, **kwargs)
            result["step_counts"] = self._step_counts
            return result

    with ReusingEnv() as env:
        env.create_session(tasks="align_blocks", max_steps=2)
        env.reset()
        first = env.take_action([{}])
        assert env.take_action([{}])["executed"] == [True]
        assert first["step_counts"] == [1]


def test_step_uses_provider_execution_flags_and_rejects_malformed_flags():
    class SelectiveEnv(FakeRobotEnv):
        def _on_take_action(self, *args, **kwargs):
            return {**super()._on_take_action(*args, **kwargs), "executed": self.executed}

    with SelectiveEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        env.executed = [False, True]
        assert env.take_action([{}, {}])["executed"] == [False, True]
        for invalid in ([True], [True, "secret"]):
            env.executed = invalid
            with pytest.raises(SandboxError) as error:
                env.take_action([{}, {}])
            assert error.value.code is ErrorCode.INVALID_FRAME


@pytest.mark.parametrize("invalid", [{"env_ids": [0, 1]}, {"step_counts": [0]}, {"dones": None}])
def test_get_obs_rejects_misaligned_provider_results(invalid):
    class MisalignedEnv(FakeRobotEnv):
        def _on_get_obs(self, *args, **kwargs):
            return {**super()._on_get_obs(*args, **kwargs), **invalid}

    with MisalignedEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        with pytest.raises(SandboxError) as err:
            env.get_obs(env_ids=[1, 0])
        assert err.value.code is ErrorCode.INVALID_FRAME


def test_partial_reset_reports_limits_and_seeds_in_selected_slot_order():
    class PerSlotLimits(FakeRobotEnv):
        def _on_create_session(self, params):
            return {**super()._on_create_session(params), "max_steps_per_env": [4, 5, 6]}

    with PerSlotLimits() as env:
        env.create_session(tasks="align_blocks", num_envs=3)
        with pytest.raises(SandboxError, match="reset all slots"):
            env.reset(env_ids=[2])
        env.reset()
        env.take_action([{}, {}, {}])
        result = env.reset(env_ids=[2, 0], seeds=[42, 10])
        assert result["max_steps_per_env"] == [6, 4]
        assert result["seeds"] == [42, 10]
        with exam_view(env=env) as view:
            assert view.step_counts == [0, 1, 0]


def test_standard_rgb_jpeg_preserves_rgb_channel_order() -> None:
    # Pure red patch on left, pure blue patch on right — catches any RGB/BGR swap.
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[:, :16, 0] = 240  # Red
    img[:, 16:, 2] = 240  # Blue

    encoded = encode_rgb_jpeg(img, quality=98)
    decoded = decode_rgb_jpeg(encoded)
    assert decoded.shape == (32, 32, 3)
    assert decoded.dtype == np.uint8
    assert decoded[:, :12, 0].mean() > 210
    assert decoded[:, :12, 2].mean() < 30
    assert decoded[:, 20:, 2].mean() > 210
    assert decoded[:, 20:, 0].mean() < 30

    obs = {"vision": {"cam_head": {"color": encoded}}}
    decode_obs_images(obs)
    assert isinstance(obs["vision"]["cam_head"]["color"], np.ndarray)


def test_action_spec_follows_action_type_and_exam_view_copies_metadata() -> None:
    with FakeRobotEnv() as env:
        joint = env.describe_task("align_blocks", action_type="joint")
        ee = env.describe_task("align_blocks", action_type="ee")
        ee_spec = ee["metadata"]["action_spec"]
        assert joint["data_format_version"] == DATA_FORMAT_VERSION
        assert (joint["action_type"], ee["action_type"]) == ("joint", "ee")
        assert action_dim(joint["metadata"]["action_spec"]) == 12
        assert {part: list(fields) for part, fields in ee_spec.items()} == {
            "left_arm": ["ee_pose"],
            "right_arm": ["ee_pose"],
        }
        assert ee_spec["left_arm"]["ee_pose"]["frame"] == "base"
        assert ee_spec["left_arm"]["ee_pose"]["names"] == ["x", "y", "z", "qw", "qx", "qy", "qz"]

        sess = env.create_session(tasks="align_blocks", num_envs=2, action_type="ee", max_steps=3)
        assert env.action_type == "ee"
        assert len(sess["task_specs"]) == 2
        assert all(slot["action_type"] == "ee" for slot in sess["task_specs"])
        sess["task_specs"][0]["metadata"].clear()
        assert sess["task_specs"][1]["metadata"]["action_spec"] == ee_spec
        assert env.action_spec == ee_spec

        env.reset(seeds=[1, 2])
        view = exam_view(env=env)
        assert view.action_type == "ee"
        assert view.action_spec == ee_spec
        assert len(view.task_specs) == 2
        assert list(view.task_specs[0]["metadata"]["camera_spec"]) == ["cam_head"]

        # Mutating returned specs cannot corrupt the link's copies.
        leaked = view.action_spec
        leaked["left_arm"]["tampered"] = {}
        view.task_specs[0]["metadata"].clear()
        assert "tampered" not in view.action_spec["left_arm"]
        assert view.task_specs[0]["metadata"]["action_spec"] == ee_spec


def test_create_session_reports_resolved_slots_with_format_action_specs() -> None:
    assert session_task_specs({"task_spec": {"task_name": "t"}, "num_envs": 2}) == []
    assert session_action_spec([{"metadata": {"action_spec": {}}}]) is None
    # Skipping a malformed slot would shift later slots onto other declarations.
    with pytest.raises(ValueError, match=r"task_specs entries \[1\]"):
        session_task_specs({"task_specs": [{"task_name": "t"}, None, {"task_name": "u"}]})

    class HookSpecEnv(FakeRobotEnv):
        def __init__(self) -> None:
            super().__init__()
            self.extra_fields: dict = {}
            self.returned_specs: list | None = None
            self.closed: list[str] = []

        def describe_task(self, *args, **kwargs):
            spec = super().describe_task(*args, **kwargs)
            spec["metadata"]["action_spec"].update(self.extra_fields)
            return spec

        def _on_create_session(self, params):
            stale = {"left_arm": {"joint_state": joint_spec(["j1"], mode="absolute")}}
            result = {**super()._on_create_session(params), "action_spec": stale}
            if self.returned_specs is not None:
                result["task_specs"] = self.returned_specs
            return result

        def _on_close_session(self, session_id):
            self.closed.append(session_id)
            return super()._on_close_session(session_id)

    with HookSpecEnv() as env:
        ee_spec = env.describe_task("align_blocks", action_type="ee")["metadata"]["action_spec"]
        sess = env.create_session(tasks="align_blocks", action_type="ee")
        assert set(sess) == CreateSessionResult.__required_keys__
        assert sess["task_specs"][0]["metadata"]["action_spec"] == env.action_spec == ee_spec
        env.reset(seeds=[1])
        assert exam_view(env=env).action_spec == ee_spec

        # Every reader of the result sees the slots that BaseEnv looked up, in order.
        names = ["align_blocks", "cover_blocks"]
        sess = env.create_session(tasks=dict.fromkeys(names, 1), force=True)
        assert session_task_specs(sess) == list(env.task_specs)
        assert [spec["task_name"] for spec in env.task_specs] == names
        env.reset(seeds=[1, 2])
        assert [spec["task_name"] for spec in exam_view(env=env).task_specs] == names

        # A forced replacement that declares a field outside the format leaves no session.
        env.extra_fields = {"locomotion": {"velocity": field_spec(3, mode="velocity")}}
        with pytest.raises(ValueError, match="locomotion"):
            env.create_session(tasks="align_blocks", action_type="ee", force=True)
        assert env.action_spec is None and len(env.closed) == 1
        env.extra_fields = {}
        env.returned_specs = [None, env.describe_task("align_blocks", action_type="ee")]
        with pytest.raises(ValueError, match="not TaskSpec mappings"):
            env.create_session(tasks={"align_blocks": 2}, action_type="ee", force=True)
        assert env.action_spec is None and len(env.closed) == 2
        env.returned_specs = [env.describe_task("align_blocks")]
        with pytest.raises(ValueError, match="one TaskSpec per slot"):
            env.create_session(tasks="align_blocks", num_envs=2)
        assert env.session_id is None and len(env.closed) == 3
        env.returned_specs = None
        env.create_session(tasks="align_blocks", action_type="ee")
        assert env.action_spec == ee_spec


def test_session_uses_effective_settings_and_rejects_incomplete_limits() -> None:
    class EffectiveSettings(FakeRobotEnv):
        limits = [2, 3]

        def _on_create_session(self, params):
            return {
                **super()._on_create_session(params),
                "max_steps_per_env": self.limits,
                "sensors": {"depth": False, "calibration": True},
                "auto_reset": True,
            }

    with EffectiveSettings() as env:
        result = env.create_session(tasks="align_blocks", num_envs=2, max_steps=9)
        assert result["max_steps_per_env"] == [2, 3]
        assert result["sensors"] == SensorConfig(calibration=True)
        assert result["auto_reset"] is True
        env.limits = [2]
        with pytest.raises(ValueError, match="max_steps_per_env"):
            env.create_session(tasks="align_blocks", num_envs=2, force=True)
        assert env.session_id is None


def test_score_finish_contract_default_finish_and_batch_state_machine() -> None:
    # BaseEnv requires _on_score() to be implemented, while _on_finish() has a clean default.
    class _MissingScoreEnv(BaseEnv):
        def capabilities(self):
            return {"task_ids": ["t"]}

        def describe_task(self, task_name, env_cfg_type=None, *, action_type=None):
            return {"task_name": task_name}

        def _on_create_session(self, params):
            return {
                "task_specs": [self.describe_task("t", action_type=params["action_type"])],
                "num_envs": 1,
                "max_steps_per_env": [5],
            }

        def _on_reset(self, session_id, params):
            return {"observations": [{"step": 0}]}

        def _on_take_action(self, session_id, actions, *, batch_id=None):
            return {"observations": [{"step": 1}], "step_counts": [1], "dones": [False]}

    with pytest.raises(TypeError):
        _MissingScoreEnv()  # type: ignore[abstract]

    class _ScoreOnlyEnv(BaseEnv):
        def __init__(self) -> None:
            super().__init__()
            self._steps = 0

        def capabilities(self):
            return {
                "task_ids": ["t"],
                "max_slots": 1,

                "supported_reward_modes": ["progress_delta"],
            }

        def describe_task(self, task_name, env_cfg_type=None, *, action_type=None):
            arm = joint_spec([f"joint{i}" for i in range(1, 7)], mode="absolute")
            return {"task_name": task_name, "metadata": {"action_spec": {"arm": {"joint_state": arm}}}}

        def _on_create_session(self, params):
            return {
                "task_specs": [self.describe_task("t", action_type=params["action_type"])],
                "num_envs": 1,
                "max_steps_per_env": [5],
            }

        def _on_reset(self, session_id, params):
            self._steps = 0
            return {"observations": [{"step": 0}]}

        def _on_take_action(self, session_id, actions, *, batch_id=None):
            self._steps += 1
            return {"observations": [{"step": self._steps}], "step_counts": [self._steps], "dones": [False]}

        def _on_get_obs(self, session_id, *, batch_id=None, env_ids=None):
            return {"observations": [{"step": self._steps}], "step_counts": [self._steps], "dones": [False]}

        def _on_score(self, session_id, *, batch_id=None, final_check=False):
            return {"scores": [min(1.0, self._steps * 0.5)], "step_counts": [self._steps]}

    with _ScoreOnlyEnv() as env:
        env.create_session(tasks="t", num_envs=1)

        # Before reset(): step / get_obs / score / finish all fail with STALE_EPISODE.
        for fn in (lambda: env.take_action([{}]), env.get_obs, env.score, env.finish):
            with pytest.raises(SandboxError) as err:
                fn()
            assert err.value.code is ErrorCode.STALE_EPISODE

        rst1 = env.reset(seeds=[1])
        view1 = exam_view(env=env)
        env.take_action([{}])

        # score() evaluates without ending the batch; canonical fields are normalized.
        sc = env.score(final_check=False)
        assert set(sc) == {"scores", "goal_success", "dones", "step_counts", "reward_breakdown"}
        assert sc["scores"] == [0.5]
        assert sc["goal_success"] == [False]
        assert sc["reward_breakdown"][0]["progress"] == 0.5
        # Can continue stepping after score().
        env.take_action([{}])

        # Default _on_finish() delegates to _on_score(final_check=True) + builds summary.
        fin1 = env.finish()
        assert fin1["scores"] == [1.0]
        assert fin1["goal_success"] == [True]
        assert fin1["summary"] == {"num_envs": 1, "mean_score": 1.0, "success_rate": 1.0}
        assert set(fin1) == {
            "scores", "goal_success", "dones", "step_counts", "reward_breakdown", "summary",
        }

        # After finish(), active batch is cleared: step/score/finish/get_obs and old SessionLink are stale.
        for fn in (lambda: env.take_action([{}]), env.get_obs, env.score, env.finish, lambda: view1.take_action([{}])):
            with pytest.raises(SandboxError) as err:
                fn()
            assert err.value.code is ErrorCode.STALE_EPISODE

        # Session reuse: reset() after finish() creates a fresh batch_id on the same session.
        rst2 = env.reset(seeds=[2])
        assert rst2["episode_id"] != rst1["episode_id"]
        env.take_action([{}])
        fin2 = env.finish()
        assert set(fin2) == set(fin1)
        assert fin2["scores"] == [0.5]
