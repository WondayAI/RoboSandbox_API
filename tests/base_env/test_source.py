"""Tests for Peer Provider 1 (Source Adapter), RGB codecs, and isolation facades."""

from __future__ import annotations

import numpy as np
import pytest

from robosandbox_api import (
    DATA_FORMAT_VERSION,
    BaseEnv,
    ErrorCode,
    SandboxEnv,
    SandboxError,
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
    write_session_specs,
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
        assert sess["num_envs"] == 2
        assert sess["is_heterogeneous"] is True

        rst = env.reset(seeds=[10, 20])
        assert len(rst["observations"]) == 2
        assert rst["task_names"] == ["align_blocks", "cover_blocks"]

        res = env.step([{"a": 1}, {"a": 2}])
        assert res["step_counts"] == [1, 1]
        assert "rewards" in res and len(res["rewards"]) == 2

        chunk_res = env.step_chunk(
            [[{"a": 1}, {"a": 1}], [{"a": 2}, {"a": 2}]],
            return_intermediate_obs=True,
        )
        assert chunk_res["step_counts"] == [3, 3]
        assert chunk_res["dones"] == [True, True]
        assert len(chunk_res["intermediate_observations"]) == 2
        assert "chunk_rewards" in chunk_res

        # Partial slot reset leaves slot 1 untouched.
        pr = env.reset(env_ids=[0], seeds=[99])
        assert pr["is_partial"] is True
        assert pr["env_ids"] == [0]
        assert len(pr["observations"]) == 1
        snap = env.observe()
        assert snap["step_counts"] == [0, 3]

        fin = env.finish()
        assert fin["scores"] == [0.0, 1.0]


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
        assert sess["action_type"] == "ee"
        assert sess["action_spec"] == ee_spec
        assert len(sess["task_specs"]) == 2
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
    assert session_task_specs({"task_spec": {"task_name": "t"}, "num_envs": 2}) == [
        {"task_name": "t"}, {"task_name": "t"},
    ]
    assert session_action_spec([{"metadata": {"action_spec": {}}}]) is None
    # Skipping a malformed slot would shift later slots onto other declarations.
    with pytest.raises(ValueError, match=r"task_specs entries \[1\]"):
        session_task_specs({"task_specs": [{"task_name": "t"}, None, {"task_name": "u"}]})
    # The slots replace a stale action_spec, and a Provider's summary task_spec stays.
    arm = {"arm": {"joint_state": joint_spec(["j1"], mode="absolute")}}
    slot = {"task_name": "t", "metadata": {"action_spec": arm}}
    summary = {"task_names": ["t", "t"], "default_max_steps": 5}
    result = {"task_spec": summary, "task_specs": [slot, slot], "action_spec": {"stale": {}}}
    assert write_session_specs(result, session_task_specs(result)) == arm
    assert result == {"task_spec": summary, "task_specs": [slot, slot], "action_spec": arm}

    class HookSpecEnv(FakeRobotEnv):
        def __init__(self) -> None:
            super().__init__()
            self.extra_fields: dict = {}
            self.returned_specs: list = []
            self.closed: list[str] = []

        def describe_task(self, *args, **kwargs):
            spec = super().describe_task(*args, **kwargs)
            spec["metadata"]["action_spec"].update(self.extra_fields)
            return spec

        def _on_create_session(self, params):
            # Neither an empty list nor a session-level spec from the hook overrides the slots.
            stale = {"left_arm": {"joint_state": joint_spec(["j1"], mode="absolute")}}
            return {
                **super()._on_create_session(params),
                "task_specs": self.returned_specs,
                "action_spec": stale,
            }

        def _on_close_session(self, session_id):
            self.closed.append(session_id)
            return super()._on_close_session(session_id)

    with HookSpecEnv() as env:
        ee_spec = env.describe_task("align_blocks", action_type="ee")["metadata"]["action_spec"]
        sess = env.create_session(tasks="align_blocks", action_type="ee")
        assert sess["action_spec"] == env.action_spec == ee_spec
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
        env.returned_specs = []
        env.create_session(tasks="align_blocks", action_type="ee")
        assert env.action_spec == ee_spec


def test_score_finish_contract_default_finish_and_batch_state_machine() -> None:
    # BaseEnv requires _on_score() to be implemented, while _on_finish() has a clean default.
    class _MissingScoreEnv(BaseEnv):
        def capabilities(self):
            return {"task_ids": ["t"]}

        def describe_task(self, task_name, env_cfg_type=None, *, action_type=None):
            return {"task_name": task_name}

        def _on_create_session(self, params):
            return {"task_names": ["t"], "num_envs": 1}

        def _on_reset(self, session_id, params):
            return {"observations": [{"step": 0}]}

        def _on_step(self, session_id, actions, *, batch_id=None):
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
            return {"task_names": ["t"], "num_envs": 1}

        def _on_reset(self, session_id, params):
            self._steps = 0
            return {"observations": [{"step": 0}]}

        def _on_step(self, session_id, actions, *, batch_id=None):
            self._steps += 1
            return {"observations": [{"step": self._steps}], "step_counts": [self._steps], "dones": [False]}

        def _on_observe(self, session_id, *, batch_id=None, env_ids=None):
            return {"observations": [{"step": self._steps}], "step_counts": [self._steps], "dones": [False]}

        def _on_score(self, session_id, *, batch_id=None, final_check=False):
            return {"scores": [min(1.0, self._steps * 0.5)], "step_counts": [self._steps]}

    with _ScoreOnlyEnv() as env:
        env.create_session(tasks="t", num_envs=1)

        # Before reset(): step / observe / score / finish all fail with STALE_EPISODE.
        for fn in (lambda: env.step([{}]), env.observe, env.score, env.finish):
            with pytest.raises(SandboxError) as err:
                fn()
            assert err.value.code is ErrorCode.STALE_EPISODE

        rst1 = env.reset(seeds=[1])
        view1 = exam_view(env=env)
        env.step([{}])

        # score() evaluates without ending the batch; canonical fields are normalized.
        sc = env.score(final_check=False)
        assert sc["scores"] == [0.5]
        assert sc["goal_success"] == [False]
        assert sc["reward_breakdown"][0]["progress"] == 0.5
        assert sc["final_check"] is False

        # Can continue stepping after score().
        env.step([{}])

        # Default _on_finish() delegates to _on_score(final_check=True) + builds summary.
        fin1 = env.finish()
        assert fin1["scores"] == [1.0]
        assert fin1["goal_success"] == [True]
        assert fin1["summary"] == {"num_envs": 1, "mean_score": 1.0, "success_rate": 1.0}
        assert fin1["batch_id"] == rst1["batch_id"]

        # After finish(), active batch is cleared: step/score/finish/observe and old SessionLink are stale.
        for fn in (lambda: env.step([{}]), env.observe, env.score, env.finish, lambda: view1.step([{}])):
            with pytest.raises(SandboxError) as err:
                fn()
            assert err.value.code is ErrorCode.STALE_EPISODE

        # Session reuse: reset() after finish() creates a fresh batch_id on the same session.
        rst2 = env.reset(seeds=[2])
        assert rst2["batch_id"] != rst1["batch_id"]
        env.step([{}])
        fin2 = env.finish()
        assert fin2["batch_id"] == rst2["batch_id"]
        assert fin2["scores"] == [0.5]
