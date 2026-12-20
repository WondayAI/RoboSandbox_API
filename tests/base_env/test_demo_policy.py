"""Run the CPU policy against a real session link and the in-memory robot."""

from unittest.mock import patch

import numpy as np
import pytest

from demos.consumer.evaluation.demo_policy import DemoPolicy, eval_episode
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import SandboxError, hold_action
from robosandbox_api.access import link_session


class MaskedEnv(DemoSourceRobotEnv):
    def _on_reset(self, session_id, params):
        return {**super()._on_reset(session_id, params), "dones": self.initial_dones}


@pytest.mark.parametrize("dones", [[False], [0, 1], None])
def test_reset_requires_one_boolean_per_slot_when_reporting_inactive_slots(dones):
    with MaskedEnv() as env:
        env.initial_dones = dones
        env.create_session(tasks="align_blocks", num_envs=2, max_steps=2)
        with pytest.raises(SandboxError, match="reset dones"):
            env.reset()


def test_reset_marks_inactive_slots_before_grant_and_preserves_other_slots_on_partial_reset():
    with MaskedEnv() as env:
        env.initial_dones = [True, False]
        env.create_session(tasks="align_blocks", num_envs=2, max_steps=2)
        env.reset()
        with link_session(env=env) as view:
            assert view.active_env_ids == [1]
            assert view.step_counts == [0, 0]
        env.initial_dones = [True]
        env.reset(env_ids=[1])
        with link_session(env=env) as view:
            assert view.is_done


@pytest.mark.parametrize("num_envs", [1, 3])
def test_demo_handles_a_partial_final_chunk(num_envs):
    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=num_envs, max_steps=3)
        env.reset()
        with link_session(env=env) as view:
            eval_episode(view, DemoPolicy(view.action_spec, action_horizon=2))
            assert view.is_done and view.active_env_ids == []
        assert env.finish()["step_counts"] == [3] * num_envs


def test_demo_updates_each_frame_and_keeps_slot_ids_when_a_slot_finishes():
    events = []

    class RecordingPolicy(DemoPolicy):
        def reset(self):
            events.append("reset")
            super().reset()

        def update_obs(self, observations, env_ids):
            events.append(("obs", list(env_ids), [obs["time"]["sim_step"] for obs in observations]))
            super().update_obs(observations, env_ids)

        def get_action(self, env_ids):
            events.append(("predict", list(env_ids)))
            chunks = super().get_action(env_ids)
            for slot, chunk in zip(env_ids, chunks, strict=True):
                # Distinguish each slot's second command after the batch shrinks.
                chunk[1]["left_ee"]["joint_state"] = [slot / 2]
            return chunks

    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=3, max_steps=4)
        env.reset()
        # Slot 1 will finish on the first action of the second two-step chunk.
        obs = env.get_obs(env_ids=[1])["observations"][0]
        env.take_action([hold_action(obs, env.action_spec)], env_ids=[1])
        with link_session(env=env) as view:
            policy = RecordingPolicy(view.action_spec, action_horizon=2)
            with patch.object(view, "take_action", wraps=view.take_action) as step:
                eval_episode(view, policy)
            assert list(policy.observations) == [0, 2]
            last_actions = step.call_args.args[0]
            assert [a["left_ee"]["joint_state"] for a in last_actions] == [[0.0], [1.0]]
            assert view.step_counts == [4, 4, 4]
    assert events == [
        "reset",
        ("obs", [0, 1, 2], [0, 1, 0]),
        ("predict", [0, 1, 2]),
        ("obs", [0, 1, 2], [1, 2, 1]),
        ("obs", [0, 1, 2], [2, 3, 2]),
        ("predict", [0, 1, 2]),
        ("obs", [0, 2], [3, 3]),
    ]


def test_local_jpeg_is_decoded_before_policy_update():
    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", image_encoding="jpeg", max_steps=1)
        env.reset()
        with link_session(env=env) as view:
            assert isinstance(view.initial_obs()[0]["vision"]["cam_head"]["color"], bytes)
            policy = DemoPolicy(view.action_spec)
            eval_episode(view, policy)
            color = policy.observations[0]["vision"]["cam_head"]["color"]
            assert color.shape == (24, 24, 3) and color.dtype == np.uint8
            assert color[8, 2, 0] > 150 and color[8, 2, 2] < 20


@pytest.mark.parametrize("fault, error", [("nan_at_tail", SandboxError), ("ragged", ValueError)])
def test_invalid_batch_rejected_before_stepping(fault, error):
    class BadPolicy(DemoPolicy):
        def get_action(self, env_ids):
            chunks = super().get_action(env_ids)
            if fault == "nan_at_tail":
                chunks[-1][-1]["right_ee"]["joint_state"] = [float("nan")]
            else:
                chunks[-1].pop()
            return chunks

    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        with link_session(env=env) as view:
            with pytest.raises(error):
                eval_episode(view, BadPolicy(view.action_spec, action_horizon=2))
            assert env.get_obs()["step_counts"] == [0, 0]
