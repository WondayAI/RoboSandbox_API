"""Offline unit & integration tests for the Minimal Robot Harness, Infer Demo, and Slime RL Demo."""

from __future__ import annotations

import asyncio
import json
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest

from demos.common.robot_harness import (
    Harness,
    MockReActModel,
    RoboSandboxAdapter,
    build_context,
    parse_react_reply,
)
from demos.consumer.expert_replay import replay
from demos.consumer.inference.run_inference import run_infer_episode
from demos.consumer.rl.slime_hooks import (
    compute_rm,
    filter_group,
    generate_rollout,
    resolve_sample_cls,
)
from demos.consumer.rl.train_slime import (
    compute_grpo_advantages,
    run_slime_rl_demo,
)
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import RpcEnvServer, ServerConfig
from robosandbox_api.access import exam_view, issue_token, link_session, revoke_token
from tests.fake_env import FakeRobotEnv


def test_parse_react_reply_xml_and_json_fallback() -> None:
    xml_reply = (
        "<think>Inspect robot first.</think>\n"
        "<tool_call>\n<function=act>\n"
        '<parameter=delta>{"left_arm": {"joint_state": [0.1, 0, 0, 0, 0, 0]}}</parameter>\n'
        "<parameter=steps>2</parameter>\n"
        "</function>\n</tool_call>"
    )
    decoded = parse_react_reply(xml_reply)
    assert decoded.thought == "Inspect robot first."
    assert len(decoded.tool_calls) == 1
    assert decoded.tool_calls[0].name == "act"
    assert decoded.tool_calls[0].arguments["steps"] == 2
    assert decoded.tool_calls[0].arguments["delta"]["left_arm"]["joint_state"][0] == 0.1

    json_reply = '<tool_call>{"name": "finish", "arguments": {"status": "completed"}}</tool_call>'
    decoded2 = parse_react_reply(json_reply)
    assert len(decoded2.tool_calls) == 1
    assert decoded2.tool_calls[0].name == "finish"
    assert decoded2.tool_calls[0].arguments == {"status": "completed"}


def test_robot_harness_tools_over_exam_view() -> None:
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=1, action_type="joint", max_steps=5)
        env.reset(seeds=[42])
        view = exam_view(env=env)

        # The tools read the link's action_spec and task_specs. No examiner data is passed in.
        tools = RoboSandboxAdapter(view)

        # 1) describe_robot
        desc = tools.execute("describe_robot")
        assert desc.ok is True
        assert desc.data["action_paths"] == {"left_arm/joint_state": 6, "right_arm/joint_state": 6}
        assert desc.data["action_type"] == "joint"
        assert "left_arm/joint_state: float64[6] (rad, absolute)" in desc.data["action_signature"]
        assert "state/left_arm/joint_state: float64[6] (rad)" in desc.data["observation_signature"]
        assert "vision/cam_head/color: uint8[16, 16, 3] (RGB)" in desc.data["observation_signature"]
        assert "depth" not in desc.data["observation_signature"]
        assert "segmentation" not in desc.data["observation_signature"]

        # 2) get_obs (produces lossless BMP RGB frames, no rewards)
        obs = tools.execute("get_obs")
        assert obs.ok is True
        assert len(obs.images) == 1
        assert obs.images[0][:2] == b"BM"
        assert "rewards" not in obs.data

        # The test robot has no right-arm reading. The caller must specify that target.
        missing = tools.execute("act")
        assert not missing.ok and "right_arm/joint_state" in missing.data["error"]
        assert view.step_counts == [0]
        act_res = tools.execute(
            "act",
            {
                "action": {"right_arm": {"joint_state": [0.0] * 6}},
                "delta": {"left_arm": {"joint_state": [0.1, 0, 0, 0, 0, 0]}},
                "steps": 2,
            },
        )
        assert act_res.ok is True
        assert act_res.data["step_count"] == 2

        # Unknown paths and flat keys return structured errors without stepping.
        bad = tools.execute("act", {"delta": {"left_arm": {"ee_pose": [0.0] * 7}}})
        assert bad.ok is False and "Unknown delta paths ['left_arm/ee_pose']" in bad.data["error"]
        flat = tools.execute("act", {"action": {"right_arm_joint_state": [0.0] * 6}})
        assert flat.ok is False and "must map parts to fields" in flat.data["error"]
        unk = tools.execute("teleport_robot")
        assert unk.ok is False

        # 4) finish (only marks agent side, does NOT call env.finish())
        fin = tools.execute("finish", {"status": "completed", "summary": "done"})
        assert fin.ok is True
        assert tools.agent_finished is True

        # Examiner still owns official finish()
        report = env.finish()
        assert report["step_counts"] == [2]


async def test_run_turn_runs_the_whole_agent_loop_using_only_link_input() -> None:
    prompts = []

    class RecordingModel(MockReActModel):
        async def generate(self, messages, tools, **kwargs):
            prompts.append(list(messages))
            return await super().generate(messages, tools, **kwargs)

    with DemoSourceRobotEnv() as env:
        env.create_session(tasks=["align_blocks", "cover_blocks"], max_steps=4)
        env.reset()
        with exam_view(env=env) as view:
            harness = Harness(RecordingModel(action_turns=1))
            ctx = build_context(view, slot_idx=1)
            assert ctx.task_name == "cover_blocks"
            assert ctx.instruction == view.instructions[1] == "Execute cover_blocks"
            assert [spec.name for spec in ctx.tools.declarations()] == [
                "describe_robot", "get_obs", "act", "finish",
            ]
            result = await harness.run_turn(ctx)
            assert [t.turn_idx for t in result.turns] == [0, 1, 2, 3]
            assert len(prompts) == 4
            assert ctx.instruction in prompts[0][1].text
            assert prompts[1][-2].sampled_token_ids == result.turns[0].generation.output_token_ids
            assert prompts[1][-1].tool_name == "describe_robot"
            assert prompts[2][-1].tool_name == "get_obs" and prompts[2][-1].images
            assert prompts[3][-1].tool_name == "act"
            assert [call["tool"] for call in result.tool_trace] == [
                "describe_robot", "get_obs", "act", "finish",
            ]
            assert result.stop_reason == "agent_finish"
            assert result.step_rewards == []
            assert view.step_counts == [1, 1]
        assert env.finish()["step_counts"] == [1, 1]


async def test_harness_reuses_model_with_independent_task_histories():
    class RecordingModel(MockReActModel):
        async def generate(self, messages, tools, *, episode_id, turn_idx, **kwargs):
            if turn_idx == 0:
                assert [message.role for message in messages] == ["system", "user"]
                assert episode_id in messages[1].text
            return await super().generate(
                messages, tools, episode_id=episode_id, turn_idx=turn_idx, **kwargs
            )

    harness = Harness(RecordingModel(action_turns=1))
    with DemoSourceRobotEnv() as env:
        for task in ("align_blocks", "cover_blocks"):
            env.create_session(tasks=task, max_steps=4)
            env.reset()
            with exam_view(env=env) as view:
                ctx = build_context(view, episode_id=task)
                result = await harness.run_turn(ctx)
            assert result.task_name == task
            assert [entry["tool"] for entry in result.tool_trace] == [
                "describe_robot", "get_obs", "act", "finish",
            ]
            assert env.finish()["step_counts"] == [1]
            env.close_session()


async def test_run_turn_handles_a_missing_call_and_stops_dispatch_at_finish():
    class ScriptedModel(MockReActModel):
        def _plan_reply(self, messages, turn_idx):
            if turn_idx == 0:
                return "Inspect the scene."
            assert turn_idx == 1 and "No <tool_call>" in messages[-1].text
            return (
                '<tool_call>{"name": "get_obs", "arguments": {}}</tool_call>'
                '<tool_call>{"name": "finish", "arguments": {"status": "failed"}}</tool_call>'
                '<tool_call>{"name": "act", "arguments": {}}</tool_call>'
            )

    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks")
        env.reset()
        with exam_view(env=env) as view:
            harness = Harness(ScriptedModel())
            result = await harness.run_turn(build_context(view))
            assert len(result.turns) == 2
            assert result.turns[0].tool_outputs == ()
            assert [event["tool"] for event in result.tool_trace] == ["get_obs", "finish"]
            assert result.finish_status == "failed"
        assert env.finish()["step_counts"] == [0]


@pytest.mark.parametrize(("limit", "reason", "steps"), [(1, "max_turns", 0), (6, "env_done", 1)])
async def test_run_turn_stops_at_turn_or_environment_limit(limit, reason, steps):
    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", max_steps=1)
        env.reset()
        harness = Harness(MockReActModel(), max_turns=limit)
        ctx = build_context(env)
        assert ctx.instruction == env.get_obs()["observations"][0]["instruction"]
        result = await harness.run_turn(ctx)
        assert result.stop_reason == reason
        assert not result.agent_finished
        assert env.finish()["step_counts"] == [steps]


async def test_harness_accepts_a_remote_grant():
    with DemoSourceRobotEnv() as env:
        server = RpcEnvServer(env, ServerConfig(port=0, auth_token="examiner-only"))
        await server.start()
        try:
            env.create_session(tasks="align_blocks", action_type="ee", max_steps=4)
            env.reset()
            auth = issue_token(env)
            view = await asyncio.to_thread(link_session, auth=auth)
            try:
                harness = Harness(MockReActModel())
                ctx = build_context(view)
                result = await harness.run_turn(ctx)
                assert all(call["ok"] for call in result.tool_trace)
                assert result.step_rewards == []
                assert result.stop_reason == "agent_finish"
            finally:
                await asyncio.to_thread(view.close)
                revoke_token(env, auth.grant_id)
            assert env.finish()["scores"] == [0.5]
        finally:
            await server.stop()


def test_infer_demo_closed_book_eval_end_to_end() -> None:
    with DemoSourceRobotEnv() as env:
        model = MockReActModel(action_turns=2, seed=7)
        report = asyncio.run(
            run_infer_episode(
                env,
                model=model,
                task_name="align_blocks",
                action_type="joint",
                image_encoding="raw",
                seed=101,
                max_steps=5,
                max_turns=6,
            )
        )
        assert report["isolation_verified"]["get_obs_reward_free"] is True
        assert "score" in report["isolation_verified"]["blocked_apis"]
        assert "finish" in report["isolation_verified"]["blocked_apis"]
        assert report["harness"]["agent_finished"] is True
        assert report["harness"]["stop_reason"] == "agent_finish"
        tool_names = [t["tool"] for t in report["harness"]["tool_trace"]]
        assert tool_names == ["describe_robot", "get_obs", "act", "act", "finish"]
        assert report["harness"]["step_count"] == 2
        assert "score" in report["examiner_evaluation"]


def test_slime_rl_hooks_and_mock_training_loop() -> None:
    sample_cls = resolve_sample_cls()
    with DemoSourceRobotEnv() as env:
        hook_args = Namespace(
            task_name="align_blocks",
            env_cfg_type="arx_x5",
            action_type="joint",
            image_encoding="raw",
            max_steps=4,
            max_turns=6,
            reuse_session=True,
            custom_rm_path="demos.consumer.rl.slime_hooks.compute_rm",
            filter_zero_variance_groups=False,
            sample_cls=sample_cls,
        )
        samples = []
        for idx in range(2):
            req = sample_cls()
            req.group_index = 0
            req.metadata = {"rollout_id": f"r{idx}", "task": "align_blocks", "seed": 10 + idx}
            # Vary action_turns so one episode reaches max_steps (higher env.score()) than the other!
            model = MockReActModel(action_turns=2 if idx == 0 else 4, seed=idx)
            out = asyncio.run(
                generate_rollout(hook_args, req, {"temperature": 1.0}, env=env, model=model)
            )
            assert len(out) == 1
            samples.append(out[0])

        # Verify env.score() API was explicitly called and recorded
        assert samples[0].metadata["env_signal"]["score_api_called"] is True
        assert samples[1].metadata["env_signal"]["goal_success"] is True
        assert samples[0].metadata["env_signal"]["goal_success"] is False

        # Verify TITO packing invariants
        for s in samples:
            assert s.response_length > 0
            assert len(s.loss_mask) == s.response_length
            assert len(s.rollout_log_probs) == s.response_length
            assert 0 < sum(s.loss_mask) < s.response_length  # assistant=1, tool_response=0

        # Verify Slime custom RM converts Env score() signal into differentiated rewards
        rewards = asyncio.run(compute_rm(hook_args, samples))
        assert isinstance(rewards, list) and len(rewards) == 2
        assert rewards[1] > rewards[0], f"Expected higher reward for completed task: {rewards}"
        for s, r in zip(samples, rewards):
            s.reward = r

        assert filter_group(hook_args, samples) is True
        adv = compute_grpo_advantages(samples)
        assert adv[1] > 0.0 and adv[0] < 0.0

        # Failed sample causes filter_group to drop the group
        bad = sample_cls()
        bad.remove_sample = True
        assert filter_group(hook_args, [samples[0], bad]) is False

    # Full CLI driver in mock CPU mode
    cli_args = Namespace(
        provider="source",
        url=None,
        token=None,
        token_file=None,
        image=None,
        gpu="0",
        assets_root=None,
        task_config="demo_clean",
        task="align_blocks",
        env_cfg_type="arx_x5",
        action_type="joint",
        image_encoding="raw",
        max_steps=4,
        seed=100,
        rl_steps=2,
        group_size=2,
        max_turns=6,
        sglang_router=None,
        sglang_workers=None,
        sglang_admin_key="",
        model_dir=None,
        score_centering_top_k=32,
        max_new_tokens=256,
        lr=2e-5,
        output=None,
    )
    report = asyncio.run(run_slime_rl_demo(cli_args))
    assert report["status"] == "PASS"
    assert len(report["steps"]) == 2
    assert all(step["group_kept"] for step in report["steps"])


def test_wire_builtin_numpy_codec_roundtrip_and_blocks_pickle_object() -> None:
    import msgpack
    import numpy as np

    from robosandbox_api.base_env.protocol import ErrorCode, SandboxError
    from robosandbox_api.base_env.rpc.wire import RpcFrame, decode_frame, encode_frame

    rgb = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    non_contig = rgb[:, ::-1, :]
    scalar = np.float32(3.25)
    frame = RpcFrame(
        message_type="take_action_result",
        request_id="req-1",
        payload={
            "rgb": rgb,
            "flipped": non_contig,
            "scalar": scalar,
            "cplx": complex(1.5, -2.5),
            "empty": np.zeros((0, 3), dtype=np.float64),
        },
    )
    raw = encode_frame(frame)
    decoded = decode_frame(raw)
    assert np.array_equal(decoded.payload["rgb"], rgb)
    assert np.array_equal(decoded.payload["flipped"], non_contig)
    assert decoded.payload["scalar"] == scalar
    assert decoded.payload["cplx"] == complex(1.5, -2.5)
    assert decoded.payload["empty"].shape == (0, 3)

    # Crafted object-dtype wire payload (msgpack_numpy pickle path) must be rejected.
    malicious = msgpack.packb(
        {
            "message_type": "take_action",
            "message_id": "req-bad",
            "payload": {
                "evil": {
                    b"nd": True,
                    b"type": "|O",
                    b"kind": b"O",
                    b"shape": (1,),
                    b"data": b"not-a-valid-pickle",
                }
            },
        },
        use_bin_type=True,
    )
    with pytest.raises(SandboxError) as exc_info:
        decode_frame(malicious)
    assert exc_info.value.code is ErrorCode.INVALID_FRAME


def test_describe_robot_reads_signatures_from_the_active_slot() -> None:
    class PartialObservationEnv(DemoSourceRobotEnv):
        def _make_obs(self, idx):
            obs = super()._make_obs(idx)
            del obs["state"]["left_arm"]["ee_pose"]
            return obs

    with PartialObservationEnv() as env:
        env.create_session(tasks=["align_blocks", "cover_blocks"], action_type="ee")
        env.reset()
        with exam_view(env=env) as view:
            for handle in (env, view):
                tools = RoboSandboxAdapter(handle, slot_idx=1)
                data = tools.describe_robot().data
                assert data["task_name"] == "cover_blocks"
                assert "left_arm/ee_pose: float64[7] (m, base, absolute)" in data["action_signature"]
                assert "left_ee/joint_state: float64[1] (normalized, absolute, [0.0, 1.0])" in data["action_signature"]
                assert "state/left_arm/joint_state: float64[6] (rad)" in data["observation_signature"]
                assert "vision/cam_head/color: uint8[24, 24, 3] (RGB)" in data["observation_signature"]
                assert "state/left_arm/ee_pose" not in data["observation_signature"]
                assert data["state_spec"] == handle.task_specs[1]["metadata"]["state_spec"]
                data["state_spec"].clear()
                assert tools.describe_robot().data["state_spec"]
                assert tools.step_count == 0


def test_robot_harness_act_empty_args_marks_noop_hold() -> None:
    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True, max_steps=5, force=True)
        env.reset(seeds=[7])
        tools = RoboSandboxAdapter(env)
        with patch.object(env, "get_obs", wraps=env.get_obs) as get_obs:
            out = tools.act()
            get_obs.assert_called_once_with()
        assert out.ok is True
        assert out.data.get("noop_hold") is True
        assert "held its current pose" in out.data.get("note", "")
        env.close_session()


def test_robot_harness_act_refreshes_state_after_step() -> None:
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=1, action_type="joint", max_steps=5)
        env.reset(seeds=[7])
        tools = RoboSandboxAdapter(env)
        action = {
            "left_arm": {"joint_state": [0.0] * 6},
            "right_arm": {"joint_state": [0.0] * 6},
        }

        out = tools.act(action=action)

        assert out.ok is True
        assert out.data["step_count"] == 1
        assert out.data["state"]["left_arm"]["joint_state"][0] == 1.0


def test_env_factory_docker_wspkg_cli_args(tmp_path: Path) -> None:
    import argparse

    from demos.common.env_factory import add_provider_args

    parser = argparse.ArgumentParser()
    add_provider_args(parser)
    wspkg = tmp_path / "pkgs"
    wspkg.mkdir()
    args = parser.parse_args(
        [
            "--provider",
            "docker",
            "--image",
            "registry/wondersim:test-ovrtx",
            "--wspkg-dir",
            str(wspkg),
            "--docker-volume",
            f"{wspkg}:/extra:ro",
        ]
    )
    assert args.provider == "docker"
    assert args.wspkg_dir == wspkg
    assert args.action_type == "ee"
    assert args.docker_renderer == "ovrtx"
    assert args.docker_volume == [f"{wspkg}:/extra:ro"]


@pytest.mark.parametrize(
    ("trace_robot", "override", "expected"),
    [
        (None, None, "pi_x5_mobile"),
        ("tianji_wujihand2", None, "tianji_wujihand2"),
        ("tianji_wujihand2", "dual_yam", "dual_yam"),
    ],
)
def test_replay_uses_same_robot_for_docker_and_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trace_robot: str | None,
    override: str | None,
    expected: str,
) -> None:
    argv = ["replay.py", "--provider", "docker", "--image", "registry/wondersim:test-ovrtx"]
    if trace_robot:
        trace = tmp_path / "trace.json"
        data = {"task_name": "test_task", "env_cfg_type": trace_robot, "action_type": "ee", "actions": [{}]}
        trace.write_text(json.dumps(data), encoding="utf-8")
        argv.extend(["--trace", str(trace)])
    if override:
        argv.extend(["--env-cfg-type", override])
    monkeypatch.setattr(sys, "argv", argv)

    sample = DemoSourceRobotEnv().describe_task("align_blocks", action_type="ee")
    state = {
        part: {name: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] if name == "ee_pose" else [1.0]}
        for part, fields in sample["metadata"]["action_spec"].items()
        for name in fields
    }
    with patch("robosandbox_api.open_docker") as launch:
        env = launch.return_value.__enter__.return_value
        env.action_spec = sample["metadata"]["action_spec"]
        env.get_obs.return_value = {"observations": [{"state": state}]}
        env.score.side_effect = [
            {"scores": [0.0], "goal_success": [False]},
            {"scores": [1.0], "goal_success": [True]},
        ]
        env.take_action.return_value = {"step_counts": [1], "executed": [True], "dones": [True]}
        env.finish.return_value = {"scores": [1.0], "goal_success": [True], "step_counts": [1]}
        replay.main()
        env.get_obs.assert_called_once_with()

    startup_args = launch.call_args.args[0].extra_args
    assert startup_args[startup_args.index("--env_cfg_type") + 1] == expected
    assert env.create_session.call_args.kwargs["env_cfg_type"] == expected
