"""Offline unit & integration tests for the Minimal Robot Harness, Infer Demo, and Slime RL Demo."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest

from demos.common.robot_harness import Agent, MockModel
from demos.common.robot_harness.sglang import parse_call
from demos.common.robot_harness.tools import take_action
from demos.consumer.inference.run_inference import run_infer_episode
from demos.consumer.rl.slime_hooks import compute_rm, generate_rollout, pack_trajectory, rollout
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import RpcEnvServer, ServerConfig
from robosandbox_api.access import exam_view, issue_token, link_session, revoke_token


def test_qwen_requires_one_tool_call():
    assert parse_call("<think>Inspect.</think><tool_call><function=get_obs></function></tool_call>") == (
        "get_obs", {},
    )
    actions = [{"arm": {"joint_state": [0.1]}}]
    call = ("<tool_call>\n<function=take_action>\n"
            f"<parameter=actions>{json.dumps(actions)}</parameter>\n</function>\n</tool_call>")
    assert parse_call(call) == ("take_action", {"actions": actions})
    for text in ("No call", call + call, call.replace("actions", "delta"),
                 "<tool_call><function=take_action></function></tool_call>"):
        with pytest.raises(ValueError):
            parse_call(text)


@pytest.mark.parametrize("encoding", ["raw", "jpeg"])
async def test_agent_uses_active_slot_order_without_implicit_reads(encoding):
    from robosandbox_api import decode_rgb_jpeg, hold_action

    model = MockModel()
    prompts = []

    async def record(messages, tools, **kwargs):
        assert [tool["name"] for tool in tools] == ["get_obs", "take_action", "finish"]
        prompts.append(list(messages))
        return await model(messages, tools, **kwargs)

    with DemoSourceRobotEnv() as env:
        env.create_session(tasks=["align_blocks", "cover_blocks"], image_encoding=encoding, max_steps=2)
        env.reset()
        obs = env.get_obs()["observations"][0]
        env.take_action([hold_action(obs, env.action_spec)], env_ids=[0])
        with exam_view(env=env) as view, patch.object(view, "get_obs", wraps=view.get_obs) as read:
            result = await Agent(record).run(view, episode_id="batch")
            assert view.step_counts == [2, 2]
            assert [call.kwargs["env_ids"] for call in read.call_args_list] == [[0, 1], [1]]
            assert prompts[0][1].content == {
                "instructions": {0: "Execute align_blocks", 1: "Execute cover_blocks"},
                "action_spec": view.action_spec,
            }
            assert prompts[1][-2].content == result.turns[0].output_token_ids
            assert [slot["env_id"] for slot in prompts[1][-1].content] == [0, 1]
            assert prompts[1][-1].content[1]["cameras"] == {"cam_head": 1}
            assert decode_rgb_jpeg(prompts[1][-1].images[1]).shape == (24, 24, 3)
            assert set(prompts[2][-1].content) == {"dones", "executed", "step_counts"}
            assert [slot["env_id"] for slot in prompts[3][-1].content] == [1]
            assert len(result.turns[3].arguments["actions"]) == 1
            assert result.tool_trace == ["get_obs", "take_action"] * 2
            assert result.stop_reason == "env_done"
            assert (await Agent(record).run(view, episode_id="done")).turns == []
        assert env.finish()["step_counts"] == [2, 2]


def test_take_action_rejects_incomplete_or_skipped_commands():
    from robosandbox_api import SandboxError, hold_action

    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks")
        env.reset()
        with exam_view(env=env) as view:
            action = hold_action(view.initial_obs()[0], view.action_spec)
            with pytest.raises(SandboxError, match="missing action"):
                take_action(view, [0], [{}])
            with pytest.raises(SandboxError, match="one action"):
                take_action(view, [0], [])
            with patch.object(view, "take_action", return_value={"executed": [False]}):
                with pytest.raises(RuntimeError, match=r"active slots \[0\]"):
                    take_action(view, [0], [action])
            assert view.step_counts == [0]


async def test_agent_reuses_model_with_independent_task_histories():
    agent = Agent(MockModel(action_turns=1))
    with DemoSourceRobotEnv() as env:
        for task in ("align_blocks", "cover_blocks"):
            env.create_session(tasks=task, max_steps=4)
            env.reset()
            with exam_view(env=env) as view:
                result = await agent.run(view, episode_id=task)
                assert task.encode() in bytes(result.turns[0].prompt_token_ids)
                assert result.tool_trace == ["get_obs", "take_action", "finish"]
                assert result.stop_reason == "agent_finish"
                for prev, curr in zip(result.turns, result.turns[1:]):
                    prefix = prev.prompt_token_ids + prev.output_token_ids
                    assert curr.prompt_token_ids[:len(prefix)] == prefix
            assert env.finish()["step_counts"] == [1]
            env.close_session()


@pytest.mark.parametrize(("limit", "reason", "steps"), [(1, "max_turns", 0), (2, "env_done", 1)])
async def test_agent_stops_at_turn_or_environment_limit(limit, reason, steps):
    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", max_steps=1)
        env.reset()
        with exam_view(env=env) as view:
            result = await Agent(MockModel(), limit).run(view, episode_id="limit")
            assert result.stop_reason == reason
        assert env.finish()["step_counts"] == [steps]


async def test_harness_accepts_a_remote_grant():
    with DemoSourceRobotEnv() as env:
        server = RpcEnvServer(env, ServerConfig(port=0, auth_token="examiner-only"))
        await server.start()
        try:
            env.create_session(tasks="align_blocks", max_steps=4)
            env.reset()
            auth = issue_token(env)
            view = await asyncio.to_thread(link_session, auth=auth)
            try:
                result = await Agent(MockModel()).run(view, episode_id="remote")
                assert result.tool_trace == ["get_obs", "take_action"] * 2 + ["finish"]
                assert result.stop_reason == "agent_finish"
            finally:
                await asyncio.to_thread(view.close)
                revoke_token(env, auth.grant_id)
            assert env.finish()["scores"] == [0.5]
        finally:
            await server.stop()


async def test_robotwin_inference_uses_task_embodiment():
    from adapters.robotwin import RoboTwinEnv
    from tests.base_env.test_adapters import _FakeNativeRoboTwinTask

    with RoboTwinEnv(native_factory=_FakeNativeRoboTwinTask) as env:
        report = await run_infer_episode(
            env, model=MockModel(), task_name="beat_block_hammer", seed=0,
            max_steps=4,
        )
        assert report["steps"] == 2
        assert report["stop_reason"] == "agent_finish"
        assert report["goal_success"] is True


def test_infer_demo_closed_book_eval_end_to_end() -> None:
    with DemoSourceRobotEnv() as env:
        model = MockModel()
        report = asyncio.run(
            run_infer_episode(
                env,
                model=model,
                task_name="align_blocks",
                image_encoding="raw",
                seed=101,
                max_steps=5,
                max_turns=6,
            )
        )
        assert report["stop_reason"] == "agent_finish"
        assert report["tools"] == ["get_obs", "take_action"] * 2 + ["finish"]
        assert report["steps"] == 2
        assert report["score"] == 0.4


@pytest.mark.parametrize(("steps", "reward"), [(2, 0.5), (4, 1.0)])
async def test_rollout_packs_only_sampled_tokens(steps, reward):
    import numpy as np

    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", max_steps=4, terminate_on_success=True)
        agent = Agent(MockModel(action_turns=steps), max_turns=8)
        episode, score = await rollout(env, agent, seed=42)
    assert score == reward
    for turn in episode.turns:
        turn.weight_version = 4
        turn.topk_token_ids = np.column_stack([turn.output_token_ids, turn.output_token_ids])
        turn.topk_logprobs = np.column_stack([turn.logprobs, turn.logprobs])
    fields = pack_trajectory(episode)
    response = fields["tokens"][-fields["response_length"]:]
    mask = np.array(fields["loss_mask"], dtype=bool)
    assert len(response) == len(mask) == len(fields["rollout_log_probs"])
    assert 0 < mask.sum() < len(response)
    outputs = [token for turn in episode.turns for token in turn.output_token_ids]
    assert np.array(response)[mask].tolist() == outputs
    assert fields["rollout_topk_token_ids"][mask, 0].tolist() == outputs
    assert np.allclose(fields["rollout_topk_log_probs"][mask, 0], -0.2)
    assert np.allclose(np.array(fields["rollout_log_probs"])[mask], -0.2)
    assert fields["weight_versions"] == ["4"]
    episode.turns[0].logprobs = ()
    with pytest.raises(ValueError, match="Turn 0"):
        pack_trajectory(episode)


async def test_slime_hooks_with_rpc_service(tmp_path, monkeypatch):
    from argparse import Namespace
    from dataclasses import make_dataclass
    from enum import Enum
    from pathlib import Path

    import yaml

    recipe = Path(__file__).resolve().parents[2] / "demos/consumer/rl/slime_recipe.yaml"
    args = Namespace(**yaml.safe_load(recipe.read_text()), sglang_router_ip="localhost",
                     sglang_router_port=1234, hf_checkpoint="test", use_score_centering=False)
    args.task_name = "align_blocks"
    args.max_steps = 4
    token = tmp_path / "control"
    token.write_text("test-token")
    monkeypatch.setenv("TOKEN_FILE", str(token))
    Sample = make_dataclass("Sample", ["index", "metadata", "status", "response", "tokens", "loss_mask",
                                       "rollout_log_probs", "response_length", "multimodal_train_inputs",
                                       "weight_versions"])
    Sample.Status = Enum("Status", "PENDING COMPLETED TRUNCATED")
    request = Sample(10, {"seed": 42}, Sample.Status.PENDING, "", [], None, None, 0, None, [])
    with DemoSourceRobotEnv() as env:
        server = RpcEnvServer(env, ServerConfig(port=0, auth_token="test-token"))
        await server.start()
        try:
            monkeypatch.setenv("SANDBOX_URL", server.url)
            with patch("demos.consumer.rl.slime_hooks._model", return_value=MockModel()):
                sample = await asyncio.to_thread(lambda: asyncio.run(generate_rollout(args, request, {})))
            assert sample.index == request.index and sample.metadata["seed"] == 42
            assert sample.status == Sample.Status.COMPLETED
            assert sample.response_length == len(sample.loss_mask)
            assert await compute_rm(args, sample) == 0.5
            assert env.health()["active_session_id"] is None
        finally:
            await server.stop()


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
