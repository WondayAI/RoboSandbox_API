"""Slot selection for a single control step, including candidate access over RPC."""

from __future__ import annotations

import asyncio

import pytest

from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import (
    ErrorCode,
    RpcEnvServer,
    SandboxError,
    ServerConfig,
    connect_rpc,
    connect_rpc_async,
    hold_action,
)
from robosandbox_api.access import issue_token, issue_token_async, link_session, link_session_async
from robosandbox_api.base_env.rpc import MessageType
from tests.fake_env import FakeRobotEnv


def test_subset_preserves_action_order_and_reports_all_slots() -> None:
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=3, max_steps=2)
        env.reset()
        actions = [{"target": 22}, {"target": 11}]
        result = env.take_action(actions, env_ids=(2, 0))
        assert env.last_actions_by_slot == {2: {"target": 22}, 0: {"target": 11}}
        assert result == {
            "step_counts": [1, 0, 1], "dones": [False, False, False], "executed": [True, False, True],
        }
        assert env.get_obs(env_ids=[1, 2])["step_counts"] == [0, 1]
        # The selection belongs to the call. Omitting it restores full session order.
        assert env.take_action([{}, {}, {}]) == {
            "step_counts": [2, 1, 2], "dones": [True, False, True], "executed": [True, True, True],
        }
        assert env.take_action([None, {}, None], env_ids=None) == {
            "step_counts": [2, 2, 2], "dones": [True, True, True], "executed": [False, True, False],
        }


def test_link_tracks_done_slots_as_the_action_batch_shrinks() -> None:
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=3, max_steps=2)
        env.reset()
        env.take_action([{}], env_ids=[1])
        with link_session(env=env) as view:
            assert view.active_env_ids == [0, 1, 2]
            result = view.take_action([{}, {}, {}], env_ids=[1, 2, 0])
            assert result["dones"] == [False, True, False]
            assert view.active_env_ids == [0, 2]
            ids = view.active_env_ids
            assert view.get_obs(env_ids=ids)["step_counts"] == [1, 1]
            assert view.take_action([{}, {}], env_ids=ids) == {
                "step_counts": [2, 2, 2], "dones": [True, True, True], "executed": [True, False, True],
            }
            assert view.step_counts == [2, 2, 2]
            assert view.is_done and view.active_env_ids == []
        assert env.finish()["step_counts"] == [2, 2, 2]


@pytest.mark.parametrize(
    "ids, count",
    [
        ([], 0), ([1, 1], 2), ([0, -1], 2), ([0, 3], 2),
        ([0, True], 2), ([0, 1.0], 2), ([0, "1"], 2), ([0, None], 2),
        ([2, 0], 1), ([2, 0], 3), ([1], 0), (1, 1), ("1", 1),
    ],
)
def test_invalid_selection_never_steps_a_slot(ids, count) -> None:
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=3)
        env.reset()
        with link_session(env=env) as view:
            for caller in (env, view):
                with pytest.raises(SandboxError):
                    caller.take_action([{}] * count, env_ids=ids)
                assert env.step_call_count == 0
                assert env.get_obs()["step_counts"] == [0, 0, 0]
                assert view.step_counts == [0, 0, 0]


def test_invalid_second_action_cannot_partially_advance_the_mock_robot() -> None:
    with DemoSourceRobotEnv() as env:
        assert env.capabilities()["supports_independent_step"]
        env.create_session(tasks="align_blocks", num_envs=3)
        env.reset()
        action = hold_action(env.get_obs()["observations"][0], env.action_spec)
        with pytest.raises(SandboxError) as exc:
            env.take_action([action, {}], env_ids=[2, 0])
        assert exc.value.code == ErrorCode.INVALID_ACTION
        assert env.score()["step_counts"] == [0, 0, 0]
        assert env.take_action([action], env_ids=[2])["step_counts"] == [0, 0, 1]


def test_provider_cannot_report_execution_for_skipped_slots() -> None:
    class BadProvider(FakeRobotEnv):
        def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
            return {"step_counts": [1, 1], "dones": [False, False], "executed": [True, True]}

    with BadProvider() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        with pytest.raises(SandboxError) as exc:
            env.take_action([{}], env_ids=[0])
        assert exc.value.code == ErrorCode.INVALID_PROVIDER_RESULT
        assert exc.value.write_state == "lost"
        with pytest.raises(SandboxError, match="no longer active"):
            link_session(env=env)


@pytest.fixture
async def rpc_server():
    with FakeRobotEnv() as backend:
        server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0, auth_token="test-owner"))
        await server.start()
        try:
            yield server.url, backend
        finally:
            await server.stop()


@pytest.mark.asyncio
async def test_rpc_and_remote_link_route_actions_to_the_requested_slots(rpc_server) -> None:
    url, backend = rpc_server
    async with connect_rpc_async(url, auth_token="test-owner") as env:
        await env.create_session(tasks="align_blocks", num_envs=3, max_steps=2)
        await env.reset()
        with pytest.raises(SandboxError):
            await env.take_action([{}, {}], env_ids=[2, 2])
        # Exercise server-side validation with a full-length payload whose IDs are invalid.
        with pytest.raises(SandboxError) as exc:
            await env._request(
                MessageType.TAKE_ACTION, {"actions": [{}, {}, {}], "env_ids": [0, 1, 1]},
                session_id=env.session_id, batch_id=env.batch_id,
            )
        assert exc.value.code == ErrorCode.INVALID_ACTION
        assert backend.step_call_count == 0
        first = await env.take_action([{"a": 2}, {"a": 0}], env_ids=[2, 0])
        assert first["executed"] == [True, False, True]
        assert backend.last_actions_by_slot == {0: {"a": 0}, 2: {"a": 2}}
        auth = await issue_token_async(env)
        async with await link_session_async(auth=auth) as view:
            with pytest.raises(SandboxError):
                await view.take_action([{}], env_ids=[0, 1])
            assert backend.step_call_count == 1
            assert view.step_counts == [1, 0, 1]
            assert await view.take_action([{}, {}], env_ids=[2, 1]) == {
                "step_counts": [1, 1, 2], "dones": [False, False, True], "executed": [False, True, True],
            }
            assert view.active_env_ids == [0, 1]
            final = await view.take_action([{}, {}, {}], env_ids=[2, 0, 1])
            assert final["executed"] == [True, True, False]
            assert view.is_done
        assert (await env.get_obs())["step_counts"] == [2, 2, 2]


@pytest.mark.asyncio
async def test_sync_rpc_and_link_forward_env_ids(rpc_server) -> None:
    url, backend = rpc_server

    def run():
        with connect_rpc(url, auth_token="test-owner") as env:
            env.create_session(tasks="align_blocks", num_envs=2, max_steps=1)
            env.reset()
            assert env.take_action([{}], env_ids=[1])["executed"] == [False, True]
            with link_session(auth=issue_token(env)) as view:
                assert view.active_env_ids == [0]
                assert view.take_action([{}], env_ids=[0])["executed"] == [True, False]
                assert view.is_done
            assert env.finish()["step_counts"] == [1, 1]

    await asyncio.to_thread(run)
    assert backend.step_call_count == 2


@pytest.mark.asyncio
async def test_older_rpc_server_cannot_silently_ignore_reordered_ids(rpc_server, monkeypatch) -> None:
    url, backend = rpc_server
    dispatch = RpcEnvServer._dispatch_frame

    async def legacy_dispatch(self, frame, **kwargs):
        reply = await dispatch(self, frame, **kwargs)
        if frame.message_type == "hello":
            reply.payload.pop("supports_take_action_env_ids", None)
        return reply

    monkeypatch.setattr(RpcEnvServer, "_dispatch_frame", legacy_dispatch)
    async with connect_rpc_async(url, auth_token="test-owner") as env:
        await env.create_session(tasks="align_blocks", num_envs=2)
        await env.reset()
        auth = await issue_token_async(env)
        async with await link_session_async(auth=auth) as view:
            for caller in (env, view):
                with pytest.raises(SandboxError) as exc:
                    await caller.take_action([{}, {}], env_ids=[1, 0])
                assert exc.value.code == ErrorCode.UNSUPPORTED_OPERATION
                assert backend.step_call_count == 0
            assert (await view.take_action([{}, {}]))["step_counts"] == [1, 1]
        assert (await env.take_action([{}, {}]))["step_counts"] == [2, 2]


@pytest.mark.asyncio
async def test_take_action_chunk_and_score_support_env_ids(rpc_server) -> None:
    url, _ = rpc_server

    def run():
        with connect_rpc(url, auth_token="test-owner") as env:
            env.create_session(tasks="align_blocks", num_envs=3, max_steps=3)
            env.reset()
            chunk_res = env.take_action_chunk([[{}, {}]], env_ids=[1])
            assert chunk_res["executed_steps"] == [0, 2, 0]
            assert chunk_res["step_counts"] == [0, 2, 0]
            sc = env.score(env_ids=[1, 0])
            assert sc["step_counts"] == [2, 0]
            assert len(sc["scores"]) == 2
            with link_session(auth=issue_token(env)) as view:
                res = view.take_action_chunk([[{}], [{}]], env_ids=[2, 0])
                assert res["executed_steps"] == [1, 0, 1]
                assert res["step_counts"] == [1, 2, 1]
            assert env.score()["step_counts"] == [1, 2, 1]

    await asyncio.to_thread(run)
