"""Provider results must follow the same contract locally and over RPC."""

from unittest.mock import patch

import numpy as np
import pytest

from robosandbox_api import (
    ErrorCode,
    RpcEnvServer,
    SandboxError,
    ServerConfig,
    connect_rpc_async,
)
from robosandbox_api.access import issue_token_async, link_session, link_session_async
from tests.fake_env import FakeRobotEnv


@pytest.mark.parametrize("method", ["score", "finish"])
@pytest.mark.parametrize("result", [
    {"scores": [0.5, 0.5]},
    {"scores": [True]},
    {"scores": [np.float32(0.2)]},
    {"scores": np.array([1.0])},
    {"reward_breakdown": [None]},
    {"scores": [np.bool_(True)]},
    {"scores": ["1"]},
    {"scores": [float("nan")]},
    {"scores": [float("inf")]},
    {"scores": [1 << 1100]},
    {"step_counts": [1.9]},
    {"step_counts": [True]},
    {"step_counts": [-1]},
    {"step_counts": []},
    {"dones": ["false"]},
    {"dones": [1]},
    {"dones": None},
    {"dones": [False, False]},
    {"goal_success": [1]},
    {"goal_success": []},
])
def test_malformed_provider_vectors_are_rejected(method, result):
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=1)
        env.reset()
        valid = getattr(env, "_on_" + method)(env.session_id)
        with patch.object(env, "_on_" + method, return_value={**valid, **result}):
            with pytest.raises(SandboxError) as err:
                getattr(env, method)()
        assert err.value.code is ErrorCode.INVALID_PROVIDER_RESULT
        assert err.value.fault_owner == "sim"
        # A rejected finish must not commit the corrupt result and end the batch.
        assert env.finish()["scores"] == [0.0]


@pytest.mark.parametrize("summary", [
    None, "bad", {"num_envs": True}, {"num_envs": 2},
    {"num_envs": 1, "mean_score": 0.0},
    {"num_envs": 1, "mean_score": float("nan"), "success_rate": 0.0},
])
def test_finish_rejects_invalid_summary(summary):
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=1)
        env.reset()
        with patch.object(env, "_on_finish", return_value={**env._on_finish(env.session_id), "summary": summary}):
            with pytest.raises(SandboxError) as err:
                env.finish()
        assert err.value.code is ErrorCode.INVALID_PROVIDER_RESULT


@pytest.mark.parametrize("method, field", [
    (method, field) for method in ("score", "finish")
    for field in ("scores", "goal_success", "dones", "step_counts", "reward_breakdown")
] + [("finish", "summary")])
def test_provider_must_supply_each_result_field(method, field):
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks")
        env.reset()
        hook = "_on_" + method
        result = getattr(env, hook)(env.session_id)
        del result[field]
        with patch.object(env, hook, return_value=result), pytest.raises(SandboxError) as err:
            getattr(env, method)()
        assert err.value.code is ErrorCode.INVALID_PROVIDER_RESULT


def _assert_validated_slots(link):
    assert link.get_robot_description([1])[0]["name"] == "arx_x5"
    assert len(link.get_robot_description()) == 2
    for env_ids in ([-1], [True], [False], [2], [0.0], "0", [], [0, 0], 1):
        with pytest.raises(SandboxError):
            link.get_robot_description(env_ids)


def test_local_link_rejects_invalid_slots():
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        with link_session(env=env) as link:
            _assert_validated_slots(link)


@pytest.mark.asyncio
async def test_rpc_link_and_server_validate_slots_and_score_vectors():
    with FakeRobotEnv() as backend:
        server = RpcEnvServer(backend, ServerConfig(port=0, auth_token="owner"))
        await server.start()
        try:
            async with connect_rpc_async(server.url, auth_token="owner") as env:
                await env.create_session(tasks="align_blocks", num_envs=2)
                await env.reset()
                async with await link_session_async(auth=await issue_token_async(env)) as link:
                    _assert_validated_slots(link)
                with patch.object(backend, "_on_score", return_value={"scores": [1, 0], "dones": [0, 1]}):
                    with pytest.raises(SandboxError) as err:
                        await env.score()
                    assert err.value.code is ErrorCode.INVALID_PROVIDER_RESULT
                with patch.object(backend, "_on_finish", return_value={"scores": [1.0]}):
                    with pytest.raises(SandboxError) as err:
                        await env.finish()
                    assert err.value.code is ErrorCode.INVALID_PROVIDER_RESULT
                assert (await env.score(env_ids=[1]))["scores"] == [0.0]
                assert (await env.finish())["scores"] == [0.0, 0.0]
        finally:
            await server.stop()
