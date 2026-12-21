"""Check provider score data before conversion and slot IDs on restricted links."""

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
    {},
    {"scores": [0.5, 0.5]},
    {"scores": [True]},
    {"scores": [np.bool_(True)]},
    {"scores": ["1"]},
    {"scores": [float("nan")]},
    {"scores": [float("inf")]},
    {"scores": [1 << 1100]},
    {"scores": [1], "step_counts": [1.9]},
    {"scores": [1], "step_counts": [True]},
    {"scores": [1], "step_counts": [-1]},
    {"scores": [1], "step_counts": []},
    {"scores": [1], "dones": ["false"]},
    {"scores": [1], "dones": [1]},
    {"scores": [1], "dones": None},
    {"scores": [1], "dones": [False, False]},
    {"scores": [1], "goal_success": [1]},
    {"scores": [1], "goal_success": []},
])
def test_malformed_provider_vectors_rejected_before_conversion(method, result):
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=1)
        env.reset()
        with patch.object(env, "_on_" + method, return_value=result):
            with pytest.raises(SandboxError) as err:
                getattr(env, method)()
        assert err.value.code is ErrorCode.INVALID_FRAME
        assert err.value.fault_owner == "sim"
        # A rejected finish must not commit the corrupt result and end the batch.
        assert env.finish()["scores"] == [0.0]


@pytest.mark.parametrize("summary", [None, "bad", {"num_envs": True}, {"num_envs": 2}])
def test_finish_rejects_invalid_summary(summary):
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=1)
        env.reset()
        with patch.object(env, "_on_finish", return_value={"scores": [1], "summary": summary}):
            with pytest.raises(SandboxError) as err:
                env.finish()
        assert err.value.code is ErrorCode.INVALID_FRAME


def test_optional_vectors_and_numpy_scalars_keep_their_documented_meaning():
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        with patch.object(env, "_on_score", return_value={"scores": [np.float32(0.5)]}):
            result = env.score(env_ids=[1])
        assert result["scores"] == [0.5]
        assert result["goal_success"] == result["dones"] == [False]
        assert result["step_counts"] == [0]
        values = {
            "scores": np.array([0, 1]),
            "goal_success": [False, np.bool_(True)],
            "dones": [np.bool_(True), True],
            "step_counts": [np.int64(3), 4],
        }
        with patch.object(env, "_on_finish", return_value=values):
            result = env.finish()
        assert result["summary"] == {"num_envs": 2, "mean_score": 0.5, "success_rate": 0.5}
        assert type(result["step_counts"][0]) is int
        assert type(result["dones"][0]) is bool
        assert type(result["scores"][0]) is float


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
                # Simulate an RPC backend bypassing BaseEnv's normalization.
                with patch.object(backend, "score", return_value={"scores": [1, 0], "dones": [0, 1]}):
                    with pytest.raises(SandboxError) as err:
                        await env.score()
                    assert err.value.code is ErrorCode.INVALID_FRAME
                with patch.object(backend, "finish", return_value={"scores": [1.0]}):
                    with pytest.raises(SandboxError) as err:
                        await env.finish()
                    assert err.value.code is ErrorCode.INVALID_FRAME
                assert (await env.score(env_ids=[1]))["scores"] == [0.0]
                assert (await env.finish())["scores"] == [0.0, 0.0]
        finally:
            await server.stop()
