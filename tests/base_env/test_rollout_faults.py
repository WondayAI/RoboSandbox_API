"""Only completed control steps and valid provider verdicts can earn rewards."""

import asyncio
from contextlib import asynccontextmanager
import threading

import pytest

from robosandbox_api import BaseEnv, ErrorCode, SandboxError, connect_rpc
from robosandbox_api.base_env.rpc import AsyncPodPool, PoolStats, RpcEnvServer, ServerConfig
from tests.fake_env import FakeRobotEnv


@asynccontextmanager
async def _server(env, **kwargs):
    server = RpcEnvServer(env, ServerConfig(host="127.0.0.1", port=0, **kwargs))
    await server.start()
    try:
        yield server
    finally:
        await server.stop()
        env.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason, valid", [("sim_crash", False), ("failed", True), ("timeout", True)])
async def test_zero_reward_distinguishes_simulator_crash_from_failure(reason, valid, caplog):
    class Provider(FakeRobotEnv):
        def _on_finish(self, *args, **kwargs):
            return {**super()._on_finish(*args, **kwargs), "scores": [0.0], "goal_success": [False],
                    "reward_breakdown": [{"terminal_reason": reason}]}

    async with _server(Provider()) as server:
        async with AsyncPodPool([server.url], quarantine_s=0) as pool:
            stats = PoolStats()
            result = await pool.run_rollout(episode_idx=0, task_name="align_blocks", max_attempts=2,
                                            max_steps=1, stats=stats)
            assert result.ok is result.has_valid_reward is valid
            assert result.score == 0
            crashes = [r for r in caplog.records if getattr(r, "code", None) == ErrorCode.SIMULATOR_CRASHED.value]
            assert len(crashes) == (0 if valid else result.attempts)
            if not valid:
                assert result.fault_owner == "sim"
                assert result.error_code == ErrorCode.SIMULATOR_CRASHED.value
                assert stats.succeeded == stats.policy_failures == 0
                assert stats.sim_retries == stats.dropped_invalid_reward == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("breakdown", [
    [{"terminal_reason": "sim_crash"}, {}], {"terminal_reason": "sim_crash"}, [False],
])
async def test_malformed_finish_breakdown_cannot_hide_a_crash(breakdown):
    class Broken(FakeRobotEnv):
        def _on_finish(self, *args, **kwargs):
            return {**super()._on_finish(*args, **kwargs), "reward_breakdown": breakdown}

    async with _server(Broken()) as server:
        async with AsyncPodPool([server.url]) as pool:
            result = await pool.run_rollout(episode_idx=0, task_name="align_blocks", max_attempts=1, max_steps=1)
            assert not result.ok and not result.has_valid_reward
            assert result.fault_owner == "sim"


@pytest.mark.asyncio
@pytest.mark.parametrize("extra, valid", [({}, True), ({"step_counts": [2]}, True),
                                          ({"dones": [False]}, False), ({"step_counts": [1]}, False)])
async def test_finish_fields_must_agree_with_confirmed_steps(extra, valid):
    class Scored(FakeRobotEnv):
        def _on_finish(self, *args, **kwargs):
            return {**super()._on_finish(*args, **kwargs), "scores": [0.25], **extra}

    async with _server(Scored()) as server:
        async with AsyncPodPool([server.url], quarantine_s=0) as pool:
            result = await pool.run_rollout(episode_idx=0, task_name="align_blocks", max_steps=2)
            assert result.ok is result.has_valid_reward is valid
            if valid:
                assert (result.score, result.steps) == (0.25, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["reset_none", "reset_empty", "get_obs", "step"])
async def test_provider_output_error_never_increments_policy_failures(fault):
    class Broken(FakeRobotEnv):
        def _on_reset(self, *args, **kwargs):
            res = super()._on_reset(*args, **kwargs)
            if fault.startswith("reset"):
                res["observations"] = [] if fault == "reset_empty" else [None]
            return res

        def _on_get_obs(self, *args, **kwargs):
            res = super()._on_get_obs(*args, **kwargs)
            if fault == "get_obs":
                res["observations"] = [None]
            return res

        def _on_take_action(self, *args, **kwargs):
            return {**super()._on_take_action(*args, **kwargs), "executed": [0]}

    calls = []

    def policy(obs, spec):
        calls.append(obs)
        return {}

    async with _server(Broken()) as server:
        async with AsyncPodPool([server.url]) as pool:
            stats = PoolStats()
            result = await pool.run_rollout(episode_idx=0, task_name="align_blocks", stats=stats,
                                            max_attempts=1, max_steps=1, policy_fn=policy)
            assert not result.has_valid_reward
            assert result.fault_owner == "sim"
            assert stats.policy_failures == 0
            assert len(calls) == int(fault == "step")


@pytest.mark.asyncio
async def test_invalid_cached_step_frame_never_reaches_inference():
    class Broken(FakeRobotEnv):
        _on_get_obs = BaseEnv._on_get_obs

        def _on_take_action(self, *args, **kwargs):
            return {**super()._on_take_action(*args, **kwargs), "observations": [None]}

    calls = []

    def policy(obs, spec):
        calls.append(obs)
        assert isinstance(obs, dict)
        return {}

    async with _server(Broken()) as server:
        async with AsyncPodPool([server.url]) as pool:
            result = await pool.run_rollout(episode_idx=0, task_name="align_blocks", max_attempts=1,
                                            max_steps=2, policy_fn=policy)
            assert result.fault_owner == "sim"
            assert not result.has_valid_reward and len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent", [False, True])
async def test_implicit_or_overlapping_handshake_failure_releases_all_callers(concurrent):
    async with _server(FakeRobotEnv(), auth_token="control") as server:
        entered, release = asyncio.Event(), asyncio.Event()
        original = server._handle_decoded_frame

        async def pause_hello(*args):
            entered.set()
            await release.wait()
            return await original(*args)

        server._handle_decoded_frame = pause_hello
        client = connect_rpc(server.url, auth_token="invalid", max_connect_attempts=1,
                             handshake_timeout_s=1, request_timeout_s=1)
        errors = []

        def call(fn):
            try:
                fn()
            except (ConnectionError, SandboxError) as exc:
                errors.append(exc)

        callers = [threading.Thread(target=call, args=(client.health,), daemon=True)]
        if concurrent:
            callers.insert(0, threading.Thread(target=call, args=(client.connect,), daemon=True))
        try:
            callers[0].start()
            await asyncio.wait_for(entered.wait(), 2)
            if concurrent:
                callers[1].start()
                await asyncio.sleep(0.02)
            release.set()
            for thread in callers:
                await asyncio.to_thread(thread.join, 2)
                assert not thread.is_alive()
            assert len(errors) == len(callers)
            assert not client._thread.is_alive()
            assert client._loop.is_closed()
        finally:
            release.set()
            await asyncio.to_thread(client.close)


@pytest.mark.asyncio
async def test_successful_handshake_without_optional_server_id_keeps_client_open():
    async with _server(FakeRobotEnv()) as server:
        dispatch = server._dispatch_frame

        async def without_id(*args, **kwargs):
            reply = await dispatch(*args, **kwargs)
            if reply is not None:
                reply.payload.pop("server_instance_id", None)
            return reply

        server._dispatch_frame = without_id

        def check():
            with connect_rpc(server.url) as client:
                assert client.server_instance_id is None
                assert client.health()["ok"]

        await asyncio.to_thread(check)
