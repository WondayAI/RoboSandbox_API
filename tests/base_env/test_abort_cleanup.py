"""A failed chunk can be cleaned up once, but cannot be stepped again."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from robosandbox_api import ErrorCode, SandboxError, connect_rpc_async
from robosandbox_api.base_env.rpc import RpcEnvServer, ServerConfig
from robosandbox_api.base_env.rpc.server import SimEnvHandler
from tests.fake_env import FakeRobotEnv


class FailingChunk(FakeRobotEnv):
    def __init__(self):
        super().__init__()
        self.started = Event()
        self.aborted = []

    def _on_reset(self, sid, params):
        return {**super()._on_reset(sid, params), "batch_id": "reused"}

    def _on_take_action_chunk(self, sid, chunks, *, batch_id=None):
        self._on_take_action(sid, [chunks[0][0]], batch_id=batch_id)
        self.started.set()
        assert self._cancel_event.wait(3)
        raise RuntimeError("chunk failed after motion")

    def _on_abort(self, sid, *, batch_id=None, reason=""):
        self.aborted.append(batch_id)
        return super()._on_abort(sid, batch_id=batch_id, reason=reason)


def test_abort_waiting_for_failed_chunk_runs_cleanup_once():
    with FailingChunk() as env, ThreadPoolExecutor(1) as executor:
        env.create_session(tasks="align_blocks")
        env.reset()
        chunk = executor.submit(env.take_action_chunk, [[{}, {}]])
        assert env.started.wait(3)
        result = env.abort(batch_id="reused")
        with pytest.raises(RuntimeError, match="failed after motion"):
            chunk.result()
        assert result["aborted_batch_id"] == "reused"
        assert env.aborted == ["reused"]
        assert env._active_batch_id is None
        with pytest.raises(SandboxError) as stale:
            env.abort(batch_id="reused")
        assert stale.value.code is ErrorCode.STALE_EPISODE
        assert env.aborted == ["reused"]
        env.reset()
        assert env.get_obs()["step_counts"] == [0]


def test_old_abort_cannot_clean_up_failed_successor_reusing_batch_id():
    class ImmediateFailure(FailingChunk):
        def _on_take_action_chunk(self, *args, **kwargs):
            raise RuntimeError("new failure")

    with ImmediateFailure() as env, ThreadPoolExecutor(1) as executor:
        env.create_session(tasks="align_blocks")
        env.reset()
        with env._write_lock:
            old = env._session.require()
            abort = executor.submit(env.abort, batch_id="reused")
            assert old.cancel.wait(3)
            env.reset()
            with pytest.raises(RuntimeError, match="new failure"):
                env.take_action_chunk([[{}]])
        with pytest.raises(SandboxError) as stale:
            abort.result()
        assert stale.value.code is ErrorCode.STALE_EPISODE
        assert not env.aborted
        assert env.abort(batch_id="reused")["ok"]
        assert env.aborted == ["reused"]


@pytest.mark.parametrize("variant", ["source", "signal_after_failure", "low_level"])
async def test_rpc_abort_waiting_for_failed_chunk_keeps_cleanup_rights(variant):
    if variant == "low_level":
        started, stop = Event(), Event()

        def fail(*args, **kwargs):
            started.set()
            assert stop.wait(3)
            raise RuntimeError("failed after motion")

        backend = Mock(spec=SimEnvHandler)
        backend.create_session.return_value = {
            "session_id": "s", "num_envs": 1, "task_specs": [{"task_name": "align_blocks"}],
            "max_steps_per_env": [4],
        }
        backend.reset.return_value = {"batch_id": "reused", "observations": [{"time": {"sim_step": 0}}]}
        backend.take_action_chunk.side_effect = fail
        backend.cancel_chunk = Mock(side_effect=lambda *args, **kwargs: stop.set())
        backend.abort.return_value = {"ok": True, "aborted_batch_id": "reused"}
    else:
        class DelayedSignal(FailingChunk):
            def cancel_chunk(self, **kwargs):
                self._cancel_event.set()
                # The step fails while the cancellation RPC is still in flight.
                with self._write_lock:
                    return super().cancel_chunk(**kwargs)

        backend = DelayedSignal() if variant == "signal_after_failure" else FailingChunk()
        started = backend.started

    server = RpcEnvServer(backend, ServerConfig(port=0, auth_token="control"))
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="control", request_timeout_s=5) as env:
            await env.create_session(tasks="align_blocks")
            await env.reset()
            chunk = asyncio.create_task(env.take_action_chunk([[{}, {}]]))
            assert await asyncio.to_thread(started.wait, 3)
            response, failure = await asyncio.gather(env.abort(reason="test"), chunk, return_exceptions=True)
            assert isinstance(failure, SandboxError) and failure.code is ErrorCode.INTERNAL
            assert isinstance(response, dict), response
            assert response["aborted_batch_id"] == "reused"
            assert env.batch_id is None
            if variant == "low_level":
                backend.abort.assert_called_once_with("s", batch_id="reused", reason="test")
            else:
                assert backend.aborted == ["reused"]
                assert backend._active_batch_id is None
            await env.reset()
            assert (await env.get_obs())["step_counts"] == [0]
    finally:
        await server.stop()


@pytest.mark.parametrize("count", [1, 2])
def test_explicit_full_reset_for_provider_without_independent_reset(count):
    class WholeBatch(FakeRobotEnv):
        def capabilities(self):
            return {**super().capabilities(), "supports_independent_reset": False}

    with WholeBatch() as env:
        env.create_session(tasks="align_blocks", num_envs=count)
        seeds = [9] * count
        reset = env.reset(env_ids=list(range(count)), seeds=seeds)
        assert reset["is_partial"] is False
        assert reset["seeds"] == seeds
        with pytest.raises(SandboxError) as err:
            env.reset(env_ids=[False])
        assert err.value.code is ErrorCode.INVALID_FRAME
        if count > 1:
            with pytest.raises(SandboxError) as err:
                env.reset(env_ids=[1])
            assert err.value.code is ErrorCode.UNSUPPORTED_OPERATION
        assert env.get_obs()["step_counts"] == [0] * count


def test_abort_hook_failure_keeps_only_cleanup_rights_until_retry():
    class CleanupFailsOnce(FailingChunk):
        def _on_abort(self, *args, **kwargs):
            result = super()._on_abort(*args, **kwargs)
            if len(self.aborted) == 1:
                raise RuntimeError("cleanup failed")
            return result

    with CleanupFailsOnce() as env:
        env.create_session(tasks="align_blocks")
        env.reset()
        with pytest.raises(RuntimeError, match="cleanup failed"):
            env.abort(batch_id="reused")
        with pytest.raises(SandboxError) as stale:
            env.get_obs()
        assert stale.value.code is ErrorCode.STALE_EPISODE
        assert env.abort(batch_id="reused")["ok"]
        assert env.aborted == ["reused", "reused"]
