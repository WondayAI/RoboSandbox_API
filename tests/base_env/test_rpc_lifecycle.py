"""RPC lifecycle failures must be bounded and never target a replacement episode."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from robosandbox_api import ErrorCode, SandboxError, connect_rpc, connect_rpc_async
from robosandbox_api.access import issue_token_async
from robosandbox_api.base_env.rpc import (
    MainThreadDispatcher,
    MessageType,
    RpcEnvServer,
    ServerConfig,
)
from tests.fake_env import FakeRobotEnv


@asynccontextmanager
async def _client(backend):
    server = RpcEnvServer(backend, ServerConfig(port=0, auth_token="control"))
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="control", request_timeout_s=1) as env:
            await env.create_session(tasks="align_blocks")
            await env.reset()
            yield env
    finally:
        await server.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("context", [False, True])
async def test_failed_rpc_connect_releases_background_loop(context):
    server = RpcEnvServer(FakeRobotEnv(), ServerConfig(port=0, auth_token="control"))
    await server.start()

    def connect():
        client = connect_rpc(server.url, auth_token="wrong")
        try:
            with pytest.raises(SandboxError) as err:
                if context:
                    with client:
                        pytest.fail("invalid credentials accepted")
                else:
                    client.connect()
            assert err.value.code is ErrorCode.UNAUTHORIZED
            assert not client._thread.is_alive()
            assert client._loop.is_closed()
            if not context:
                client._async.config.auth_token = "control"
                assert client.connect()["ok"]
        finally:
            client.close()

    try:
        await asyncio.to_thread(connect)
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_unencodable_finish_returns_nonretryable_error_and_keeps_connection():
    class BadArtifacts(FakeRobotEnv):
        def _on_finish(self, *args, **kwargs):
            return {**super()._on_finish(*args, **kwargs), "artifacts": [Path("private")]}

    async with _client(BadArtifacts()) as env:
        with pytest.raises(SandboxError) as err:
            await env.finish()
        assert err.value.code is ErrorCode.INVALID_PROVIDER_RESULT
        assert err.value.fault_owner == "sim"
        assert not err.value.retryable and not err.value.has_valid_reward
        assert not err.value.details and "private" not in err.value.message
        assert (await env.health())["ok"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["reset", "cancel_chunk", "get_obs", "score"])
async def test_rpc_does_not_coerce_invalid_slot_ids(method):
    async with _client(FakeRobotEnv()) as env:
        for ids in ([False], [0.5], ["0"], b"\x00", "0", [-1], [1]):
            with pytest.raises(SandboxError) as err:
                await getattr(env, method)(env_ids=ids)
            expected = ErrorCode.INVALID_ACTION if method == "score" else ErrorCode.INVALID_FRAME
            assert err.value.code is expected
        assert (await env.get_obs(env_ids=(0, 0)))["step_counts"] == [0, 0]


class ReusedIDs(FakeRobotEnv):
    def _on_create_session(self, params):
        return {**super()._on_create_session(params), "session_id": "session"}

    def _on_reset(self, sid, params):
        return {**super()._on_reset(sid, params), "batch_id": "reused"}


@pytest.mark.asyncio
@pytest.mark.parametrize("method", [MessageType.RESET, MessageType.CANCEL_CHUNK])
async def test_raw_invalid_slot_preserves_episode(method):
    backend = ReusedIDs()
    async with _client(backend) as env:
        with pytest.raises(SandboxError) as err:
            await env._request(method, {"env_ids": [1]}, session_id=env.session_id)
        assert err.value.code is ErrorCode.INVALID_FRAME
        assert not backend.is_cancel_requested()
        assert (await env.get_obs())["step_counts"] == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["reset", "force"])
async def test_rpc_failed_replacement_retires_previous_snapshot(operation):
    backend = ReusedIDs()
    async with _client(backend) as env:
        sid = env.session_id
        failure = SandboxError(ErrorCode.RESET_FAILED, "provider changed state then failed")
        with pytest.raises(SandboxError) as err:
            if operation == "reset":
                backend._on_reset = Mock(side_effect=failure)
                await env.reset()
            else:
                backend._on_create_session = Mock(side_effect=failure)
                await env.create_session(tasks="align_blocks", force=True)
        assert err.value.code is ErrorCode.RESET_FAILED
        assert env.batch_id is env._session.current is None
        assert env.session_id == (None if operation == "force" else sid)
        with pytest.raises(SandboxError) as stale:
            await env.get_obs(session_id=sid)
        assert stale.value.code is ErrorCode.STALE_EPISODE


@pytest.mark.asyncio
async def test_abort_does_not_end_replacement_episode_with_reused_batch_id():
    backend = ReusedIDs()
    async with _client(backend) as env:
        loop = asyncio.get_running_loop()

        def cancel_then_reset(**kwargs):
            asyncio.run_coroutine_threadsafe(env.reset(), loop).result(timeout=2)
            return {"ok": True}

        backend.cancel_chunk = cancel_then_reset
        backend._on_abort = Mock()
        with pytest.raises(SandboxError) as err:
            await env.abort()
        assert err.value.code is ErrorCode.STALE_EPISODE
        backend._on_abort.assert_not_called()
        assert (await env.get_obs())["step_counts"] == [0]


@pytest.mark.parametrize("failure", ["stop", "timeout"])
def test_main_thread_server_propagates_shutdown_failures(monkeypatch, failure):
    backend = ReusedIDs()
    dispatcher = MainThreadDispatcher()
    backend.close = Mock(wraps=backend.close)
    server = RpcEnvServer(backend, ServerConfig(port=0), dispatcher=dispatcher)
    # Ensure the IO thread has started before asking it to stop.
    monkeypatch.setattr(dispatcher, "run_forever", server.request_stop)
    if failure == "stop":
        stop = server.stop

        async def bad_stop():
            await stop()
            raise RuntimeError("shutdown failed")

        monkeypatch.setattr(server, "stop", bad_stop)
        expected = RuntimeError
    else:
        join = threading.Thread.join

        def timed_out_join(thread, timeout=None):
            join(thread, timeout)
            if thread.name == "robosandbox-ws-io":
                monkeypatch.setattr(thread, "is_alive", lambda: True)

        monkeypatch.setattr(threading.Thread, "join", timed_out_join)
        expected = TimeoutError
    with pytest.raises(expected):
        server.serve_forever_main_thread(install_signal_handlers=False)
    backend.close.assert_called_once()


@pytest.mark.asyncio
async def test_session_link_validates_initial_and_live_reads_consistently():
    from robosandbox_api.access import exam_view_async, issue_token_async

    async with _client(FakeRobotEnv()) as env:
        async with await exam_view_async(auth=await issue_token_async(env)) as link:
            for ids in ([-1], [False], [0.0], ["0"], [1]):
                with pytest.raises(SandboxError) as err:
                    link.initial_obs(ids)
                assert err.value.code is ErrorCode.INVALID_FRAME
            assert len(link.initial_obs([0, 0])) == 2
            assert len((await link.get_obs([0, 0]))["observations"]) == 2


@pytest.mark.asyncio
async def test_rpc_chunk_failure_retires_cached_snapshot():
    backend = ReusedIDs()
    backend._on_take_action_chunk = Mock(side_effect=SandboxError(ErrorCode.INTERNAL, "failed at step 2"))
    async with _client(backend) as env:
        with pytest.raises(SandboxError) as failure:
            await env.take_action_chunk([[{}, {}]])
        assert failure.value.code is ErrorCode.INTERNAL
        with pytest.raises(SandboxError) as stale:
            await env.get_obs()
        assert stale.value.code is ErrorCode.STALE_EPISODE
        assert (await env.abort())["ok"]


@pytest.mark.asyncio
async def test_control_cache_survives_preflight_rejection_but_not_provider_failure():
    backend = FakeRobotEnv()
    async with _client(backend) as env:
        session_id, batch_id = env.session_id, env.batch_id
        with pytest.raises(SandboxError) as invalid:
            await env.create_session(tasks="align_blocks", force=True, reward_mode="bad")
        assert invalid.value.code is ErrorCode.UNSUPPORTED_OPERATION
        assert (env.session_id, env.batch_id) == (session_id, batch_id)
        assert (await env.get_obs())["step_counts"] == [0]

        with pytest.raises(SandboxError) as failed:
            await env.create_session(tasks="missing", force=True)
        assert failed.value.code is ErrorCode.TASK_NOT_FOUND
        assert env.session_id is env.batch_id is None
        assert not env.task_specs and env.action_spec is None
        assert env._session.current is None and not env._session.config


@pytest.mark.asyncio
async def test_control_cache_after_failed_reset_preserves_session_only():
    backend = FakeRobotEnv()
    async with _client(backend) as env:
        session_id = env.session_id
        backend._on_reset = Mock(side_effect=SandboxError(ErrorCode.RESET_FAILED, "failed reset"))
        with pytest.raises(SandboxError) as failed:
            await env.reset()
        assert failed.value.code is ErrorCode.RESET_FAILED
        assert env.session_id == session_id and env.task_specs
        assert env.batch_id is env._session.current is None
        assert (await env.abort())["ok"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["abort", "cancel_chunk"])
async def test_delayed_cancel_cannot_signal_new_generation(method):
    entered, proceed = threading.Event(), threading.Event()

    class PausedCancellation(FakeRobotEnv):
        def _on_reset(self, *args, **kwargs):
            return {**super()._on_reset(*args, **kwargs), "batch_id": "reused"}

        def cancel_chunk(self, **kwargs):
            entered.set()
            assert proceed.wait(2)
            return super().cancel_chunk(**kwargs)

    backend = PausedCancellation()
    async with _client(backend) as env:
        operation = asyncio.create_task(getattr(env, method)())
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            await env.reset()
        finally:
            proceed.set()
        with pytest.raises(SandboxError) as err:
            await operation
        assert err.value.code is ErrorCode.STALE_EPISODE
        assert not backend.is_cancel_requested()
        assert env.batch_id == "reused"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["take_action", "take_action_chunk"])
@pytest.mark.parametrize("mode", ["cached", "evicted", "legacy"])
@pytest.mark.parametrize("disconnect", [True, False])
async def test_dropped_action_reply_must_not_reexecute(method, mode, disconnect):
    class DropReply(RpcEnvServer):
        dropped = False

        async def _dispatch_frame(self, frame, **kwargs):
            reply = await super()._dispatch_frame(frame, **kwargs)
            if mode == "legacy" and frame.message_type == MessageType.HELLO:
                reply.payload.pop("supports_replay_only", None)
            return reply

        async def _handle_decoded_frame(self, frame, ws):
            reply = await super()._handle_decoded_frame(frame, ws)
            if frame.message_type == method and not self.dropped:
                self.dropped = True
                if mode != "cached":
                    await observer.health()  # Evict the only cached reply.
                if disconnect:
                    await ws.close()
                return None
            return reply

    backend = FakeRobotEnv()
    server = DropReply(backend, ServerConfig(port=0, response_cache_size=1))
    await server.start()
    try:
        async with connect_rpc_async(server.url) as env, connect_rpc_async(server.url) as observer:
            await env.create_session(tasks="align_blocks", max_steps=4)
            await env.reset()
            env.config.request_timeout_s = 0.15
            op = getattr(env, method)([{}] if method == "take_action" else [[{}]])
            if mode == "cached":
                assert (await op)["step_counts"] == [1]
            else:
                with pytest.raises(SandboxError) as lost:
                    await op
                assert lost.value.code == ErrorCode.CONNECTION_LOST
                assert lost.value.write_state == "pending"
                with pytest.raises(SandboxError) as blocked:
                    await env.take_action([{}])
                assert blocked.value.code == ErrorCode.SLOT_BUSY
            assert backend.step_call_count == 1
            assert (await env.get_obs())["step_counts"] == [1]
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_timeout_lookup_preserves_partial_chunk_error(monkeypatch):
    class InterruptedChunk(FakeRobotEnv):
        def _on_take_action_chunk(self, session_id, action_chunks, **kwargs):
            result = super()._on_take_action_chunk(session_id, [action_chunks[0][:2]], **kwargs)
            self._session.require().update(result)
            raise SandboxError(ErrorCode.INVALID_ACTION, "step rejected",
                               details={"executed_steps": result["executed_steps"]})

    dispatch = RpcEnvServer._handle_decoded_frame

    async def drop_first_reply(server, frame, ws):
        reply = await dispatch(server, frame, ws)
        if frame.message_type != MessageType.TAKE_ACTION_CHUNK or frame.replay_only:
            return reply

    monkeypatch.setattr(RpcEnvServer, "_handle_decoded_frame", drop_first_reply)
    async with _client(InterruptedChunk()) as env:
        env.config.request_timeout_s = 0.15
        with pytest.raises(SandboxError) as error:
            await env.take_action_chunk([[{}, {}, {}]])
        assert error.value.code == ErrorCode.INVALID_ACTION
        assert error.value.details == {"executed_steps": [2]}
        assert (await env.take_action([{}]))["step_counts"] == [3]


@pytest.mark.asyncio
async def test_timeout_lookup_cannot_return_steps_from_a_previous_episode(monkeypatch):
    async with _client(FakeRobotEnv()) as env:
        dispatch = RpcEnvServer._handle_decoded_frame

        async def reset_during_lookup(server, frame, ws):
            reply = await dispatch(server, frame, ws)
            if frame.message_type == MessageType.TAKE_ACTION:
                if not frame.replay_only:
                    return None
                await env.reset()
            return reply

        monkeypatch.setattr(RpcEnvServer, "_handle_decoded_frame", reset_during_lookup)
        env.config.request_timeout_s = 0.15
        with pytest.raises(SandboxError) as stale:
            await env.take_action([{}])
        assert stale.value.code == ErrorCode.STALE_EPISODE
        assert (await env.get_obs())["step_counts"] == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_lost_partial_reset_requires_full_reset_before_further_control(cancel):
    committed, release = asyncio.Event(), asyncio.Event()

    class HoldReply(RpcEnvServer):
        async def _handle_decoded_frame(self, frame, ws):
            reply = await super()._handle_decoded_frame(frame, ws)
            if frame.message_type == MessageType.RESET and frame.payload.get("env_ids"):
                committed.set()
                await release.wait()
            return reply

    server = HoldReply(FakeRobotEnv(), ServerConfig(port=0))
    await server.start()
    try:
        async with connect_rpc_async(server.url) as env:
            await env.create_session(tasks="align_blocks", num_envs=2)
            await env.reset(seeds=[5, 6])
            old_batch = env.batch_id
            await env.take_action([{}, {}])
            env.config.request_timeout_s = 1 if cancel else 0.1
            op = asyncio.create_task(env.reset(env_ids=[1], seeds=[12]))
            await asyncio.wait_for(committed.wait(), 2)
            if cancel:
                op.cancel()
            with pytest.raises(asyncio.CancelledError if cancel else SandboxError) as failed:
                await op
            if not cancel:
                assert failed.value.code == ErrorCode.TIMEOUT
            release.set()
            assert env.batch_id is env._session.current is None
            for method, kwargs in (
                ("take_action", {"actions": [{}, {}], "batch_id": old_batch}),
                ("abort", {}), ("finish", {}), ("reset", {"env_ids": [0]}),
            ):
                with pytest.raises(SandboxError) as stale:
                    await getattr(env, method)(**kwargs)
                assert stale.value.code == ErrorCode.STALE_EPISODE
            await env.reset(seeds=[7, 8])
            assert (await env.take_action([{}, {}]))["step_counts"] == [1, 1]
    finally:
        release.set()
        await server.stop()


@pytest.mark.asyncio
async def test_unconfirmed_close_can_be_retried():
    backend = ReusedIDs()
    backend._on_close_session = Mock(side_effect=[{"ok": False}, {"ok": True}])
    async with _client(backend) as env:
        assert not (await env.close_session())["ok"]
        assert (await env.get_obs())["step_counts"] == [0]
        assert (await env.close_session())["ok"]
        assert env.session_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", [False, True])
async def test_late_reset_after_watchdog_timeout_cannot_grant_control(partial):
    release, committed = threading.Event(), threading.Event()

    class SlowReset(FakeRobotEnv):
        def reset(self, **kwargs):
            if partial and not kwargs.get("env_ids"):
                return super().reset(**kwargs)
            assert release.wait(2)
            result = super().reset(**kwargs)
            committed.set()
            return result

    server = RpcEnvServer(SlowReset(), ServerConfig(port=0, sim_call_timeout_s=0.05))
    await server.start()
    try:
        async with connect_rpc_async(server.url) as env:
            await env.create_session(tasks="align_blocks", num_envs=2)
            if partial:
                await env.reset(seeds=[11, 12])
            with pytest.raises(SandboxError) as timed_out:
                await env.reset(env_ids=[1] if partial else None)
            assert timed_out.value.code == ErrorCode.ENV_TIMEOUT
            release.set()
            assert await asyncio.to_thread(committed.wait, 1)
            with pytest.raises(SandboxError) as stale:
                await env.take_action([{}, {}])
            assert stale.value.code == ErrorCode.STALE_EPISODE
            with pytest.raises(SandboxError) as unconfirmed:
                await env.reset(env_ids=[0])
            assert unconfirmed.value.code == ErrorCode.STALE_EPISODE
            if partial:
                assert (await env.reset(seeds=[19, 20]))["seeds"] == [19, 20]
    finally:
        release.set()
        await server.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["finish", "abort", "close_session"])
async def test_delayed_terminal_reply_cannot_clear_new_reset_with_reused_id(method, monkeypatch):
    backend = ReusedIDs()
    async with _client(backend) as env:
        dispatch = RpcEnvServer._handle_decoded_frame

        async def delay(server, frame, ws):
            reply = await dispatch(server, frame, ws)
            if frame.message_type == method:
                if method == "close_session":
                    await env.create_session(tasks="align_blocks")
                await env.reset()  # The next generation wins the race to the client.
            return reply

        monkeypatch.setattr(RpcEnvServer, "_handle_decoded_frame", delay)
        await getattr(env, method)()
        assert env.batch_id == "reused"
        assert (await env.get_obs())["step_counts"] == [0]


@pytest.mark.asyncio
async def test_queued_reset_cannot_target_replacement_with_same_session_id(monkeypatch):
    committed, release = asyncio.Event(), asyncio.Event()
    dispatch = RpcEnvServer._handle_decoded_frame

    async def delay(server, frame, ws):
        reply = await dispatch(server, frame, ws)
        if frame.message_type == MessageType.RESET:
            committed.set()
            await release.wait()
        return reply

    backend = ReusedIDs()
    backend._on_reset = Mock(wraps=backend._on_reset)
    async with _client(backend) as env:
        monkeypatch.setattr(RpcEnvServer, "_handle_decoded_frame", delay)
        first = asyncio.create_task(env.reset())
        await asyncio.wait_for(committed.wait(), 1)
        queued = asyncio.create_task(env.reset())
        await asyncio.sleep(0)
        try:
            await env.create_session(tasks="align_blocks", force=True)
        finally:
            release.set()
        results = await asyncio.gather(first, queued, return_exceptions=True)
        assert all(isinstance(e, SandboxError) and e.code == ErrorCode.STALE_EPISODE for e in results)
        assert env.batch_id is None
        assert backend._on_reset.call_count == 2  # Initial reset and the old in-flight reset.
        await env.reset()
        assert (await env.get_obs())["step_counts"] == [0]


@pytest.mark.asyncio
async def test_queued_reset_cannot_lose_its_session_generation_when_owner_changes():
    class StableID(FakeRobotEnv):
        def _on_create_session(self, params):
            return {**super()._on_create_session(params), "session_id": "same"}

    backend = StableID()
    async with _client(backend) as a, connect_rpc_async(a.config.url, auth_token="control") as b:
        await b.create_session(tasks="cover_blocks", force=True)
        await b.reset(seeds=[77])
        results = await asyncio.gather(a.reset(seeds=[21]), a.reset(seeds=[22]), return_exceptions=True)
        assert all(isinstance(error, SandboxError) for error in results)
        assert backend._seeds == [77]


@pytest.mark.asyncio
async def test_reconnect_keeps_episode_identity_across_partial_reset():
    backend = FakeRobotEnv()
    async with _client(backend) as env, connect_rpc_async(env.config.url, auth_token="control") as other:
        await env.close()
        with pytest.raises((ConnectionError, SandboxError)):
            await issue_token_async(env)
        await env.connect()
        assert (await env.get_obs())["step_counts"] == [0]
        await env.close()
        await other.reset(session_id=env.session_id, env_ids=[0], seeds=[99])
        await env.connect()
        with pytest.raises(SandboxError) as stale:
            await env.take_action([{}])
        assert stale.value.code == ErrorCode.STALE_EPISODE
        assert backend.step_call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["take_action", "take_action_chunk"])
async def test_client_timeout_after_motion_recovers_only_the_original_request(method, monkeypatch):
    backend = FakeRobotEnv()
    async with _client(backend) as env:
        dispatch = RpcEnvServer._handle_decoded_frame
        release = asyncio.Event()

        async def delay(server, frame, ws):
            reply = await dispatch(server, frame, ws)
            if frame.message_type == method:
                await release.wait()
            return reply

        monkeypatch.setattr(RpcEnvServer, "_handle_decoded_frame", delay)
        env.config.request_timeout_s = 0.1
        try:
            with pytest.raises(SandboxError) as error:
                await getattr(env, method)([{}] if method == "take_action" else [[{}]])
        finally:
            release.set()
        assert error.value.code == ErrorCode.TIMEOUT and error.value.write_state == "pending"
        recovered = await env.recover_action(error.value.details["request_id"])
        assert recovered["step_counts"] == [1]
        assert backend.step_call_count == 1
        assert (await env.get_obs())["step_counts"] == [1]


@pytest.mark.asyncio
async def test_close_during_connect_retires_late_socket(monkeypatch):
    import websockets

    entered, release = asyncio.Event(), asyncio.Event()
    connect = websockets.connect

    async def delayed(*args, **kwargs):
        entered.set()
        await release.wait()
        return await connect(*args, **kwargs)

    async with _client(FakeRobotEnv()) as owner:
        monkeypatch.setattr(websockets, "connect", delayed)
        env = connect_rpc_async(owner.config.url, auth_token="control")
        attempts = [asyncio.create_task(env.connect()) for _ in range(2)]
        try:
            await asyncio.wait_for(entered.wait(), 1)
            await env.close()
            release.set()
            results = await asyncio.gather(*attempts, return_exceptions=True)
            assert all(isinstance(error, ConnectionError) for error in results)
            assert env._ws is env._recv_task is None
            with pytest.raises(ConnectionError):
                await env.health()
            assert (await env.connect())["ok"]
        finally:
            release.set()
            await env.close()
