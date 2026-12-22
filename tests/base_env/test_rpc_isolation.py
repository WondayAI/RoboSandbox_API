"""RPC requests affect only the session and generation that actually ran."""

import asyncio
import threading
from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest

from robosandbox_api import ErrorCode, SandboxError, connect_rpc_async
from robosandbox_api.access import issue_token_async, link_session_async
from robosandbox_api.base_env.rpc import RpcEnvServer, ServerConfig
from tests.fake_env import FakeRobotEnv

pytestmark = pytest.mark.asyncio


@asynccontextmanager
async def running(backend, **kwargs):
    server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0, **kwargs))
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


async def test_factory_routes_sessions_and_closes_instances_on_the_simulator_thread():
    created, closed = [], []

    class TrackedEnv(FakeRobotEnv):
        def __init__(self):
            super().__init__()
            created.append((self, threading.get_ident()))

        def _on_close(self):
            closed.append((self, threading.get_ident()))

    async with running(TrackedEnv, auth_token="control") as server, \
            connect_rpc_async(server.url, auth_token="control") as a, \
            connect_rpc_async(server.url, auth_token="control") as b:
        assert not created
        assert (await a.capabilities())["max_slots"] == 8
        assert "align_blocks" in await a.get_doc()
        await a.create_session(tasks="align_blocks", env_cfg_type="first", num_envs=2)
        await b.create_session(tasks="cover_blocks", env_cfg_type="second")
        assert a.session_id != b.session_id
        assert (await b.capabilities())["max_slots"] == 8
        assert len(created) == 2
        assert (await b.health())["details"]["active_sessions"] == 2
        created[0][0].crashed = True
        assert not (await b.health())["ready"]
        created[0][0].crashed = False
        assert created[0][1] == created[1][1] != threading.get_ident()
        assert (await a.get_meta_info())[1]["robot_spec"]["name"] == "first"
        assert (await b.get_robot_description())[0]["name"] == "second"
        assert "## Task `cover_blocks`" in await b.get_doc()
        await asyncio.gather(a.reset(seeds=[1, 2]), b.reset(seeds=[3]))
        async with await link_session_async(auth=await issue_token_async(a)) as link:
            await link.take_action([{}], env_ids=[1])
            assert (await a.get_obs())["step_counts"] == [0, 1]
            assert (await b.get_obs())["step_counts"] == [0]
            await a.close_session()
            with pytest.raises(SandboxError):
                await link.get_obs()
        assert closed == created[:1]
        assert (await b.take_action_chunk([[{}, {}]]))["step_counts"] == [2]
        assert (await b.score())["step_counts"] == [2]
        assert (await b.finish())["step_counts"] == [2]
        assert created[1][0].step_thread_ids == [created[1][1]] * 2
    assert closed == created


async def test_factory_closes_unbound_instance_and_failed_allocations():
    created = []

    def factory():
        env = FakeRobotEnv()
        created.append(env)
        return env

    async with running(factory) as server, connect_rpc_async(server.url) as client:
        with pytest.raises(SandboxError) as err:
            await client.create_session(tasks="unknown")
        assert err.value.code is ErrorCode.TASK_NOT_FOUND
        assert created[0]._closed
        await client.capabilities()
        assert len(created) == 2 and not created[1]._closed
    assert created[1]._closed


class NamedEnv(FakeRobotEnv):
    def _on_create_session(self, params):
        task = params["tasks"]
        if task == "unknown":
            raise SandboxError(ErrorCode.TASK_NOT_FOUND, "missing")
        result = super()._on_create_session({**params, "tasks": "align_blocks"})
        return {**result, "session_id": task}


@pytest.mark.parametrize("replacement", ["unknown", "new", "a"])
async def test_force_never_retires_unrelated_sessions(replacement):
    async with running(NamedEnv) as server, connect_rpc_async(server.url) as a, connect_rpc_async(server.url) as b:
        await a.create_session(tasks="a")
        await b.create_session(tasks="b")
        await b.reset()
        if replacement == "unknown":
            with pytest.raises(SandboxError) as error:
                await a.create_session(tasks=replacement, force=True)
            assert error.value.code is ErrorCode.TASK_NOT_FOUND
        else:
            await a.create_session(tasks=replacement, force=True)
            await a.reset()
            assert (await a.get_obs())["step_counts"] == [0]
        assert (await b.get_obs())["step_counts"] == [0]
        if replacement != "a":
            assert "a" not in server._sessions
            assert "a" not in server._active_sessions


@pytest.mark.parametrize("operation", ["force", "reset", "abort", "take_action_chunk"])
async def test_blocked_simulator_rejects_before_retiring_a_session_or_episode(operation):
    unblock = threading.Event()
    async with running(NamedEnv, sim_call_timeout_s=0.1) as server, \
            connect_rpc_async(server.url) as a, connect_rpc_async(server.url) as b:
        try:
            await a.create_session(tasks="a")
            await a.reset()
            await b.create_session(tasks="b")
            await b.reset()
            old = b.batch_id
            server._env("a")._on_score = Mock(side_effect=lambda *a, **kw: unblock.wait(5))
            with pytest.raises(SandboxError) as hung:
                await a.score()
            assert hung.value.code is ErrorCode.ENV_TIMEOUT
            with pytest.raises(SandboxError) as error:
                if operation == "force":
                    await a.create_session(tasks="unknown", force=True)
                elif operation == "take_action_chunk":
                    await b.take_action_chunk([[{}]])
                else:
                    await getattr(b, operation)()
            assert error.value.code is ErrorCode.QUEUE_TIMEOUT
            assert error.value.write_state == "unchanged"
            assert set(server._sessions) == {"a", "b"}
            assert b.batch_id == old
            assert (await b.get_obs())["step_counts"] == [0]
        finally:
            unblock.set()


@pytest.mark.parametrize("failure", ["invalid", "collision", "timeout", "late_error"])
async def test_force_failure_releases_replaced_and_unclaimed_ids(failure):
    release, cleaned = threading.Event(), threading.Event()

    class Provider(NamedEnv):
        def _on_create_session(self, params):
            result = super()._on_create_session(params)
            if params.get("force"):
                if failure in ("timeout", "late_error"):
                    assert release.wait(3)
                if failure == "late_error":
                    raise SandboxError(ErrorCode.TASK_NOT_FOUND, "missing")
                if failure == "invalid":
                    result["max_steps_per_env"] = []
                if failure == "collision":
                    result["session_id"] = "b"
            return result

        def _on_close(self):
            cleaned.set()

    async with running(Provider, sim_call_timeout_s=0.1) as server, \
            connect_rpc_async(server.url) as a, connect_rpc_async(server.url) as b:
        await a.create_session(tasks="a")
        await b.create_session(tasks="b")
        await b.reset()
        try:
            with pytest.raises(SandboxError):
                await a.create_session(tasks="c", force=True)
        finally:
            release.set()
        assert await asyncio.to_thread(cleaned.wait, 2)
        assert set(server._sessions) == {"b"}
        assert a.session_id is None
        assert (await b.get_obs())["step_counts"] == [0]


async def test_invalid_action_result_retires_snapshot_but_allows_abort():
    backend = NamedEnv()

    def move_then_fail(sid, actions, **kwargs):
        NamedEnv._on_take_action(backend, sid, actions, **kwargs)
        return {"step_counts": [1], "dones": [True], "observations": [None]}

    backend._on_take_action = move_then_fail
    async with running(backend) as server, connect_rpc_async(server.url) as client:
        await client.create_session(tasks="a")
        await client.reset()
        with pytest.raises(SandboxError):
            await client.take_action([{}])
        with pytest.raises(SandboxError) as stale:
            await client.get_obs()
        assert stale.value.code == ErrorCode.STALE_EPISODE
        assert (await client.abort())["ok"]


async def test_idle_reaper_counts_only_confirmed_closes():
    async with running(NamedEnv) as server, connect_rpc_async(server.url) as client:
        await client.create_session(tasks="a")
        backend = server._env("a")
        backend._on_close_session = Mock(side_effect=[{"ok": False}, {"ok": True}])
        await server._reap_idle_session("a", 0)
        assert "a" in server._active_sessions and not server._reaped_sessions_count
        assert not backend._closed
        await server._reap_idle_session("a", 0)
        assert "a" not in server._active_sessions and server._reaped_sessions_count == 1
        assert backend._closed


async def test_watchdog_is_not_blocked_by_cancel_hook():
    backend = NamedEnv()
    release = threading.Event()
    backend._on_take_action = Mock(side_effect=lambda *a, **kw: release.wait(3))
    backend.cancel_chunk = Mock(side_effect=backend._on_take_action.side_effect)
    async with running(backend, sim_call_timeout_s=0.05) as server, \
            connect_rpc_async(server.url, request_timeout_s=0.6) as client:
        await client.create_session(tasks="a")
        await client.reset()
        try:
            with pytest.raises(SandboxError) as err:
                await client.take_action([{}])
            assert err.value.code is ErrorCode.ENV_TIMEOUT
            backend.cancel_chunk.assert_called_once()
        finally:
            release.set()


async def test_unread_creation_reply_does_not_strand_the_slot():
    backend = FakeRobotEnv()
    released = threading.Event()

    def close(sid):
        released.set()
        return {"ok": True}

    backend._on_close_session = close
    async with running(backend) as server, connect_rpc_async(server.url, request_timeout_s=0.1) as client:
        # The server successfully sends the reply before the client's deadline.
        transport = client._ws.transport
        transport.pause_reading()
        asyncio.get_running_loop().call_later(0.25, transport.resume_reading)
        with pytest.raises(SandboxError) as err:
            await client.create_session(tasks="align_blocks")
        assert err.value.code is ErrorCode.TIMEOUT and client.session_id is None
        assert await asyncio.to_thread(released.wait, 1)
        async with connect_rpc_async(server.url) as other:
            await other.create_session(tasks="align_blocks")
            await other.close_session()


async def test_confirmed_creation_survives_transport_close():
    async with running(FakeRobotEnv()) as server:
        async with connect_rpc_async(server.url) as owner:
            session = await owner.create_session(tasks="align_blocks")
        async with connect_rpc_async(server.url) as other:
            await other.reset(session_id=session["session_id"])
            await other.close_session(session_id=session["session_id"])


async def test_unclaimed_session_retries_an_unconfirmed_close():
    backend = FakeRobotEnv()
    backend._on_close_session = Mock(side_effect=[{"ok": False}, {"ok": True}])
    async with running(backend) as server, connect_rpc_async(server.url, max_message_bytes=1024) as client:
        with pytest.raises(SandboxError) as err:
            await client.create_session(tasks="align_blocks", num_envs=4)
        assert err.value.code is ErrorCode.CAPACITY_EXCEEDED
        assert backend._on_close_session.call_count == 2
        assert backend.session_id is None


async def test_shared_clock_chunk_allows_explicit_full_selection():
    class SharedClock(NamedEnv):
        def _on_take_action_chunk(self, sid, chunks, *, batch_id=None, env_ids=None):
            assert env_ids == [0]
            return {"step_counts": [1], "executed_steps": [1], "dones": [False]}

    async with running(SharedClock) as server, connect_rpc_async(server.url) as client:
        await client.create_session(tasks="a")
        await client.reset()
        assert (await client.take_action_chunk([[{}]], env_ids=[0]))["executed_steps"] == [1]


async def test_second_reset_failure_discards_the_first_result_even_if_queued():
    started, release = threading.Event(), threading.Event()

    def reset(sid, params):
        if params.get("seeds") == [1]:
            started.set()
            assert release.wait(5)
        elif params.get("seeds") == [2]:
            raise SandboxError(ErrorCode.RESET_FAILED, "second reset failed")
        return {"observations": [{"time": {"sim_step": 0}}], "batch_id": "same"}

    backend = FakeRobotEnv()
    backend._on_reset = reset
    async with running(backend) as server, connect_rpc_async(server.url) as client:
        await client.create_session(tasks="align_blocks")
        await client.reset()
        first = asyncio.create_task(client.reset(seeds=[1]))
        assert await asyncio.to_thread(started.wait, 2)
        second = asyncio.create_task(client.reset(seeds=[2]))
        await asyncio.sleep(0.05)
        release.set()
        await first
        with pytest.raises(SandboxError) as failed:
            await second
        assert failed.value.code is ErrorCode.RESET_FAILED
        assert backend._session.current is None
        assert client.batch_id is client._session.current is None
        assert (await client.abort())["ok"]
        await client.reset()
        assert client.batch_id == "same"


@pytest.mark.parametrize("failure", ["encoding", "timeout", "sim_timeout", "oversized"])
async def test_undelivered_creation_releases_backend_slot(failure):
    release, closed = threading.Event(), threading.Event()

    class Provider(FakeRobotEnv):
        def _on_create_session(self, params):
            if params.get("force") and failure in ("timeout", "sim_timeout"):
                assert release.wait(5)
            result = super()._on_create_session(params)
            if params.get("force") and failure == "encoding":
                result["task_specs"][0]["metadata"]["bad"] = object()
            if params.get("force") and failure == "oversized":
                result["task_specs"][0]["metadata"]["large"] = "x" * 4096
            return result

        def _on_close_session(self, sid):
            closed.set()
            return super()._on_close_session(sid)

    timeout = 0.05 if failure == "sim_timeout" else None
    async with running(Provider(), sim_call_timeout_s=timeout) as server:
        try:
            async with connect_rpc_async(server.url, request_timeout_s=0.1, max_message_bytes=1024) as client:
                with pytest.raises(SandboxError) as failed:
                    await client.create_session(tasks="align_blocks", force=True)
                assert failed.value.code is {
                    "encoding": ErrorCode.INVALID_PROVIDER_RESULT, "timeout": ErrorCode.TIMEOUT,
                    "sim_timeout": ErrorCode.ENV_TIMEOUT,
                    "oversized": ErrorCode.CAPACITY_EXCEEDED,
                }[failure]
        finally:
            release.set()
        assert await asyncio.to_thread(closed.wait, 1)
        async with connect_rpc_async(server.url) as owner:
            await owner.create_session(tasks="align_blocks")
            await owner.close_session()


async def test_force_timeout_releases_old_and_undelivered_sessions_before_retry():
    release, closed = threading.Event(), threading.Event()

    class Slow(FakeRobotEnv):
        def _on_create_session(self, params):
            if params.get("force"):
                assert release.wait(5)
            return super()._on_create_session(params)

        def _on_close_session(self, sid):
            closed.set()
            return super()._on_close_session(sid)

    async with running(Slow()) as server, connect_rpc_async(server.url, request_timeout_s=0.1) as client:
        await client.create_session(tasks="align_blocks")
        await client.reset()
        try:
            with pytest.raises(SandboxError) as timeout:
                await client.create_session(tasks="align_blocks", force=True)
            assert timeout.value.code is ErrorCode.TIMEOUT
        finally:
            release.set()
        assert await asyncio.to_thread(closed.wait, 1)
        assert client.session_id is client.batch_id is None
        await client.create_session(tasks="align_blocks")
        await client.close_session()


async def test_timed_out_create_leaves_another_pending_read_intact():
    started, release = threading.Event(), threading.Event()
    closed = []

    class Delayed(NamedEnv):
        def _on_create_session(self, params):
            if params["tasks"] == "slow":
                started.set()
                assert release.wait(3)
            return super()._on_create_session(params)

        def _on_get_obs(self, *args, **kwargs):
            assert release.wait(3)
            return super()._on_get_obs(*args, **kwargs)

        def _on_close_session(self, sid):
            closed.append(sid)
            return super()._on_close_session(sid)

    async with running(Delayed) as server, connect_rpc_async(server.url, request_timeout_s=0.25) as client:
        await client.create_session(tasks="live")
        await client.reset()
        create_task = asyncio.create_task(client.create_session(tasks="slow"))
        assert await asyncio.to_thread(started.wait, 2)
        await asyncio.sleep(0.1)
        read = asyncio.create_task(client.get_obs())
        try:
            with pytest.raises(SandboxError) as timed_out:
                await create_task
            assert timed_out.value.code == ErrorCode.TIMEOUT
        finally:
            release.set()
        assert (await read)["step_counts"] == [0]
        assert (await client.get_obs())["step_counts"] == [0]
        await client.close_session()
        assert "slow" in closed


async def test_disconnected_creator_does_not_close_id_delivered_to_reconnect():
    import websockets

    from robosandbox_api.base_env.rpc.wire import (
        MessageType,
        RpcFrame,
        decode_frame,
        encode_frame,
    )

    started, release = threading.Event(), threading.Event()
    backend = NamedEnv()
    create = backend._on_create_session

    def delayed_create(params):
        started.set()
        assert release.wait(3)
        return create(params)

    backend._on_create_session = Mock(side_effect=delayed_create)
    backend._on_close_session = Mock()
    async with running(backend) as server, websockets.connect(server.url) as ws1, \
            websockets.connect(server.url) as ws2:
        for i, ws in enumerate((ws1, ws2)):
            await ws.send(encode_frame(RpcFrame(MessageType.HELLO, f"hello-{i}")))
            await ws.recv()
        frame = encode_frame(RpcFrame(MessageType.CREATE_SESSION, "same", payload={"tasks": "a"}))
        await ws1.send(frame)
        try:
            assert await asyncio.to_thread(started.wait, 2)
            await ws1.close()
            await ws2.send(frame)
            for _ in range(100):
                if server._creations["same"].waiters == 2:
                    break
                await asyncio.sleep(0.005)
            assert server._creations["same"].waiters == 2
        finally:
            release.set()
        result = decode_frame(await ws2.recv())
        assert result.message_type == MessageType.CREATE_SESSION_RESULT
        assert result.session_id == "a"
        await ws2.send(encode_frame(RpcFrame(MessageType.RESET, "reset", session_id="a")))
        assert decode_frame(await ws2.recv()).message_type == MessageType.RESET_RESULT
        backend._on_create_session.assert_called_once()
        backend._on_close_session.assert_not_called()


async def test_cancelled_creation_ack_does_not_strand_server_session():
    from robosandbox_api.base_env.rpc.wire import MessageType, decode_frame

    backend = FakeRobotEnv()
    async with running(backend) as server, connect_rpc_async(server.url) as client:
        ack_sent = asyncio.Event()
        hold_ack = asyncio.Event()
        orig_send = client._ws.send

        async def intercept_send(data):
            frame = decode_frame(data)
            await orig_send(data)
            if frame.message_type == MessageType.HEARTBEAT and "creation_ack" in frame.payload:
                ack_sent.set()
                await hold_ack.wait()

        client._ws.send = intercept_send
        task = asyncio.create_task(client.create_session(tasks="align_blocks"))
        try:
            await asyncio.wait_for(ack_sent.wait(), timeout=2)
            # Let the server process creation_ack before the client cancels.
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            hold_ack.set()

        assert client.session_id is None
        async with connect_rpc_async(server.url) as other:
            await other.create_session(tasks="align_blocks")
            await other.close_session()


async def test_timed_out_reset_does_not_cancel_next_episode_chunk():
    first_release = threading.Event()
    cancel_calls = 0

    class SlowFirstReset(FakeRobotEnv):
        resets = 0

        def _on_reset(self, session_id, params):
            self.resets += 1
            if self.resets == 1:
                assert first_release.wait(3)
            return super()._on_reset(session_id, params)

        def cancel_chunk(self, *, env_ids=None, session_id=None, batch_id=None):
            nonlocal cancel_calls
            cancel_calls += 1
            return super().cancel_chunk(env_ids=env_ids, session_id=session_id, batch_id=batch_id)

    backend = SlowFirstReset()
    async with running(backend, sim_call_timeout_s=0.08) as server, connect_rpc_async(server.url) as env:
        await env.create_session(tasks="align_blocks", max_steps=5)
        try:
            with pytest.raises(SandboxError) as err:
                await env.reset(seeds=[1])
            assert err.value.code is ErrorCode.ENV_TIMEOUT
            assert err.value.retryable is True
        finally:
            first_release.set()
        for _ in range(100):
            if (await env.health())["ready"]:
                break
            await asyncio.sleep(0.01)
        await env.reset(seeds=[2])
        res = await env.take_action_chunk([[{}, {}]])
        assert cancel_calls == 0
        assert res["cancelled"] is False
        assert res["executed_steps"] == [2]


async def test_cancelled_handshake_does_not_leave_false_connected_state():
    entered, release = asyncio.Event(), asyncio.Event()
    backend = FakeRobotEnv()
    async with running(backend, auth_token="secret") as server:
        dispatch = server._dispatch_frame
        delayed_once = False

        async def slow_first_hello(frame, **kwargs):
            nonlocal delayed_once
            if frame.message_type == "hello" and not delayed_once:
                delayed_once = True
                entered.set()
                await release.wait()
            return await dispatch(frame, **kwargs)

        server._dispatch_frame = slow_first_hello
        client = connect_rpc_async(server.url, auth_token="secret", handshake_timeout_s=5.0)
        try:
            connect_task = asyncio.create_task(client.connect())
            await asyncio.wait_for(entered.wait(), timeout=2)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(connect_task, timeout=0.05)
            release.set()
            ack = await client.connect()
            assert ack["ok"] is True
            assert ack.get("server_instance_id") == server.instance_id
            assert client.server_instance_id == server.instance_id
            assert (await client.capabilities())["protocol_version"]
        finally:
            release.set()
            await client.close()


async def test_immediate_create_session_after_cancelled_create_succeeds_on_same_client():
    entered, release = threading.Event(), threading.Event()
    calls = 0

    class SlowFirstCreate(FakeRobotEnv):
        def _on_create_session(self, params):
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                assert release.wait(3)
            return super()._on_create_session(params)

    backend = SlowFirstCreate()
    async with running(backend) as server, connect_rpc_async(server.url) as client:
        task = asyncio.create_task(client.create_session(tasks="align_blocks"))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(task, timeout=0.05)
        finally:
            release.set()
        for _ in range(100):
            if backend.session_id is None and (await client.health())["ready"]:
                break
            await asyncio.sleep(0.01)
        # Reusing the same client immediately after a cancelled create_session
        # must reconnect cleanly rather than hitting a closing socket.
        res = await client.create_session(tasks="align_blocks")
        assert res["session_id"]
        assert client.session_id == res["session_id"]
        await client.close_session()
