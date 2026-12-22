"""Progress, original diagnostics and replay share one episode boundary."""

import asyncio
import logging
from threading import Event
from unittest.mock import patch

import pytest

from robosandbox_api import (
    AsyncPodPool, Diagnostic, ErrorCode, PoolStats, RequestRejected, RpcEnvServer,
    SandboxError, ServerConfig, connect_rpc_async,
)
from robosandbox_api.base_env.rpc import MessageType, RpcFrame, decode_frame
from tests.fake_env import FakeRobotEnv


class FeedbackEnv(FakeRobotEnv):
    def _on_take_action(self, *args, env_ids=None, **kwargs):
        result = super()._on_take_action(*args, env_ids=env_ids, **kwargs)
        result["info"] = [Diagnostic(
            code=ErrorCode.TARGET_NOT_APPLIED.value, message="private solver trace",
            details=dict(env_id=i, step=result["step_counts"][i], parts=["left_arm"],
                         reason="ik_failed", score=100),
        ) for i in self.last_actions_by_slot]
        return result


def test_rejection_does_not_probe_or_invalidate_episode():
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks")
        generation = env.reset()["episode_id"]
        with patch.object(env, "_on_get_obs") as read, patch.object(env, "_on_score") as score:
            with pytest.raises(RequestRejected):
                env.take_action_chunk([[{}, None]])
            with patch.object(env, "_on_reset", side_effect=RequestRejected(ErrorCode.INVALID_FRAME, "bad seed")):
                with pytest.raises(RequestRejected):
                    env.reset()
            assert env._session.require().generation == generation
            assert env.take_action([{}])["step_counts"] == [1]
            read.assert_not_called()
            score.assert_not_called()


def test_native_action_error_requires_confirmed_progress_to_continue():
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks")
        env.reset()
        with (
            patch.object(env, "_on_take_action", side_effect=SandboxError(ErrorCode.INVALID_ACTION, "rejected")),
            pytest.raises(SandboxError) as rejected,
        ):
            env.take_action([{}])
        assert rejected.value.write_state is None
        assert env.take_action([{}])["step_counts"] == [1]
        with (
            patch.object(env, "_on_take_action", side_effect=SandboxError(ErrorCode.INVALID_ACTION, "rejected")),
            patch.object(env, "_on_score", side_effect=RuntimeError("progress unavailable")),
            pytest.raises(SandboxError) as failed,
        ):
            env.take_action([{}])
        assert failed.value.code == ErrorCode.INVALID_ACTION and failed.value.write_state == "lost"
        assert env.abort()["ok"]


def test_partial_progress_without_cancellation_is_committed_once():
    class Partial(FeedbackEnv):
        def _on_take_action_chunk(self, sid, chunks, *, env_ids=None, **options):
            return super()._on_take_action_chunk(sid, [row[:2] for row in chunks], env_ids=env_ids, **options)

    with Partial() as env:
        env.create_session(tasks="align_blocks", num_envs=2, max_steps=10)
        env.reset()
        env.take_action([{}], env_ids=[1])
        result = env.take_action_chunk([[{}, {}, {}]], env_ids=[1])
        assert result["executed_steps"] == [0, 2] and not result["cancelled"]
        assert [(d["details"]["env_id"], d["details"]["step"]) for d in result["info"]] == [(1, 2), (1, 3)]
        assert env.take_action([{}], env_ids=[1])["step_counts"] == [0, 4]
        assert env.step_call_count == 4


def test_only_confirmed_lost_slot_requires_independent_reset():
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        lost = SandboxError(ErrorCode.SIMULATOR_CRASHED, "slot 1 failed", details={"env_ids": [1]},
                            write_state="lost", source="provider")
        with patch.object(env, "_on_take_action", side_effect=lost), pytest.raises(SandboxError):
            env.take_action([{}], env_ids=[1])
        with pytest.raises(SandboxError, match="unavailable"):
            env.take_action([{}], env_ids=[1])
        assert env.take_action([{}], env_ids=[0])["step_counts"] == [1, 0]
        env.reset(env_ids=[1])
        assert env.take_action([{}, {}])["step_counts"] == [2, 1]


async def test_replay_checks_original_action_content_and_generation():
    with FakeRobotEnv() as env:
        sid = env.create_session(tasks="align_blocks")["session_id"]
        generation = env.reset()["episode_id"]
        server = RpcEnvServer(env)
        ws = object()

        async def send(value, query=False):
            frame = RpcFrame("take_action", "id", session_id=sid, replay_only=query,
                             payload={"actions": [{"a": value}], "episode_id": generation})
            return decode_frame(await server._handle_decoded_frame(frame, ws))

        try:
            assert (await send(1)).payload["step_counts"] == [1]
            assert (await send(2, True)).payload["code"] == ErrorCode.INVALID_FRAME.value
            assert (await send(1, True)).payload["step_counts"] == [1]
            env.reset()
            assert (await send(1, True)).payload["code"] == ErrorCode.STALE_EPISODE.value
            assert env.step_call_count == 1
        finally:
            await server.stop()


async def test_timeout_recovered_once_with_original_feedback_and_valid_reward(caplog):
    class LostReply(RpcEnvServer):
        async def _handle_decoded_frame(self, frame, ws):
            data = await super()._handle_decoded_frame(frame, ws)
            if frame.message_type == MessageType.TAKE_ACTION and not frame.replay_only:
                return None
            return data

    backend = FeedbackEnv()
    server = LostReply(backend, ServerConfig(port=0))
    await server.start()
    try:
        caplog.set_level(logging.INFO, logger="robosandbox_api")
        async with AsyncPodPool([server.url], request_timeout_s=0.1) as pool:
            stats = PoolStats()
            result = await pool.run_rollout(episode_idx=1, task_name="align_blocks", max_steps=1, stats=stats)
            assert result.ok and result.has_valid_reward and result.attempts == 1
            assert result.info[0]["details"]["step"] == 1
            assert stats.succeeded == stats.diagnostics == backend.step_call_count == 1
            assert stats.pending == stats.dropped_invalid_reward == stats.sim_retries == 0
            records = [r for r in caplog.records if getattr(r, "operation", None) == "take_action"]
            assert len({r.request_id for r in records}) == 1
            assert [r.msg for r in records] == ["sandbox call completed", "action diagnostic",
                                               "RPC deadline exceeded", "action recovered"]
            assert "private solver trace" not in caplog.text
    finally:
        await server.stop()
        backend.close()


async def test_watchdog_keeps_final_result_and_blocks_other_writer():
    release = Event()

    class Slow(FeedbackEnv):
        def _on_take_action(self, *args, **kwargs):
            assert release.wait(3)
            return super()._on_take_action(*args, **kwargs)

    backend = Slow()
    server = RpcEnvServer(backend, ServerConfig(port=0, sim_call_timeout_s=0.05))
    await server.start()
    try:
        async with connect_rpc_async(server.url) as owner, connect_rpc_async(server.url) as other:
            await owner.create_session(tasks="align_blocks")
            await owner.reset()
            with pytest.raises(SandboxError) as timeout:
                await owner.take_action([{}])
            assert timeout.value.write_state == "pending"
            with pytest.raises(SandboxError) as queued:
                await other.take_action([{}], session_id=owner.session_id, batch_id=owner.batch_id)
            assert queued.value.code is ErrorCode.QUEUE_TIMEOUT
            assert queued.value.write_state == "unchanged"
            assert (await owner.cancel_chunk())["ok"]
            release.set()
            recovered = await owner.recover_action(timeout.value.details["request_id"])
            assert recovered["info"][0]["details"]["step"] == 1
            assert backend.step_call_count == 1
            assert (await owner.take_action([{}]))["step_counts"] == [2]
    finally:
        release.set()
        await server.stop()
        backend.close()


async def test_evicted_commit_blocks_all_writers_but_unknown_query_does_not():
    with FakeRobotEnv() as env:
        sid = env.create_session(tasks="align_blocks", num_envs=2)["session_id"]
        env.reset()
        server = RpcEnvServer(env, ServerConfig(response_cache_size=0))
        ws = object()

        async def send(request, query=False):
            frame = RpcFrame("take_action", request, session_id=sid, replay_only=query, payload={"actions": [{}, {}]})
            return decode_frame(await server._handle_decoded_frame(frame, ws)).payload

        try:
            assert (await send("never-issued", True))["write_state"] == "pending"
            assert (await send("first"))["step_counts"] == [1, 1]
            assert (await send("first", True))["write_state"] == "pending"
            assert (await send("second"))["code"] == ErrorCode.SLOT_BUSY.value
            with pytest.raises(SandboxError, match="unconfirmed"):
                env.reset(env_ids=[1])
            with pytest.raises(SandboxError, match="unconfirmed"):
                env.take_action([{}, {}])
            env.reset()
            assert (await send("third"))["step_counts"] == [1, 1]
        finally:
            await server.stop()


async def test_late_timeout_cannot_block_new_generation_with_same_batch_id():
    committed = asyncio.Event()

    class LostReply(RpcEnvServer):
        async def _handle_decoded_frame(self, frame, ws):
            data = await super()._handle_decoded_frame(frame, ws)
            if frame.message_type == MessageType.TAKE_ACTION and not committed.is_set():
                committed.set()
                return None
            return data

    with FakeRobotEnv() as backend:
        server = LostReply(backend, ServerConfig(port=0))
        await server.start()
        try:
            async with connect_rpc_async(server.url, request_timeout_s=0.15) as client:
                await client.create_session(tasks="align_blocks", num_envs=2)
                await client.reset()
                batch = client.batch_id
                old = asyncio.create_task(client.take_action([{}, {}]))
                await asyncio.wait_for(committed.wait(), 2)
                await client.reset(env_ids=[1])
                assert client.batch_id == batch
                with pytest.raises(SandboxError) as stale:
                    await old
                assert stale.value.code == ErrorCode.STALE_EPISODE
                assert (await client.take_action([{}, {}]))["step_counts"] == [2, 1]
        finally:
            await server.stop()


@pytest.mark.parametrize("method", ["get_obs", "score"])
def test_read_error_only_retires_episode_on_explicit_loss(method):
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks")
        env.reset()
        read = getattr(env, method)
        with patch.object(env, "_on_" + method, side_effect=RuntimeError("capture failed")):
            with pytest.raises(SandboxError) as failure:
                read()
            assert failure.value.source == "provider" and failure.value.write_state is None
        assert env.take_action([{}])["step_counts"] == [1]
        crash = SandboxError(ErrorCode.SIMULATOR_CRASHED, "scene lost", write_state="lost")
        with patch.object(env, "_on_" + method, side_effect=crash), pytest.raises(SandboxError):
            read()
        with pytest.raises(SandboxError) as stale:
            env.take_action([{}])
        assert stale.value.code is ErrorCode.STALE_EPISODE
        assert env.abort()["ok"]


def test_read_reporting_lost_scene_prevents_inflight_action_commit():
    from concurrent.futures import ThreadPoolExecutor

    started, release = Event(), Event()

    class LostScene(FakeRobotEnv):
        def _on_take_action(self, *args, **kwargs):
            started.set()
            assert release.wait(3)
            return super()._on_take_action(*args, **kwargs)

        def _on_get_obs(self, *args, **kwargs):
            raise SandboxError(ErrorCode.SIMULATOR_CRASHED, "scene lost", write_state="lost")

    with LostScene() as env, ThreadPoolExecutor(1) as executor:
        env.create_session(tasks="align_blocks")
        env.reset()
        action = executor.submit(env.take_action, [{}])
        try:
            assert started.wait(2)
            with pytest.raises(SandboxError, match="scene lost"):
                env.get_obs()
        finally:
            release.set()
        with pytest.raises(SandboxError) as stale:
            action.result(timeout=2)
        assert stale.value.code is ErrorCode.STALE_EPISODE and stale.value.write_state == "lost"
        assert env.abort()["ok"]
