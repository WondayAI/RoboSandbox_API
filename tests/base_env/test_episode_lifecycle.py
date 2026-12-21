"""Lifecycle boundaries for a session shared by the owner and its links."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import ErrorCode, SandboxError, hold_action
from robosandbox_api.access import link_session
from tests.fake_env import FakeRobotEnv


@pytest.mark.parametrize("options", [
    {"env_ids": []}, {"env_ids": [-1]}, {"env_ids": [2]}, {"env_ids": [0, 0]},
    {"env_ids": [False]}, {"env_ids": ["1"]}, {"env_ids": [1.0]},
    {"seeds": [1]}, {"seeds": [1, True]}, {"layout_ids": [1]},
    {"env_ids": [0], "layout_ids": [None, None]}, {"env_ids": [1], "seeds": [2, 3]},
    {"env_ids": [0], "max_steps": [2, 4]},
    {"max_steps": True}, {"max_steps": {"align_blocks": False}}, {"max_steps": {1: 2}},
])
def test_invalid_reset_never_touches_the_active_episode(options):
    class CountingEnv(FakeRobotEnv):
        calls = 0

        def _on_reset(self, session_id, params):
            self.calls += 1
            return super()._on_reset(session_id, params)

    with CountingEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        with link_session(env=env) as link:
            link.take_action([{}, {}])
            with pytest.raises(SandboxError) as err:
                env.reset(**options)
            assert err.value.code is ErrorCode.INVALID_FRAME
            assert env.calls == 1
            assert link.get_obs()["step_counts"] == [1, 1]


@pytest.mark.parametrize("failure", ["exception", "frames", "bad_frame", "wrong_ids", "wrong_mode"])
def test_provider_reset_failure_retires_the_old_episode_until_full_reset(failure):
    class BrokenReset(FakeRobotEnv):
        def _on_reset(self, session_id, params):
            result = super()._on_reset(session_id, params)
            if "env_ids" in params:
                if failure == "exception":
                    raise RuntimeError("reset failed after mutation")
                if failure == "frames":
                    result["observations"] = []
                if failure == "bad_frame":
                    result["observations"] = [None]
                if failure == "wrong_ids":
                    result["env_ids"] = [0]
                if failure == "wrong_mode":
                    return super()._on_reset(session_id, {})
            return result

    with BrokenReset() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        with link_session(env=env) as old:
            old.take_action([{}, {}])
            with pytest.raises(RuntimeError if failure == "exception" else SandboxError):
                env.reset(env_ids=[1])
            for op in (old.get_obs, old.cancel_chunk, env.get_obs, env.score):
                with pytest.raises(SandboxError) as err:
                    op()
                assert err.value.code is ErrorCode.STALE_EPISODE
        env.reset()
        assert env.get_obs()["step_counts"] == [0, 0]


def test_old_batch_cannot_observe_or_abort_an_unpublished_reset():
    changed, publish = Event(), Event()

    class BlockingReset(FakeRobotEnv):
        def _on_reset(self, session_id, params):
            result = super()._on_reset(session_id, params)
            if "env_ids" in params:
                changed.set()
                assert publish.wait(5)
            return result

    with BlockingReset() as env, ThreadPoolExecutor(2) as pool:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        old_batch = env._session.require().batch_id
        with link_session(env=env) as old:
            old.take_action([{}, {}])
            pending = pool.submit(env.reset, env_ids=[1])
            try:
                assert changed.wait(5)
                with pytest.raises(SandboxError) as err:
                    old.get_obs()
                assert err.value.code is ErrorCode.STALE_EPISODE
                with pytest.raises(SandboxError) as err:
                    pool.submit(env.abort, batch_id=old_batch).result(timeout=2)
                assert err.value.code is ErrorCode.STALE_EPISODE
            finally:
                publish.set()
                pending.result(timeout=5)
        with link_session(env=env) as current:
            assert current.step_counts == [1, 0]


def test_abort_queued_behind_reset_cannot_stop_a_new_generation_of_the_same_batch():
    with FakeRobotEnv() as env, ThreadPoolExecutor(1) as pool:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset()
        old = env._session.require()
        # A partial reset reuses the batch ID. Hold the writer lock until abort
        # signals the old chunk, then complete the reset before abort can write.
        with env._write_lock:
            pending = pool.submit(env.abort, batch_id=old.batch_id)
            assert old.cancel.wait(5)
            env.reset(env_ids=[1])
        with pytest.raises(SandboxError) as err:
            pending.result(timeout=5)
        assert err.value.code is ErrorCode.STALE_EPISODE
        assert not env.is_cancel_requested()
        assert env.take_action([{}, {}])["step_counts"] == [1, 1]


@pytest.mark.parametrize("accepts_kwargs", [False, True])
def test_shared_clock_hook_receives_only_full_session_order(accepts_kwargs):
    class SharedClock(FakeRobotEnv):
        def _on_reset(self, session_id, params):
            result = super()._on_reset(session_id, params)
            self._dones[1] = True
            return dict(result, dones=list(self._dones))

        def _on_take_action(self, session_id, actions, *, batch_id=None):
            self.received = actions
            return super()._on_take_action(session_id, actions, batch_id=batch_id)

    class WithOptions(SharedClock):
        def _on_take_action(self, session_id, actions, *, batch_id=None, **kwargs):
            assert not kwargs
            return super()._on_take_action(session_id, actions, batch_id=batch_id)

    with (WithOptions if accepts_kwargs else SharedClock)() as env:
        env.create_session(tasks="align_blocks", num_envs=3)
        env.reset()
        with pytest.raises(SandboxError) as err:
            env.take_action([{}], env_ids=[0])
        assert err.value.code is ErrorCode.UNSUPPORTED_OPERATION
        assert env.step_call_count == 0
        result = env.take_action([{"id": 2}, {"id": 0}], env_ids=[2, 0])
        assert env.received == [{"id": 0}, None, {"id": 2}]
        assert result["executed"] == [True, False, True]


def test_invalid_later_mock_action_cannot_advance_even_one_slot():
    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=3)
        env.reset()
        action = hold_action(env.get_obs()["observations"][0], env.action_spec)
        with pytest.raises(SandboxError) as err:
            env.take_action_chunk([[action, action], [action, {}]], env_ids=[2, 0])
        assert err.value.code is ErrorCode.INVALID_ACTION
        assert env.get_obs()["step_counts"] == env.score()["step_counts"] == [0, 0, 0]
        with link_session(env=env) as link:
            assert link.step_counts == [0, 0, 0]
            assert link.take_action([action], env_ids=[2])["step_counts"] == [0, 0, 1]


def test_mock_partial_reset_preserves_the_unselected_frame():
    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        env.reset(max_steps={"align_blocks": 4})
        before = env.get_obs()["observations"][0]["time"]
        env.reset(env_ids=[1], max_steps=2)
        with link_session(env=env) as link:
            assert link.initial_obs()[0]["time"] == before
            assert link.get_obs()["observations"][0]["time"] == before


@pytest.mark.parametrize("reply", [
    {"step_counts": [True]}, {"step_counts": [5]}, {"dones": ["False"]},
    {"executed": [1]}, {"step_counts": [0], "executed": [True]},
    {"observations": [None]}, None,
])
def test_bad_single_step_after_motion_invalidates_links_and_scoring(reply):
    class BrokenStep(FakeRobotEnv):
        def _on_take_action(self, *args, **kwargs):
            result = super()._on_take_action(*args, **kwargs)
            if reply is None:
                raise RuntimeError("failed after motion")
            return {**result, **reply}

    with BrokenStep() as env:
        env.create_session(tasks="align_blocks", max_steps=1)
        env.reset()
        with link_session(env=env) as link:
            with pytest.raises(RuntimeError if reply is None else SandboxError):
                env.take_action([{}])
            assert env.step_call_count == 1
            for op in (link.get_obs, env.get_obs, env.score, env.finish):
                with pytest.raises(SandboxError) as err:
                    op()
                assert err.value.code is ErrorCode.STALE_EPISODE
        assert env.abort()["ok"]
        env.reset()
        assert env.get_obs()["step_counts"] == [0]


@pytest.mark.parametrize("counts, executed", [(15, 15), (1, 0), (2, 1)])
def test_chunk_cannot_report_more_steps_than_requested_or_inconsistent_progress(counts, executed):
    class BrokenChunk(FakeRobotEnv):
        def _on_take_action_chunk(self, sid, chunks, *, batch_id=None):
            result = super()._on_take_action_chunk(sid, chunks, batch_id=batch_id)
            return dict(result, step_counts=[counts], executed_steps=[executed])

    with BrokenChunk() as env:
        env.create_session(tasks="align_blocks", max_steps=20)
        env.reset()
        with pytest.raises(SandboxError) as err:
            env.take_action_chunk([[{}]])
        assert err.value.code is ErrorCode.INVALID_FRAME
        with pytest.raises(SandboxError) as stale:
            env.finish()
        assert stale.value.code is ErrorCode.STALE_EPISODE


def test_shared_clock_chunk_hook_receives_session_order_without_env_ids():
    class SharedClock(FakeRobotEnv):
        def _on_take_action_chunk(self, sid, chunks, *, batch_id=None):
            self.received = chunks
            return super()._on_take_action_chunk(sid, chunks, batch_id=batch_id)

    with SharedClock() as env:
        env.create_session(tasks="align_blocks", num_envs=2, max_steps=2)
        env.reset()
        with pytest.raises(SandboxError) as err:
            env.take_action_chunk([[{}]], env_ids=[0])
        assert err.value.code is ErrorCode.UNSUPPORTED_OPERATION
        assert env.step_call_count == 0
        env.take_action_chunk([[{"id": 1}], [{"id": 0}]], env_ids=[1, 0])
        assert env.received == [[{"id": 0}], [{"id": 1}]]
        env.take_action([{}], env_ids=[1])
        result = env.take_action_chunk([[{}, {}]], env_ids=[0])
        assert env.received == [[{}, {}], [None, None]]
        assert result["executed_steps"] == [1, 0]


@pytest.mark.parametrize("failure", ["exception", "late_rejection", "bad_reply", "bad_counts", "bad_dones"])
def test_chunk_failure_after_motion_cannot_leave_a_stale_snapshot(failure):
    class BrokenChunk(FakeRobotEnv):
        def _on_take_action_chunk(self, session_id, action_chunks, *, batch_id=None):
            self._on_take_action(session_id, [action_chunks[0][0]], batch_id=batch_id)
            if failure == "late_rejection":
                raise SandboxError(ErrorCode.INVALID_ACTION, "failed after motion")
            if failure == "bad_reply":
                return {}
            if failure == "bad_counts":
                return {"step_counts": [True], "dones": [False], "executed_steps": [1]}
            if failure == "bad_dones":
                return {"step_counts": [1], "dones": [1], "executed_steps": [1]}
            raise RuntimeError("failed after motion")

    with BrokenChunk() as env:
        env.create_session(tasks="align_blocks")
        env.reset()
        with pytest.raises(RuntimeError if failure == "exception" else SandboxError):
            env.take_action_chunk([[{}, {}]])
        with pytest.raises(SandboxError) as err:
            env.get_obs()
        assert err.value.code is ErrorCode.STALE_EPISODE
        env.abort()
        env.reset()
        assert env.get_obs()["step_counts"] == [0]


def test_unconfirmed_close_keeps_the_session_available_for_cleanup():
    class RetryClose(FakeRobotEnv):
        refused = False

        def _on_close_session(self, sid):
            if not self.refused:
                self.refused = True
                return {"ok": False}
            return super()._on_close_session(sid)

    with RetryClose() as env:
        sid = env.create_session(tasks="align_blocks")["session_id"]
        env.reset()
        assert not env.close_session()["ok"]
        assert env.session_id == sid
        assert env.close_session()["ok"]
        assert env.session_id is None


def test_failed_force_replacement_does_not_expose_the_previous_session():
    class BrokenCleanup(DemoSourceRobotEnv):
        def _on_close_session(self, session_id):
            if session_id == initial:
                self.closed = session_id
                raise RuntimeError("cleanup failed")
            return super()._on_close_session(session_id)

    with BrokenCleanup() as env:
        initial = env.create_session(tasks="align_blocks")["session_id"]
        env.reset()
        with pytest.raises(SandboxError):
            env.create_session(tasks="align_blocks", force=True, extra={"tasks": "duplicate"})
        assert env.get_obs()["step_counts"] == [0]
        with pytest.raises(SandboxError) as err:
            env.create_session(tasks="unknown", force=True)
        assert err.value.code is ErrorCode.TASK_NOT_FOUND
        assert env.closed == initial
        assert env.session_id is None
        assert env.task_specs == () and env.action_spec is None
        with pytest.raises(SandboxError) as err:
            env.reset()
        assert err.value.code is ErrorCode.SESSION_NOT_FOUND
        env.create_session(tasks="align_blocks")
        env.reset()
        assert env.get_obs()["step_counts"] == [0]
