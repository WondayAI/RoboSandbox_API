"""End-to-end regressions for single-environment pooled rollouts."""

import asyncio
import threading
from contextlib import asynccontextmanager

import pytest

from robosandbox_api import ErrorCode, SandboxError, connect_rpc_async
from robosandbox_api.base_env.rpc import AsyncPodPool, PoolStats, RpcEnvServer, ServerConfig
from tests.fake_env import FakeRobotEnv


@asynccontextmanager
async def running_pool(backend):
    server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        async with AsyncPodPool([server.url], quarantine_s=0) as pool:
            yield pool
    finally:
        await server.stop()
        backend.close()


async def rollout(pool, **kwargs):
    return await pool.run_rollout(episode_idx=0, task_name="align_blocks", **kwargs)


async def assert_released(pool):
    # A new owner must be able to reserve the server without force-stealing a session.
    async with connect_rpc_async(pool.urls[0]) as owner:
        await owner.create_session(tasks="align_blocks")
        await owner.close_session()


async def test_step_limit_is_part_of_session_identity():
    async with running_pool(FakeRobotEnv()) as pool:
        outcomes = [await rollout(pool, max_steps=n) for n in (5, 1, 4)]
        assert [o.steps for o in outcomes] == [5, 1, 4]
        assert all(o.ok and o.has_valid_reward and o.goal_success for o in outcomes)


async def test_mismatched_task_never_produces_a_pooled_reward():
    class Remapped(FakeRobotEnv):
        def _on_create_session(self, params):
            return super()._on_create_session({**params, "tasks": "cover_blocks"})

    async with running_pool(Remapped()) as pool:
        result = await rollout(pool, max_steps=1)
        assert not result.ok and not result.has_valid_reward
        await assert_released(pool)


@pytest.mark.parametrize("profile, valid", [(None, True), ("ARX-X5", True), ("other_robot", False)])
async def test_pool_checks_the_resolved_profile_when_reported(profile, valid):
    class Provider(FakeRobotEnv):
        def _on_create_session(self, params):
            result = super()._on_create_session(params)
            if profile is not None:
                result["task_specs"][0]["env_cfg_type"] = profile
            return result

    backend = Provider()
    async with running_pool(backend) as pool:
        result = await rollout(pool, env_cfg_type="arx_x5", max_steps=1)
        assert result.ok is result.has_valid_reward is valid
        if not valid:
            assert result.fault_owner == "sim" and backend.step_call_count == 0
            await assert_released(pool)


@pytest.mark.parametrize("failure", ["wrong_task", "rejected"])
async def test_caught_rebuild_error_drops_the_unvalidated_session(failure):
    class Remapped(FakeRobotEnv):
        def _on_create_session(self, params):
            if params["image_encoding"] == "raw" and params.get("max_steps") == 2:
                if failure == "rejected":
                    raise SandboxError(ErrorCode.TASK_NOT_FOUND, "unsupported configuration")
                params = {**params, "tasks": "cover_blocks"}
            return super()._on_create_session(params)

    backend = Remapped()
    async with running_pool(backend) as pool:
        assert (await rollout(pool, max_steps=3)).ok
        async with pool.lease() as slot:
            # Catch inside the lease. Its normal exit must not retain a bad replacement.
            with pytest.raises(SandboxError):
                await pool.ensure_session(
                    slot, task_name="align_blocks", image_encoding="raw", max_steps=2
                )
            assert slot.session_key is None and slot.client is None
            await assert_released(pool)

        result = await rollout(pool, max_steps=3)
        assert result.ok and result.has_valid_reward and result.steps == 3
        assert backend._task_names == ["align_blocks"] and backend._image_encoding == "jpeg"


async def test_lease_cannot_swap_out_a_validated_session_under_its_cached_key():
    class SameID(FakeRobotEnv):
        def _on_create_session(self, params):
            return {**super()._on_create_session(params), "session_id": "pod"}

    backend = SameID()
    async with running_pool(backend) as pool:
        async with pool.lease() as slot:
            opts = dict(task_name="align_blocks", max_steps=3)
            client = await pool.ensure_session(slot, **opts)
            await client.reset()
            batch = client.batch_id
            assert (await pool.ensure_session(slot, **opts)).batch_id == batch
            await client.create_session(tasks="align_blocks", image_encoding="raw", max_steps=1, force=True)

        result = await rollout(pool, max_steps=3)
        assert result.ok and result.has_valid_reward and result.steps == 3
        assert backend._image_encoding == "jpeg"


async def test_recycled_session_id_does_not_let_pool_drive_or_close_another_owner():
    class SameID(FakeRobotEnv):
        def _on_create_session(self, params):
            return {**super()._on_create_session(params), "session_id": "pod"}

    async with running_pool(SameID()) as pool, connect_rpc_async(pool.urls[0]) as owner:
        assert (await rollout(pool, max_steps=3)).ok
        await owner.create_session(tasks="cover_blocks", max_steps=2, force=True)
        await owner.reset()
        result = await rollout(pool, max_steps=3)
        assert not result.ok and not result.has_valid_reward
        await pool.close()
        assert (await owner.get_obs())["step_counts"] == [0]


@pytest.mark.parametrize("permanent", [False, True])
async def test_pool_close_retries_once_and_reports_persistent_failure(permanent):
    class CloseFails(FakeRobotEnv):
        attempts = 0
        rejecting = permanent

        def _on_close_session(self, session_id):
            self.attempts += 1
            if self.rejecting:
                return {"ok": False}
            if self.attempts == 1:
                raise SandboxError(ErrorCode.INTERNAL, "transient error")
            return {"ok": True}

    backend = CloseFails()
    async with running_pool(backend) as pool:
        assert (await rollout(pool, max_steps=1)).ok
        if permanent:
            for _ in range(2):
                with pytest.raises(SandboxError, match="close"):
                    await pool.close()
            backend.rejecting = False
        await pool.close()
        assert backend.attempts == (5 if permanent else 2)
        await assert_released(pool)


class RecoveringClose(FakeRobotEnv):
    can_close = False

    def _on_create_session(self, params):
        return {**super()._on_create_session(params), "session_id": "pod"}

    def _on_close_session(self, session_id):
        return {"ok": self.can_close}


async def test_rebuild_stops_if_old_session_release_fails():
    backend = RecoveringClose()
    async with running_pool(backend) as pool:
        assert (await rollout(pool, max_steps=3)).ok
        async with pool.lease() as slot:
            with pytest.raises(SandboxError, match="close"):
                await pool.ensure_session(slot, task_name="cover_blocks", max_steps=2)
            assert slot.session_key is None and slot.client is None
            assert backend._task_names == ["align_blocks"]
        backend.can_close = True
        assert (await rollout(pool, max_steps=2)).steps == 2


@pytest.mark.parametrize("replace", [False, True])
async def test_failed_release_retries_only_the_original_reservation(replace):
    backend = RecoveringClose()
    async with running_pool(backend) as pool:
        with pytest.raises(SandboxError, match="close"):
            async with pool.lease() as slot:
                await pool.ensure_session(slot, task_name="align_blocks")
                raise RuntimeError("unusable session")
        backend.can_close = True
        if replace:
            async with connect_rpc_async(pool.urls[0]) as owner:
                await owner.create_session(tasks="cover_blocks", force=True)
                await owner.reset()
                await pool.close()
                assert (await owner.get_obs())["step_counts"] == [0]
                await owner.close_session()
        else:
            assert (await rollout(pool, max_steps=1)).ok


async def test_caught_cancellation_during_rebuild_releases_replacement_immediately():
    loop = asyncio.get_running_loop()
    creating = asyncio.Event()
    resume = threading.Event()

    class SlowReplacement(FakeRobotEnv):
        def _on_create_session(self, params):
            result = super()._on_create_session(params)
            if params["image_encoding"] == "raw" and params.get("max_steps") == 1:
                loop.call_soon_threadsafe(creating.set)
                assert resume.wait(timeout=2)
            return result

    async with running_pool(SlowReplacement()) as pool:
        async with pool.lease() as slot:
            await pool.ensure_session(slot, task_name="align_blocks", max_steps=3)
            task = asyncio.create_task(pool.ensure_session(
                slot, task_name="cover_blocks", image_encoding="raw", max_steps=1
            ))
            try:
                await asyncio.wait_for(creating.wait(), timeout=2)
                task.cancel()
            finally:
                resume.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            await assert_released(pool)
            assert slot.session_key is None and slot.client is None
        assert (await rollout(pool, max_steps=3)).steps == 3


@pytest.mark.parametrize("limit", [0, -1, True])
async def test_invalid_step_limit_is_not_a_valid_rollout(limit):
    async with running_pool(FakeRobotEnv()) as pool:
        result = await rollout(pool, max_steps=limit)
        assert not result.ok and not result.has_valid_reward and result.attempts == 1


@pytest.mark.parametrize("overrides", [
    {"dones": [False]},
    {"step_counts": [0]},
    {"summary": {"valid_count": 0}},
    {"summary": {"valid_count": True}},
    {"summary": {"invalid_env_ids": None}},
    {"summary": {"invalid_env_ids": [0]}},
    {"scores": [float("nan")]},
])
async def test_inconsistent_finish_is_not_rewarded(overrides):
    class Inconsistent(FakeRobotEnv):
        def _on_finish(self, *args, **kwargs):
            result = super()._on_finish(*args, **kwargs)
            if "summary" in overrides:
                result["summary"].update(overrides["summary"])
                return result
            return {**result, **overrides}

    async with running_pool(Inconsistent()) as pool:
        stats = PoolStats()
        result = await rollout(pool, max_steps=1, stats=stats)
        assert not result.ok and not result.has_valid_reward
        assert result.fault_owner == "sim"
        assert stats.succeeded == stats.sim_retries == 0
        assert stats.dropped_invalid_reward == 1


@pytest.mark.parametrize("overrides", [
    {"executed": [False]},
    {"dones": [False]},
    {"step_counts": [2]},
])
async def test_abnormal_step_is_not_rewarded_even_when_finish_would_report_success(overrides):
    class Inconsistent(FakeRobotEnv):
        def _on_take_action(self, *args, **kwargs):
            return {**super()._on_take_action(*args, **kwargs), **overrides}

    async with running_pool(Inconsistent()) as pool:
        result = await rollout(pool, max_steps=1)
        assert not result.ok and not result.has_valid_reward and result.fault_owner == "sim"


async def test_legitimate_early_termination_and_arbitrary_finite_score():
    class EarlyStop(FakeRobotEnv):
        def _on_take_action(self, *args, **kwargs):
            result = super()._on_take_action(*args, **kwargs)
            self._dones[0] = True
            result["dones"] = list(self._dones)
            return result

        def _on_finish(self, *args, **kwargs):
            return {**super()._on_finish(*args, **kwargs), "scores": [-2.5]}

    async with running_pool(EarlyStop()) as pool:
        result = await rollout(pool, max_steps=5)
        assert result.ok and result.has_valid_reward
        assert result.steps == 1 and result.score == -2.5 and not result.goal_success


@pytest.mark.parametrize("asynchronous", [True, False])
async def test_policy_exception_is_not_retried(asynchronous):
    def policy(obs, spec):
        raise RuntimeError("policy failed")

    async def async_policy(obs, spec):
        return policy(obs, spec)

    async with running_pool(FakeRobotEnv()) as pool:
        stats = PoolStats()
        result = await rollout(pool, policy_fn=async_policy if asynchronous else policy, stats=stats)
        assert not result.ok and not result.has_valid_reward
        assert result.fault_owner == "policy" and result.attempts == 1
        assert "policy failed" in result.error
        assert stats.policy_failures == stats.dropped_invalid_reward == 1
        assert stats.sim_retries == stats.infra_retries == 0
        assert stats.retained_episodes == 1
        async with pool.lease() as slot:
            assert (await slot.client.take_action([{}]))["step_counts"] == [1]
        assert (await rollout(pool, max_steps=1)).ok


async def test_policy_mutating_its_spec_cannot_affect_later_steps_or_rollouts():
    def policy(obs, spec):
        assert spec["left_arm"]["joint_state"]["mode"] == "absolute"
        spec["left_arm"].clear()
        spec.clear()
        return {}

    async with running_pool(FakeRobotEnv()) as pool:
        assert (await rollout(pool, max_steps=2, policy_fn=policy)).ok
        assert (await rollout(pool, max_steps=2)).ok


class FlakyReset(FakeRobotEnv):
    fail_once = True

    def _on_reset(self, *args, **kwargs):
        if self.fail_once:
            self.fail_once = False
            raise SandboxError(ErrorCode.RESET_FAILED, "reset failed")
        return super()._on_reset(*args, **kwargs)


@pytest.mark.parametrize("retry", [False, True])
async def test_stats_failure_does_not_retry_a_completed_episode(retry):
    class BrokenLog(list):
        def append(self, item):
            raise OSError("stats unavailable")

    stats = PoolStats(outcomes=BrokenLog())
    backend = FlakyReset()
    backend.fail_once = retry
    async with running_pool(backend) as pool:
        with pytest.raises(OSError, match="stats unavailable"):
            await rollout(pool, max_steps=1, stats=stats)
        assert backend.step_call_count == 1 and stats == PoolStats()
        assert (await rollout(pool, max_steps=1)).ok


async def test_retry_then_policy_failure_reports_actual_attempts():
    def policy(obs, spec):
        raise TimeoutError("inference timed out")

    async with running_pool(FlakyReset()) as pool:
        stats = PoolStats()
        result = await rollout(pool, policy_fn=policy, stats=stats)
        assert result.fault_owner == "policy" and result.attempts == 2
        assert stats.sim_retries == stats.policy_failures == 1
        assert stats.infra_retries == 0


async def test_last_failed_attempt_releases_session_without_counting_retry():
    class Crashed(FakeRobotEnv):
        def _on_take_action(self, *args, **kwargs):
            raise SandboxError(ErrorCode.SIMULATOR_CRASHED, "sim crashed")

    async with running_pool(Crashed()) as pool:
        stats = PoolStats()
        result = await rollout(pool, max_attempts=1, stats=stats)
        assert not result.ok and result.fault_owner == "sim"
        await assert_released(pool)
        assert stats.sim_retries == 0


async def test_cancel_releases_session_and_returns_lease():
    started = asyncio.Event()

    async def policy(obs, spec):
        started.set()
        await asyncio.Future()

    async with running_pool(FakeRobotEnv()) as pool:
        task = asyncio.create_task(rollout(pool, policy_fn=policy))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await assert_released(pool)
        assert (await asyncio.wait_for(rollout(pool), timeout=2)).ok


async def test_cancel_during_session_creation_is_not_an_orphaned_reservation():
    loop = asyncio.get_running_loop()
    creating = asyncio.Event()
    resume = threading.Event()

    class SlowCreation(FakeRobotEnv):
        def _on_create_session(self, params):
            result = super()._on_create_session(params)
            loop.call_soon_threadsafe(creating.set)
            assert resume.wait(timeout=2)
            return result

    async with running_pool(SlowCreation()) as pool:
        task = asyncio.create_task(rollout(pool))
        try:
            await asyncio.wait_for(creating.wait(), timeout=2)
            task.cancel()
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await assert_released(pool)


async def test_lease_error_closes_session_and_returns_slot():
    async with running_pool(FakeRobotEnv()) as pool:
        with pytest.raises(ValueError, match="failed"):
            async with pool.lease() as slot:
                await pool.ensure_session(slot, task_name="align_blocks")
                raise ValueError("failed")
        await assert_released(pool)
        assert (await asyncio.wait_for(rollout(pool), timeout=2)).ok


async def test_close_wakes_all_blocked_borrowers_and_rejects_new_work():
    pool = AsyncPodPool(["ws://unused"])
    slot = await pool.acquire()
    waiting = [asyncio.create_task(pool.acquire()) for _ in range(3)]
    await asyncio.sleep(0)
    await pool.close()
    await pool.release(slot)
    results = await asyncio.wait_for(
        asyncio.gather(*waiting, return_exceptions=True), timeout=1
    )
    assert all(isinstance(result, RuntimeError) and "closed" in str(result) for result in results)
    with pytest.raises(RuntimeError, match="closed"):
        await asyncio.wait_for(pool.acquire(), timeout=1)


async def test_close_with_idle_slot_rejects_new_work():
    pool = AsyncPodPool(["ws://unused"])
    await pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        await asyncio.wait_for(pool.acquire(), timeout=1)


async def test_stale_pending_close_recovers_on_first_rollout_after_takeover():
    backend = RecoveringClose()
    async with running_pool(backend) as pool:
        # Leave a failed release as _pending_close.
        with pytest.raises(SandboxError, match="close"):
            async with pool.lease() as slot:
                await pool.ensure_session(slot, task_name="align_blocks")
                raise RuntimeError("unusable session")
        backend.can_close = True
        # Another client takes over the pod and cleanly releases it.
        async with connect_rpc_async(pool.urls[0]) as owner:
            await owner.create_session(tasks="cover_blocks", force=True)
            await owner.close_session()
        # The very next pooled rollout must succeed on attempt 1 (no SessionNotFound).
        result = await rollout(pool, max_steps=1, max_attempts=1)
        assert result.ok and result.has_valid_reward and result.attempts == 1


async def test_pool_default_action_checks_joint_order_only_when_used():
    class ReversedJoints(FakeRobotEnv):
        def _build_task_spec(self, *args, **kwargs):
            spec = super()._build_task_spec(*args, **kwargs)
            names = list(spec["metadata"]["action_spec"]["left_arm"]["joint_state"]["names"])
            spec["metadata"]["action_spec"]["left_arm"]["joint_state"]["names"] = list(reversed(names))
            if allow_ee_pose:
                spec["metadata"]["action_spec"]["left_arm"]["ee_pose"] = {
                    "shape": [7], "dtype": "float64", "mode": "absolute", "frame": "base",
                }
            return spec

        def _build_obs(self, idx):
            obs = super()._build_obs(idx)
            if allow_ee_pose:
                del obs["state"]["left_arm"]["joint_state"]
                obs["state"]["left_arm"]["ee_pose"] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            return obs

    allow_ee_pose = False
    backend = ReversedJoints()
    async with running_pool(backend) as pool:
        res = await rollout(pool, max_steps=1, max_attempts=1)
        assert not res.ok and not res.has_valid_reward
        assert res.fault_owner == "policy" and backend.step_call_count == 0

    allow_ee_pose = True
    backend2 = ReversedJoints()
    async with running_pool(backend2) as pool:
        res2 = await rollout(pool, max_steps=1, max_attempts=1)
        assert res2.ok and res2.has_valid_reward and res2.steps == 1


async def test_pool_preserves_pending_action_without_restarting_rollout():
    unblock = threading.Event()

    class HangingPod(FakeRobotEnv):
        def _on_take_action(self, *args, **kwargs):
            unblock.wait(timeout=3.0)
            return super()._on_take_action(*args, **kwargs)

    b0, b1 = HangingPod(), FakeRobotEnv()
    s0 = RpcEnvServer(b0, ServerConfig(host="127.0.0.1", port=0, sim_call_timeout_s=0.1))
    s1 = RpcEnvServer(b1, ServerConfig(host="127.0.0.1", port=0))
    await s0.start()
    await s1.start()
    try:
        async with AsyncPodPool([s0.url, s1.url], quarantine_s=2.0) as pool:
            try:
                stats = PoolStats()
                res = await pool.run_rollout(
                    episode_idx=0, task_name="align_blocks", max_steps=1, max_attempts=2, stats=stats
                )
                assert not res.ok and not res.has_valid_reward and res.pod_url == s0.url
                assert res.write_state == "pending" and res.request_id
                assert stats.pending == stats.retained_episodes == 1
                assert stats.sim_retries == stats.dropped_invalid_reward == b1.step_call_count == 0
            finally:
                # Unblock the hung Pod before pool.close() cleans up its pending session.
                unblock.set()
                for _ in range(100):
                    if s0._hung_sim_future is None:
                        break
                    await asyncio.sleep(0.01)
    finally:
        unblock.set()
        await s0.stop()
        await s1.stop()
        b0.close()
        b1.close()


def test_pool_rejects_duplicate_pod_urls():
    for dupes in (
        ["ws://127.0.0.1:19100", "ws://127.0.0.1:19100"],
        ["ws://127.0.0.1:19100", "WS://127.0.0.1:19100/"],
        ["ws://pod-0:19100", "ws://pod-1:19100", " ws://pod-0:19100 "],
        ["ws://pod-0:80", "ws://pod-0"],
        ["wss://pod-0:443/rpc", "wss://pod-0/rpc/"],
    ):
        with pytest.raises(ValueError, match="unique"):
            AsyncPodPool(dupes)
