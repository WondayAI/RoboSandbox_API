"""Tests for RPC and pool reliability features:

1. Fine-grained error classification (`fault_owner`, `retryable`, `has_valid_reward`)
   and wire round-trip over RPC.
2. Server-side zombie session idle auto-reaper (`session_idle_timeout_s`).
3. Server-side sim-call timeout watchdog (`sim_call_timeout_s` -> `ENV_TIMEOUT`).
4. Multi-Pod async RL worker pool (`demos/consumer/rl/parallel_rollouts.py`) and Slime error metadata.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import pytest

from demos.consumer.rl.parallel_rollouts import AsyncPodPool, PoolStats
from demos.consumer.rl.slime_hooks import FallbackSlimeSample, generate_rollout
from robosandbox_api import (
    ERROR_CLASSIFICATION,
    ErrorClassification,
    ErrorCode,
    SandboxError,
    SandboxStartupError,
    ServerRestartedError,
    classify_error_code,
    classify_exception,
    connect_rpc_async,
    statefulset_pod_urls,
)
from robosandbox_api.base_env.errors import ErrorCode as ErrorsModErrorCode
from robosandbox_api.base_env.rpc import (
    AsyncPodPool as RpcAsyncPodPool,
    MainThreadDispatcher,
    RpcEnvServer,
    ServerConfig,
    statefulset_pod_urls as rpc_statefulset_pod_urls,
)
from tests.fake_env import FakeRobotEnv


def _http_get(url: str) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=3.0) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8")
        return err.code, json.loads(body) if body else {}


# ----------------------------------------------------------------------
# 1. Error Classification & RPC Wire Round-Trip
# ----------------------------------------------------------------------


def test_error_classification_covers_all_error_codes() -> None:
    for code in ErrorCode:
        assert code in ERROR_CLASSIFICATION, f"Missing classification for {code}"
        cls = classify_error_code(code)
        assert isinstance(cls, ErrorClassification)
        assert cls.code is code
        assert cls.fault_owner in ("infra", "sim", "policy")
        assert cls.has_valid_reward is False

    # Spot-check key fault boundaries for RL trainers.
    assert classify_error_code(ErrorCode.INVALID_ACTION) == ErrorClassification(
        fault_owner="policy", retryable=False, has_valid_reward=False, code=ErrorCode.INVALID_ACTION
    )
    assert classify_error_code(ErrorCode.SLOT_BUSY) == ErrorClassification(
        fault_owner="infra", retryable=True, has_valid_reward=False, code=ErrorCode.SLOT_BUSY
    )
    assert classify_error_code(ErrorCode.SIMULATOR_CRASHED) == ErrorClassification(
        fault_owner="sim", retryable=True, has_valid_reward=False, code=ErrorCode.SIMULATOR_CRASHED
    )
    assert classify_error_code(ErrorCode.ENV_TIMEOUT) == ErrorClassification(
        fault_owner="sim", retryable=True, has_valid_reward=False, code=ErrorCode.ENV_TIMEOUT
    )


def test_sandbox_error_defaults_overrides_and_classify_exception() -> None:
    default_err = SandboxError(ErrorCode.SLOT_BUSY, "slot busy")
    assert default_err.fault_owner == "infra"
    assert default_err.retryable is True
    assert default_err.has_valid_reward is False
    payload = default_err.to_error_payload()
    assert payload["fault_owner"] == "infra"
    assert payload["retryable"] is True
    assert payload["has_valid_reward"] is False

    custom_err = SandboxError(
        ErrorCode.RESET_FAILED,
        "non-retryable asset mismatch",
        fault_owner="policy",
        retryable=False,
    )
    assert custom_err.fault_owner == "policy"
    assert custom_err.retryable is False
    assert classify_exception(custom_err) == ErrorClassification(
        fault_owner="policy",
        retryable=False,
        has_valid_reward=False,
        code=ErrorCode.RESET_FAILED,
    )

    with pytest.raises(ValueError):
        SandboxError(ErrorCode.INTERNAL, "bad", fault_owner="unknown")  # type: ignore[arg-type]

    assert classify_exception(ServerRestartedError("restarted")).fault_owner == "infra"
    assert classify_exception(ServerRestartedError("restarted")).retryable is True
    assert classify_exception(SandboxStartupError("docker failed")).fault_owner == "infra"
    assert classify_exception(TimeoutError("socket timeout")).fault_owner == "infra"
    assert classify_exception(ValueError("bad shape")).fault_owner == "policy"
    assert classify_exception(ValueError("bad shape")).retryable is False
    assert classify_exception(RuntimeError("unexpected cuda error")).fault_owner == "sim"
    assert classify_exception(RuntimeError("unexpected cuda error")).retryable is True


@pytest.mark.asyncio
async def test_rpc_error_wire_roundtrip_preserves_classification() -> None:
    class _CustomErrEnv(FakeRobotEnv):
        def _on_take_action(self, session_id: str, actions: Any, *, batch_id: str | None = None) -> dict[str, Any]:
            if actions == ["trigger_custom_override"]:
                raise SandboxError(
                    ErrorCode.INTERNAL,
                    "custom non-retryable sim fault",
                    details={"reason": "explicit_test"},
                    fault_owner="sim",
                    retryable=False,
                    has_valid_reward=False,
                )
            return super()._on_take_action(session_id, actions, batch_id=batch_id)

    backend = _CustomErrEnv()
    server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        async with connect_rpc_async(server.url) as env:
            await env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True)
            await env.reset(seeds=[1])

            # Default policy error (INVALID_ACTION)
            with pytest.raises(SandboxError) as policy_exc:
                await env.take_action("not-a-list")
            assert policy_exc.value.code is ErrorCode.INVALID_ACTION
            assert policy_exc.value.fault_owner == "policy"
            assert policy_exc.value.retryable is False
            assert policy_exc.value.has_valid_reward is False

            # Explicit override preserved across wire
            with pytest.raises(SandboxError) as custom_exc:
                await env.take_action(["trigger_custom_override"])
            assert custom_exc.value.code is ErrorCode.INTERNAL
            assert custom_exc.value.fault_owner == "sim"
            assert custom_exc.value.retryable is False
            assert custom_exc.value.details.get("reason") == "explicit_test"
    finally:
        await server.stop()
        backend.close()


# ----------------------------------------------------------------------
# 2. Zombie Session Auto-Reaper
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zombie_session_reaper_releases_slot_after_client_drop() -> None:
    backend = FakeRobotEnv()
    server = RpcEnvServer(
        backend,
        ServerConfig(
            host="127.0.0.1",
            port=0,
            session_idle_timeout_s=0.35,
            session_reap_interval_s=0.05,
        ),
    )
    await server.start()
    try:
        # Worker 1 opens a session, resets, steps, and crashes (closes socket without close_session).
        worker1 = connect_rpc_async(server.url)
        await worker1.connect()
        sess1 = await worker1.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True)
        await worker1.reset(seeds=[7])
        await worker1.take_action([{"a": 1}])
        await worker1.close()  # Abruptly drop client WITHOUT calling close_session()!

        # Immediately after drop, another worker with force=False hits SLOT_BUSY.
        async with connect_rpc_async(server.url) as worker2:
            with pytest.raises(SandboxError) as busy_exc:
                await worker2.create_session(
                    tasks="align_blocks", num_envs=1, terminate_on_success=True, force=False
                )
            assert busy_exc.value.code is ErrorCode.SLOT_BUSY
            assert busy_exc.value.fault_owner == "infra"
            assert busy_exc.value.retryable is True

            # Wait for idle reaper to reclaim the zombie session.
            deadline = time.monotonic() + 3.0
            reaped = False
            while time.monotonic() < deadline:
                health = await worker2.health()
                if health.get("details", {}).get("reaped_sessions", 0) >= 1:
                    reaped = True
                    assert health["details"]["last_reaped_session_id"] == sess1["session_id"]
                    assert health.get("active_session_id") is None
                    break
                await asyncio.sleep(0.05)
            assert reaped, "Zombie session was not reaped within timeout"

            # Now Worker 2 can acquire the slot cleanly with force=False!
            sess2 = await worker2.create_session(
                tasks="align_blocks", num_envs=1, terminate_on_success=True, force=False
            )
            assert sess2["session_id"] != sess1["session_id"]
            await worker2.close_session()
    finally:
        await server.stop()
        backend.close()


@pytest.mark.asyncio
async def test_zombie_reaper_handles_session_without_reset_and_protects_inflight_step() -> None:
    # Step takes 0.45s while idle timeout is 0.25s: active step MUST NOT be reaped mid-flight!
    backend = FakeRobotEnv(step_delay_s=0.45)
    server = RpcEnvServer(
        backend,
        ServerConfig(
            host="127.0.0.1",
            port=0,
            session_idle_timeout_s=0.25,
            session_reap_interval_s=0.05,
        ),
    )
    await server.start()
    try:
        async with connect_rpc_async(server.url) as env:
            # First verify a session that never called reset() IS reaped when idle.
            s0 = await env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True)
            await asyncio.sleep(0.55)
            health0 = await env.health()
            assert health0["details"].get("reaped_sessions", 0) == 1
            assert health0["details"].get("last_reaped_session_id") == s0["session_id"]

            # Next verify an active in-flight slow step (> session_idle_timeout_s) completes safely.
            await env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True, force=False)
            await env.reset(seeds=[1])
            step_res = await env.take_action([{"a": 1}])
            assert step_res["step_counts"] == [1]
            health1 = await env.health()
            assert health1["details"].get("reaped_sessions", 0) == 1
            await env.close_session()
    finally:
        await server.stop()
        backend.close()


# ----------------------------------------------------------------------
# 3. Sim-Call Timeout Watchdog (`ENV_TIMEOUT`)
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sim_call_timeout_watchdog_raises_env_timeout_and_recovers() -> None:
    unblock = threading.Event()
    cancel_seen = threading.Event()

    class _SlowStepEnv(FakeRobotEnv):
        def _on_take_action(self, session_id: str, actions: Any, *, batch_id: str | None = None) -> dict[str, Any]:
            if actions == ["hang"]:
                unblock.wait(timeout=3.0)
                return super()._on_take_action(session_id, [{"a": 1}], batch_id=batch_id)
            return super()._on_take_action(session_id, actions, batch_id=batch_id)

        def cancel_chunk(self, *, session_id: str | None = None, batch_id: str | None = None) -> dict[str, Any]:
            cancel_seen.set()
            return super().cancel_chunk(session_id=session_id, batch_id=batch_id)

    backend = _SlowStepEnv()
    server = RpcEnvServer(
        backend,
        ServerConfig(host="127.0.0.1", port=0, sim_call_timeout_s=0.25),
    )
    await server.start()
    try:
        async with connect_rpc_async(server.url) as env:
            await env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True)
            await env.reset(seeds=[1])

            with pytest.raises(SandboxError) as timeout_exc:
                await env.take_action(["hang"])
            assert timeout_exc.value.code is ErrorCode.ENV_TIMEOUT
            assert timeout_exc.value.fault_owner == "sim"
            assert timeout_exc.value.retryable is True
            assert timeout_exc.value.has_valid_reward is False
            assert cancel_seen.is_set()

            # While the blocked sim thread hasn't returned, health reports not-ready and
            # subsequent sim calls fail fast with ENV_TIMEOUT instead of piling up.
            r_status, ready = await asyncio.to_thread(_http_get, f"{server.http_base_url}/readyz")
            assert r_status == 503
            assert ready["ready"] is False
            assert "details" not in ready
            assert (await env.health())["details"].get("sim_call_hung") is True

            with pytest.raises(SandboxError) as fast_fail:
                await env.take_action([{"a": 1}])
            assert fast_fail.value.code is ErrorCode.ENV_TIMEOUT

            # Release the blocked sim thread -> health and sim calls recover cleanly!
            unblock.set()
            deadline = time.monotonic() + 2.0
            recovered = False
            while time.monotonic() < deadline:
                code_http, health = await asyncio.to_thread(
                    _http_get, f"{server.http_base_url}/readyz"
                )
                if code_http == 200 and health.get("ready") is True:
                    recovered = True
                    break
                await asyncio.sleep(0.03)
            assert recovered, "Server did not recover after hung call completed"

            ok_step = await env.take_action([{"a": 1}])
            assert ok_step["step_counts"][0] >= 2
            await env.close_session()
    finally:
        unblock.set()
        await server.stop()
        backend.close()


# ----------------------------------------------------------------------
# 4. Multi-Pod Async RL Pool & Slime Hook Error Attribution
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_pod_pool_failover_and_zero_slot_busy() -> None:
    class _FlakyEnv(FakeRobotEnv):
        def __init__(self, *, fail_once: bool = False) -> None:
            super().__init__()
            self._fail_once = fail_once

        def _on_take_action(self, session_id: str, actions: Any, *, batch_id: str | None = None) -> dict[str, Any]:
            if self._fail_once:
                self._fail_once = False
                raise SandboxError(ErrorCode.SIMULATOR_CRASHED, "simulated GPU crash")
            return super()._on_take_action(session_id, actions, batch_id=batch_id)

    b0 = _FlakyEnv(fail_once=True)
    b1 = _FlakyEnv(fail_once=False)
    s0 = RpcEnvServer(b0, ServerConfig(host="127.0.0.1", port=0, auth_token="pool-tok"))
    s1 = RpcEnvServer(b1, ServerConfig(host="127.0.0.1", port=0, auth_token="pool-tok"))
    await s0.start()
    await s1.start()
    try:
        pool = AsyncPodPool(
            [s0.url, s1.url], auth_token="pool-tok", quarantine_s=0.3
        )
        stats = PoolStats()
        try:
            # 6 concurrent rollouts across 2 Pods: zero SlotBusy, transparent retry on simulated crash.
            outcomes = await asyncio.gather(
                *[
                    pool.run_rollout(
                        episode_idx=i,
                        task_name="align_blocks",
                        action_type="joint",
                        image_encoding="jpeg",
                        max_steps=3,
                        seed=10 + i,
                        max_attempts=3,
                        stats=stats,
                    )
                    for i in range(6)
                ]
            )
            assert len(outcomes) == 6
            assert all(o.ok and o.has_valid_reward for o in outcomes)
            assert stats.succeeded == 6
            assert stats.sim_retries >= 1
            assert stats.dropped_invalid_reward == 0

            # Policy fault (e.g. bad action schema) must NOT retry and must mark has_valid_reward=False.
            policy_out = await pool.run_rollout(
                episode_idx=99,
                task_name="align_blocks",
                action_type="joint",
                image_encoding="raw",
                max_steps=2,
                seed=99,
                max_attempts=3,
                policy_fn=lambda _obs, _schema: None,
                stats=stats,
            )
            assert policy_out.ok is False
            assert policy_out.has_valid_reward is False
            assert policy_out.fault_owner == "policy"
            assert policy_out.error_code == ErrorCode.INVALID_ACTION.value
            assert policy_out.attempts == 1
            assert stats.policy_failures == 1
            assert stats.dropped_invalid_reward == 1
        finally:
            await pool.close()
    finally:
        await s0.stop()
        await s1.stop()
        b0.close()
        b1.close()


@pytest.mark.asyncio
async def test_sim_call_timeout_with_main_thread_dispatcher() -> None:
    """Verify timeout watchdog works with MainThreadDispatcher (WonderSim's exact execution model)."""
    unblock = threading.Event()

    class _SlowMainThreadEnv(FakeRobotEnv):
        def _on_take_action(self, session_id: str, actions: Any, *, batch_id: str | None = None) -> dict[str, Any]:
            if actions == ["hang"]:
                unblock.wait(timeout=3.0)
                return super()._on_take_action(session_id, [{"a": 1}], batch_id=batch_id)
            return super()._on_take_action(session_id, actions, batch_id=batch_id)

    backend = _SlowMainThreadEnv()
    dispatcher = MainThreadDispatcher()
    sim_thread = threading.Thread(target=dispatcher.run_forever, daemon=True)
    sim_thread.start()
    server = RpcEnvServer(
        backend,
        ServerConfig(host="127.0.0.1", port=0, sim_call_timeout_s=0.2),
        dispatcher=dispatcher,
    )
    await server.start()
    try:
        async with connect_rpc_async(server.url) as env:
            await env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True)
            await env.reset(seeds=[1])
            with pytest.raises(SandboxError) as exc:
                await env.take_action(["hang"])
            assert exc.value.code is ErrorCode.ENV_TIMEOUT
            assert exc.value.fault_owner == "sim"
            assert exc.value.retryable is True
            unblock.set()
            await asyncio.sleep(0.15)
            ok = await env.take_action([{"a": 1}])
            assert ok["step_counts"][0] >= 2
            await env.close_session()
    finally:
        unblock.set()
        await server.stop()
        dispatcher.stop()
        sim_thread.join(timeout=2.0)
        backend.close()


@pytest.mark.asyncio
async def test_slime_generate_rollout_attaches_fault_classification_on_error() -> None:
    class _BrokenEnv(FakeRobotEnv):
        def _on_reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
            raise SandboxError(ErrorCode.RESET_FAILED, "physics reset diverged")

    class _Args:
        task_name = "align_blocks"
        env_cfg_type = "arx_x5"
        action_type = "joint"
        image_encoding = "raw"
        max_steps = 3
        max_turns = 2
        reuse_session = True
        _session_ready = False

    args = _Args()
    env = _BrokenEnv()
    try:
        sample = FallbackSlimeSample(metadata={"task": "align_blocks", "seed": 1, "rollout_id": "r1"})
        out = await generate_rollout(args, sample, {}, env=env, model=object())  # type: ignore[arg-type]
        assert len(out) == 1
        stub = out[0]
        assert stub.remove_sample is True
        assert stub.metadata["error_code"] == ErrorCode.RESET_FAILED.value
        assert stub.metadata["fault_owner"] == "sim"
        assert stub.metadata["retryable"] is True
        assert stub.metadata["has_valid_reward"] is False
        # Session-ready flag must be cleared on infra/sim failure so next rollout recreates cleanly.
        assert args._session_ready is False
    finally:
        env.close()


def test_module_split_and_statefulset_url_helper() -> None:
    """Verify env.py split into errors.py + isolation.py and RPC pool exports."""
    assert ErrorsModErrorCode is ErrorCode
    assert AsyncPodPool is RpcAsyncPodPool
    assert statefulset_pod_urls is rpc_statefulset_pod_urls

    urls_short = statefulset_pod_urls("wondersim-server", "wondersim-headless", 3)
    assert urls_short == [
        "ws://wondersim-server-0.wondersim-headless:19100",
        "ws://wondersim-server-1.wondersim-headless:19100",
        "ws://wondersim-server-2.wondersim-headless:19100",
    ]
    urls_ns = statefulset_pod_urls(
        "wondersim-server", "wondersim-headless", 2, namespace="staging", port=19200
    )
    assert urls_ns == [
        "ws://wondersim-server-0.wondersim-headless.staging.svc.cluster.local:19200",
        "ws://wondersim-server-1.wondersim-headless.staging.svc.cluster.local:19200",
    ]
    pool = AsyncPodPool.from_statefulset("wondersim-server", "wondersim-headless", 2)
    assert pool.size == 2
    assert len(pool.urls) == 2


@pytest.mark.asyncio
async def test_rpc_client_fails_fast_on_graceful_ws_close_1001() -> None:
    """Server clean shutdown (WS 1001 Going Away / ConnectionClosedOK) during an
    in-flight RPC must fail fast (<2s) instead of hanging until request_timeout_s.
    """
    import websockets

    from robosandbox_api import PROTOCOL_VERSION, AsyncRpcEnv, RpcConfig, ServerRestartedError, classify_exception
    from robosandbox_api.base_env.rpc.wire import MessageType, RpcFrame, decode_frame, encode_frame

    conn_count = 0

    async def _handler(ws) -> None:
        nonlocal conn_count
        conn_count += 1
        instance_id = f"inst-{conn_count}"
        async for raw in ws:
            frame = decode_frame(raw)
            if frame.message_type == MessageType.HELLO.value:
                ack = RpcFrame(
                    message_type=MessageType.HELLO_ACK.value,
                    request_id=frame.request_id,
                    payload={"protocol_version": PROTOCOL_VERSION, "server_instance_id": instance_id},
                )
                await ws.send(encode_frame(ack))
            elif frame.message_type == MessageType.RESET.value:
                # Simulate Kubernetes Pod SIGTERM graceful close (1001 Going Away).
                await ws.close(code=1001, reason="pod terminating")
                return

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        env = AsyncRpcEnv(
            RpcConfig(
                url=f"ws://127.0.0.1:{port}",
                request_timeout_s=30.0,
                max_connect_attempts=3,
                connect_retry_delay_s=0.05,
            )
        )
        await env.connect()
        t0 = time.monotonic()
        with pytest.raises(ServerRestartedError) as exc_info:
            await env.reset(session_id="sess-test")
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0, f"Expected fast-fail (<3s), stalled for {elapsed:.2f}s"
        cls = classify_exception(exc_info.value)
        assert cls.fault_owner == "infra"
        assert cls.retryable is True
        assert cls.has_valid_reward is False
        await env.close()


def test_pool_default_action_holds_readings_and_tools_reject_malformed_numbers() -> None:
    """Pool hold actions follow the action spec, and RoboSandboxAdapter.act()
    returns a recoverable tool error on malformed model arrays.
    """
    import numpy as np

    from demos.common.robot_harness import RoboSandboxAdapter
    from robosandbox_api import field_spec, gripper_spec, pose_spec
    from robosandbox_api.base_env.rpc.pool import _default_action
    from tests.fake_env import FakeRobotEnv

    spec = {
        "right_arm": {"ee_pose": pose_spec("base", mode="absolute")},
        "right_ee": {"joint_state": gripper_spec(mode="absolute")},
        "left_arm": {"ee_pose": pose_spec("base", mode="absolute")},
        "base": {"twist": field_spec(3, frame="base", mode="velocity")},
    }
    obs = {
        "state": {
            "right_arm": {"ee_pose": [0.4, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0]},
            "right_ee": {"joint_state": [0.85]},
            "base": {"twist": [0.5, 0.0, 0.1]},
        }
    }
    act = _default_action(spec, obs)
    assert {part: set(fields) for part, fields in act.items()} == {
        part: set(fields) for part, fields in spec.items()
    }
    assert np.allclose(act["right_arm"]["ee_pose"], [0.4, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0])
    assert np.allclose(act["right_ee"]["joint_state"], [0.85])
    # Without a reading, an absolute pose falls back to the identity pose.
    assert np.allclose(act["left_arm"]["ee_pose"], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    # Velocity commands stop the base even while it moves.
    assert np.allclose(act["base"]["twist"], [0.0, 0.0, 0.0])
    with pytest.raises(SandboxError) as err:
        _default_action(None, obs)
    assert err.value.code is ErrorCode.INVALID_ACTION

    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True, action_type="joint")
        env.reset(seeds=[0])
        tools = RoboSandboxAdapter(env)
        bad = tools.act(delta={"left_arm": {"joint_state": [[0.1, 0.2], 0.3]}})  # type: ignore[dict-item]
        assert bad.ok is False
        assert "expects numeric floats" in bad.data["error"]


@pytest.mark.asyncio
async def test_async_pod_pool_quarantines_dead_pod_off_queue_while_healthy_pods_busy() -> None:
    """When one Pod dies while healthy Pods are busy running rollouts, waiting episodes
    must wait for healthy Pods instead of repeatedly stealing the quarantined dead Pod.
    """
    from robosandbox_api.base_env.rpc import RpcEnvServer, ServerConfig
    from tests.fake_env import FakeRobotEnv

    # Healthy Pod with slow step delay (0.15s/step) + dead unreachable Pod URL
    healthy_backend = FakeRobotEnv(step_delay_s=0.05)
    healthy_srv = RpcEnvServer(
        healthy_backend,
        ServerConfig(host="127.0.0.1", port=0, auth_token="q-tok"),
    )
    await healthy_srv.start()
    dead_url = "ws://127.0.0.1:1"  # immediate ECONNREFUSED
    try:
        async with AsyncPodPool(
            [healthy_srv.url, dead_url],
            auth_token="q-tok",
            quarantine_s=5.0,
        ) as pool:
            stats = PoolStats()
            outcomes = await asyncio.gather(
                *[
                    pool.run_rollout(
                        episode_idx=i,
                        task_name="align_blocks",
                        action_type="joint",
                        max_steps=3,
                        seed=i,
                        max_attempts=3,
                        stats=stats,
                    )
                    for i in range(6)
                ]
            )
            # Every single episode must succeed on the healthy Pod; dead Pod hit at most once!
            assert all(o.ok for o in outcomes), outcomes
            assert stats.succeeded == 6
            assert stats.infra_retries <= 1, f"Quarantined Pod leaked retries: {stats}"
    finally:
        await healthy_srv.stop()
        healthy_backend.close()
