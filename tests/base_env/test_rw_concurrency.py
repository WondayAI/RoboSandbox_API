"""Tests for read+write concurrency across Source, Async RPC, Sync RPC, and SessionLink.

Verifies that external Harnesses calling read-only tools (get_obs/health/capabilities/
get_doc/get_robot_description) concurrently with slow write tools (step/take_action_chunk) on a SINGLE handle
or WebSocket connection experience zero head-of-line blocking, while concurrent writes
still serialize safely without corrupting simulator state.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import threading
import time
from typing import Any

import pytest

from robosandbox_api import connect_rpc, connect_rpc_async
from robosandbox_api.base_env.rpc import RpcEnvServer, ServerConfig
from robosandbox_api.base_env.rpc.server import _start_parent_watcher
from robosandbox_api.access import issue_token, exam_view
from tests.fake_env import FakeRobotEnv


class _ConcurrencyTrackedEnv(FakeRobotEnv):
    """FakeRobotEnv tracking overlapping writer invocations to prove write serialization."""

    def __init__(self, *, step_delay_s: float = 0.15) -> None:
        super().__init__(step_delay_s=step_delay_s)
        self._writer_guard = threading.Lock()
        self._active_writers = 0
        self.max_concurrent_writers = 0

    def _on_take_action(
        self,
        session_id: str,
        actions: Any,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        with self._writer_guard:
            self._active_writers += 1
            self.max_concurrent_writers = max(
                self.max_concurrent_writers, self._active_writers
            )
        try:
            return super()._on_take_action(session_id, actions, batch_id=batch_id, env_ids=env_ids)
        finally:
            with self._writer_guard:
                self._active_writers -= 1


@pytest.mark.asyncio
async def test_single_connection_async_rpc_read_write_concurrency() -> None:
    """One AsyncRpcEnv connection runs take_action_chunk + get_obs/health/capabilities/get_doc/get_robot_description in parallel."""
    backend = _ConcurrencyTrackedEnv(step_delay_s=0.15)
    server = RpcEnvServer(
        backend,
        ServerConfig(host="127.0.0.1", port=0, auth_token="harness-tok"),
    )
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="harness-tok") as env:
            await env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True, max_steps=10)
            await env.reset(seeds=[1])

            chunk_done_at: list[float] = []
            read_done_at: list[float] = []
            read_elapsed: list[float] = []

            async def _slow_write() -> dict[str, Any]:
                res = await env.take_action_chunk([[{"a": 1}, {"a": 1}, {"a": 1}]])
                chunk_done_at.append(time.perf_counter())
                return res

            async def _concurrent_reads() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, dict[str, Any]]:
                await asyncio.sleep(0.05)
                t0 = time.perf_counter()
                obs, health, caps, doc, robot = await asyncio.gather(
                    env.get_obs(),
                    env.health(),
                    env.capabilities(),
                    env.get_doc(),
                    env.get_robot_description(),
                )
                now = time.perf_counter()
                read_done_at.append(now)
                read_elapsed.append(now - t0)
                return obs, health, caps, doc, robot

            chunk_res, (obs, health, caps, doc, robot) = await asyncio.gather(
                _slow_write(), _concurrent_reads()
            )

            assert chunk_res["step_counts"] == [3]
            assert health["ok"] is True
            assert caps["supports_get_obs"] is True
            assert "## Task `align_blocks`" in doc
            assert robot[0]["name"] == "arx_x5"
            assert len(obs["observations"]) == 1
            # All 5 read tools MUST complete strictly before take_action_chunk finishes!
            assert read_done_at[0] < chunk_done_at[0]
            assert read_elapsed[0] < 0.25
            assert obs["step_counts"][0] < 3

            # Concurrent writes on the SAME connection serialize cleanly without overlap.
            w1, w2 = await asyncio.gather(
                env.take_action([{"a": 1}]),
                env.take_action([{"a": 1}]),
            )
            assert sorted([w1["step_counts"][0], w2["step_counts"][0]]) == [4, 5]
            assert backend.max_concurrent_writers == 1
    finally:
        await server.stop()
        backend.close()


def test_single_sync_rpc_and_exam_view_threaded_read_write_concurrency() -> None:
    """One SessionLink over one RpcEnv supports concurrent take_action_chunk + get_obs across threads."""
    backend = _ConcurrencyTrackedEnv(step_delay_s=0.15)
    server = RpcEnvServer(
        backend,
        ServerConfig(host="127.0.0.1", port=0, auth_token="eval-tok"),
    )
    ready_url: list[str] = []
    t_srv = threading.Thread(
        target=server.serve_forever_main_thread,
        kwargs={"install_signal_handlers": False, "on_ready": ready_url.append},
        daemon=True,
    )
    t_srv.start()
    deadline = time.monotonic() + 5.0
    while not ready_url and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ready_url

    try:
        with connect_rpc(ready_url[0], auth_token="eval-tok") as env:
            env.create_session(tasks="align_blocks", num_envs=1, max_steps=10)
            env.reset(seeds=[7])
            view = exam_view(env=env)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_write = pool.submit(view.take_action_chunk, [[{"a": 1}, {"a": 1}, {"a": 1}]])
                time.sleep(0.05)
                t0 = time.perf_counter()
                snap = pool.submit(view.get_obs).result(timeout=2.0)
                obs_elapsed = time.perf_counter() - t0
                chunk_res = fut_write.result(timeout=5.0)

            assert obs_elapsed < 0.25
            assert snap["step_counts"][0] < 3
            assert "rewards" not in snap
            assert "rewards" not in chunk_res
            assert chunk_res["step_counts"] == [3]
    finally:
        server.request_stop()
        t_srv.join(timeout=5.0)


def test_source_base_env_lock_free_reads_and_serialized_writes() -> None:
    """Bare BaseEnv (Source mode) supports lock-free get_obs during take_action_chunk & serializes writes."""
    with _ConcurrencyTrackedEnv(step_delay_s=0.15) as env:
        env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True, max_steps=10)
        env.reset(seeds=[9])

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            fut_chunk = pool.submit(env.take_action_chunk, [[{"a": 1}, {"a": 1}, {"a": 1}]])
            time.sleep(0.05)

            # Concurrent read tools must NOT block on _write_lock.
            t0 = time.perf_counter()
            snap = pool.submit(env.get_obs).result(timeout=2.0)
            health = pool.submit(env.health).result(timeout=2.0)
            read_elapsed = time.perf_counter() - t0

            # Concurrent write tool serializes safely behind take_action_chunk.
            fut_step = pool.submit(env.take_action, [{"a": 1}])

            chunk_res = fut_chunk.result(timeout=5.0)
            step_res = fut_step.result(timeout=5.0)

        assert read_elapsed < 0.20
        assert health["ok"] is True
        assert snap["step_counts"][0] < 3
        assert chunk_res["step_counts"] == [3]
        assert step_res["step_counts"] == [4]
        assert env.max_concurrent_writers == 1


@pytest.mark.asyncio
async def test_single_connection_async_rpc_lock_free_cancel_chunk() -> None:
    """cancel_chunk() bypasses _sim_lock and stops an in-flight take_action_chunk at the next step."""
    backend = _ConcurrencyTrackedEnv(step_delay_s=0.12)
    server = RpcEnvServer(
        backend,
        ServerConfig(host="127.0.0.1", port=0, auth_token="harness-tok"),
    )
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="harness-tok") as env:
            caps = await env.capabilities()
            assert caps["supports_cancel_chunk"] is True
            await env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True, max_steps=20)
            await env.reset(seeds=[1])

            cancel_elapsed: list[float] = []

            async def _cancel_soon() -> dict[str, Any]:
                await asyncio.sleep(0.08)
                t0 = time.perf_counter()
                res = await env.cancel_chunk()
                cancel_elapsed.append(time.perf_counter() - t0)
                return res

            t_start = time.perf_counter()
            chunk_res, cancel_res = await asyncio.gather(
                env.take_action_chunk([[{"a": 1}] * 8]),
                _cancel_soon(),
            )
            total_elapsed = time.perf_counter() - t_start

            assert cancel_res["ok"] is True
            assert cancel_elapsed[0] < 0.15
            assert chunk_res["cancelled"] is True
            assert 1 <= chunk_res["executed_steps"][0] < 8
            assert total_elapsed < 0.60

            # Episode stays live after cancel_chunk() so subsequent steps still work.
            next_res = await env.take_action([{"a": 1}])
            assert next_res["step_counts"][0] == chunk_res["executed_steps"][0] + 1
    finally:
        await server.stop()
        backend.close()


@pytest.mark.asyncio
async def test_async_rpc_cancel_chunk_can_target_one_slot() -> None:
    backend = FakeRobotEnv(step_delay_s=0.03)
    server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        async with connect_rpc_async(server.url) as env:
            await env.create_session(tasks="align_blocks", num_envs=2, max_steps=10)
            await env.reset()
            chunk = asyncio.create_task(env.take_action_chunk([[{}] * 4, [{}] * 4]))
            await asyncio.sleep(0.01)
            assert await env.cancel_chunk(env_ids=[0]) == {"ok": True}
            result = await asyncio.wait_for(chunk, 2.0)
            assert result["cancelled"] is True
            assert 0 <= result["executed_steps"][0] < 4
            assert result["executed_steps"][1] == 4
    finally:
        await server.stop()
        backend.close()


@pytest.mark.asyncio
async def test_single_connection_async_rpc_abort_interrupts_inflight_chunk() -> None:
    """abort() signals cancel lock-free first so it does not stall behind a long take_action_chunk."""
    backend = _ConcurrencyTrackedEnv(step_delay_s=0.12)
    server = RpcEnvServer(
        backend,
        ServerConfig(host="127.0.0.1", port=0, auth_token="harness-tok"),
    )
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="harness-tok") as env:
            await env.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True, max_steps=20)
            await env.reset(seeds=[2])

            async def _abort_soon() -> dict[str, Any]:
                await asyncio.sleep(0.08)
                return await env.abort(reason="operator_stop")

            t_start = time.perf_counter()
            chunk_res, abort_res = await asyncio.gather(
                env.take_action_chunk([[{"a": 1}] * 8]),
                _abort_soon(),
            )
            total_elapsed = time.perf_counter() - t_start

            assert abort_res["ok"] is True
            assert abort_res["reason"] == "operator_stop"
            assert chunk_res["cancelled"] is True
            assert 1 <= chunk_res["executed_steps"][0] < 8
            assert total_elapsed < 0.60
    finally:
        await server.stop()
        backend.close()


def test_exam_view_over_sync_rpc_cancel_chunk_mid_flight() -> None:
    """SessionLink (exam-safe) can cancel an in-flight take_action_chunk over sync RpcEnv."""
    backend = _ConcurrencyTrackedEnv(step_delay_s=0.12)
    server = RpcEnvServer(
        backend,
        ServerConfig(host="127.0.0.1", port=0, auth_token="eval-tok"),
    )
    ready_url: list[str] = []
    t_srv = threading.Thread(
        target=server.serve_forever_main_thread,
        kwargs={"install_signal_handlers": False, "on_ready": ready_url.append},
        daemon=True,
    )
    t_srv.start()
    deadline = time.monotonic() + 5.0
    while not ready_url and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ready_url

    try:
        with (
            connect_rpc(ready_url[0], auth_token="eval-tok") as examiner,
        ):
            examiner.create_session(tasks="align_blocks", num_envs=1, max_steps=20)
            examiner.reset(seeds=[5])
            view = exam_view(auth=issue_token(examiner))

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_chunk = pool.submit(view.take_action_chunk, [[{"a": 1}] * 8])
                time.sleep(0.08)
                cancel_res = pool.submit(view.cancel_chunk).result(timeout=2.0)
                chunk_res = fut_chunk.result(timeout=5.0)

            assert cancel_res["ok"] is True
            assert chunk_res["cancelled"] is True
            assert 1 <= chunk_res["executed_steps"][0] < 8
            assert "rewards" not in chunk_res
            view.close()
    finally:
        server.request_stop()
        t_srv.join(timeout=5.0)


def test_parent_watcher_triggers_callback_on_stdin_eof() -> None:
    """_start_parent_watcher invokes on_eof promptly once the watched pipe closes."""
    r_fd, w_fd = os.pipe()
    triggered = threading.Event()
    reader = os.fdopen(r_fd, "rb", buffering=0)
    try:
        thread = _start_parent_watcher(triggered.set, stream=reader)
        assert triggered.wait(timeout=0.05) is False
        os.close(w_fd)
        assert triggered.wait(timeout=2.0) is True
        thread.join(timeout=2.0)
    finally:
        reader.close()
