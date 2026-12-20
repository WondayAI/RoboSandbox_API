"""Tests for Peer Provider 2 (Remote RPC Service) including security & wire compatibility."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import websockets

from robosandbox_api import (
    CreateSessionResult,
    ErrorCode,
    GetObsResult,
    ResetResult,
    SandboxError,
    SensorConfig,
    ServerRestartedError,
    connect_rpc,
    connect_rpc_async,
    joint_spec,
)
from robosandbox_api.base_env.rpc import (
    MainThreadDispatcher,
    MessageType,
    RpcEnvServer,
    RpcFrame,
    ServerConfig,
    decode_frame,
    encode_frame,
    resolve_server_auth_token,
)
from robosandbox_api.access import exam_view, exam_view_async, issue_token_async
from tests.fake_env import FakeRobotEnv


def _http_get(url: str) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=3.0) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8")
        return err.code, json.loads(body) if body else {}


@pytest.mark.asyncio
async def test_rpc_async_full_lifecycle_and_jpeg_decoding() -> None:
    backend = FakeRobotEnv()
    server = RpcEnvServer(
        backend,
        ServerConfig(host="127.0.0.1", port=0, auth_token="secret-train-token"),
    )
    await server.start()
    try:
        # HTTP probes work on the same port.
        status, health = await asyncio.to_thread(_http_get, f"{server.http_base_url}/healthz")
        assert status == 200 and health["ok"] is True
        r_status, ready = await asyncio.to_thread(_http_get, f"{server.http_base_url}/readyz")
        assert r_status == 200 and ready["ready"] is True

        async with connect_rpc_async(server.url, auth_token="secret-train-token") as env:
            caps = await env.capabilities()
            assert caps["supports_get_obs"] is True
            sess = await env.create_session(
                tasks={"align_blocks": 1, "cover_blocks": 1},
                terminate_on_success=True,
                image_encoding="jpeg",
                sensors=SensorConfig(depth=True),
                max_steps=3,
            )
            assert set(sess) == CreateSessionResult.__required_keys__
            assert sess["sensors"] == SensorConfig(depth=True)
            assert sess["num_envs"] == len(sess["task_specs"]) == 2
            assert sess["max_steps_per_env"] == [3, 3]

            rst = await env.reset(seeds=[1, 2])
            assert set(rst) == ResetResult.__required_keys__
            assert rst["seeds"] == [1, 2] and rst["max_steps_per_env"] == [3, 3]
            # JPEG frames automatically decoded back to RGB uint8 ndarray.
            snapshot = await env.get_obs()
            assert set(snapshot) == GetObsResult.__required_keys__
            img0 = snapshot["observations"][0]["vision"]["cam_head"]["color"]
            assert isinstance(img0, np.ndarray) and img0.shape == (16, 16, 3)
            assert img0[:, :4, 0].mean() > 170  # Red channel intact (no BGR swap)

            step_res = await env.take_action([{"a": 1}, {"a": 1}])
            assert step_res == {"step_counts": [1, 1], "dones": [False, False], "executed": [True, True]}
            snapshot = await env.get_obs()
            assert snapshot["observations"][0]["time"]["sim_step"] == 1

            fin = await env.finish()
            assert fin["summary"]["num_envs"] == 2
            await env.close_session()
    finally:
        await server.stop()
        backend.close()


@pytest.mark.asyncio
async def test_rpc_lock_free_get_obs_during_slow_take_action_chunk() -> None:
    backend = FakeRobotEnv(step_delay_s=0.12)
    server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        async with (
            connect_rpc_async(server.url) as trainer,
            connect_rpc_async(server.url) as observer,
        ):
            sess = await trainer.create_session(tasks="align_blocks", num_envs=1, terminate_on_success=True)
            await trainer.reset(seeds=[1])

            chunk_task = asyncio.create_task(
                trainer.take_action_chunk([[{"a": 1}, {"a": 1}, {"a": 1}]])
            )
            await asyncio.sleep(0.05)
            t0 = time.perf_counter()
            snap = await observer.get_obs(session_id=sess["session_id"], batch_id=trainer.batch_id)
            obs_elapsed = time.perf_counter() - t0

            assert len(snap["observations"]) == 1
            # get_obs() ran without waiting for all 3 steps (~0.36s) to finish.
            assert obs_elapsed < 0.25
            chunk_res = await chunk_task
            assert chunk_res["step_counts"] == [3]
    finally:
        await server.stop()
        backend.close()


@pytest.mark.asyncio
async def test_rpc_sanitizes_internal_exceptions_and_detects_restart() -> None:
    backend = FakeRobotEnv()

    def _exploding_caps() -> dict[str, Any]:
        raise RuntimeError(f"leaked secret={backend._secret_scoring_key}")

    backend.capabilities = _exploding_caps  # type: ignore[method-assign]
    server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0))
    await server.start()
    port = int(server.url.rsplit(":", 1)[1])

    client = connect_rpc_async(server.url, max_connect_attempts=5, connect_retry_delay_s=0.05)
    try:
        await client.connect()
        with pytest.raises(SandboxError) as err:
            await client.capabilities()
        assert err.value.code is ErrorCode.INTERNAL
        assert "SUPER_SECRET_SCORING_KEY" not in err.value.message

        # Restart server on the same port -> client must raise ServerRestartedError.
        await server.stop()
        server2 = RpcEnvServer(FakeRobotEnv(), ServerConfig(host="127.0.0.1", port=port))
        await server2.start()
        try:
            with pytest.raises(ServerRestartedError):
                await client.health()
        finally:
            await server2.stop()
    finally:
        await client.close()
        backend.close()


def test_sync_rpc_and_main_thread_dispatcher() -> None:
    backend = FakeRobotEnv()
    dispatcher = MainThreadDispatcher()
    server = RpcEnvServer(
        backend,
        ServerConfig(host="127.0.0.1", port=0, auth_token="sync-tok"),
        dispatcher=dispatcher,
    )
    ready_url: list[str] = []
    owner_tid: list[int] = []

    def _run_owner() -> None:
        owner_tid.append(threading.get_ident())
        server.serve_forever_main_thread(
            install_signal_handlers=False,
            on_ready=lambda u: ready_url.append(u),
        )

    t = threading.Thread(target=_run_owner, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while not ready_url and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ready_url, "server did not start"

    try:
        with connect_rpc(ready_url[0], auth_token="sync-tok") as env:
            env.create_session(tasks="align_blocks", num_envs=1, max_steps=2)
            env.reset(seeds=[42])
            view = exam_view(env=env)
            res = view.take_action([{"a": 1}])
            assert "rewards" not in res
            assert backend.step_thread_ids == [owner_tid[0]]
            fin = env.finish()
            assert fin["step_counts"] == [1]
    finally:
        server.request_stop()
        t.join(timeout=5.0)


def test_wire_frame_matches_wondersim_schema() -> None:
    frame = RpcFrame(
        message_type=MessageType.TAKE_ACTION.value,
        request_id="req-123",
        session_id="sess-1",
        batch_id="batch-1",
        payload={"actions": [np.zeros(6, dtype=np.float32)]},
    )
    wire = frame.to_wire_dict()
    assert set(wire.keys()) == {
        "message_type",
        "message_id",
        "step",
        "sent_at",
        "payload",
        "session_id",
        "batch_id",
    }
    restored = decode_frame(encode_frame(frame))
    assert restored.message_type == "take_action"
    assert restored.request_id == "req-123"
    assert np.allclose(restored.payload["actions"][0], np.zeros(6, dtype=np.float32))


@pytest.mark.asyncio
async def test_rpc_request_id_dedup_replay_and_reuse_rejection() -> None:
    import websockets

    backend = FakeRobotEnv()
    server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        async with websockets.connect(server.url) as ws:
            async def _send(frame: RpcFrame) -> RpcFrame:
                await ws.send(encode_frame(frame))
                return decode_frame(await ws.recv())

            await _send(RpcFrame(MessageType.HELLO.value, "h1"))
            c = await _send(
                RpcFrame(
                    MessageType.CREATE_SESSION.value,
                    "c1",
                    payload={"tasks": "align_blocks", "num_envs": 1},
                )
            )
            assert set(c.payload) == CreateSessionResult.__required_keys__
            assert c.payload["sensors"] == {"depth": False, "calibration": False}
            sid = c.payload["session_id"]
            r = await _send(
                RpcFrame(MessageType.RESET.value, "r1", session_id=sid, payload={"seeds": [1]})
            )
            assert set(r.payload) == ResetResult.__required_keys__
            assert r.session_id == sid and r.batch_id
            bid = r.batch_id
            observed = await _send(
                RpcFrame(MessageType.GET_OBS.value, "o1", session_id=sid, batch_id=bid)
            )
            assert observed.session_id == sid and observed.batch_id == bid
            assert set(observed.payload) == GetObsResult.__required_keys__

            step_frame = RpcFrame(
                MessageType.TAKE_ACTION.value,
                "step-dup-1",
                session_id=sid,
                batch_id=bid,
                payload={"actions": [{"a": 1}]},
            )
            res1 = await _send(step_frame)
            res2 = await _send(step_frame)
            # Duplicate request_id must replay cached response without stepping twice.
            assert res1.payload == res2.payload == {"step_counts": [1], "dones": [False], "executed": [True]}
            assert res1.session_id == sid and res1.batch_id == bid
            assert backend.step_call_count == 1

            # Reusing same request_id with a different RPC method must error cleanly.
            bad_reuse = await _send(
                RpcFrame(MessageType.HEALTH.value, "step-dup-1")
            )
            assert bad_reuse.message_type == MessageType.ERROR.value
            assert bad_reuse.payload["code"] == ErrorCode.INVALID_FRAME.value

            chunk = await _send(
                RpcFrame(
                    MessageType.TAKE_ACTION_CHUNK.value, "chunk-1", session_id=sid, batch_id=bid,
                    payload={"action_chunks": [[{}]]},
                )
            )
            assert chunk.session_id == sid and chunk.batch_id == bid
            assert chunk.payload == {
                "step_counts": [2], "dones": [False], "executed_steps": [1], "cancelled": False,
            }
    finally:
        await server.stop()
        backend.close()


@pytest.mark.asyncio
async def test_rpc_server_accepts_low_level_sim_env_handler() -> None:
    class LowLevelHandler:
        def get_health(self) -> dict[str, Any]:
            return {"ok": True, "ready": True, "status": "ready"}
        def get_capabilities(self) -> dict[str, Any]:
            return {"task_ids": ["demo"], "max_slots": 1}
        def _task_spec(
            self,
            task_name: str,
            env_cfg_type: str | None = None,
        ) -> dict[str, Any]:
            return {
                "task_name": task_name,
                "metadata": {
                    "robot_spec": {"name": "demo_arm", "parts": {"arm": {"kind": "arm", "joint_names": ["j1"]}}},
                    "action_spec": {"arm": {"joint_state": joint_spec(["j1"], mode="absolute")}},
                },
            }
        def create_session(self, params: dict[str, Any]) -> dict[str, Any]:
            # One task spec is returned for the single slot.
            return {
                "session_id": "ll-1",
                "max_steps_per_env": [1],
                "terminate_on_success": False,
                "num_envs": 1,
                "task_specs": [self._task_spec("demo")],
                "action_spec": {"arm": {"joint_state": joint_spec(["stale"], mode="absolute")}},
            }
        def close_session(self, session_id: str) -> dict[str, Any]:
            return {"ok": True, "session_id": session_id}
        def reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
            return {
                "batch_id": "b-1",
                "observations": [
                    {
                        "time": {"sim_step": 0},
                        "vision": {
                            "cam_head": {
                                "color": np.zeros((4, 4, 3), dtype=np.uint8),
                                "depth": np.ones((4, 4), dtype=np.float32),
                                "intrinsics": np.eye(3, dtype=np.float32),
                            }
                        },
                    }
                ],
            }
        def take_action(self, session_id: str, actions: Any, *, batch_id: str | None = None) -> dict[str, Any]:
            return {
                "observations": [
                    {
                        "time": {"sim_step": 1},
                        "vision": {
                            "cam_head": {
                                "color": np.zeros((4, 4, 3), dtype=np.uint8),
                                "depth": np.ones((4, 4), dtype=np.float32),
                                "extrinsics": np.eye(4, dtype=np.float32),
                            }
                        },
                    }
                ],
                "rewards": [1.0],
                "dones": [True],
                "step_counts": [1],
            }
        def take_action_chunk(self, session_id: str, action_chunks: Any, *, batch_id: str | None = None) -> dict[str, Any]:
            return {**self.take_action(session_id, action_chunks, batch_id=batch_id), "executed_steps": [1]}
        def score(self, session_id: str, *, batch_id: str | None = None, final_check: bool = False) -> dict[str, Any]:
            return {"scores": [1.0]}
        def finish(self, session_id: str, *, batch_id: str | None = None) -> dict[str, Any]:
            return {"scores": [1.0]}
        def abort(self, session_id: str, *, batch_id: str | None = None, reason: str = "") -> dict[str, Any]:
            return {"ok": True}
        def shutdown(self) -> None:
            return None

    server = RpcEnvServer(LowLevelHandler(), ServerConfig(port=0, auth_token="control"))
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="control") as env:
            # Without get_doc() or get_robot_description(), the server derives both from the active session.
            assert "Tasks: `demo`." in await env.get_doc()
            with pytest.raises(SandboxError) as err:
                await env.get_robot_description()
            assert err.value.code is ErrorCode.SESSION_NOT_FOUND

            sess = await env.create_session(tasks="demo")
            robot = await env.get_robot_description()
            assert robot["name"] == "demo_arm"
            assert robot["control_mapping"] == [
                {
                    "path": "arm/joint_state", "part": "arm", "field": "joint_state",
                    "in_state": False, "in_action": True, "names": ["j1"], "joints": ["j1"],
                    "unit": "rad", "mode": "absolute",
                }
            ]
            with pytest.raises(SandboxError) as bad_slot:
                await env.get_robot_description(slot=1)
            assert bad_slot.value.code is ErrorCode.INVALID_FRAME
            assert "| `action/arm/joint_state` | [1] | rad |" in await env.get_doc()
            assert env.action_spec == {"arm": {"joint_state": joint_spec(["j1"], mode="absolute")}}
            assert set(sess) == CreateSessionResult.__required_keys__
            assert sess["sensors"] == SensorConfig()
            assert sess["task_specs"][0]["metadata"]["action_spec"] == env.action_spec
            assert sess["task_specs"] == list(env.task_specs) and len(env.task_specs) == 1
            rst = await env.reset()
            assert set(rst) == ResetResult.__required_keys__
            assert rst["max_steps_per_env"] == [1] and rst["seeds"] == []
            snapshot = await env.get_obs()
            assert set(snapshot) == GetObsResult.__required_keys__
            cam0 = snapshot["observations"][0]["vision"]["cam_head"]
            assert cam0["depth"] is not None and "intrinsics" in cam0

            res = await env.take_action([{"a": 0}])
            assert res == {"step_counts": [1], "dones": [True], "executed": [True]}
            cam1 = (await env.get_obs())["observations"][0]["vision"]["cam_head"]
            assert cam1["depth"] is not None and "extrinsics" in cam1
            await env.reset()
            assert await env.take_action_chunk([[{}]]) == {
                "step_counts": [1], "dones": [True], "executed_steps": [1], "cancelled": False,
            }
            assert (await env.get_obs())["observations"][0]["time"]["sim_step"] == 1
            await env.reset()
            async with await exam_view_async(auth=await issue_token_async(env)) as exam:
                assert exam.action_spec == env.action_spec and len(exam.task_specs) == 1
                assert exam.task_names == ("demo",)
                assert set((await exam.get_obs())["observations"][0]["vision"]["cam_head"]) == {"color"}
                public = await exam.get_obs()
                assert set(public["observations"][0]["vision"]["cam_head"]) == {"color"}
                assert "seeds" not in public
                assert "rewards" not in await exam.take_action([{}])
            # Even a handler without get_obs() can share its latest committed step.
            async with await exam_view_async(env=env) as local:
                assert local.step_counts == [1] and local.is_done
                assert set((await local.get_obs())["observations"][0]["vision"]["cam_head"]) == {"color"}
            assert (await env.finish())["scores"] == [1.0]
    finally:
        await server.stop()


async def test_rpc_server_reports_wondersim_specs_and_frames_in_the_format() -> None:
    def declared(size: int, unit: str, **extra: Any) -> dict[str, Any]:
        return {"shape": [size], "dtype": "float64", "unit": unit, "mode": "absolute", **extra}

    # WonderSim declares every action field once and lists the fields of each action_type in
    # a schema. It has its own unit and source names and describes extrinsics in each frame.
    parts = {
        "arm": {
            "joint_state": declared(1, "rad", frame="base", names=["j1"]),
            "ee_pose": declared(7, "m+wxyz", frame="base", reference_link="arm_base"),
        },
        "ee": {"joint_state": declared(1, "normalized_0_1")},
    }
    schemas = {
        "joint": {"keys": {"arm/joint_state": 1, "ee/joint_state": 1}},
        "ee": {"keys": {"arm/ee_pose": 7, "ee/joint_state": 1}},
        "legs": {"keys": {"leg/joint_state": 6}},
        "broken": {"keys": {"arm/joint_state": "one"}},
        "gap": {"keys": {"arm/joint_state": 1, "ee/joint_state": 1}},
    }
    created: list[str] = []
    closed: list[str] = []

    class WonderSimLike:
        _session = None

        def get_health(self) -> dict[str, Any]:
            return {"ok": True, "ready": True, "status": "ready"}

        def get_capabilities(self) -> dict[str, Any]:
            return {"task_ids": ["demo"], "max_slots": 1}

        def _task_spec(
            self, task_name: str, env_cfg_type: str | None = None
        ) -> dict[str, Any]:
            ee_pose = declared(7, "m+wxyz", frame="base", source="simulation")
            return {
                "task_name": task_name,
                "metadata": {
                    "robot_spec": {"name": "demo", "base_link": "base_link"},
                    "state_spec": {"arm": {"ee_pose": ee_pose}},
                    "action_spec": parts,
                },
                "action_schema": schemas[env_cfg_type or "ee"],
            }

        def create_session(self, params: dict[str, Any]) -> dict[str, Any]:
            cfg = params.get("env_cfg_type")
            spec = self._task_spec("demo", env_cfg_type=cfg)
            spec["metadata"]["action_spec"] = {"control_mode": "joint", "parts": parts}
            created.append(f"ws-{len(created)}")
            slots = [None, spec] if cfg == "gap" else [spec]
            return {
                "session_id": created[-1], "num_envs": len(slots), "terminate_on_success": False,
                "max_steps_per_env": [1] * len(slots),
                "task_specs": slots, "action_schema": spec["action_schema"],
            }

        def close_session(self, session_id: str) -> dict[str, Any]:
            closed.append(session_id)
            return {"ok": True, "session_id": session_id}

        def reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
            camera = {"color": np.zeros((4, 4, 3), np.uint8), "extrinsics": np.eye(4)}
            opengl = {"frame": "base", "convention": "opengl"}
            frame = {
                "state": {"arm": {"ee_pose": np.array([0.3, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0])}},
                "vision": {"cam_head": camera},
                "metadata": {
                    "robot_spec": {"base_link": "base_link"},
                    "state_spec": {"vision": {"cam_head": {"extrinsics": opengl}}},
                    "action_spec": {"control_mode": "joint", "parts": parts},
                },
            }
            return {"batch_id": "b-1", "observations": [frame]}

        def get_obs(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
            return {**self.reset(session_id, {}), "step_counts": [0], "dones": [False], "latency_ms": 1.0}

        def take_action(self, session_id: str, actions: Any, **kwargs: Any) -> dict[str, Any]:
            return {**self.reset(session_id, {}), "dones": [False], "step_counts": [1]}

        def take_action_chunk(self, session_id: str, action_chunks: Any, **kwargs: Any) -> dict[str, Any]:
            return {**self.take_action(session_id, action_chunks), "executed_steps": [1]}

        def score(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
            return {"scores": [0.0]}

        def finish(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
            return {"scores": [0.0]}

        def abort(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def shutdown(self) -> None:
            return None

    pose_names = ["x", "y", "z", "qw", "qx", "qy", "qz"]
    ee_spec = {
        "arm": {"ee_pose": {**parts["arm"]["ee_pose"], "unit": "m", "names": pose_names}},
        "ee": {"joint_state": {**parts["ee"]["joint_state"], "unit": "normalized"}},
    }
    server = RpcEnvServer(WonderSimLike(), ServerConfig(port=0, auth_token="control"))
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="control") as env:
            sess = await env.create_session(tasks="demo", env_cfg_type="ee")
            assert set(sess) == CreateSessionResult.__required_keys__
            assert sess["task_specs"][0]["metadata"]["action_spec"] == env.action_spec == ee_spec
            assert sess["task_specs"][0]["metadata"]["state_spec"]["arm"]["ee_pose"]["source"] == "measured"
            assert sess["task_specs"][0]["action_schema"] == schemas["ee"]
            assert sess["max_steps_per_env"] == [1]
            assert sess["task_specs"] == list(env.task_specs)
            doc = await env.get_doc()
            assert "| `action/arm/ee_pose` | [7] | m | base (arm_base) | absolute |" in doc
            # The legacy OpenGL camera pose arrives with OpenCV axes.
            await env.reset()
            snapshot = await env.get_obs()
            assert set(snapshot) == GetObsResult.__required_keys__
            obs = snapshot["observations"][0]
            extrinsics = obs["vision"]["cam_head"]["extrinsics"]
            np.testing.assert_allclose(extrinsics, np.diag([1.0, -1.0, -1.0, 1.0]))
            # The frame's copy of every control mode's fields gives way to the task's.
            assert set(obs["metadata"]) == {"robot_spec", "state_spec"}
            async with await exam_view_async(auth=await issue_token_async(env)) as exam:
                assert exam.action_spec == ee_spec
                assert set((await exam.get_obs())["observations"][0]["state"]["arm"]) == {"ee_pose"}

            # A schema path outside the format, a schema that cannot be read, or a slot
            # list with a gap closes the new session.
            for cfg in ("legs", "broken", "gap"):
                with pytest.raises(SandboxError) as err:
                    await env.create_session(tasks="demo", env_cfg_type=cfg, force=True)
                assert err.value.code is ErrorCode.INTERNAL
            assert created == ["ws-0", "ws-1", "ws-2", "ws-3"]
            assert closed == ["ws-1", "ws-2", "ws-3"]
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_rpc_action_spec_descriptions_and_session_reuse_state_machine() -> None:
    backend = FakeRobotEnv()
    server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0, auth_token="tok"))
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="tok") as env:
            assert not hasattr(env, "describe_task")
            # Before a session, get_doc() lists available tasks and get_robot_description() requires a session.
            assert "Tasks: `align_blocks`, `cover_blocks`." in await env.get_doc()
            with pytest.raises(SandboxError) as err:
                await env.get_robot_description()
            assert err.value.code is ErrorCode.SESSION_NOT_FOUND

            sess = await env.create_session(
                tasks="align_blocks", num_envs=1, terminate_on_success=True, max_steps=3
            )
            spec = sess["task_specs"][0]
            action_spec = spec["metadata"]["action_spec"]
            assert "action_type" not in spec
            assert action_spec["left_arm"]["ee_pose"]["shape"] == [7]
            assert action_spec["left_arm"]["joint_state"]["shape"] == [6]
            assert env.action_spec == action_spec

            robot = await env.get_robot_description()
            assert robot["name"] == "arx_x5"
            assert robot["control_mapping"][0]["path"] == "left_arm/joint_state"
            mapping = {row["path"]: row for row in robot["control_mapping"]}
            assert mapping["left_arm/joint_state"]["joints"] == [f"joint{i}" for i in range(1, 7)]
            assert mapping["left_arm/joint_state"]["in_state"] and mapping["left_arm/joint_state"]["in_action"]
            with pytest.raises(SandboxError) as bad_slot:
                await env.get_robot_description(slot=1)
            assert bad_slot.value.code is ErrorCode.INVALID_FRAME

            doc = await env.get_doc()
            assert "## Task `align_blocks`" in doc
            assert "| `action/left_arm/ee_pose` | [7] | m | base | absolute |" in doc
            assert "the action has 12 values" in doc

            pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            action = {"left_arm": {"ee_pose": pose}, "right_arm": {"ee_pose": pose}}
            rst1 = await env.reset(seeds=[1])
            bid1 = env.batch_id
            step = await env.take_action([action], env_ids=[0])
            assert step["executed"] == [True]
            sc = await env.score(final_check=False)
            assert set(sc) == {"scores", "goal_success", "dones", "step_counts", "reward_breakdown"}
            assert sc["scores"] == [0.0]
            # FakeRobotEnv reports fractional progress separately from binary success.
            assert sc["step_counts"] == [1]
            assert sc["reward_breakdown"][0]["progress"] == pytest.approx(1 / 3)

            fin1 = await env.finish()
            assert set(fin1) == {
                "scores", "goal_success", "dones", "step_counts", "reward_breakdown", "summary",
            }
            assert env.batch_id is None

            # Stepping after finish() without reset() must fail with STALE_EPISODE.
            with pytest.raises(SandboxError) as stale:
                await env.take_action([action])
            assert stale.value.code is ErrorCode.STALE_EPISODE

            # Reusing the same session with a new reset() starts a fresh batch cleanly.
            rst2 = await env.reset(seeds=[2])
            bid2 = env.batch_id
            assert bid2 != bid1 and rst2["episode_id"] != rst1["episode_id"]
            await env.take_action([action])
            fin2 = await env.finish()
            assert set(fin2) == set(fin1)
    finally:
        await server.stop()
        backend.close()


_PUBLIC_HEALTH_KEYS = {"ok", "ready", "status", "protocol_version"}


@pytest.mark.asyncio
async def test_unauthenticated_and_exam_callers_see_only_liveness() -> None:
    server = RpcEnvServer(
        FakeRobotEnv(),
        ServerConfig(host="127.0.0.1", port=0, auth_token="ctrl"),
    )
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="ctrl") as ctrl:
            sess = await ctrl.create_session(tasks="align_blocks", num_envs=1)
            full = await ctrl.health()
            assert full["active_session_id"] == sess["session_id"]
            assert full["server_instance_id"] == server.instance_id

            for path in ("/healthz", "/readyz"):
                status, probe = await asyncio.to_thread(_http_get, f"{server.http_base_url}{path}")
                assert status == 200 and set(probe) == _PUBLIC_HEALTH_KEYS
            _, root = await asyncio.to_thread(_http_get, f"{server.http_base_url}/")
            assert set(root["health"]) == _PUBLIC_HEALTH_KEYS

            async with websockets.connect(server.url) as ws:
                await ws.send(encode_frame(RpcFrame(message_type="health", request_id="h-1")))
                reply = decode_frame(await ws.recv())
                assert set(reply.payload) == _PUBLIC_HEALTH_KEYS

            await ctrl.reset()
            auth = await issue_token_async(ctrl)
            async with websockets.connect(server.url) as ws:
                await ws.send(encode_frame(RpcFrame("hello", "link", payload={"session_token": auth.token})))
                assert "linked" in decode_frame(await ws.recv()).payload
                await ws.send(encode_frame(RpcFrame("health", "h-2")))
                assert set(decode_frame(await ws.recv()).payload) == _PUBLIC_HEALTH_KEYS
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_per_frame_auth_token_is_not_forwarded_to_backend() -> None:
    captured: dict[str, Any] = {}

    class _CapturingEnv(FakeRobotEnv):
        def _on_create_session(self, params: dict[str, Any]) -> dict[str, Any]:
            captured.update(params)
            return super()._on_create_session(params)

    server = RpcEnvServer(_CapturingEnv(), ServerConfig(host="127.0.0.1", port=0, auth_token="ctrl"))
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="ctrl") as ctrl:
            await ctrl.create_session(
                tasks="align_blocks", num_envs=1, extra={"auth_token": "ctrl", "note": "x"}
            )
        assert captured["note"] == "x"
        assert "auth_token" not in captured
    finally:
        await server.stop()


def test_resolve_server_auth_token_fails_closed(tmp_path: Path) -> None:
    assert resolve_server_auth_token(host="127.0.0.1") is None
    assert resolve_server_auth_token(host="0.0.0.0", require_auth=False) is None
    for kwargs in ({"host": "0.0.0.0"}, {"host": "127.0.0.1", "require_auth": True}):
        with pytest.raises(ValueError, match="requires an auth token"):
            resolve_server_auth_token(**kwargs)

    token_file = tmp_path / "token"
    token_file.write_text("from-file\n", encoding="utf-8")
    assert resolve_server_auth_token(host="0.0.0.0", auth_token_file=token_file) == "from-file"
    assert resolve_server_auth_token(host="0.0.0.0", auth_token="explicit") == "explicit"
    empty = tmp_path / "empty"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        resolve_server_auth_token(host="0.0.0.0", auth_token_file=empty)


@pytest.mark.parametrize("adapter", ["robotwin", "robodojo"])
def test_serve_scripts_refuse_to_start_without_required_token(adapter: str) -> None:
    script = Path(__file__).resolve().parents[2] / "adapters" / adapter / "serve.py"
    env = {
        k: v for k, v in os.environ.items()
        if k not in {"ROBOSANDBOX_AUTH_TOKEN", "ROBOSANDBOX_AUTH_TOKEN_FILE"}
    }
    cases = [
        (["--host", "0.0.0.0"], {}),
        (["--host", "127.0.0.1"], {"ROBOSANDBOX_REQUIRE_AUTH": "1"}),
    ]
    for argv, extra_env in cases:
        proc = subprocess.run(
            [sys.executable, str(script), *argv, "--port", "0"],
            env={**env, **extra_env},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 2, proc.stderr
        assert "requires an auth token" in proc.stderr


def test_robodojo_serve_keeps_its_options_out_of_isaac_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    # Isaac Sim forwards leftover sys.argv entries to Kit, which logs its command line.
    import adapters.robodojo.serve as robodojo_serve

    seen: dict[str, Any] = {}
    monkeypatch.setattr(robodojo_serve, "RoboDojoEnv", lambda **kwargs: object())
    monkeypatch.setattr(
        robodojo_serve,
        "serve",
        lambda env, **kwargs: seen.update(argv=list(sys.argv), auth_token=kwargs["auth_token"]),
    )
    monkeypatch.setattr(sys, "argv", ["serve.py", "--auth-token", "ctrl-secret", "--port", "0"])
    robodojo_serve.main()
    assert seen == {"argv": ["serve.py"], "auth_token": "ctrl-secret"}
