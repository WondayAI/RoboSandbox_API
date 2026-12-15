"""End-to-end access tests for the same task through an Env and a session credential."""

from __future__ import annotations

import asyncio
import gc
import json
import sys
import weakref
from contextlib import asynccontextmanager
from dataclasses import asdict, replace

import numpy as np
import pytest
import websockets

from robosandbox_api import (
    PROTOCOL_VERSION,
    ErrorCode,
    RpcEnvServer,
    SandboxError,
    SensorConfig,
    ServerConfig,
    connect_rpc_async,
    open_source,
)
from robosandbox_api.access import (
    SessionAuth,
    exam_view,
    exam_view_async,
    issue_token,
    issue_token_async,
    link_session,
    link_session_async,
    revoke_token,
    revoke_token_async,
)
from robosandbox_api.base_env.rpc import RpcFrame, decode_frame, encode_frame
from tests.fake_env import FakeRobotEnv


class RichEnv(FakeRobotEnv):
    """Mock backend with extra private data at multiple levels."""

    def _build_obs(self, idx):
        obs = super()._build_obs(idx)
        obs["extra_info"] = {"object_pose": [1]}
        obs["state"]["object_pose"] = [2]
        obs["state"]["q"] = {"hidden": 3}
        obs["vision"]["cam_head"]["distortion"] = np.array([0.1])
        obs["metadata"] = {
            "secret": True,
            "camera_spec": {
                "cam_head": {
                    "intrinsic_matrix": np.eye(3),
                    "actor_segmentation": np.ones(1),
                }
            },
        }
        return obs

    def describe_task(self, *args, **kwargs):
        spec = super().describe_task(*args, **kwargs)
        spec["observation_schema"] = {
            "state": {
                "left_arm_joint_state": {
                    "shape": [6],
                    "dtype": "float32",
                    "unit": "rad",
                    "private": "secret",
                    "frame": {"score": 1},
                },
                "object_pose": {"shape": [7]},
                "q": {"shape": [3]},
            },
            "vision": {
                "cam_head": {
                    "color": {"shape": [16, 16, 3], "dtype": "uint8"},
                    "depth": {"shape": [16, 16]},
                    "intrinsics": {"shape": [3, 3]},
                    "extrinsics": {"shape": [4, 4]},
                    "distortion": {"shape": [1]},
                    "segmentation": {"shape": [16, 16]},
                },
                "private_camera": {"color": {"shape": [20, 20, 3]}},
            },
            "extra_info": {"goal": "secret"},
        }
        return {**spec, "private": 3, "metadata": {"score": 1}}

    def _on_step(self, *args, **kwargs):
        result = super()._on_step(*args, **kwargs)
        result["private"] = "hidden"
        result["infos"] = [
            {"final_observation": obs, "success": True, "score": 100}
            for obs in result["observations"]
        ]
        return result


@asynccontextmanager
async def serving(backend=None, *, secret="service"):
    backend = backend or RichEnv()
    server = RpcEnvServer(backend, ServerConfig(port=0, auth_token=secret))
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token=secret) as env:
            yield server, env
    finally:
        await server.stop()
        backend.close()


def assert_public(obs, *, depth=False, calibration=False):
    assert "extra_info" not in obs
    assert set(obs["state"]) == {"left_arm_joint_state"}
    assert "secret" not in obs["metadata"]
    spec = obs["metadata"]["camera_spec"]["cam_head"]
    assert "actor_segmentation" not in spec
    assert ("intrinsic_matrix" in spec) == calibration
    cam = obs["vision"]["cam_head"]
    assert ("depth" in cam) == depth
    assert ("intrinsics" in cam) == ("extrinsics" in cam) == ("distortion" in cam) == calibration
    assert {"actor_segmentation", "pointcloud", "segmentation", "approximate_depth"}.isdisjoint(cam)


def assert_step(result):
    assert {
        "rewards",
        "chunk_rewards",
        "reward_breakdown",
        "private",
        "terminated",
        "truncated",
        "terminal_reasons",
    }.isdisjoint(result)
    assert_public(result["observations"][0])
    assert set(result["infos"][0]) == {"final_observation"}
    assert_public(result["infos"][0]["final_observation"])


def test_full_and_exam_share_one_episode_without_changing_owner_data():
    with open_source(RichEnv) as owner:
        owner.create_session(tasks="align_blocks", sensors=SensorConfig(True, True))
        initial = owner.reset()
        assert "object_pose" in initial["observations"][0]["state"]
        with link_session(env=owner) as link:
            for name in (
                "create_session",
                "reset",
                "score",
                "finish",
                "abort",
                "close_session",
                "issue_token",
                "revoke_token",
                "_env",
                "auth_token",
            ):
                assert not hasattr(link, name)
            assert owner.step_call_count == 0
            assert not {"private", "metadata"}.intersection(link.task_specs[0])
            schema = link.task_specs[0]["observation_schema"]
            assert set(schema) == {"state", "vision"}
            assert schema["state"] == {
                "left_arm_joint_state": {"shape": [6], "dtype": "float32", "unit": "rad"}
            }
            schema["state"]["left_arm_joint_state"]["shape"][0] = 99
            assert link.task_specs[0]["observation_schema"]["state"]["left_arm_joint_state"]["shape"] == [6]
            assert "object_pose" in owner.task_specs[0]["observation_schema"]["state"]
            assert_public(link.get_obs()[0])
            assert_public(link.observe()["observations"][0])
            frame = link.get_obs()[0]["vision"]["cam_head"]["color"]
            frame[:] = 0
            assert np.any(link.get_obs()[0]["vision"]["cam_head"]["color"])
            assert_step(link.step([{}]))
            chunk = link.step_chunk([[{}, {}]], return_intermediate_obs=True)
            assert_step(chunk)
            for batch in chunk["intermediate_observations"]:
                assert_public(batch[0])
        assert owner.step_call_count == 3
        full = owner.step([{}])
        assert "rewards" in full and full["infos"][0]["success"]
        assert "object_pose" in full["observations"][0]["state"]
        assert owner.finish()["step_counts"] == [4]


async def test_mobile_proprioception_and_ground_truth_across_the_episode():
    readings = {
        "joint_pos": 12, "joint_vel": 12, "base_twist_b": 3,
        "base_lin_vel_b": 3, "base_ang_vel_b": 3,
        "wheel_pos": 2, "wheel_vel": 2, "odom_pose": 7, "odom_fused_pose": 7,
        "left_ee_aperture": 1, "right_ee_aperture": 1,
        "left_base_ee_pose": 7, "right_base_ee_pose": 7,
    }
    hidden = {
        "base_pose_env": 7, "wheel_slip_ratio": 2, "base_pose": 7,
        "left_ee_pose": 7, "right_ee_pose": 7, "object_pose": 7,
    }
    dims = readings | hidden

    class MobileEnv(RichEnv):
        def describe_task(self, *args, **kwargs):
            spec = super().describe_task(*args, **kwargs)
            state = {key: {"shape": [dim]} for key, dim in dims.items()}
            # A declaration cannot admit a simulator-only key.
            state["wheel_slip_ratio"]["privileged"] = False
            state["base_pose_env"]["privileged"] = False
            state["left_ee_pose"]["frame"] = "world"
            spec["observation_schema"]["state"] = state
            return spec

        def _build_obs(self, idx):
            obs = super()._build_obs(idx)
            obs["state"] = {k: np.arange(n, dtype=np.float32) for k, n in dims.items()}
            obs["metadata"].update({
                "frequency_hz": 25,
                "action_spec": {"joint_names": ["j0", "j1"], "goal": [1]},
                "robot_spec": {"joint_names": ["j0", "j1"], "base_pose_env": [2]},
            })
            obs["metadata"]["camera_spec"]["cam_head"]["extrinsic_matrix"] = np.eye(4)
            obs["vision"]["cam_head"]["extrinsic_base_matrix"] = np.eye(4)
            return obs

    def check(obs):
        assert set(obs["state"]) == set(readings)
        np.testing.assert_array_equal(obs["state"]["odom_fused_pose"], np.arange(7))
        assert obs["metadata"]["frequency_hz"] == 25
        for name in ("robot_spec", "action_spec"):
            assert obs["metadata"][name] == {"joint_names": ["j0", "j1"]}
        assert "extrinsic_matrix" not in obs["metadata"]["camera_spec"]["cam_head"]
        camera = obs["vision"]["cam_head"]
        assert "extrinsics" not in camera
        assert {"depth", "intrinsics", "extrinsic_base_matrix"} <= camera.keys()

    sensors = SensorConfig(depth=True, calibration=True)
    async with serving(MobileEnv()) as (_, env):
        await env.create_session(tasks="align_blocks", sensors=sensors, max_steps=8)
        full = await env.reset()
        assert set(full["observations"][0]["state"]) == set(dims)
        auth = await issue_token_async(env, sensors=sensors)
        for kwargs in ({"env": env, "sensors": sensors}, {"auth": auth}):
            async with await exam_view_async(**kwargs) as view:
                schema = view.task_specs[0]["observation_schema"]
                assert set(schema["state"]) == set(readings)
                assert "extrinsics" not in schema["vision"]["cam_head"]
                check(view.get_obs()[0])
                check((await view.observe())["observations"][0])
                check((await view.step([{}]))["observations"][0])
                chunk = await view.step_chunk([[{}, {}]], return_intermediate_obs=True)
                check(chunk["observations"][0])
                for batch in chunk["intermediate_observations"]:
                    check(batch[0])
                check(chunk["infos"][0]["final_observation"])
        owner = (await env.observe())["observations"][0]
        assert set(owner["state"]) == set(dims)
        assert "extrinsics" in owner["vision"]["cam_head"]
        assert set(env.task_specs[0]["observation_schema"]["state"]) == set(dims)


def test_slot_specific_sensor_sources_and_frames_follow_subset_order():
    class MixedEnv(FakeRobotEnv):
        def describe_task(self, task_name, *args, **kwargs):
            spec = super().describe_task(task_name, *args, **kwargs)
            mobile = task_name == "cover_blocks"
            spec["is_mobile"] = mobile
            spec["observation_schema"] = {"state": {
                "left_ee_pose": {"frame": "world"},
                "right_ee_pose": {"frame": "robot_base"},
                "base_pose": {"shape": [7], "privileged": not mobile},
                "joint_vel": {"shape": [2], "privileged": mobile},
            }}
            return spec

        def _build_obs(self, idx):
            obs = super()._build_obs(idx)
            obs["state"] = {
                "left_ee_hand_joints": np.arange(20), "right_ee_hand_joints": np.arange(20),
                "left_ee_pose": [0] * 7, "right_ee_pose": [0] * 7,
                "base_pose": [0] * 7, "joint_vel": [0, 0],
                "arm_joint_state": [0], "ee_joint_state": [0],
                "left_ee_aperture": {"secret": 1}, "unreviewed": [1],
            }
            return obs

    common = {
        "left_ee_hand_joints", "right_ee_hand_joints", "right_ee_pose",
        "arm_joint_state", "ee_joint_state",
    }
    fixed = common | {"left_ee_pose", "joint_vel"}
    mobile = common | {"base_pose"}
    with MixedEnv() as env:
        env.create_session(tasks=["align_blocks", "cover_blocks"])
        env.reset()
        with link_session(env=env) as view:
            assert [set(o["state"]) for o in view.get_obs()] == [fixed, mobile]
            subset = view.observe(env_ids=[1, 0])["observations"]
            assert [set(o["state"]) for o in subset] == [mobile, fixed]
            schema = view.task_specs[1]["observation_schema"]["state"]
            assert schema == {"base_pose": {"shape": [7]}, "right_ee_pose": {"frame": "robot_base"}}


def test_sparse_final_frame_cannot_restore_mobile_world_transforms():
    class SparseEnv(RichEnv):
        def _build_obs(self, idx):
            obs = super()._build_obs(idx)
            obs["state"]["left_ee_pose"] = [0] * 7
            if not self._step_counts[idx]:
                obs["state"]["base_twist_b"] = [0] * 3
            return obs

    sensors = SensorConfig(calibration=True)
    with SparseEnv() as env:
        env.create_session(tasks="align_blocks", max_steps=1, sensors=sensors)
        env.reset()
        with exam_view(env=env, sensors=sensors) as view:
            assert "base_twist_b" in view.get_obs()[0]["state"]
            step = view.step([{}])
            final = step["infos"][0]["final_observation"]
            assert "left_ee_pose" not in final["state"]
            assert "extrinsics" not in final["vision"]["cam_head"]
            assert "intrinsics" in final["vision"]["cam_head"]


def test_local_link_does_not_retain_environment():
    env = FakeRobotEnv()
    env.create_session(tasks="align_blocks")
    env.reset()
    ref = weakref.ref(env)
    view = exam_view(env=env)
    del env
    gc.collect()
    assert ref() is None
    with pytest.raises(SandboxError) as err:
        view.observe()
    assert err.value.code == ErrorCode.STALE_EPISODE
    view.close()


def test_only_an_initialized_fixed_length_episode_can_be_shared():
    env = FakeRobotEnv()
    with pytest.raises(ValueError):
        link_session()
    with pytest.raises(ValueError):
        link_session(env=env, auth=object())
    with pytest.raises(SandboxError):
        exam_view(env=env)
    env.create_session(tasks="align_blocks")
    with pytest.raises(SandboxError):
        link_session(env=env)
    env.reset()
    with pytest.raises(SandboxError):
        issue_token(env)
    with pytest.raises(SandboxError):
        link_session(env=env, sensors=SensorConfig(depth=True))
    env.create_session(tasks="align_blocks", terminate_on_success=True, force=True)
    env.reset()
    with pytest.raises(SandboxError):
        exam_view(env=env)
    assert "rewards" in env.step([{}])


async def test_backend_requiring_early_termination_cannot_issue_exam_access():
    class EarlyTermination(RichEnv):
        def _on_create_session(self, params):
            return {**super()._on_create_session(params), "terminate_on_success": True}

    async with serving(EarlyTermination()) as (_, env):
        config = await env.create_session(tasks="align_blocks")
        assert config["terminate_on_success"]
        await env.reset()
        with pytest.raises(SandboxError) as err:
            await issue_token_async(env)
        assert err.value.code == ErrorCode.UNSUPPORTED_OPERATION
        with pytest.raises(SandboxError):
            await link_session_async(env=env)


def test_unsupported_sensor_is_rejected_before_allocation():
    class RGBOnly(FakeRobotEnv):
        def capabilities(self):
            return {**super().capabilities(), "supports_depth": False}

    with RGBOnly() as env:
        with pytest.raises(SandboxError) as err:
            env.create_session(tasks="align_blocks", sensors=SensorConfig(depth=True))
        assert err.value.code == ErrorCode.UNSUPPORTED_OPERATION
        assert env.session_id is None


@pytest.mark.parametrize("change", ["partial", "reset", "finish", "abort", "replace", "close"])
def test_generation_guards_actions_reads_and_cancellation(change):
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", num_envs=2)
        batch = env.reset()["batch_id"]
        old = exam_view(env=env)
        old.step([{}, {}])
        if change == "partial":
            assert env.reset(env_ids=[0])["batch_id"] == batch
            assert env.observe()["step_counts"] == [0, 1]
        else:
            if change == "replace":
                env.create_session(tasks="align_blocks", num_envs=2, force=True)
            elif change == "close":
                env.close_session()
                env.create_session(tasks="align_blocks", num_envs=2)
            elif change != "reset":
                getattr(env, change)()
            env.reset()
        for op in (old.observe, old.cancel_chunk, lambda: old.step([{}, {}])):
            with pytest.raises(SandboxError) as err:
                op()
            assert err.value.code == ErrorCode.STALE_EPISODE
        assert not env.is_cancel_requested()
        assert env.step_call_count == 1
        with exam_view(env=env) as current:
            current.cancel_chunk()
            assert env.is_cancel_requested()


@pytest.mark.parametrize(
    "calibration,depth", [(False, False), (True, False), (False, True), (True, True)]
)
async def test_sensor_protocol_identical_for_env_and_auth(calibration, depth):
    sensors = SensorConfig(calibration=calibration, depth=depth)
    async with serving() as (_server, env):
        await env.create_session(
            tasks="align_blocks", sensors=SensorConfig(True, True), image_encoding="jpeg"
        )
        await env.reset()
        auth = await issue_token_async(env, sensors=sensors)
        expected = {"color"}
        if depth:
            expected.add("depth")
        if calibration:
            expected.update({"intrinsics", "extrinsics", "distortion"})
        for kwargs in ({"env": env, "sensors": sensors}, {"auth": auth}):
            async with await exam_view_async(**kwargs) as view:
                schema = view.task_specs[0]["observation_schema"]
                assert set(schema["vision"]) == {"cam_head"}
                assert set(schema["vision"]["cam_head"]) == expected
                assert set(schema["state"]) == {"left_arm_joint_state"}
                for obs in (view.get_obs()[0], (await view.observe())["observations"][0]):
                    assert_public(obs, calibration=calibration, depth=depth)
                    assert isinstance(obs["vision"]["cam_head"]["color"], np.ndarray)
                assert_public(
                    (await view.step([{}]))["observations"][0], calibration=calibration, depth=depth
                )
        assert (await env.finish())["step_counts"] == [2]


async def test_new_local_rpc_link_starts_from_last_step_on_another_connection():
    backend = RichEnv()
    async with serving(backend) as (_, env):
        await env.create_session(tasks="align_blocks")
        await env.reset()
        async with await exam_view_async(auth=await issue_token_async(env)) as remote:
            await remote.step([{}])
        async with await exam_view_async(env=env) as local:
            assert local.step_counts == [1]
            assert local.get_obs()[0]["step"] == 1
            assert_public(local.get_obs()[0])
        assert backend.step_call_count == 1


async def test_independent_grants_reconnect_revocation_and_expiry():
    async with serving() as (server, env):
        await env.create_session(tasks="align_blocks")
        await env.reset()
        one = await issue_token_async(env)
        two = await issue_token_async(env)
        assert one.token != two.token and one.token not in repr(one)
        assert "service" not in asdict(one).values()
        with pytest.raises(SandboxError):
            async with connect_rpc_async(server.url, auth_token=one.token):
                pytest.fail("session credential received full access")
        with pytest.raises(SandboxError):
            await link_session_async(auth=replace(one, token="service"))
        async with await link_session_async(auth=one) as view:
            await view.step([{}])
        async with await link_session_async(auth=one) as view:
            assert view.step_counts == [1]
            await revoke_token_async(env, one.grant_id)
            with pytest.raises(SandboxError):
                await view.observe()
        with pytest.raises(SandboxError):
            await link_session_async(auth=one)
        async with await link_session_async(auth=two) as viewer:
            assert_step(await viewer.step([{}]))
        short = await issue_token_async(env, ttl_s=0.01)
        await asyncio.sleep(0.03)
        with pytest.raises(SandboxError):
            await link_session_async(auth=short)


async def test_unprotected_service_cannot_issue():
    async with serving(secret=None) as (_, env):
        await env.create_session(tasks="align_blocks")
        await env.reset()
        with pytest.raises(SandboxError) as err:
            await issue_token_async(env)
        assert err.value.code == ErrorCode.UNAUTHORIZED


async def test_separate_candidate_process_receives_only_session_auth():
    backend = RichEnv()
    backend.create_session(tasks="align_blocks")
    backend.reset()
    async with serving(backend) as (_server, _):
        # The instance was initialized before it was hosted.
        auth = issue_token(backend)
        script = """
import json, sys
from robosandbox_api.access import exam_view, SessionAuth
with exam_view(auth=SessionAuth(**json.load(sys.stdin))) as candidate:
    assert candidate.step_counts == [0]
    assert not hasattr(candidate, 'finish')
    result = candidate.step([{}])
    assert 'rewards' not in result
    print(result['step_counts'])
"""
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(proc.communicate(json.dumps(asdict(auth)).encode()), 10)
        assert proc.returncode == 0, err.decode()
        assert out.strip() == b"[1]"
        assert backend.step_call_count == 1
        revoke_token(backend, auth.grant_id)
        assert backend.finish()["step_counts"] == [1]


async def test_direct_requests_are_bound_checked_before_replay_and_projected():
    backend = RichEnv()
    async with serving(backend) as (server, env):
        session = await env.create_session(tasks="align_blocks")
        reset = await env.reset()
        auth = await issue_token_async(env)
        async with websockets.connect(server.url) as ws:

            async def send(method, key, payload=None, **kwargs):
                await ws.send(encode_frame(RpcFrame(method, key, payload=payload or {}, **kwargs)))
                return decode_frame(await ws.recv())

            initial = await send("hello", "bind", {"session_token": auth.token})
            assert_public(initial.payload["linked"]["observations"][0])
            for method in (
                "create_session",
                "reset",
                "close_session",
                "score",
                "finish",
                "abort",
                "issue_token",
                "revoke_token",
                "session_snapshot",
                "describe_task",
                "capabilities",
            ):
                assert (await send(method, method)).payload["code"] == ErrorCode.UNAUTHORIZED.value
            for method in ("step", "observe", "cancel_chunk", "heartbeat"):
                denied = await send(
                    method,
                    "wrong-" + method,
                    {"session_id": "other"},
                    session_id=session["session_id"],
                )
                assert denied.payload["code"] == ErrorCode.UNAUTHORIZED.value
            denied = await send(
                "cancel_chunk", "wrong-batch", {"batch_id": "other"}, batch_id=reset["batch_id"]
            )
            assert denied.payload["code"] == ErrorCode.UNAUTHORIZED.value
            assert not backend.is_cancel_requested() and backend.step_call_count == 0
            bad = await send("observe", "negative", {"env_ids": [-1]})
            assert bad.payload["code"] == ErrorCode.UNAUTHORIZED.value
            action = {"actions": [{}]}
            for _ in range(2):
                assert_step((await send("step", "retry", action)).payload)
            assert backend.step_call_count == 1
            await revoke_token_async(env, auth.grant_id)
            denied = await send("step", "retry", action)
            assert denied.payload["code"] == ErrorCode.UNAUTHORIZED.value
            assert backend.step_call_count == 1


async def test_same_request_id_cannot_replay_another_grants_sensors():
    async with serving() as (server, env):
        sensors = SensorConfig(depth=True, calibration=True)
        await env.create_session(tasks="align_blocks", sensors=sensors)
        await env.reset()
        for allowed in (True, False):
            auth = await issue_token_async(env, sensors=sensors if allowed else None)
            async with websockets.connect(server.url) as ws:
                await ws.send(
                    encode_frame(RpcFrame("hello", "bind", payload={"session_token": auth.token}))
                )
                assert "linked" in decode_frame(await ws.recv()).payload
                await ws.send(encode_frame(RpcFrame("observe", "same-request-id")))
                reply = decode_frame(await ws.recv())
                assert_public(reply.payload["observations"][0], depth=allowed, calibration=allowed)


@pytest.mark.parametrize("version", ["1.1", PROTOCOL_VERSION])
async def test_session_client_rejects_unbound_handshake(version):
    async def control_only(ws):
        hello = decode_frame(await ws.recv())
        assert hello.payload["session_token"] == "candidate"
        assert "auth_token" not in hello.payload
        data = {"protocol_version": version, "ok": True, "server_instance_id": "other"}
        await ws.send(encode_frame(RpcFrame("hello_ack", hello.request_id, payload=data)))

    async with websockets.serve(control_only, "127.0.0.1", 0) as server:
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        with pytest.raises(SandboxError) as err:
            await link_session_async(auth=SessionAuth(url, "candidate", "test", 1e12))
        assert err.value.code == (
            ErrorCode.UNAUTHORIZED if version == PROTOCOL_VERSION else ErrorCode.INVALID_FRAME
        )


async def test_link_reauthenticates_during_inflight_retry_without_double_step():
    backend = RichEnv(step_delay_s=0.15)
    async with serving(backend) as (_, env):
        await env.create_session(tasks="align_blocks")
        await env.reset()
        auth = await issue_token_async(env)
        async with await exam_view_async(auth=auth) as candidate:
            action = asyncio.create_task(candidate.step([{}]))
            for _ in range(100):
                if backend.step_call_count:
                    break
                await asyncio.sleep(0.005)
            assert backend.step_call_count == 1
            # Drop the connection after the simulator accepted the action.
            await candidate._transport.client._ws.close()
            result = await asyncio.wait_for(action, timeout=3)
            assert_step(result)
            assert result["step_counts"] == [1]
            assert backend.step_call_count == 1


async def test_episode_grant_expires_when_idle_session_is_reclaimed():
    backend = RichEnv()
    server = RpcEnvServer(
        backend,
        ServerConfig(
            port=0, auth_token="service", session_idle_timeout_s=0.25, session_reap_interval_s=0.05
        ),
    )
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="service") as env:
            await env.create_session(tasks="align_blocks")
            await env.reset()
            auth = await issue_token_async(env)
            async with await exam_view_async(auth=auth) as candidate:
                for _ in range(100):
                    if backend.session_id is None:
                        break
                    await asyncio.sleep(0.02)
                assert backend.session_id is None
                await env.create_session(tasks="align_blocks")
                await env.reset()
                with pytest.raises(SandboxError):
                    await candidate.step([{}])
                with pytest.raises(SandboxError):
                    await exam_view_async(auth=auth)
                assert backend.step_call_count == 0
    finally:
        await server.stop()
        backend.close()


async def test_async_exam_cancel_and_observe_do_not_wait_for_chunk():
    backend = RichEnv(step_delay_s=0.09)
    async with serving(backend) as (_, env):
        await env.create_session(tasks="align_blocks", max_steps=20)
        await env.reset()
        async with await link_session_async(auth=await issue_token_async(env)) as view:
            chunk = asyncio.create_task(view.step_chunk([[{}] * 12]))
            for _ in range(100):
                if backend.step_call_count:
                    break
                await asyncio.sleep(0.01)
            assert backend.step_call_count
            assert "rewards" not in await view.observe()
            assert not chunk.done()
            assert (await view.cancel_chunk())["ok"]
            result = await asyncio.wait_for(chunk, 3)
            assert result["cancelled"] and result["executed_steps"][0] < 12


async def test_revoked_queued_request_cannot_reach_simulator():
    backend = RichEnv()
    async with serving(backend) as (server, env):
        await env.create_session(tasks="align_blocks")
        await env.reset()
        auth = await issue_token_async(env)
        async with await exam_view_async(auth=auth) as view:
            async with server._get_sim_lock():
                step = asyncio.create_task(view.step([{}]))
                for _ in range(100):
                    if server._sim_inflight_count:
                        break
                    await asyncio.sleep(0.01)
                assert server._sim_inflight_count
                await revoke_token_async(env, auth.grant_id)
            with pytest.raises(SandboxError) as exc:
                await step
            assert exc.value.code == ErrorCode.UNAUTHORIZED
            assert backend.step_call_count == 0


async def test_partial_reset_invalidates_local_and_remote_rpc_links_even_on_same_batch():
    backend = RichEnv()
    async with serving(backend) as (_, env):
        await env.create_session(tasks="align_blocks", num_envs=2)
        initial = await env.reset()
        auth = await issue_token_async(env)
        async with (
            await link_session_async(env=env) as local,
            await link_session_async(auth=auth) as remote,
        ):
            await remote.step([{}, {}])
            new = await env.reset(env_ids=[1])
            assert new["batch_id"] == initial["batch_id"]
            assert new["episode_id"] != initial["episode_id"]
            for view in (local, remote):
                for method in (view.observe, view.cancel_chunk):
                    with pytest.raises(SandboxError):
                        await method()
            assert not backend.is_cancel_requested()
            assert (await env.observe())["step_counts"] == [1, 0]
        with pytest.raises(SandboxError):
            await link_session_async(auth=auth)
        for kwargs in ({"env": env}, {"auth": await issue_token_async(env)}):
            async with await link_session_async(**kwargs) as current:
                assert current.step_counts == [1, 0]


async def test_authorization_does_not_migrate_to_other_instances():
    async with serving() as (_, owner), serving() as (other, other_owner):
        for env in (owner, other_owner):
            await env.create_session(tasks="align_blocks")
            await env.reset()
        auth = await issue_token_async(owner)
        with pytest.raises(SandboxError):
            await link_session_async(auth=replace(auth, endpoint=other.url))
        assert (await other_owner.observe())["step_counts"] == [0]
