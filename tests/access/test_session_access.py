"""End-to-end access tests for the same task through an Env and a session credential."""

from __future__ import annotations

import asyncio
import gc
import json
import sys
import threading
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
    field_spec,
    gripper_spec,
    joint_spec,
    open_source,
    pose_spec,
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
from robosandbox_api.access.policy import ObservationPolicy, public_result
from robosandbox_api.base_env.rpc import RpcFrame, decode_frame, encode_frame
from robosandbox_api.data_format import TIME_FIELDS
from tests.fake_env import FakeRobotEnv

JOINTS = [f"joint{i}" for i in range(1, 7)]


class RichEnv(FakeRobotEnv):
    """Mock backend with extra private data at multiple levels."""

    def _build_obs(self, idx):
        obs = super()._build_obs(idx)
        obs["time"]["wall_clock"] = 1
        obs["state"]["object"] = {"pose": [2] * 7}
        obs["state"]["left_arm"]["ee_wrench"] = np.zeros(6)
        obs["state"]["left_arm"]["tcp_pose"] = {"hidden": 3}
        obs["vision"]["cam_head"]["distortion"] = np.array([0.1])
        obs["metadata"] = {"secret": True}
        return obs

    def _build_task_spec(self, *args, **kwargs):
        spec = super()._build_task_spec(*args, **kwargs)
        metadata = spec["metadata"]
        state = metadata["state_spec"]
        state["left_arm"]["joint_state"].update(private="secret", frame={"score": 1})
        # Declared, but the frames carry no array for it.
        state["left_arm"]["tcp_pose"] = pose_spec("base", source="estimated")
        state["object"] = {"pose": pose_spec("env", source="measured")}
        state["right_arm"] = {
            "ee_pose": pose_spec("base", source="ground_truth"),
            "joint_state": {**joint_spec(JOINTS, source="measured"), "privileged": True},
        }
        metadata["camera_spec"]["cam_head"].update(
            mount_link="head_camera_link",
            distortion_model="plumb_bob",
            distortion_coefficients=[0.1, 0.0, 0.0, 0.0, 0.0],
            actor_segmentation=[1],
        )
        metadata["camera_spec"]["private_camera"] = {"sensor_type": "camera", "shape": [20, 20, 3]}
        metadata["score"] = 1
        return {**spec, "private": 3, "extensions": {"goal": "secret"}}

    def _on_take_action(self, *args, **kwargs):
        result = super()._on_take_action(*args, **kwargs)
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


def paths(tree):
    return {part: set(fields) for part, fields in tree.items()}


def assert_public(obs, *, depth=False, calibration=False):
    assert set(obs) <= {"data_format_version", "instruction", "time", "state", "vision"}
    assert set(obs["time"]) <= TIME_FIELDS
    assert paths(obs["state"]) == {"left_arm": {"joint_state"}}
    cam = obs["vision"]["cam_head"]
    assert ("depth" in cam) == ("approximate_depth" in cam) == depth
    assert ("intrinsics" in cam) == ("extrinsics" in cam) == calibration
    assert {"pointcloud", "segmentation", "distortion"}.isdisjoint(cam)


def assert_public_spec(spec, *, calibration=False):
    assert not {"private", "extensions"} & set(spec)
    metadata = spec["metadata"]
    assert "score" not in metadata
    # Declared fields stay in the spec even when a frame carries no array for them.
    assert paths(metadata["state_spec"]) == {"left_arm": {"joint_state", "tcp_pose"}}
    assert metadata["state_spec"]["left_arm"]["joint_state"] == {
        "shape": [6], "dtype": "float64", "unit": "rad", "source": "measured", "names": JOINTS,
    }
    camera = metadata["camera_spec"]
    assert set(camera) == {"cam_head"}
    expected = {"sensor_type", "shape", "mount_link"}
    if calibration:
        expected |= {"distortion_model", "distortion_coefficients"}
    assert set(camera["cam_head"]) == expected


def assert_step(result):
    assert set(result) == {"step_counts", "dones", "executed"}
    assert result["executed"] == [True]


def assert_chunk(result):
    assert set(result) == {"step_counts", "dones", "executed_steps", "cancelled"}
    assert result["cancelled"] is False


def test_full_and_exam_share_one_episode_without_changing_owner_data():
    with open_source(RichEnv) as owner:
        owner.create_session(tasks="align_blocks", sensors=SensorConfig(True, True))
        owner.reset()
        initial = owner.get_obs()
        assert {"object", "left_arm"} <= set(initial["observations"][0]["state"])
        assert "extensions" in initial["observations"][0]
        policy = ObservationPolicy({"task_specs": list(owner.task_specs)})
        infos = [{"final_observation": initial["observations"][0], "success": True, "score": 100}]
        public = public_result({"infos": infos}, {"depth": False, "calibration": False}, policy)
        assert set(public["infos"][0]) == {"final_observation"}
        assert_public(public["infos"][0]["final_observation"])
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
            spec = link.task_specs[0]
            assert_public_spec(spec)
            spec["metadata"]["state_spec"]["left_arm"]["joint_state"]["shape"][0] = 99
            assert link.task_specs[0]["metadata"]["state_spec"]["left_arm"]["joint_state"]["shape"] == [6]
            assert "object" in owner.task_specs[0]["metadata"]["state_spec"]
            assert_public(link.get_obs()["observations"][0])
            assert_public(link.get_obs()["observations"][0])
            frame = link.get_obs()["observations"][0]["vision"]["cam_head"]["color"]
            frame[:] = 0
            assert np.any(link.get_obs()["observations"][0]["vision"]["cam_head"]["color"])
            assert_step(link.take_action([{}]))
            assert link.get_obs()["observations"][0]["time"]["sim_step"] == 1
            current = link.get_obs()["observations"][0]
            assert_public(current)
            assert current["time"]["sim_step"] == 1
            chunk = link.take_action_chunk([[{}, {}]])
            assert_chunk(chunk)
            assert chunk["executed_steps"] == [2] and chunk["step_counts"] == [3]
            assert link.get_obs()["observations"][0]["time"]["sim_step"] == 3
            current = link.get_obs()["observations"][0]
            assert_public(current)
            assert current["time"]["sim_step"] == 3
        assert owner.step_call_count == 3
        full = owner.take_action([{}])
        assert_step(full)
        assert "object" in owner.get_obs()["observations"][0]["state"]
        assert owner.finish()["step_counts"] == [4]


async def test_mobile_robot_links_keep_robot_frame_readings_only():
    state_spec = {
        "left_arm": {
            "joint_state": joint_spec(JOINTS, source="measured"),
            "joint_vel": field_spec(6, unit="rad/s", source="measured"),
            # Measured from the arm's own base, which moves with the robot.
            "ee_pose": pose_spec("base", reference_link="left_base", source="estimated"),
            # A pose fixed to the scene reveals where the robot is.
            "tcp_pose": pose_spec("env", source="estimated"),
        },
        "right_arm": {
            "joint_state": joint_spec(JOINTS, source="measured"),
            "ee_pose": pose_spec("base", source="estimated"),
            # So does a base-frame pose measured from the scene origin.
            "tcp_pose": pose_spec("base", reference_link="env", source="estimated"),
            "ee_wrench": field_spec(6, frame="ee", source="ground_truth"),
        },
        "left_ee": {"joint_state": gripper_spec(source="commanded")},
        "right_ee": {"joint_state": gripper_spec(source="commanded")},
        "base": {
            "pose": pose_spec("odom", source="estimated"),
            "twist": field_spec(6, frame="base", source="measured"),
        },
        "torso": {"pose": {**pose_spec("base"), "privileged": True}},
        # A declaration cannot admit a name outside the data format.
        "wheel": {"slip_ratio": field_spec(2, privileged=False)},
        "object": {"pose": pose_spec("env", source="measured")},
    }
    visible = {
        "left_arm": {"joint_state", "joint_vel", "ee_pose"},
        "right_arm": {"joint_state", "ee_pose"},
        "left_ee": {"joint_state"},
        "right_ee": {"joint_state"},
        "base": {"pose", "twist"},
    }
    wrist_camera = {
        "sensor_type": "camera", "shape": [16, 16, 3], "mount_link": "left_camera_link",
        "reference_link": "left_base",
    }

    class MobileEnv(RichEnv):
        def _build_task_spec(self, *args, **kwargs):
            spec = super()._build_task_spec(*args, **kwargs)
            metadata = spec["metadata"]
            metadata["frequency_hz"] = 25.0
            metadata["robot_spec"]["is_mobile"] = True
            metadata["robot_spec"]["parts"]["base"] = {"kind": "base", "pose_in_env": [2]}
            metadata["action_spec"]["base"] = {
                "twist": {**field_spec(3, frame="base", mode="velocity"), "goal": [1]}
            }
            metadata["state_spec"] = state_spec
            metadata["camera_spec"]["cam_left_wrist"] = wrist_camera
            return spec

        def _build_obs(self, idx):
            obs = super()._build_obs(idx)
            obs["state"] = {
                part: {name: np.arange(int(np.prod(f["shape"])), dtype=np.float64) for name, f in fields.items()}
                for part, fields in state_spec.items()
            }
            obs["state"]["head"] = {"pose": np.zeros(7)}
            obs["vision"]["cam_left_wrist"] = dict(obs["vision"]["cam_head"])
            return obs

    def check(obs):
        assert paths(obs["state"]) == visible
        np.testing.assert_array_equal(obs["state"]["base"]["pose"], np.arange(7))
        # A scene camera's pose from the moving base would reveal its motion, so links of a
        # mobile robot receive no extrinsics at all.
        for camera in ("cam_head", "cam_left_wrist"):
            assert {"depth", "intrinsics"} <= obs["vision"][camera].keys()
            assert "extrinsics" not in obs["vision"][camera]

    sensors = SensorConfig(depth=True, calibration=True)
    async with serving(MobileEnv()) as (_, env):
        await env.create_session(tasks="align_blocks", sensors=sensors, max_steps=8)
        await env.reset()
        full = await env.get_obs()
        assert set(full["observations"][0]["state"]) == set(state_spec) | {"head"}
        auth = await issue_token_async(env, sensors=sensors)
        for kwargs in ({"env": env, "sensors": sensors}, {"auth": auth}):
            async with await exam_view_async(**kwargs) as view:
                metadata = view.task_specs[0]["metadata"]
                assert paths(metadata["state_spec"]) == visible
                ee_pose = metadata["state_spec"]["left_arm"]["ee_pose"]
                assert ee_pose["reference_link"] == "left_base"
                assert metadata["frequency_hz"] == 25.0
                assert metadata["robot_spec"]["parts"]["base"] == {"kind": "base"}
                assert metadata["action_spec"]["base"]["twist"] == field_spec(3, frame="base", mode="velocity")
                assert metadata["camera_spec"]["cam_left_wrist"] == wrist_camera
                check((await view.get_obs())["observations"][0])
                check((await view.get_obs())["observations"][0])
                assert_step(await view.take_action([{}]))
                check((await view.get_obs())["observations"][0])
                assert_chunk(await view.take_action_chunk([[{}, {}]]))
                check((await view.get_obs())["observations"][0])
        owner = (await env.get_obs())["observations"][0]
        assert set(owner["state"]) == set(state_spec) | {"head"}
        assert "extrinsics" in owner["vision"]["cam_head"]
        assert set(env.task_specs[0]["metadata"]["state_spec"]) == set(state_spec)


def test_mobile_robot_measured_from_the_scene_origin_keeps_only_its_own_frames():
    # A robot of separately mounted parts measures its base frame from the scene origin.
    unframed = {"shape": [7], "unit": "m", "source": "estimated"}
    state_spec = {
        "left_arm": {
            "joint_state": joint_spec(JOINTS, source="measured"),
            "ee_pose": pose_spec("base", source="estimated"),
            "tcp_pose": pose_spec("base", reference_link="left_base", source="estimated"),
        },
        # Poses default to the base frame, and only a link name can replace its anchor.
        "right_arm": {
            "ee_pose": unframed,
            "tcp_pose": {**pose_spec("base", source="estimated"), "reference_link": ""},
        },
        "head": {"pose": {**pose_spec("base", source="estimated"), "reference_link": 5}},
        "torso": {"pose": {**pose_spec("base", source="estimated"), "reference_link": False}},
        "left_foot": {"ee_pose": {**unframed, "frame": 0}},
        "right_foot": {"ee_pose": {**pose_spec("base", source="estimated"), "reference_link": []}},
        "base": {"pose": {**unframed, "frame": None}},
    }
    obs = {"state": {
        "left_arm": {"joint_state": np.zeros(6), "ee_pose": np.zeros(7), "tcp_pose": np.zeros(7)},
        "right_arm": {"ee_pose": np.zeros(7), "tcp_pose": np.zeros(7)},
        "head": {"pose": np.zeros(7)},
        "torso": {"pose": np.zeros(7)},
        "left_foot": {"ee_pose": np.zeros(7)},
        "right_foot": {"ee_pose": np.zeros(7)},
        "base": {"pose": np.zeros(7)},
    }}
    sensors = {"depth": False, "calibration": False}

    def visible(base_link):
        spec = {"metadata": {
            "robot_spec": {"name": "pair", "is_mobile": True, "base_link": base_link},
            "state_spec": state_spec,
        }}
        policy = ObservationPolicy({"task_specs": [spec]})
        public = public_result({"observations": [obs]}, sensors, policy)
        return paths(public["observations"][0]["state"])

    # base/pose defaults to odom, which starts at the robot.
    assert visible("env") == {"left_arm": {"joint_state", "tcp_pose"}, "base": {"pose"}}
    assert visible("chassis") == {
        "left_arm": {"joint_state", "ee_pose", "tcp_pose"},
        "right_arm": {"ee_pose", "tcp_pose"},
        "base": {"pose"},
    }


def test_slot_that_drives_a_base_counts_as_mobile_without_a_declaration():
    # A first frame may not carry the chassis reading yet.
    obs = {"state": {}, "vision": {"cam_head": {
        "color": np.zeros((2, 2, 3), np.uint8), "intrinsics": np.eye(3), "extrinsics": np.eye(4),
    }}}
    sensors = {"depth": False, "calibration": True}

    def camera(action_spec):
        policy = ObservationPolicy({"task_specs": [{"metadata": {"action_spec": action_spec}}]})
        return set(public_result({"observations": [obs]}, sensors, policy)["observations"][0][
            "vision"]["cam_head"])

    assert camera({"base": {"twist": field_spec(3, mode="velocity")}}) == {"color", "intrinsics"}
    assert camera({"arm": {"joint_state": joint_spec(JOINTS)}}) == {
        "color", "intrinsics", "extrinsics",
    }


async def test_slot_specific_declarations_and_frames_follow_subset_order():
    class MixedEnv(FakeRobotEnv):
        def _build_task_spec(self, task_name, *args, **kwargs):
            spec = super()._build_task_spec(task_name, *args, **kwargs)
            mobile = task_name == "cover_blocks"
            spec["metadata"]["robot_spec"]["is_mobile"] = mobile
            spec["metadata"]["state_spec"] = {
                "left_arm": {
                    "joint_state": joint_spec(JOINTS, source="measured"),
                    "ee_pose": pose_spec("env", source="estimated"),
                    "joint_vel": field_spec(6, unit="rad/s", privileged=mobile),
                },
                "right_arm": {"ee_pose": pose_spec("base", source="estimated")},
                "base": {"pose": {**pose_spec("odom"), "privileged": not mobile}},
                "left_ee": {"joint_state": field_spec(20, unit="rad")},
                "right_ee": {"joint_state": field_spec(20, unit="rad")},
            }
            return spec

        def _build_obs(self, idx):
            obs = super()._build_obs(idx)
            obs["state"] = {
                "left_arm": {"joint_state": np.zeros(6), "ee_pose": [0] * 7, "joint_vel": [0] * 6},
                "right_arm": {"ee_pose": [0] * 7},
                "base": {"pose": [0] * 7},
                "left_ee": {"joint_state": np.arange(20)},
                "right_ee": {"joint_state": np.arange(20)},
                "torso": {"lift": [1]},
            }
            return obs

    common = {
        "left_arm": {"joint_state"},
        "right_arm": {"ee_pose"},
        "left_ee": {"joint_state"},
        "right_ee": {"joint_state"},
    }
    fixed = {**common, "left_arm": {"joint_state", "ee_pose", "joint_vel"}}
    mobile = {**common, "base": {"pose"}}
    with MixedEnv() as env:
        env.create_session(tasks=["align_blocks", "cover_blocks"])
        env.reset()
        with link_session(env=env) as view:
            assert [paths(o["state"]) for o in view.get_obs()["observations"]] == [fixed, mobile]
            subset = view.get_obs(env_ids=[1, 0])
            assert set(subset) == {"observations", "step_counts", "dones"}
            assert [paths(o["state"]) for o in subset["observations"]] == [mobile, fixed]
            state_spec = view.task_specs[1]["metadata"]["state_spec"]
            assert paths(state_spec) == mobile
            assert state_spec["base"]["pose"]["frame"] == "odom"

    async with serving(MixedEnv()) as (_, env):
        await env.create_session(tasks=["align_blocks", "cover_blocks"])
        await env.reset()
        auth = await issue_token_async(env)
        for kwargs in ({"env": env}, {"auth": auth}):
            async with await link_session_async(**kwargs) as view:
                subset = await view.get_obs(env_ids=[1, 0])
                assert set(subset) == {"observations", "step_counts", "dones"}
                assert [paths(o["state"]) for o in subset["observations"]] == [mobile, fixed]
                single = await view.get_obs(env_ids=[1])
                assert paths(single["observations"][0]["state"]) == mobile
        full = await env.get_obs(env_ids=[1])
        assert "joint_vel" in full["observations"][0]["state"]["left_arm"]


def test_sparse_final_frame_cannot_restore_mobile_world_transforms():
    class SparseEnv(RichEnv):
        def _build_task_spec(self, *args, **kwargs):
            spec = super()._build_task_spec(*args, **kwargs)
            # Without a declaration, a chassis reading marks the slot as mobile.
            del spec["metadata"]["robot_spec"]["is_mobile"]
            spec["metadata"]["state_spec"]["left_arm"] = {
                "joint_state": joint_spec(JOINTS, source="measured"),
                "ee_pose": pose_spec("env", source="estimated"),
                # On a mobile robot, a frame that is not a known robot frame is withheld.
                "tcp_pose": {**pose_spec("base"), "frame": {"score": 1}},
            }
            return spec

        def _build_obs(self, idx):
            obs = super()._build_obs(idx)
            obs["state"]["left_arm"].update(ee_pose=[0] * 7, tcp_pose=[0] * 7)
            if not self._step_counts[idx]:
                obs["state"]["base"] = {"twist": [0] * 6}
            return obs

    sensors = SensorConfig(calibration=True)
    with SparseEnv() as env:
        env.create_session(tasks="align_blocks", max_steps=1, sensors=sensors)
        env.reset()
        with exam_view(env=env, sensors=sensors) as view:
            first = view.get_obs()["observations"][0]
            assert paths(first["state"]) == {"left_arm": {"joint_state"}}
            assert "extrinsics" not in first["vision"]["cam_head"]
            assert_chunk(view.take_action_chunk([[{}]]))
            final = view.get_obs()["observations"][0]
            assert "base" not in env.get_obs()["observations"][0]["state"]
            assert paths(final["state"]) == {"left_arm": {"joint_state"}}
            assert "extrinsics" not in final["vision"]["cam_head"]
            assert "intrinsics" in final["vision"]["cam_head"]


def test_visuotactile_frames_and_reference_image_reach_links():
    class TactileEnv(FakeRobotEnv):
        def _build_task_spec(self, *args, **kwargs):
            spec = super()._build_task_spec(*args, **kwargs)
            spec["metadata"]["camera_spec"]["cam_left_tactile_pad_0"] = {
                "sensor_type": "visuotactile",
                "shape": [16, 16, 3],
                "mount_link": "left_pad",
                "reference_color": np.zeros((16, 16, 3), dtype=np.uint8),
            }
            return spec

        def _build_obs(self, idx):
            obs = super()._build_obs(idx)
            obs["vision"]["cam_left_tactile_pad_0"] = {
                "color": np.zeros((16, 16, 3), dtype=np.uint8),
                "displacement_px": np.zeros((16, 16, 2), dtype=np.float32),
                "indentation": np.zeros((16, 16), dtype=np.float32),
                "depth": np.zeros((16, 16), dtype=np.float32),
            }
            return obs

    with TactileEnv() as env:
        env.create_session(tasks="align_blocks", sensors=SensorConfig(depth=True))
        env.reset()
        with exam_view(env=env) as view:
            pad = view.get_obs()["observations"][0]["vision"]["cam_left_tactile_pad_0"]
            assert set(pad) == {"color", "displacement_px", "indentation"}
            camera = view.task_specs[0]["metadata"]["camera_spec"]["cam_left_tactile_pad_0"]
            assert set(camera) == {"sensor_type", "shape", "mount_link", "reference_color"}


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
        view.get_obs()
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
    assert_step(env.take_action([{}]))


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
        env.reset()
        batch = env._session.require().batch_id
        old = exam_view(env=env)
        old.take_action([{}, {}])
        if change == "partial":
            env.reset(env_ids=[0])
            assert env._session.require().batch_id == batch
            assert env.get_obs()["step_counts"] == [0, 1]
        else:
            if change == "replace":
                env.create_session(tasks="align_blocks", num_envs=2, force=True)
            elif change == "close":
                env.close_session()
                env.create_session(tasks="align_blocks", num_envs=2)
            elif change != "reset":
                getattr(env, change)()
            env.reset()
        for op in (old.get_obs, old.cancel_chunk, lambda: old.take_action([{}, {}])):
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
        for kwargs in ({"env": env, "sensors": sensors}, {"auth": auth}):
            async with await exam_view_async(**kwargs) as view:
                assert_public_spec(view.task_specs[0], calibration=calibration)
                for obs in ((await view.get_obs())["observations"][0], (await view.get_obs())["observations"][0]):
                    assert_public(obs, calibration=calibration, depth=depth)
                    assert isinstance(obs["vision"]["cam_head"]["color"], np.ndarray)
                assert_step(await view.take_action([{}]))
                assert_public(
                    (await view.get_obs())["observations"][0], calibration=calibration, depth=depth
                )
        assert (await env.finish())["step_counts"] == [2]


def test_late_get_obs_does_not_rewind_link_status(monkeypatch):
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks", max_steps=1)
        env.reset()
        earlier = env.get_obs()
        with exam_view(env=env) as view:
            view.take_action([{}])
            monkeypatch.setattr(env, "_on_get_obs", lambda *args, **kwargs: earlier)
            assert view.get_obs()["step_counts"] == [0]
            assert view.step_counts == [1] and view.is_done


async def test_rpc_link_step_reports_skips_without_refreshing_cached_frames():
    async with serving() as (_, env):
        await env.create_session(tasks="align_blocks", num_envs=2, max_steps=1)
        await env.reset()
        await env.take_action([{}, {}])
        await env.reset(env_ids=[1])
        async with await link_session_async(auth=await issue_token_async(env)) as view:
            result = await view.take_action([None, {}])
            assert result == {"step_counts": [1, 1], "dones": [True, True], "executed": [False, True]}
            assert view.is_done and view.step_counts == [1, 1]
            assert [obs["time"]["sim_step"] for obs in (await view.get_obs())["observations"]] == [1, 1]
            frame = (await view.get_obs(env_ids=[1]))["observations"][0]
            assert_public(frame)
            assert frame["time"]["sim_step"] == 1
            assert [obs["time"]["sim_step"] for obs in (await view.get_obs())["observations"]] == [1, 1]


async def test_new_local_rpc_link_starts_from_last_step_on_another_connection():
    backend = RichEnv()
    async with serving(backend) as (_, env):
        await env.create_session(tasks="align_blocks")
        await env.reset()
        async with await exam_view_async(auth=await issue_token_async(env)) as remote:
            await remote.take_action([{}])
        async with await exam_view_async(env=env) as local:
            assert local.step_counts == [1]
            assert (await local.get_obs())["observations"][0]["time"]["sim_step"] == 1
            assert_public((await local.get_obs())["observations"][0])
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
            await view.take_action([{}])
        async with await link_session_async(auth=one) as view:
            assert view.step_counts == [1]
            await revoke_token_async(env, one.grant_id)
            with pytest.raises(SandboxError):
                await view.get_obs()
        with pytest.raises(SandboxError):
            await link_session_async(auth=one)
        async with await link_session_async(auth=two) as viewer:
            assert_step(await viewer.take_action([{}]))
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
    result = candidate.take_action([{}])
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
        await env.reset()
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
                "capabilities",
                "get_doc",
                "get_robot_description",
            ):
                assert (await send(method, method)).payload["code"] == ErrorCode.UNAUTHORIZED.value
            for method in ("take_action", "get_obs", "cancel_chunk", "heartbeat"):
                denied = await send(
                    method,
                    "wrong-" + method,
                    {"session_id": "other"},
                    session_id=session["session_id"],
                )
                assert denied.payload["code"] == ErrorCode.UNAUTHORIZED.value
            denied = await send(
                "cancel_chunk", "wrong-batch", {"batch_id": "other"}, batch_id=env.batch_id
            )
            assert denied.payload["code"] == ErrorCode.UNAUTHORIZED.value
            assert not backend.is_cancel_requested() and backend.step_call_count == 0
            bad = await send("get_obs", "negative", {"env_ids": [-1]})
            assert bad.payload["code"] == ErrorCode.UNAUTHORIZED.value
            action = {"actions": [{}]}
            for _ in range(2):
                assert_step((await send("take_action", "retry", action)).payload)
            assert backend.step_call_count == 1
            await revoke_token_async(env, auth.grant_id)
            denied = await send("take_action", "retry", action)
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
                await ws.send(encode_frame(RpcFrame("get_obs", "same-request-id")))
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
            action = asyncio.create_task(candidate.take_action([{}]))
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
                    await candidate.take_action([{}])
                with pytest.raises(SandboxError):
                    await exam_view_async(auth=auth)
                assert backend.step_call_count == 0
    finally:
        await server.stop()
        backend.close()


async def test_cancelled_async_caller_does_not_lose_executed_step():
    with RichEnv(step_delay_s=0.1) as backend:
        backend.create_session(tasks="align_blocks", max_steps=1)
        backend.reset()
        async with await link_session_async(env=backend) as view:
            step = asyncio.create_task(view.take_action([{}]))
            for _ in range(100):
                if backend.step_call_count:
                    break
                await asyncio.sleep(0.005)
            assert backend.step_call_count
            step.cancel()
            with pytest.raises(asyncio.CancelledError):
                await step
            for _ in range(100):
                if view.is_done:
                    break
                await asyncio.sleep(0.005)
            assert backend.control_status()["dones"] == [True]
            assert view.is_done and view.step_counts == [1] and not view.active_env_ids


@pytest.mark.parametrize("transport", ["local", "rpc"])
@pytest.mark.parametrize("method", ["take_action", "take_action_chunk"])
async def test_cancelled_queued_async_action_does_not_execute(transport, method, monkeypatch):
    payload = [{}] if method == "take_action" else [[{}, {}, {}]]
    if transport == "local":
        backend = RichEnv()
        backend.create_session(tasks="align_blocks", max_steps=5)
        backend.reset()
        queued = asyncio.Event()
        release = asyncio.Event()
        original = getattr(backend, method)

        async def gated(*args, **kwargs):
            queued.set()
            await release.wait()
            return original(*args, **kwargs)

        monkeypatch.setattr(backend, method, gated)
        try:
            async with await link_session_async(env=backend) as view:
                op = asyncio.create_task(getattr(view, method)(payload))
                await asyncio.wait_for(queued.wait(), timeout=2)
                op.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await op
                release.set()
                await asyncio.sleep(0.05)
                assert backend.step_call_count == 0
                assert view.step_counts == [0]
        finally:
            release.set()
            backend.close()
    else:
        backend = RichEnv()
        async with serving(backend) as (_, env):
            await env.create_session(tasks="align_blocks", max_steps=5)
            await env.reset()
            auth = await issue_token_async(env)
            async with await link_session_async(auth=auth) as view:
                # Hold the RPC client's send lock so the action waits queued before transmission.
                async with view._transport.client._send_lock:
                    with pytest.raises(asyncio.TimeoutError):
                        await asyncio.wait_for(getattr(view, method)(payload), timeout=0.05)
                await asyncio.sleep(0.05)
                assert backend.step_call_count == 0
                assert view.step_counts == [0]


async def test_cancelled_inflight_rpc_action_commits_late_reply():
    backend = RichEnv(step_delay_s=0.12)
    async with serving(backend) as (_, env):
        await env.create_session(tasks="align_blocks", max_steps=1)
        await env.reset()
        auth = await issue_token_async(env)
        async with await link_session_async(auth=auth) as view:
            step = asyncio.create_task(view.take_action([{}]))
            for _ in range(100):
                if backend.step_call_count:
                    break
                await asyncio.sleep(0.005)
            assert backend.step_call_count == 1
            step.cancel()
            with pytest.raises(asyncio.CancelledError):
                await step
            for _ in range(100):
                if view.is_done:
                    break
                await asyncio.sleep(0.01)
            assert view.is_done and view.step_counts == [1] and not view.active_env_ids


@pytest.mark.parametrize("method,payload", [("take_action", [{}]), ("take_action_chunk", [[{}, {}, {}]])])
async def test_cancelled_local_action_blocked_on_write_lock_does_not_execute(method, payload):
    with RichEnv() as backend:
        backend.create_session(tasks="align_blocks", max_steps=5)
        backend.reset()
        held = threading.Event()
        release = threading.Event()

        def hold_lock():
            with backend._write_lock:
                held.set()
                release.wait(timeout=3.0)

        holder = threading.Thread(target=hold_lock, daemon=True)
        holder.start()
        try:
            assert await asyncio.to_thread(held.wait, 2.0)
            async with await link_session_async(env=backend) as view:
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(getattr(view, method)(payload), timeout=0.05)
                release.set()
                await asyncio.to_thread(holder.join, 2.0)
                await asyncio.sleep(0.05)
                assert backend.step_call_count == 0
                assert view.step_counts == [0]
                # Episode stays healthy for subsequent actions.
                res = await view.take_action([{}])
                assert res["step_counts"] == [1]
                assert view.step_counts == [1]
        finally:
            release.set()
            holder.join(timeout=2.0)


async def test_cancelled_rpc_action_with_same_tick_completed_future_commits_result():
    backend = RichEnv(step_delay_s=0.05)
    async with serving(backend) as (_, env):
        await env.create_session(tasks="align_blocks", max_steps=1)
        await env.reset()
        auth = await issue_token_async(env)
        async with await link_session_async(auth=auth) as view:
            client = view._transport.client
            step = asyncio.create_task(view.take_action([{}]))
            for _ in range(100):
                if client._pending:
                    break
                await asyncio.sleep(0.002)
            fut = next(iter(client._pending.values()))
            # Resolve fut and cancel step in the same loop turn so fut.done() is
            # already True when _send_once handles CancelledError.
            set_result = fut.set_result

            def resolve_and_cancel(value):
                step.cancel()
                set_result(value)

            fut.set_result = resolve_and_cancel
            with pytest.raises(asyncio.CancelledError):
                await step
            assert view.is_done and view.step_counts == [1] and not view.active_env_ids


@pytest.mark.parametrize("last_count", [1, 2])
async def test_delayed_action_reply_cannot_rewind_link(monkeypatch, last_count):
    with RichEnv() as backend:
        backend.create_session(tasks="align_blocks", max_steps=2)
        backend.reset()
        first, release = asyncio.Event(), asyncio.Event()
        take = backend.take_action

        async def delayed(**kwargs):
            if first.is_set() and last_count == 1:
                # A slot can stop without another control tick.
                return {"step_counts": [1], "dones": [True], "executed": [False]}
            result = take(**kwargs)
            if result["step_counts"] == [1]:
                first.set()
                await release.wait()
            return result

        monkeypatch.setattr(backend, "take_action", delayed)
        async with await link_session_async(env=backend) as view:
            earlier = asyncio.create_task(view.take_action([{}]))
            await asyncio.wait_for(first.wait(), 1)
            await view.take_action([{}])
            release.set()
            assert (await earlier)["step_counts"] == [1]
            assert view.step_counts == [last_count] and view.is_done


async def test_async_exam_cancel_and_get_obs_do_not_wait_for_chunk():
    backend = RichEnv(step_delay_s=0.09)
    async with serving(backend) as (_, env):
        await env.create_session(tasks="align_blocks", max_steps=20)
        await env.reset()
        async with await link_session_async(auth=await issue_token_async(env)) as view:
            chunk = asyncio.create_task(view.take_action_chunk([[{}] * 12]))
            for _ in range(100):
                if backend.step_call_count:
                    break
                await asyncio.sleep(0.01)
            assert backend.step_call_count
            assert "rewards" not in await view.get_obs()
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
                step = asyncio.create_task(view.take_action([{}]))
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
        batch = env.batch_id
        auth = await issue_token_async(env)
        async with (
            await link_session_async(env=env) as local,
            await link_session_async(auth=auth) as remote,
        ):
            await remote.take_action([{}, {}])
            new = await env.reset(env_ids=[1])
            assert env.batch_id == batch
            assert new["episode_id"] != initial["episode_id"]
            for view in (local, remote):
                for method in (view.get_obs, view.cancel_chunk):
                    with pytest.raises(SandboxError):
                        await method()
            assert not backend.is_cancel_requested()
            assert (await env.get_obs())["step_counts"] == [1, 0]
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
        assert (await other_owner.get_obs())["step_counts"] == [0]


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_link_feedback_and_failure_visibility(remote, asynchronous):
    from robosandbox_api import RequestRejected

    class Feedback(RichEnv):
        def _on_get_obs(self, *args, **kwargs):
            raise SandboxError(ErrorCode.INVALID_FRAME, "private renderer error", source="provider",
                               fault_owner="sim", details={"token": "private"}, retryable=True)

        def _on_take_action(self, sid, actions, **kwargs):
            if actions == [None]:
                raise RequestRejected(ErrorCode.INVALID_ACTION, "private error", details={
                    "path": "left_arm/joint_state", "expected_shape": [6], "actual_shape": [2], "score": 1,
                })
            if actions == ["reject"]:
                raise RequestRejected(ErrorCode.INTERNAL, "private evaluator", details={"score": 1})
            result = super()._on_take_action(sid, actions, **kwargs)
            result["info"] = [
                {"code": "internal", "message": "private evaluator", "details": {"score": 1}},
                {"code": "TargetNotApplied", "message": "private solver", "details": {
                    "env_id": 0, "step": result["step_counts"][0], "parts": ["left_arm"],
                    "reason": "ik_failed", "token": "private",
                }},
            ]
            return result

    backend = Feedback()
    async with serving(backend) as (_, owner):
        await owner.create_session(tasks="align_blocks", max_steps=6)
        await owner.reset()
        binding = {"auth": await issue_token_async(owner)} if remote else {"env": backend}
        if asynchronous:
            link = await link_session_async(**binding)
        else:
            link = await asyncio.to_thread(link_session, **binding)

        async def call(fn, *args):
            return await fn(*args) if asynchronous else await asyncio.to_thread(fn, *args)

        try:
            with pytest.raises(SandboxError) as invalid:
                await call(link.take_action, [None])
            assert invalid.value.details == {
                "path": "left_arm/joint_state", "expected_shape": [6], "actual_shape": [2],
            }
            with pytest.raises(SandboxError) as private:
                await call(link.take_action, ["reject"])
            assert private.value.code is ErrorCode.OPERATION_FAILED
            assert private.value.write_state == "unchanged" and private.value.fault_owner is None
            with pytest.raises(SandboxError) as projected:
                await call(link.get_obs)
            assert projected.value.fault_owner is None
            assert "private" not in str(projected.value.to_error_payload())
            with pytest.raises(SandboxError) as original:
                await owner.get_obs()
            assert original.value.source == "provider" and original.value.fault_owner == "sim"
            assert original.value.retryable and original.value.details == {"token": "private"}
            result = await call(link.take_action_chunk, [[{}, {}]])
            assert result["info"] == [
                {"code": "TargetNotApplied", "message": "Target not applied", "details": {
                    "env_id": 0, "step": step, "parts": ["left_arm"], "reason": "ik_failed",
                }} for step in (1, 2)
            ]
            assert link.step_counts == [2]
            full = await owner.take_action([{}])
            assert len(full["info"]) == 2 and full["info"][1]["message"] == "private solver"
        finally:
            await call(link.close)


@pytest.mark.parametrize("remote", [False, True])
async def test_link_recovers_only_its_own_projected_action(remote):
    release = threading.Event()

    class Delayed(RichEnv):
        def _on_take_action(self, *args, **kwargs):
            assert release.wait(3)
            result = super()._on_take_action(*args, **kwargs)
            result["info"] = [{"code": "TargetNotApplied", "message": "secret", "details": {
                "env_id": 0, "step": 1, "parts": ["left_arm"], "reason": "ik_failed", "score": 1,
            }}]
            return result

    async with serving(Delayed()) as (server, owner):
        server.config.sim_call_timeout_s = 0.05
        await owner.create_session(tasks="align_blocks")
        await owner.reset()
        binding = {"auth": await issue_token_async(owner)} if remote else {"env": owner}
        async with await link_session_async(**binding) as view, await link_session_async(**binding) as other:
            try:
                with pytest.raises(SandboxError) as pending:
                    await view.take_action([{}])
                assert pending.value.write_state == "pending"
                request_id = pending.value.details["request_id"]
                with pytest.raises(SandboxError):
                    await other.recover_action(request_id)
            finally:
                release.set()
            result = await view.recover_action(request_id)
            assert result["step_counts"] == view.step_counts == [1]
            assert result["info"][0]["details"] == {
                "env_id": 0, "step": 1, "parts": ["left_arm"], "reason": "ik_failed",
            }
            assert "secret" not in str(result)


def test_provider_request_id_does_not_grant_local_replay():
    class Pending(RichEnv):
        def _on_take_action(self, *args, **kwargs):
            raise SandboxError(ErrorCode.INTERNAL, "secret", write_state="pending", details={"request_id": "secret"})

    with Pending() as env:
        env.create_session(tasks="align_blocks")
        env.reset()
        with link_session(env=env) as view:
            with pytest.raises(SandboxError) as pending:
                view.take_action([{}])
            assert pending.value.write_state == "pending" and not pending.value.details
            with pytest.raises(SandboxError):
                view.recover_action("secret")
