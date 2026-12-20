from __future__ import annotations

import pytest

from robosandbox_api.access import exam_view
from robosandbox_api.base_env.rpc.client import connect_rpc_async
from robosandbox_api.base_env.rpc.server import RpcEnvServer, ServerConfig
from tests.fake_env import FakeRobotEnv


def test_source_get_meta_info_matches_active_slot_and_isolated_copy() -> None:
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks")
        metadata = env.get_meta_info()[0]

        assert metadata["frequency_hz"] == 10.0
        metadata["robot_spec"]["name"] = "changed"
        assert env.get_meta_info()[0]["robot_spec"]["name"] == "arx_x5"
        assert len(env.get_meta_info(env_ids=[0])) == 1
        assert len(env.get_robot_description(env_ids=[0])) == 1


def test_session_link_get_meta_info_returns_public_slot_metadata() -> None:
    with FakeRobotEnv() as env:
        env.create_session(tasks="align_blocks")
        env.reset()
        with exam_view(env=env) as view:
            metadata = view.get_meta_info()[0]
            assert metadata["action_spec"]["left_arm"]["ee_pose"]["shape"] == [7]
            metadata["action_spec"].clear()
            assert view.get_meta_info()[0]["action_spec"]
            assert len(view.get_robot_description(env_ids=[0])) == 1


@pytest.mark.asyncio
async def test_rpc_get_meta_info_round_trip() -> None:
    backend = FakeRobotEnv()
    server = RpcEnvServer(backend, ServerConfig(host="127.0.0.1", port=0, auth_token="token"))
    await server.start()
    try:
        async with connect_rpc_async(server.url, auth_token="token") as env:
            await env.create_session(tasks="align_blocks")
            metadata = (await env.get_meta_info())[0]
            assert metadata["action_spec"]["left_arm"]["ee_pose"]["shape"] == [7]
    finally:
        await server.stop()
        backend.close()
