"""Exercise the WonderSim quick start without a simulator or Docker daemon."""

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from demos.consumer.expert_replay.actions import make_action
from demos.consumer import wondersim
from demos.consumer.deployment import docker_rollouts
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import ErrorCode, RpcEnvServer, SandboxError, ServerConfig

from .test_docker_provider import _create_fake_docker_cli

TRACE = json.loads(wondersim.TRACE.read_text(encoding="utf-8"))


class SampleServer(DemoSourceRobotEnv):
    """Advertise the sample task and record the requests received over RPC."""

    def capabilities(self):
        return {**super().capabilities(), "task_ids": [TRACE["task_name"]], "available_env_cfgs": ["pi_x5_mobile"]}

    def _build_task_spec(self, task_name, env_cfg_type=None):
        assert (task_name, env_cfg_type) == (TRACE["task_name"], "pi_x5_mobile")
        spec = super()._build_task_spec("align_blocks", env_cfg_type)
        return {**spec, "task_name": task_name, "instruction": "Sample task"}


SAMPLE_SPEC = SampleServer()._build_task_spec(TRACE["task_name"], "pi_x5_mobile")
HOLD_STATE = {
    "left_arm": {"ee_pose": [0.35, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]},
    "left_ee": {"joint_state": [1.0]},
    "right_arm": {"ee_pose": [0.35, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0]},
    "right_ee": {"joint_state": [1.0]},
}


def _assert_replayed(sent, recorded):
    """A sent action carries the recorded fields and holds every other field."""
    expected = make_action({"state": HOLD_STATE}, SAMPLE_SPEC["metadata"]["action_spec"], action=recorded)
    assert {part: set(fields) for part, fields in sent.items()} == {
        part: set(fields) for part, fields in expected.items()
    }
    for part, fields in expected.items():
        for name, value in fields.items():
            np.testing.assert_allclose(sent[part][name], value, rtol=1e-6, atol=1e-7)


async def test_check_and_run_on_authenticated_service(tmp_path, monkeypatch, capsys):
    token_file = tmp_path / "control"
    token_file.write_text("demo-control-secret\n")
    monkeypatch.setenv("TOKEN_FILE", str(token_file))
    with SampleServer() as env:
        server = RpcEnvServer(env, ServerConfig(port=0, auth_token="demo-control-secret"))
        await server.start()
        try:
            monkeypatch.setenv("SANDBOX_URL", server.url)
            with (
                patch.object(env, "_on_create_session", wraps=env._on_create_session) as create,
                patch.object(env, "_on_reset", wraps=env._on_reset) as reset,
                patch.object(env, "_on_take_action", wraps=env._on_take_action) as take_action,
            ):
                monkeypatch.setattr(sys, "argv", ["wondersim.py"])
                await asyncio.to_thread(wondersim.main)
                create.assert_not_called()
                monkeypatch.setattr(sys, "argv", ["wondersim.py", "--run"])
                await asyncio.to_thread(wondersim.main)
                params = create.call_args.args[0]
                assert params["force"] is False
                assert params["num_envs"] == 1
                assert params["env_cfg_type"] == "pi_x5_mobile"
                assert reset.call_args.args[1]["seeds"] == [42]
                sent = [call.args[1][0] for call in take_action.call_args_list]
                assert len(sent) == len(TRACE["actions"])
                for action, recorded in zip(sent, TRACE["actions"]):
                    _assert_replayed(action, recorded)
                assert env.health()["active_session_id"] is None
        finally:
            await server.stop()
    output = capsys.readouterr().out
    assert "Check passed" in output and "Steps 267" in output
    assert "demo-control-secret" not in output


@pytest.mark.parametrize(
    ("health", "caps", "message"),
    [
        ({"ready": False}, {}, "not ready"),
        ({"ready": True, "active_session_id": "other"}, {}, "idle instance"),
        ({"ready": True}, {"task_ids": []}, "task packages"),
        ({"ready": True}, {"task_ids": [TRACE["task_name"]], "available_env_cfgs": ["dual_yam"]}, "pi_x5_mobile"),
    ],
)
def test_preflight_rejects_unavailable_sandbox(health, caps, message):
    env = Mock()
    env.health.return_value = health
    env.capabilities.return_value = caps
    with pytest.raises(RuntimeError, match=message):
        wondersim.check_sandbox(env, TRACE)
    env.create_session.assert_not_called()
    env.close_session.assert_not_called()


@pytest.mark.parametrize("renderer", [None, "newton_warp"])
def test_docker_previews_match(monkeypatch, tmp_path, capsys, renderer):
    args = ["--image", "wondersim:sample", "--dry-run", "--gpu", "2"]
    if renderer:
        args.extend(["--renderer", renderer])
    for name in ("wspkg-dir", "robots-dir", "cache-dir", "shared-assets"):
        path = tmp_path / name
        path.mkdir()
        args.extend([f"--{name}", str(path)])
    monkeypatch.setattr(sys, "argv", ["wondersim.py", *args])
    wondersim.main()
    preview = capsys.readouterr().out.strip()
    assert "docker run -d" in preview and "--gpus device=2" in preview
    assert "--env_cfg_type pi_x5_mobile" in preview
    assert "--renderer " + (renderer or "ovrtx") in preview
    assert "noexec,nosuid,size=8g" in preview
    monkeypatch.setattr(sys, "argv", ["docker_rollouts.py", *args])
    docker_rollouts.main()
    assert capsys.readouterr().out.splitlines()[-1].strip() == preview


def test_managed_docker_launch_and_cleanup(monkeypatch, tmp_path, capsys):
    # Only replace the Docker CLI. The SDK checks readiness and authenticates over RPC.
    docker, state = _create_fake_docker_cli(tmp_path)
    monkeypatch.setenv("PATH", str(docker.parent), prepend=os.pathsep)
    trace = tmp_path / "trace.json"
    # The fake image serves a two-arm robot without grippers.
    pose = [0.3, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]
    actions = [{"left_arm": {"ee_pose": pose}, "right_arm": {"ee_pose": pose}}] * 2
    trace.write_text(json.dumps({**TRACE, "task_name": "align_blocks", "actions": actions}))
    monkeypatch.setattr(sys, "argv", [
        "wondersim.py", "--image", "wondersim:sample", "--run", "--trace", str(trace), "--startup-timeout", "15",
    ])
    wondersim.main()
    output = capsys.readouterr().out
    assert "WonderSim ready" in output and "Steps 2" in output
    assert len(list(state.glob("*.removed"))) == 1
    assert not Path((state / "env_file_path.txt").read_text()).exists()


def test_docker_uses_the_recorded_robot_and_stops_on_done(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SANDBOX_URL", "ws://unused")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wondersim.py",
            "--image",
            "registry/wondersim:test-ovrtx",
            "--run",
            "--robots-dir",
            str(tmp_path),
            "--renderer",
            "ovrtx",
        ],
    )
    with patch.object(wondersim, "open_docker") as launch:
        env = launch.return_value.__enter__.return_value
        env.health.return_value = {"ready": True}
        env.capabilities.return_value = {"task_ids": [TRACE["task_name"]]}
        env.action_spec = SAMPLE_SPEC["metadata"]["action_spec"]
        env.get_obs.return_value = {"observations": [{"state": HOLD_STATE, "instruction": "test", "vision": {}}]}
        env.take_action.return_value = {"observations": [{}], "dones": [True], "rewards": [1.0]}
        env.finish.return_value = {"scores": [0.25], "goal_success": [False], "step_counts": [1]}
        with pytest.raises(SystemExit) as result:
            wondersim.main()
    assert result.value.code == 2
    assert "Score 0.25" in capsys.readouterr().out
    cfg = launch.call_args.args[0]
    robot = cfg.extra_args[cfg.extra_args.index("--env_cfg_type") + 1]
    assert robot == env.create_session.call_args.kwargs["env_cfg_type"] == "pi_x5_mobile"
    assert cfg.volumes[str(tmp_path)] == "/opt/wondersim/builtin_shared_assets/Robots:ro"
    assert cfg.tmpfs_size == "8g"
    env.take_action.assert_called_once()
    (sent,) = env.take_action.call_args.args[0]
    _assert_replayed(sent, TRACE["actions"][0])
    env.close_session.assert_called_once()


def test_cleanup_only_after_session_creation():
    env = Mock()
    env.create_session.side_effect = SandboxError(ErrorCode.SLOT_BUSY, "busy")
    with pytest.raises(SandboxError, match="busy"):
        wondersim.run_episode(env, TRACE)
    env.close_session.assert_not_called()

    env.create_session.side_effect = None
    env.action_spec = SAMPLE_SPEC["metadata"]["action_spec"]
    env.get_obs.return_value = {"observations": [{"state": "initial", "instruction": "test", "vision": {}}]}
    env.take_action.side_effect = SandboxError(ErrorCode.ENV_TIMEOUT, "simulation timeout")
    policy = Mock(return_value={"right_ee": {"joint_state": [1.0]}})
    with pytest.raises(SandboxError, match="simulation timeout"):
        wondersim.run_episode(env, TRACE, policy=policy)
    policy.assert_called_once_with(env.get_obs.return_value["observations"][0])
    env.take_action.assert_called_once_with([policy.return_value])
    env.finish.assert_not_called()
    env.close_session.assert_called_once()


@pytest.mark.parametrize("persistent", [False, True])
async def test_docker_rollout_controls_both_slots(monkeypatch, capsys, persistent):
    from robosandbox_api import connect_rpc

    with DemoSourceRobotEnv() as env:
        server = RpcEnvServer(env, ServerConfig(port=0, auth_token="test-token"))
        await server.start()
        try:
            argv = ["docker_rollouts.py", "--image", "wondersim:sample"]
            with patch.object(docker_rollouts, "open_docker") as managed, patch.object(
                docker_rollouts, "start_docker"
            ) as start:
                client = connect_rpc(server.url, auth_token="test-token")
                if persistent:
                    argv.append("--persistent")
                    start.return_value.__enter__.return_value.connect.return_value = client
                else:
                    managed.return_value = client
                monkeypatch.setattr(sys, "argv", argv)
                await asyncio.to_thread(docker_rollouts.main)
            assert env.health()["active_session_id"] is None
            assert "Executed [True, True]" in capsys.readouterr().out
        finally:
            await server.stop()


async def test_hold_uses_custom_recording_seed_and_budget(tmp_path, monkeypatch, capsys):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({**TRACE, "seed": 63, "actions": TRACE["actions"][:2]}))
    monkeypatch.delenv("TOKEN_FILE", raising=False)
    with SampleServer() as env:
        server = RpcEnvServer(env, ServerConfig(port=0))
        await server.start()
        try:
            monkeypatch.setattr(sys, "argv", ["wondersim.py", "--url", server.url, "--trace", str(trace), "--hold"])
            with (
                patch.object(env, "_on_reset", wraps=env._on_reset) as reset,
                patch.object(env, "_on_take_action", wraps=env._on_take_action) as take_action,
            ):
                await asyncio.to_thread(wondersim.main)
                assert reset.call_args.args[1]["seeds"] == [63]
                assert take_action.call_count == 2
                for call in take_action.call_args_list:
                    action = call.args[1][0]
                    for arm in ("left_arm", "right_arm"):
                        np.testing.assert_array_equal(action[arm]["joint_state"], np.zeros(6))
            assert "Steps 2" in capsys.readouterr().out
            assert env.health()["active_session_id"] is None
        finally:
            await server.stop()
