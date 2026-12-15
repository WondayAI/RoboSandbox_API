"""Exercise the WonderSim quick start without a simulator or Docker daemon."""

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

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

    def describe_task(self, task_name, env_cfg_type=None, *, action_type=None):
        assert (task_name, env_cfg_type, action_type) == (TRACE["task_name"], "pi_x5_mobile", "ee")
        return {"task_name": task_name, "instruction": "Sample task", "cameras": ["cam_head"]}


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
                patch.object(env, "_on_step", wraps=env._on_step) as step,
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
                assert [call.args[1][0] for call in step.call_args_list] == TRACE["actions"]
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
    trace.write_text(json.dumps({**TRACE, "task_name": "align_blocks", "actions": TRACE["actions"][:2]}))
    monkeypatch.setattr(wondersim, "TRACE", trace)
    monkeypatch.setattr(sys, "argv", ["wondersim.py", "--image", "wondersim:sample", "--run", "--startup-timeout", "15"])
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
        env.describe_task.return_value = {}
        env.reset.return_value = {"observations": [{}]}
        env.step.return_value = {"observations": [{}], "dones": [True], "rewards": [1.0]}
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
    env.step.assert_called_once_with([TRACE["actions"][0]])
    env.close_session.assert_called_once()


def test_cleanup_only_after_session_creation():
    env = Mock()
    env.create_session.side_effect = SandboxError(ErrorCode.SLOT_BUSY, "busy")
    with pytest.raises(SandboxError, match="busy"):
        wondersim.run_episode(env, TRACE)
    env.close_session.assert_not_called()

    env.create_session.side_effect = None
    env.reset.return_value = {"observations": [{"state": "initial"}]}
    env.step.side_effect = SandboxError(ErrorCode.ENV_TIMEOUT, "simulation timeout")
    policy = Mock(return_value={"right_ee_aperture": 1.0})
    with pytest.raises(SandboxError, match="simulation timeout"):
        wondersim.run_episode(env, TRACE, policy=policy)
    policy.assert_called_once_with({"state": "initial"})
    env.step.assert_called_once_with([policy.return_value])
    env.finish.assert_not_called()
    env.close_session.assert_called_once()
