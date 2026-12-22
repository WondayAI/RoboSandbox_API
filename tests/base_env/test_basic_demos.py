"""Run the entry points as documented, without a simulator, GPU or Docker daemon."""

import asyncio
import importlib
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from demos.provider.mock_robot import DemoSourceRobotEnv
from demos.provider.reach_target import ReachTargetEnv
from robosandbox_api import ErrorCode, RpcEnvServer, SandboxError, ServerConfig

ROOT = Path(__file__).resolve().parents[2]


def run_demo(script, *args):
    result = subprocess.run(
        [sys.executable, "-B", f"demos/{script}", *args],
        cwd=ROOT,
        capture_output=True,
        check=False,
        text=True,
        timeout=40,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_first_episode_compares_reaching_and_holding():
    moving = run_demo("consumer/first_episode.py")
    assert moving.splitlines() == [
        "Start 0 cm, target 3 cm",
        "Move +1 cm -> position 1 cm",
        "Move +1 cm -> position 2 cm",
        "Move +1 cm -> position 3 cm",
        "Target reached True",
        "Score 1.0",
    ]
    holding = run_demo("consumer/first_episode.py", "--hold")
    assert holding.count("Move +0 cm -> position 0 cm") == 5
    assert "Target reached False\nScore 0.0" in holding


def test_demo_policy_cli_reports_remaining_slots_and_full_counts():
    output = run_demo("consumer/evaluation/demo_policy.py", "--stagger")
    assert output.splitlines()[-3:] == [
        "Chunk step 1/2  env_ids=[0, 1, 2]  counts=[3, 4, 3]",
        "Chunk step 2/2  env_ids=[0, 2]  counts=[4, 4, 4]",
        "Examiner scores [1.0, 1.0, 1.0]",
    ]


def _move(cm):
    return {"arm": {"joint_state": [cm / 100]}}


def test_slider_reset_limits_and_cached_first_frame():
    with ReachTargetEnv() as env:
        env.create_session(tasks="reach_target", max_steps=4)
        result = env.reset(max_steps=2)
        assert result["max_steps_per_env"] == [2] and result["seeds"] == []
        initial = env.get_obs()["observations"][0]
        initial["state"]["arm"]["joint_state"][0] = 9.0
        assert env.get_obs()["observations"][0]["state"]["arm"]["joint_state"] == [0.0]
        env.take_action([_move(1)])
        assert env.get_obs()["step_counts"] == [1]
        assert env.reset()["max_steps_per_env"] == [4]


def test_slider_keeps_success_until_reset_in_a_fixed_length_episode():
    with ReachTargetEnv() as env:
        env.create_session(tasks="reach_target", max_steps=4)
        env.reset()
        for move in [1, 1, 1]:
            assert env.take_action([_move(move)])["dones"] == [False]
        assert env.score()["scores"] == [1.0]
        final = env.take_action([_move(-1)])
        assert env.get_obs()["observations"][0]["state"]["arm"]["joint_state"] == pytest.approx([0.02])
        assert final["dones"] == [True]
        assert env.finish()["goal_success"] == [True]
        env.reset()
        assert env.score()["scores"] == [0.0]
        for bad in (_move(3), {"delta_cm": [1]}, [0.01]):
            with pytest.raises(SandboxError) as error:
                env.take_action([bad])
            assert error.value.code == ErrorCode.INVALID_ACTION


def test_slime_recipe_points_to_importable_demo_hooks():
    recipe = ROOT / "demos/consumer/rl/slime_recipe.yaml"
    hooks = yaml.safe_load(recipe.read_text())
    for key in ("custom_generate_function_path", "custom_rm_path"):
        module_name, function_name = hooks[key].rsplit(".", 1)
        assert callable(getattr(importlib.import_module(module_name), function_name))


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("consumer/basic/hold_joints.py", "Scores [1.0]"),
        ("consumer/basic/inspect_task.py", "cover_blocks"),
        ("consumer/basic/take_action_chunk.py", "Executed steps [3]"),
        ("consumer/evaluation/local_exam.py", "Examiner scores [1.0]"),
        ("consumer/evaluation/examiner.py", "Candidate steps [2]\nExaminer scores [0.5]"),
        ("consumer/inference/run_inference.py", '"stop_reason": "agent_finish"'),
        ("consumer/rl/parallel_rollouts.py", "succeeded=6/6"),
        ("consumer/rl/slime_rollout.py", "Reward 1.0 Assistant tokens"),
        ("consumer/deployment/rpc_sessions.py", "Executed [True, True]"),
        (
            "consumer/inference/tool_calling.py",
            "Stopped agent_finish\nExaminer scores [0.5]",
        ),
    ],
)
def test_offline_examples(script, expected):
    assert expected in run_demo(script)


async def test_rpc_example_with_control_token(tmp_path):
    token = tmp_path / "secret"
    token.write_text("demo-control-secret\n")
    with DemoSourceRobotEnv() as env:
        config = ServerConfig(port=0, auth_token="demo-control-secret")
        server = RpcEnvServer(env, config)
        await server.start()
        try:
            output = await asyncio.to_thread(
                run_demo, "consumer/basic/connect_rpc.py", "--url", server.url, "--token-file", str(token)
            )
            assert "Scores [1.0]" in output
            assert "demo-control-secret" not in output
        finally:
            await server.stop()


def test_docker_and_replay_entry_points_without_external_services():
    assert "--image" in run_demo("consumer/basic/inspect_docker.py", "--help")
    preview = run_demo("consumer/deployment/docker_rollouts.py", "--dry-run")
    assert "docker run" in preview
    assert "<your-registry>/wondersim:<version>-ovrtx" in preview
    assert "--renderer ovrtx" in preview
    assert "/tmp:rw,noexec,nosuid,size=8g" in preview
    assert "--env_cfg_type pi_x5_mobile" in preview
    assert "--trace" in run_demo("consumer/wondersim.py", "--help")


def test_wondersim_preview_mounts_external_robots_read_only(tmp_path):
    robots = tmp_path / "Robots"
    robots.mkdir()
    preview = run_demo(
        "consumer/deployment/docker_rollouts.py",
        "--dry-run", "--image", "registry/wondersim:sample-ovrtx",
        "--wspkg-dir", str(tmp_path), "--robots-dir", str(robots),
        "--renderer", "ovrtx", "--env-cfg-type", "dual_yam",
    )
    assert f"{tmp_path.resolve()}:/wondersim:ro" in preview
    assert f"{robots.resolve()}:/opt/wondersim/builtin_shared_assets/Robots:ro" in preview
    assert "--renderer ovrtx" in preview
    assert "/tmp:rw,noexec,nosuid,size=8g" in preview
    assert "--env_cfg_type dual_yam" in preview


def test_local_pool_runs_the_requested_task():
    script = "consumer/rl/parallel_rollouts.py"
    output = run_demo(script, "--task", "cover_blocks", "--rollouts", "1", "--steps", "2")
    assert "cover_blocks 0" in output and "steps 2" in output
    result = subprocess.run(
        [sys.executable, f"demos/{script}", "--task", "unknown_task", "--rollouts", "1"],
        cwd=ROOT, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode != 0
    assert "unknown task: unknown_task" in result.stderr


async def test_rpc_inference_preserves_existing_session():
    with DemoSourceRobotEnv() as env:
        server = RpcEnvServer(env, ServerConfig(port=0))
        await server.start()
        try:
            session = env.create_session(tasks="align_blocks")
            result = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "demos/consumer/inference/run_inference.py", "--provider", "rpc", "--url", server.url],
                cwd=ROOT, capture_output=True, text=True, timeout=20,
            )
            assert result.returncode != 0 and "active session" in result.stderr
            assert env.health()["active_session_id"] == session["session_id"]
        finally:
            await server.stop()
