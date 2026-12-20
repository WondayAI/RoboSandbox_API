"""Start WonderSim with --image or connect with --url. Add --run to replay one episode."""

import argparse
import json
import os
import sys
from pathlib import Path

from robosandbox_api import SandboxError, connect_rpc, iter_fields, open_docker

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from demos.common.docker_launch import (
    add_docker_args,
    build_wondersim_config,
    preview_command,
)
from demos.common.robot_harness.actions import make_action

TRACE = Path(__file__).parent / "expert_replay" / "assets" / "sample_211_pi_x5_ee_trace.json"
REQUEST_TIMEOUT_S = 1200  # The first simulation call may need to load a large scene.


def run_episode(env, trace, policy=None):
    """Use the recording by default, or supply a function that maps one observation to an action.

    A recorded step moves one arm. The other fields hold their current readings.
    """
    print("Creating a session and loading the scene...", flush=True)
    session = env.create_session(
        tasks=trace["task_name"],
        env_cfg_type=trace["env_cfg_type"],
        num_envs=1,
        image_encoding="jpeg",
        reward_mode="sparse",
        max_steps=len(trace["actions"]),
        terminate_on_success=True,
        force=False,
    )
    try:
        spec = (session.get("task_specs") or [{}])[0] if isinstance(session, dict) else {}
        metadata = spec.get("metadata") or {}
        print("Instruction", spec.get("instruction") or trace["task_name"])
        print("Cameras", list(metadata.get("camera_spec") or {}))
        print("Action fields", [f"{p}/{f}" for p, f, _ in iter_fields(metadata.get("action_spec"))])
        env.reset(seeds=[trace["seed"]])
        print("Running up to", len(trace["actions"]), "steps.", flush=True)
        for step, recorded_action in enumerate(trace["actions"], start=1):
            obs = env.get_obs()["observations"][0]
            action = make_action(obs, env.action_spec, action=recorded_action) if policy is None else policy(obs)
            result = env.take_action([action])
            if result["dones"][0]:
                break
            if step % 50 == 0:
                print("Completed", step, "steps", flush=True)
        return env.finish()
    finally:
        # Only a successful create_session() gives this client a session to close.
        env.close_session()


def check_sandbox(env, trace):
    """Check the task and robot before reserving a slot."""
    health = env.health()
    if not health.get("ok", True) or not health.get("ready", True):
        raise RuntimeError("WonderSim is not ready. Check the service before retrying.")
    caps = env.capabilities()
    print("WonderSim ready. Available tasks", len(caps.get("task_ids", [])), flush=True)
    if health.get("active_session_id") or caps.get("active_session_id"):
        raise RuntimeError("This instance already has a session. Choose an idle instance.")

    task, robot = trace["task_name"], trace["env_cfg_type"]
    if task not in caps.get("task_ids", []):
        raise RuntimeError(f"Task {task} is unavailable. Check the mounted WonderSim task packages.")
    if caps.get("available_env_cfgs") and robot not in caps["available_env_cfgs"]:
        raise RuntimeError(f"This sample needs {robot}. Check the service robot configuration.")
    if caps.get("supported_reward_modes") and "sparse" not in caps["supported_reward_modes"]:
        raise RuntimeError("This sample needs sparse rewards.")
    if caps.get("supported_image_encodings") and "jpeg" not in caps["supported_image_encodings"]:
        raise RuntimeError("This sample needs JPEG camera support.")


def connect_to_service(args):
    from adapters.wondersim import WonderSimRpcEnv

    token = args.token_file.read_text(encoding="utf-8").strip() if args.token_file else None
    if token == "":
        raise ValueError("The control credential file is empty.")
    return connect_rpc(
        args.url,
        auth_token=token,
        request_timeout_s=REQUEST_TIMEOUT_S,
        env_cls=WonderSimRpcEnv,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--url", default=os.getenv("SANDBOX_URL"), help="WonderSim WebSocket URL (SANDBOX_URL)")
    target.add_argument("--image", help="Start a local WonderSim container and remove it on exit")
    parser.add_argument(
        "--token-file", type=Path, default=os.getenv("TOKEN_FILE"), help="RPC credential file (TOKEN_FILE)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Replay one episode after the service check")
    mode.add_argument("--dry-run", action="store_true", help="Preview --image and its mounts without starting Docker")
    add_docker_args(parser.add_argument_group("Docker"))
    args = parser.parse_args()
    if args.dry_run and not args.image:
        parser.error("--dry-run requires --image.")
    if not args.url and not args.image:
        parser.error("Set SANDBOX_URL, pass --url or start a container with --image.")

    trace = json.loads(TRACE.read_text(encoding="utf-8"))
    if args.image is not None:
        config = build_wondersim_config(args, env_cfg_type=trace["env_cfg_type"])
        if args.dry_run:
            print(preview_command(config))
            return
        print("Starting WonderSim with Docker...", flush=True)
        from adapters.wondersim import WonderSimRpcEnv

        sandbox = open_docker(
            config,
            request_timeout_s=REQUEST_TIMEOUT_S,
            env_cls=WonderSimRpcEnv,
        )
    else:
        sandbox = connect_to_service(args)

    print("Task", trace["task_name"], "Robot", trace["env_cfg_type"], "Seed", trace["seed"], flush=True)
    with sandbox as env:
        check_sandbox(env, trace)
        if not args.run:
            print("Check passed. Add --run to replay the episode.")
            return
        report = run_episode(env, trace)
        print("Steps", report["step_counts"][0])
        print("Score", report["scores"][0])
        print("Goal reached", report["goal_success"][0])
        if not report["goal_success"][0]:
            raise SystemExit(2)


if __name__ == "__main__":
    try:
        main()
    except SandboxError as exc:
        raise SystemExit(f"{exc.code.value} (retryable={exc.retryable}): {exc}") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
