"""Run one tool-calling episode on the mock robot, a local simulator or an RPC service."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from demos.common.robot_harness import Agent, MockModel
from demos.common.robot_harness.sglang import SGLangModel
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api.access import exam_view


async def run_infer_episode(
    env, *, model, task_name, env_cfg_type=None, image_encoding="jpeg", seed=1001, max_steps=20, max_turns=6
):
    agent = Agent(model, max_turns)
    env.create_session(
        tasks=task_name,
        env_cfg_type=env_cfg_type,
        num_envs=1,
        image_encoding=image_encoding,
        max_steps=max_steps,
    )
    try:
        episode = env.reset(seeds=[seed])
        with exam_view(env=env) as view:
            result = await agent.run(view, episode_id=episode["episode_id"])
        report = env.finish()
    finally:
        env.close_session()

    return {
        "task": task_name,
        "seed": seed,
        "tools": result.tool_trace,
        "stop_reason": result.stop_reason,
        "steps": report["step_counts"][0],
        "score": report["scores"][0],
        "goal_success": report["goal_success"][0],
    }


def open_env(args):
    if args.provider == "source":
        return DemoSourceRobotEnv()
    if args.provider == "robotwin":
        from adapters.robotwin import RoboTwinEnv

        return RoboTwinEnv(task_config=args.task_config)
    if args.provider == "robodojo":
        from adapters.robodojo import RoboDojoEnv

        return RoboDojoEnv(assets_root=args.assets_root, device_id=args.gpu)

    from robosandbox_api import connect_rpc

    token = args.token_file.read_text().strip() if args.token_file else None
    return connect_rpc(args.url, auth_token=token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("source", "robotwin", "robodojo", "rpc"), default="source")
    parser.add_argument("--task", help="Defaults to the first task advertised by the provider")
    parser.add_argument("--env-cfg-type", help="Leave unset to use the simulator's robot configuration")
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--output", type=Path, help="Write the episode report as JSON")
    parser.add_argument("--task-config", default="demo_clean", help="RoboTwin task config")
    parser.add_argument("--assets-root", type=Path, help="RoboDojo assets directory")
    parser.add_argument("--gpu", type=int, default=0, help="RoboDojo GPU index")
    parser.add_argument("--url", help="RPC service URL")
    parser.add_argument("--token-file", type=Path, help="RPC credential file")
    parser.add_argument("--sglang-url", help="Use a running SGLang model instead of the scripted policy")
    parser.add_argument("--model-dir", help="SGLang tokenizer and image processor checkpoint")
    args = parser.parse_args()

    if args.provider == "rpc" and not args.url:
        parser.error("--provider rpc requires --url")
    if args.provider != "rpc" and (args.url or args.token_file):
        parser.error("--url and --token-file require --provider rpc")
    if bool(args.sglang_url) != bool(args.model_dir):
        parser.error("pass --sglang-url and --model-dir together")
    if args.sglang_url:
        model = SGLangModel(
            router_url=args.sglang_url,
            model_dir=args.model_dir,
            default_sampling_params={"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 1024},
        )
    else:
        model = MockModel()

    with open_env(args) as env:
        task = args.task or env.capabilities()["task_ids"][0]
        report = asyncio.run(
            run_infer_episode(
                env,
                model=model,
                task_name=task,
                env_cfg_type=args.env_cfg_type,
                seed=args.seed,
                max_steps=args.max_steps,
                max_turns=args.max_turns,
            )
        )
    output = json.dumps(report, indent=2, allow_nan=False)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")


if __name__ == "__main__":
    main()
