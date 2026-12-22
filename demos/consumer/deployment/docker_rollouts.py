"""Run two WonderSim slots in a managed container or share it with a candidate."""

import argparse
import sys
from pathlib import Path

from robosandbox_api import hold_action, open_docker, start_docker
from robosandbox_api.access import exam_view, issue_token

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.common.docker_launch import add_docker_args, build_wondersim_config, preview_command


def step(view):
    observations = view.get_obs()["observations"]
    actions = [hold_action(obs, view.action_spec) for obs in observations]
    print("Executed", view.take_action(actions)["executed"])


def run_episode(env, args):
    task = args.task or env.capabilities()["task_ids"][0]
    env.create_session(tasks=task, env_cfg_type=args.env_cfg_type, num_envs=2, max_steps=1)
    try:
        env.reset(seeds=[100, 101])
        if args.persistent:
            # A second connection can act on this episode with a limited grant.
            with exam_view(auth=issue_token(env)) as candidate:
                step(candidate)
        else:
            step(env)
        print(task, "Scores", env.finish()["scores"])
    finally:
        env.close_session()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image")
    parser.add_argument("--dry-run", action="store_true", help="Preview the launch command")
    parser.add_argument("--persistent", action="store_true", help="Connect an examiner and a candidate")
    parser.add_argument("--task")
    parser.add_argument("--env-cfg-type", default="pi_x5_mobile")
    add_docker_args(parser)
    args = parser.parse_args()
    if args.image is None:
        if not args.dry_run:
            parser.error("--image is required to start a container")
        args.image = "<your-registry>/wondersim:<version>-ovrtx"
    config = build_wondersim_config(args, env_cfg_type=args.env_cfg_type)
    if args.dry_run:
        print(preview_command(config))
    elif args.persistent:
        with start_docker(config) as sandbox, sandbox.connect() as examiner:
            run_episode(examiner, args)
    else:
        with open_docker(config) as env:
            run_episode(env, args)


if __name__ == "__main__":
    main()
