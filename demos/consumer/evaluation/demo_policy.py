"""Run a batch policy on the mock robot with only the base SDK installed."""

import argparse
import sys
from pathlib import Path

from robosandbox_api import check_action, decode_obs_images, hold_action, open_source
from robosandbox_api.access import SessionLink, link_session


class DemoPolicy:
    """Hold the latest pose for a short sequence of steps on each robot."""

    def __init__(self, action_spec, action_horizon=2):
        if type(action_horizon) is not int or action_horizon < 1:
            raise ValueError("action_horizon must be a positive integer")
        self.action_spec = action_spec
        self.action_horizon = action_horizon
        self.observations = {}

    def reset(self):
        self.observations.clear()

    def update_obs(self, observations, env_ids):
        self.observations = dict(zip(env_ids, observations, strict=True))

    def get_action(self, env_ids):
        return [
            [hold_action(self.observations[i], self.action_spec) for _ in range(self.action_horizon)]
            for i in env_ids
        ]


def validate_chunks(chunks, env_ids, action_spec):
    """Check the entire prediction before sending its first action."""
    if not isinstance(chunks, (list, tuple)) or len(chunks) != len(env_ids):
        raise ValueError("Expected one action chunk per active slot")
    if any(not isinstance(chunk, (list, tuple)) or not chunk for chunk in chunks):
        raise ValueError("Each slot needs a nonempty action sequence")
    horizon = len(chunks[0])
    if any(len(chunk) != horizon for chunk in chunks):
        raise ValueError("All action chunks must have the same length")
    for chunk in chunks:
        for action in chunk:
            check_action(action, action_spec)
    return horizon


def eval_episode(view: SessionLink, policy: DemoPolicy):
    """Drive one episode with a shared action spec and no slot refills."""
    policy.reset()
    action_spec = view.action_spec
    by_id = {}
    step = horizon = 0
    while env_ids := view.active_env_ids:
        observations = view.get_obs(env_ids=env_ids)["observations"]
        policy.update_obs(decode_obs_images(observations), env_ids)
        if step == horizon:
            chunks = policy.get_action(env_ids)
            horizon = validate_chunks(chunks, env_ids, action_spec)
            by_id = dict(zip(env_ids, chunks, strict=True))
            step = 0
        elif any(i not in by_id for i in env_ids):
            raise RuntimeError("A new slot joined during an action chunk")

        # A slot can finish between predictions. Keep the remaining IDs stable.
        actions = [by_id[i][step] for i in env_ids]
        result = view.take_action(actions, env_ids=env_ids)
        if not all(result["executed"][i] for i in env_ids):
            raise RuntimeError("An active slot skipped its action")
        step += 1
        print(f"Chunk step {step}/{horizon}  env_ids={env_ids}  counts={result['step_counts']}")


def main():
    # Only the local examiner needs the example provider from this checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from demos.provider.mock_robot import DemoSourceRobotEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--image-encoding", choices=("raw", "jpeg"), default="raw",
                        help="Use jpeg to test RGB decoding with the optional RPC dependencies")
    parser.add_argument("--action-horizon", type=int, default=2)
    parser.add_argument("--stagger", action="store_true", help="Give slot 1 a one-step head start")
    args = parser.parse_args()
    if args.action_horizon < 1:
        parser.error("--action-horizon must be positive")
    if args.stagger and args.num_envs < 2:
        parser.error("--stagger requires at least two slots")

    # The examiner owns the session, seeds and final score.
    with open_source(DemoSourceRobotEnv) as env:
        session = env.create_session(
            tasks="align_blocks",
            num_envs=args.num_envs,
            image_encoding=args.image_encoding,
            max_steps=4,
            auto_reset=False,
            terminate_on_success=False,
        )
        try:
            env.reset(seeds=list(range(session["num_envs"])))
            if args.stagger:
                # This mock supports independent steps. Do this before opening the link.
                obs = env.get_obs(env_ids=[1])["observations"][0]
                env.take_action([hold_action(obs, env.action_spec)], env_ids=[1])

            with link_session(env=env) as view:
                spec = view.task_specs[0]
                print(spec["bench_name"], spec["task_name"], spec["env_cfg_type"])
                eval_episode(view, DemoPolicy(view.action_spec, args.action_horizon))
            print("Examiner scores", env.finish()["scores"])
        finally:
            env.close_session()


if __name__ == "__main__":
    main()
