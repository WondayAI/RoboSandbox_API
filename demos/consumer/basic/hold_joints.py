"""Run a single episode in process. Replace policy() with your controller."""

import sys
from pathlib import Path

from robosandbox_api import hold_action, open_source

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.provider.mock_robot import DemoSourceRobotEnv


def policy(obs, action_spec):
    # Absolute targets read from the same state paths: action/left_arm/joint_state
    # holds state/left_arm/joint_state.
    return hold_action(obs, action_spec)


def main():
    with open_source(DemoSourceRobotEnv) as env:
        env.create_session(tasks="align_blocks", action_type="joint", num_envs=1, max_steps=4)
        try:
            env.reset(seeds=[42])
            obs = env.get_obs()["observations"][0]
            print(obs["instruction"])
            while True:
                result = env.take_action([policy(obs, env.action_spec)])
                if result["dones"][0]:
                    break
                obs = env.get_obs()["observations"][0]
            print("Scores", env.finish()["scores"])
        finally:
            env.close_session()


if __name__ == "__main__":
    main()
