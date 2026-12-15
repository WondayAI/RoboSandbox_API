"""Run a single episode in process. Replace policy() with your controller."""

import sys
from pathlib import Path

from robosandbox_api import open_source

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.provider.mock_robot import DemoSourceRobotEnv


def policy(obs, keys):
    # This robot's joint targets share names and units with its joint readings.
    return {key: obs["state"][key] for key in keys}


def main():
    with open_source(DemoSourceRobotEnv) as env:
        env.create_session(tasks="align_blocks", action_type="joint", num_envs=1, max_steps=4)
        try:
            obs = env.reset(seeds=[42])["observations"][0]
            keys = env.task_specs[0]["action_schema"]["keys"]
            print(obs["instruction"])
            while True:
                result = env.step([policy(obs, keys)])
                if result["dones"][0]:
                    break
                obs = result["observations"][0]
            print("Scores", env.finish()["scores"])
        finally:
            env.close_session()


if __name__ == "__main__":
    main()
