"""Send a sequence of actions to one slot and read the resulting snapshot."""

import sys
from pathlib import Path

from robosandbox_api import open_source

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.provider.mock_robot import DemoSourceRobotEnv

if __name__ == "__main__":
    with open_source(DemoSourceRobotEnv) as env:
        env.create_session(tasks="align_blocks", action_type="joint", num_envs=1, max_steps=4)
        try:
            obs = env.reset(seeds=[42])["observations"][0]
            keys = env.task_specs[0]["action_schema"]["keys"]
            hold = {key: obs["state"][key] for key in keys}
            # Outer list indexes slots, inner list indexes time.
            result = env.step_chunk([[hold, hold, hold]])
            print("Executed steps", result["executed_steps"])
            print("Current steps", env.observe()["step_counts"])
            print("Scores", env.finish()["scores"])
        finally:
            env.close_session()
