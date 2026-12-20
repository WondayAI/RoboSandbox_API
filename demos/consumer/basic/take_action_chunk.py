"""Send a sequence of actions to one slot and read the execution counts."""

import sys
from pathlib import Path

from robosandbox_api import hold_action, open_source

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.provider.mock_robot import DemoSourceRobotEnv

if __name__ == "__main__":
    with open_source(DemoSourceRobotEnv) as env:
        env.create_session(tasks="align_blocks", action_type="joint", num_envs=1, max_steps=4)
        try:
            env.reset(seeds=[42])
            obs = env.get_obs()["observations"][0]
            hold = hold_action(obs, env.action_spec)
            # Outer list indexes slots, inner list indexes time.
            result = env.take_action_chunk([[hold, hold, hold]])
            print("Executed steps", result["executed_steps"])
            print("Current steps", result["step_counts"])
            print("Scores", env.finish()["scores"])
        finally:
            env.close_session()
