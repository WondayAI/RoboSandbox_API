"""A trusted in-process policy receives only the limited session interface."""

import sys
from pathlib import Path

from robosandbox_api import open_source
from robosandbox_api.access import exam_view

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.provider.mock_robot import DemoSourceRobotEnv


def candidate(view):
    print("Task", view.instructions[0])
    keys = view.task_specs[0]["action_schema"]["keys"]
    while not view.is_done:
        obs = view.get_obs()[0]
        view.step([{key: obs["state"][key] for key in keys}])


if __name__ == "__main__":
    with open_source(DemoSourceRobotEnv) as env:
        env.create_session(tasks="align_blocks", action_type="joint", max_steps=4)
        try:
            env.reset(seeds=[42])
            with exam_view(env=env) as view:
                candidate(view)
            print("Examiner scores", env.finish()["scores"])
        finally:
            env.close_session()
