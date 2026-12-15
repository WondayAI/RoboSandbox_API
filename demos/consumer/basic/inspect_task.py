"""Look up action and observation formats before and after creating a session."""

import sys
from pathlib import Path
from pprint import pprint

from robosandbox_api import open_source

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.provider.mock_robot import DemoSourceRobotEnv

if __name__ == "__main__":
    with open_source(DemoSourceRobotEnv) as env:
        print("Tasks", env.capabilities()["task_ids"])
        spec = env.describe_task("align_blocks", action_type="ee")
        pprint(spec["action_schema"])
        pprint(spec.get("observation_schema", {}))

        env.create_session(tasks=["align_blocks", "cover_blocks"], action_type="joint")
        try:
            for spec in env.task_specs:
                print(spec["task_name"], spec["action_schema"]["keys"])
        finally:
            env.close_session()
