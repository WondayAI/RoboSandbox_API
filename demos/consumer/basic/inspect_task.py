"""Look up observation and action formats, the robot and the calls before and during a session."""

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
        pprint(spec["metadata"]["action_spec"])
        pprint(spec["metadata"]["state_spec"])

        env.create_session(tasks=["align_blocks", "cover_blocks"], action_type="joint")
        try:
            for spec in env.task_specs:
                print(spec["task_name"], list(spec["metadata"]["action_spec"]))
            robot = env.get_robot_description()
            for row in robot["control_mapping"]:
                print(row["path"], row.get("joints") or row.get("link", ""))
            # get_doc() explains every field, frame and call as Markdown.
            print(env.get_doc().splitlines()[0])
        finally:
            env.close_session()
