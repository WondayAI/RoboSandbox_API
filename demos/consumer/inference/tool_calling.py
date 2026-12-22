"""Give the initialized task to the harness once, then let the examiner score it."""

import asyncio
import sys
from pathlib import Path

from robosandbox_api import open_source
from robosandbox_api.access import exam_view

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.common.robot_harness import Agent, MockModel
from demos.provider.mock_robot import DemoSourceRobotEnv


async def main():
    agent = Agent(MockModel())
    with open_source(DemoSourceRobotEnv) as env:
        env.create_session(tasks="align_blocks", max_steps=4)
        try:
            episode = env.reset(seeds=[42])
            with exam_view(env=env) as view:
                print("Task", view.instructions[0])
                result = await agent.run(view, episode_id=episode["episode_id"])
            print("Tools", " -> ".join(result.tool_trace))
            print("Stopped", result.stop_reason)
            print("Examiner scores", env.finish()["scores"])
        finally:
            env.close_session()


if __name__ == "__main__":
    asyncio.run(main())
