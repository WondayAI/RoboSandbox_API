"""Give the initialized task to the harness once, then let the examiner score it."""

import asyncio
import sys
from pathlib import Path

from robosandbox_api import open_source
from robosandbox_api.access import exam_view

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.common.robot_harness import Harness, MockReActModel, build_context
from demos.provider.mock_robot import DemoSourceRobotEnv


async def main():
    harness = Harness(MockReActModel(action_turns=2))
    with open_source(DemoSourceRobotEnv) as env:
        env.create_session(tasks="align_blocks", action_type="joint", max_steps=4)
        try:
            env.reset(seeds=[42])
            with exam_view(env=env) as view:
                ctx = build_context(view)
                result = await harness.run_turn(ctx)
            print("Task", result.instruction)
            print("Tools", " -> ".join(call["tool"] for call in result.tool_trace))
            print("Stopped", result.stop_reason)
            print("Examiner scores", env.finish()["scores"])
        finally:
            env.close_session()


if __name__ == "__main__":
    asyncio.run(main())
