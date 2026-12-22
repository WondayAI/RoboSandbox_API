"""Collect two training samples on CPU. Slime owns the optimizer and model weights."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from demos.common.robot_harness import Agent, MockModel
from demos.consumer.rl.slime_hooks import pack_trajectory, rollout
from demos.provider.mock_robot import DemoSourceRobotEnv


async def main():
    with DemoSourceRobotEnv() as env:
        env.create_session(tasks="align_blocks", max_steps=4, terminate_on_success=True)
        try:
            # The mock robot scores one quarter point per step.
            for steps in (2, 4):
                agent = Agent(MockModel(action_turns=steps), max_turns=8)
                episode, score = await rollout(env, agent, seed=42)
                fields = pack_trajectory(episode)
                print("Tools", " -> ".join(episode.tool_trace))
                print("Reward", score, "Assistant tokens", sum(fields["loss_mask"]),
                      "Response tokens", fields["response_length"])
        finally:
            env.close_session()


if __name__ == "__main__":
    asyncio.run(main())
