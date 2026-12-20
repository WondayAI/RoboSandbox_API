"""Harness runs the model and tools for one task. The caller owns scoring."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .codec import ChatMessage, DecodedReply, parse_react_reply
from .models import ModelGeneration, ReActModel
from .tools import RobotHarnessTools, ToolOutput

DEFAULT_SYSTEM_PROMPT = (
    "You are an embodied robot manipulation agent operating via a ReAct loop.\n"
    "You have 4 tools: `describe_robot`, `get_obs`, `act`, and `finish`.\n"
    "Recommended workflow:\n"
    "1. Call `describe_robot` first to learn the robot's cameras, action mode, and action keys.\n"
    "2. Call `get_obs` to inspect RGB camera images and current robot state.\n"
    "3. Call `act` with small, safe `delta` (or `action`) commands to progress the task.\n"
    "4. Repeat `get_obs` / `act` as needed, then call `finish` when done.\n"
    "Always emit one <tool_call> per turn."
)


@dataclass(frozen=True)
class ReActTurn:
    """One model-generation turn + tool execution records (carries TITO data for RL)."""

    turn_idx: int
    generation: ModelGeneration
    decoded: DecodedReply
    tool_outputs: tuple[ToolOutput, ...]


@dataclass
class ReActEpisodeResult:
    """Full trajectory returned by Harness.run_turn(ctx)."""

    episode_id: str
    task_name: str
    instruction: str
    turns: list[ReActTurn] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    agent_finished: bool = False
    finish_status: str | None = None
    finish_summary: str = ""
    env_done: bool = False
    step_count: int = 0
    stop_reason: str = "max_turns"
    wall_s: float = 0.0
    step_rewards: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class TurnContext:
    """Task inputs and bound tools for one evaluation or training rollout."""

    task_name: str
    instruction: str
    tools: RobotHarnessTools
    episode_id: str


@dataclass(frozen=True)
class Harness:
    """Reusable model and settings. Each task has its own conversation and tools."""

    model: ReActModel
    max_turns: int = 6
    sampling_params: Mapping[str, Any] | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    def __post_init__(self) -> None:
        if self.max_turns < 1:
            raise ValueError("max_turns must be positive")

    async def run_turn(self, ctx: TurnContext) -> ReActEpisodeResult:
        """Run the complete agent loop until finish, environment completion or the turn limit."""
        started_at = time.perf_counter()
        tools = ctx.tools
        declarations = tools.declarations()
        messages = [
            ChatMessage(role="system", text=self.system_prompt),
            ChatMessage(
                role="user",
                text=(
                    f"Task: {ctx.instruction}\n"
                    "Start by inspecting the robot or observing the scene, then act to complete the task."
                ),
            ),
        ]

        turns = []
        for turn_idx in range(self.max_turns):
            if tools.agent_finished or tools.env_done:
                break
            generation = await self.model.generate(
                messages,
                declarations,
                episode_id=ctx.episode_id,
                turn_idx=turn_idx,
                sampling_params=self.sampling_params,
            )
            decoded = parse_react_reply(generation.text, declarations)
            # Preserve sampled IDs for Slime's exact token sequence.
            messages.append(
                ChatMessage(
                    role="assistant",
                    text=generation.text,
                    sampled_token_ids=generation.output_token_ids,
                )
            )

            outputs = []
            if not decoded.tool_calls:
                messages.append(
                    ChatMessage(
                        role="user",
                        text="No <tool_call> detected. Please call describe_robot, get_obs, act or finish.",
                    )
                )
            for call in decoded.tool_calls:
                out = await asyncio.to_thread(tools.execute, call.name, call.arguments)
                outputs.append(out)
                messages.append(
                    ChatMessage(
                        role="tool",
                        tool_name=call.name,
                        text=json.dumps(out.data),
                        images=list(out.images),
                    )
                )
                if tools.agent_finished or tools.env_done:
                    break
            turns.append(ReActTurn(turn_idx, generation, decoded, tuple(outputs)))

        if tools.agent_finished:
            stop_reason = "agent_finish"
        elif tools.env_done:
            stop_reason = "env_done"
        else:
            stop_reason = "max_turns"

        return ReActEpisodeResult(
            episode_id=ctx.episode_id,
            task_name=ctx.task_name,
            instruction=ctx.instruction,
            turns=turns,
            tool_trace=tools.tool_trace,
            agent_finished=tools.agent_finished,
            finish_status=tools.finish_status,
            finish_summary=tools.finish_summary,
            env_done=tools.env_done,
            step_count=tools.step_count,
            stop_reason=stop_reason,
            wall_s=round(time.perf_counter() - started_at, 3),
            step_rewards=list(tools.step_rewards),
        )
