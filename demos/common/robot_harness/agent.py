"""Run one conversation. The caller owns reset, scoring and session lifetime."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter

from robosandbox_api.access import SessionLink

from .models import Generation, Message
from .tools import TOOLS, get_obs, take_action

SYSTEM_PROMPT = (
    "Follow each slot's instruction. Observe before acting. Use the same target field "
    "on both arms. Send complete actions for active slots only. Call finish when done. "
    "Emit exactly one tool call per turn."
)


@dataclass
class Episode:
    turns: list[Generation]
    stop_reason: str
    wall_s: float

    @property
    def tool_trace(self):
        return [turn.name for turn in self.turns]


@dataclass
class Agent:
    model: Callable[..., Awaitable[Generation]]
    max_turns: int = 6

    def __post_init__(self):
        if self.max_turns < 1:
            raise ValueError(f"max_turns must be positive, got {self.max_turns}")

    async def run(self, view: SessionLink, *, episode_id: str, sampling_params=None) -> Episode:
        instructions = view.instructions
        return await self.run_episode(
            view,
            {i: instructions[i] for i in view.active_env_ids},
            episode_id=episode_id,
            sampling_params=sampling_params,
        )

    async def run_episode(
        self, env, instructions: dict[int, str], *, episode_id, sampling_params=None
    ) -> Episode:
        """Run the active slots of a batch with a shared action spec and no refills."""
        started = perf_counter()
        ids = list(instructions)
        messages = [
            Message("system", SYSTEM_PROMPT),
            Message("user", {"instructions": instructions, "action_spec": env.action_spec}),
        ]
        turns = []
        reason = "max_turns"
        for _ in range(self.max_turns):
            if not ids:
                break
            call = await self.model(
                messages, TOOLS, episode_id=episode_id, sampling_params=sampling_params
            )
            turns.append(call)
            if call.name == "finish":
                reason = "agent_finish"
                break
            messages.append(Message("assistant", call.output_token_ids))
            if call.name == "get_obs":
                slots, images = await asyncio.to_thread(get_obs, env, ids, **call.arguments)
                messages.append(Message(call.name, slots, images))
            elif call.name == "take_action":
                result = await asyncio.to_thread(take_action, env, ids, **call.arguments)
                ids = [i for i in ids if not result["dones"][i]]
                messages.append(Message(call.name, result))
            else:
                raise ValueError(f"Episode {episode_id}: unknown tool {call.name!r}")

        return Episode(turns, reason if ids else "env_done", round(perf_counter() - started, 3))
