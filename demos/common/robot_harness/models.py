"""One model call produces one tool call and the sampled tokens for Slime."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from robosandbox_api import hold_action


def to_json(data):
    return json.dumps(data, default=lambda array: array.tolist(), allow_nan=False)


@dataclass
class Message:
    role: str
    content: Any
    images: Sequence[bytes] = ()


@dataclass
class Generation:
    name: str
    arguments: dict
    prompt_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    finish_reason: str = "stop"
    weight_version: str | int | None = None
    multimodal_inputs: dict | None = None
    topk_token_ids: np.ndarray | None = None
    topk_logprobs: np.ndarray | None = None


@dataclass
class MockModel:
    """Observe and hold each active robot. Byte tokens simulate sampling for CPU training."""

    action_turns: int = 2

    async def __call__(self, messages, tools, *, episode_id, sampling_params):
        prompt = []
        for message in messages:
            if message.role == "assistant":
                prompt.extend(message.content)
            else:
                prompt.extend(to_json([message.role, message.content]).encode())

        if sum(m.role == "take_action" for m in messages) == self.action_turns:
            name, arguments = "finish", {}
        elif messages[-1].role == "get_obs":
            spec = messages[1].content["action_spec"]
            actions = [hold_action(slot, spec) for slot in messages[-1].content]
            name, arguments = "take_action", {"actions": actions}
        else:
            name, arguments = "get_obs", {}
        output = tuple(to_json({"name": name, "arguments": arguments}).encode())
        return Generation(name, arguments, tuple(prompt), output, (-0.2,) * len(output))
