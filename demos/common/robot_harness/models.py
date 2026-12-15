"""Pluggable async model backends for the minimal Robot Harness ReAct loop.

Provides two implementations behind one tiny :class:`ReActModel` protocol:
1. :class:`MockReActModel` — zero-GPU deterministic ReAct policy for instant offline demos/tests.
2. :class:`SGLangReActModel` — real async ``/generate`` client targeting SGLang (e.g. Qwen3.5-4B)
   with exact token IDs, logprobs, optional top-k logprobs (for Slime score centering), and
   consistent-hash routing via ``X-SMG-Routing-Key``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .codec import ChatMessage, EncodedPrompt, SimpleVLMCodec
from .tools import ToolSpec


@dataclass(frozen=True)
class ModelGeneration:
    """Raw output of one assistant turn (carrying TITO evidence for RL)."""

    text: str
    prompt_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    finish_reason: str = "stop"
    weight_version: int = 0
    multimodal_inputs: dict[str, Any] | None = None
    topk_token_ids: np.ndarray | None = None
    topk_logprobs: np.ndarray | None = None


class ReActModel(Protocol):
    async def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        episode_id: str,
        turn_idx: int,
        sampling_params: Mapping[str, Any] | None = None,
    ) -> ModelGeneration: ...


class MockReActModel:
    """Zero-GPU scripted ReAct policy: describe_robot -> observe -> act (xN) -> finish.

    Emits valid ChatML XML ``<think>...</think><tool_call>...</tool_call>`` turns
    and monotonically extending synthetic token IDs + logprobs so both the Infer
    demo and the Slime RL demo run end-to-end without a GPU or model checkpoint.
    """

    def __init__(self, *, action_turns: int = 2, seed: int = 0) -> None:
        self.action_turns = max(1, int(action_turns))
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    @staticmethod
    def _synthetic_tokens(text: str) -> tuple[int, ...]:
        # Deterministic byte-level pseudo-tokens (offset >= 100 to avoid special IDs).
        raw = text.encode("utf-8", errors="ignore")[:96]
        return tuple(100 + b for b in raw) + (2,)  # 2 = synthetic EOS

    def _plan_reply(self, messages: Sequence[ChatMessage], turn_idx: int) -> str:
        if turn_idx == 0:
            return (
                "<think>First inspect the robot embodiment, cameras, and action keys.</think>\n"
                "<tool_call>\n<function=describe_robot>\n</function>\n</tool_call>"
            )
        if turn_idx == 1:
            return (
                "<think>Now capture the latest camera views and robot state.</think>\n"
                "<tool_call>\n<function=observe>\n</function>\n</tool_call>"
            )
        if turn_idx < 2 + self.action_turns:
            # Parse discovered action keys from turn-0 describe_robot response.
            action_key = "left_arm_joint_state"
            dim = 6
            for msg in messages:
                if msg.role == "tool" and msg.tool_name == "describe_robot":
                    try:
                        info = json.loads(msg.text)
                        ak = info.get("action_keys") or {}
                        if ak:
                            action_key = next(iter(ak.keys()))
                            dim = int(ak[action_key])
                    except ValueError:
                        pass
            step_delta = [0.0] * dim
            if dim > 0:
                step_delta[0] = round(0.01 * (turn_idx - 1), 4)
            return (
                f"<think>Execute small motion step {turn_idx - 1} using {action_key}.</think>\n"
                "<tool_call>\n<function=act>\n"
                f"<parameter=delta>{json.dumps({action_key: step_delta})}</parameter>\n"
                "<parameter=steps>1</parameter>\n"
                "</function>\n</tool_call>"
            )
        return (
            "<think>Completed planned manipulation steps; calling finish.</think>\n"
            "<tool_call>\n<function=finish>\n"
            "<parameter=status>completed</parameter>\n"
            "<parameter=summary>Executed robot inspection, observation, and control steps.</parameter>\n"
            "</function>\n</tool_call>"
        )

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        episode_id: str,
        turn_idx: int,
        sampling_params: Mapping[str, Any] | None = None,
    ) -> ModelGeneration:
        del tools, episode_id, sampling_params
        # Build append-only synthetic prompt tokens across turns (preserving TITO invariant).
        prompt_ids: list[int] = [1]  # synthetic BOS
        for msg in messages:
            if msg.role == "assistant" and msg.sampled_token_ids is not None:
                prompt_ids.extend(msg.sampled_token_ids)
            else:
                snippet = f"{msg.role}:{msg.text[:48]}".encode("utf-8", errors="ignore")
                prompt_ids.extend(100 + b for b in snippet)

        reply = self._plan_reply(messages, turn_idx)
        out_ids = self._synthetic_tokens(reply)
        logps = tuple(float(-0.2 - 0.05 * self._rng.random()) for _ in out_ids)
        return ModelGeneration(
            text=reply,
            prompt_token_ids=tuple(prompt_ids),
            output_token_ids=out_ids,
            logprobs=logps,
            finish_reason="stop",
            weight_version=0,
            multimodal_inputs=None,
        )


def _extract_topk(
    meta_info: Mapping[str, Any], n_tokens: int, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Decode SGLang ``output_top_logprobs`` JSON list into ``(N, K)`` int32/float32 arrays."""
    raw = meta_info.get("output_top_logprobs")
    if not raw or len(raw) != n_tokens:
        raise ValueError(
            f"Expected output_top_logprobs of length {n_tokens}, got {len(raw) if raw else 0}"
        )
    ids = np.zeros((n_tokens, k), dtype=np.int32)
    lps = np.full((n_tokens, k), -100.0, dtype=np.float32)
    for t, entries in enumerate(raw):
        for j, item in enumerate(entries[:k]):
            lps[t, j] = float(item[0])
            ids[t, j] = int(item[1])
    return ids, lps


class SGLangReActModel:
    """Async SGLang ``/generate`` VLM backend with exact TITO + optional top-k score centering."""

    def __init__(
        self,
        *,
        router_url: str,
        codec: SimpleVLMCodec,
        default_sampling_params: Mapping[str, Any] | None = None,
        session_header: str = "X-SMG-Routing-Key",
        score_centering_top_k: int | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        self.router_url = router_url.rstrip("/")
        self.codec = codec
        self.default_sampling_params = dict(
            default_sampling_params
            or {
                "temperature": 0.7,
                "top_p": 0.95,
                "max_new_tokens": 1024,
            }
        )
        self.session_header = session_header
        self.score_centering_top_k = score_centering_top_k
        self.timeout_s = float(timeout_s)

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        episode_id: str,
        turn_idx: int,
        sampling_params: Mapping[str, Any] | None = None,
    ) -> ModelGeneration:
        del turn_idx
        import aiohttp

        encoded: EncodedPrompt = self.codec.encode(messages, tools, episode_id=episode_id)
        sp = dict(self.default_sampling_params)
        if sampling_params:
            sp.update(dict(sampling_params))

        wire_ids = encoded.engine_token_ids if encoded.image_data else encoded.token_ids
        payload: dict[str, Any] = {
            "input_ids": list(wire_ids),
            "sampling_params": sp,
            "return_logprob": True,
        }
        if self.score_centering_top_k is not None:
            payload["top_logprobs_num"] = int(self.score_centering_top_k)
        if encoded.image_data:
            payload["image_data"] = list(encoded.image_data)

        headers = {self.session_header: episode_id} if self.session_header else {}
        timeout = aiohttp.ClientTimeout(total=self.timeout_s)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{self.router_url}/generate", json=payload, headers=headers
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"SGLang /generate failed ({resp.status}): {body[:500]}")
                result = await resp.json()

        meta = result.get("meta_info") or {}
        tok_lps = meta.get("output_token_logprobs") or []
        out_ids = tuple(
            int(x) for x in (result.get("output_ids") or [entry[1] for entry in tok_lps])
        )
        logprobs = tuple(float(entry[0]) for entry in tok_lps)
        finish_info = meta.get("finish_reason") or {}
        finish_reason = str(
            finish_info.get("type", "stop") if isinstance(finish_info, Mapping) else "stop"
        )
        raw_wv = meta.get("weight_version", 0)
        weight_version = int(raw_wv) if str(raw_wv).isdigit() else 0

        topk_ids = topk_lps = None
        if self.score_centering_top_k is not None and out_ids:
            topk_ids, topk_lps = _extract_topk(meta, len(out_ids), self.score_centering_top_k)

        text = self.codec.decode_tokens(out_ids)
        return ModelGeneration(
            text=text,
            prompt_token_ids=encoded.token_ids,
            output_token_ids=out_ids,
            logprobs=logprobs,
            finish_reason=finish_reason,
            weight_version=weight_version,
            multimodal_inputs=encoded.multimodal_inputs or None,
            topk_token_ids=topk_ids,
            topk_logprobs=topk_lps,
        )
