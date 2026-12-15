"""Slime training hooks for RoboSandbox_API environments.

``generate_rollout`` runs one task with ``harness.run_turn(ctx)``, collects the
environment score and packs tokens, loss masks and log probabilities.
``compute_rm`` computes the scalar training reward from the recorded signals.
``filter_group`` rejects invalid groups before advantage normalization.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from demos.common.robot_harness import (
    Harness,
    ReActEpisodeResult,
    ReActModel,
    build_context,
)
from robosandbox_api import SandboxEnv, classify_exception


@dataclass
class FallbackSlimeSample:
    """Drop-in stand-in for ``slime.utils.types.Sample`` when slime is not installed."""

    tokens: list[int] = field(default_factory=list)
    response_length: int = 0
    loss_mask: list[int] = field(default_factory=list)
    rollout_log_probs: list[float] = field(default_factory=list)
    rollout_topk_token_ids: Any = None
    rollout_topk_log_probs: Any = None
    reward: float | dict[str, Any] | None = None
    rollout_id: str = ""
    group_index: int = 0
    weight_versions: list[str] = field(default_factory=list)
    multimodal_train_inputs: dict[str, Any] | None = None
    status: Any = "completed"
    remove_sample: bool = False
    prompt: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def resolve_sample_cls(args: Any = None, sample: Any = None) -> Any:
    """Prefer real ``slime.utils.types.Sample`` whenever slime is installed."""
    explicit = getattr(args, "sample_cls", None) if args is not None else None
    if explicit is not None:
        return explicit
    if sample is not None and type(sample).__module__.startswith("slime"):
        return type(sample)
    try:
        from slime.utils.types import Sample as SlimeSample

        return SlimeSample
    except ImportError:
        return FallbackSlimeSample


def _build_sample(sample_cls: Any, **fields: Any) -> Any:
    inst = sample_cls()
    status = fields.pop("status", "completed")
    for k, v in fields.items():
        setattr(inst, k, v)
    status_enum = getattr(sample_cls, "Status", None)
    inst.status = status_enum(status) if status_enum is not None else status
    return inst


def pack_trajectory_to_slime_sample(
    result: ReActEpisodeResult,
    *,
    env_signal: Mapping[str, Any],
    reward: float | None,
    rollout_id: str,
    group_index: int = 0,
    sample_cls: Any = None,
) -> Any:
    """Pack an append-only TITO multi-turn ReAct trajectory into one Slime ``Sample``.

    Assistant generated tokens get ``loss_mask=1`` with exact sampler ``rollout_log_probs``;
    interleaved tool returns & image placeholders get ``loss_mask=0``.
    """
    cls = sample_cls or resolve_sample_cls()
    valid_turns = [t for t in result.turns if t.generation.output_token_ids]
    if not valid_turns:
        return _build_sample(
            cls,
            tokens=[],
            response_length=0,
            loss_mask=[],
            rollout_log_probs=[],
            reward=0.0,
            rollout_id=rollout_id,
            group_index=group_index,
            status="failed",
            remove_sample=True,
            metadata={"failure_kind": "no_assistant_tokens", "env_signal": dict(env_signal)},
        )

    first_gen = valid_turns[0].generation
    last_gen = valid_turns[-1].generation
    prompt_len = len(first_gen.prompt_token_ids)
    tokens = list(last_gen.prompt_token_ids) + list(last_gen.output_token_ids)
    response_len = len(tokens) - prompt_len
    if response_len <= 0:
        raise ValueError(f"rollout={rollout_id}: non-positive response_length {response_len}")

    loss_mask = [0] * response_len
    rollout_log_probs = [0.0] * response_len
    has_topk = all(t.generation.topk_token_ids is not None for t in valid_turns)
    topk_ids = topk_lps = None
    if has_topk:
        k = int(np.asarray(valid_turns[0].generation.topk_token_ids).shape[1])
        topk_ids = np.broadcast_to(np.arange(k, dtype=np.int32), (response_len, k)).copy()
        topk_lps = np.full((response_len, k), -math.log(k), dtype=np.float32)

    versions: list[str] = []
    for turn in valid_turns:
        gen = turn.generation
        offset = len(gen.prompt_token_ids) - prompt_len
        end = offset + len(gen.output_token_ids)
        # Verify append-only TITO invariant: every turn starts at or after prompt_len.
        if offset < 0 or end > response_len:
            raise ValueError(
                f"rollout={rollout_id}: turn {turn.turn_idx} token span [{offset}, {end}) "
                f"exceeds response_length={response_len}"
            )
        loss_mask[offset:end] = [1] * len(gen.output_token_ids)
        rollout_log_probs[offset:end] = list(gen.logprobs)
        if topk_ids is not None and topk_lps is not None:
            topk_ids[offset:end] = gen.topk_token_ids
            topk_lps[offset:end] = gen.topk_logprobs
        wv = str(gen.weight_version)
        if wv not in versions:
            versions.append(wv)

    sample_fields: dict[str, Any] = {
        "tokens": tokens,
        "response_length": response_len,
        "loss_mask": loss_mask,
        "rollout_log_probs": rollout_log_probs,
        "reward": reward,
        "rollout_id": rollout_id,
        "group_index": int(group_index),
        "weight_versions": versions or ["0"],
        "multimodal_train_inputs": last_gen.multimodal_inputs,
        "status": "truncated" if last_gen.finish_reason == "length" else "completed",
        "remove_sample": False,
        "metadata": {
            "task_name": result.task_name,
            "instruction": result.instruction,
            "turns": len(result.turns),
            "stop_reason": result.stop_reason,
            "agent_finished": result.agent_finished,
            "step_count": result.step_count,
            "wall_s": result.wall_s,
            "tool_trace": result.tool_trace,
            "env_signal": dict(env_signal),
        },
    }
    if topk_ids is not None and topk_lps is not None:
        sample_fields["rollout_topk_token_ids"] = topk_ids
        sample_fields["rollout_topk_log_probs"] = topk_lps
    return _build_sample(cls, **sample_fields)


def query_env_score_signal(
    env: SandboxEnv,
    *,
    step_rewards: Sequence[float] = (),
) -> dict[str, Any]:
    """Consume RoboSandbox_API's ``score()`` and ``finish()`` APIs to extract the RL signal.

    - ``env.score(final_check=True)`` queries the environment's native evaluator without
      ending the batch.
    - ``env.finish()`` finalizes the episode batch, clears the active batch state, and
      returns standardized ``FinishResult`` scores, breakdowns, and summary.
    """
    score_res = env.score(final_check=True)
    finish_res = env.finish()
    scores = finish_res.get("scores") or score_res.get("scores") or [0.0]
    goal_success = finish_res.get("goal_success") or score_res.get("goal_success") or [False]
    breakdowns = finish_res.get("reward_breakdown") or score_res.get("reward_breakdown") or [{}]
    bd = dict(breakdowns[0]) if breakdowns and isinstance(breakdowns[0], Mapping) else {}
    step_counts = finish_res.get("step_counts") or score_res.get("step_counts") or [0]

    env_score = float(scores[0])
    progress = float(bd.get("progress", env_score))
    return {
        "env_score": env_score,
        "goal_success": bool(goal_success[0]),
        "progress": progress,
        "step_reward_sum": float(sum(step_rewards)),
        "step_count": int(step_counts[0]),
        "reward_breakdown": bd,
        "score_api_called": bool(score_res),
    }


def compute_signal_reward(
    env_signal: Mapping[str, Any],
    tool_trace: Sequence[Mapping[str, Any]] = (),
    *,
    success_weight: float = 1.0,
    progress_weight: float = 0.5,
    valid_tool_bonus: float = 0.05,
) -> float:
    """Turn the Env ``score()`` / ``finish()`` signal into a finite scalar RL reward.

    Primary signal comes directly from the environment's scoring API:
    - ``goal_success`` (binary task completion from ``env.score()`` / ``env.finish()``)
    - ``env_score`` / ``progress`` (continuous task progress from ``env.score()``)
    A small tie-breaker bonus for valid tool execution prevents degenerate zero-variance
    groups during early cold-start exploration.
    """
    success_term = success_weight * (1.0 if env_signal.get("goal_success") else 0.0)
    progress_val = max(
        float(env_signal.get("env_score", 0.0)),
        float(env_signal.get("progress", 0.0)),
    )
    progress_term = progress_weight * progress_val
    valid_calls = sum(1 for t in tool_trace if t.get("ok"))
    tool_ratio = valid_calls / max(len(tool_trace), 1)
    reward = success_term + progress_term + valid_tool_bonus * tool_ratio
    if not math.isfinite(reward):
        raise ValueError(f"Non-finite reward computed from env_signal={env_signal!r}")
    return round(float(reward), 6)


# ======================================================================
# Native Slime Hook 1: --custom-generate-function-path
# ======================================================================


async def generate_rollout(
    args: Any,
    sample: Any,
    sampling_params: Mapping[str, Any],
    *,
    env: SandboxEnv | None = None,
    model: ReActModel | None = None,
) -> list[Any]:
    """Slime ``--custom-generate-function-path`` hook consuming ``SandboxEnv``.

    When invoked by Slime, ``args`` provides ``env`` / ``env_factory`` and ``model``
    (or SGLang router URL + checkpoint), and ``sample.metadata`` carries ``task``,
    ``seed``, and ``rollout_id``.
    """
    sample_cls = resolve_sample_cls(args, sample)
    meta = getattr(sample, "metadata", None) or {}
    rollout_id = str(meta.get("rollout_id") or getattr(sample, "rollout_id", "") or "r0")
    group_index = int(getattr(sample, "group_index", 0) or 0)
    task_name = str(meta.get("task") or getattr(args, "task_name", "align_blocks"))
    env_cfg_type = str(meta.get("env_cfg_type") or getattr(args, "env_cfg_type", "dual_yam"))
    action_type = str(getattr(args, "action_type", "ee"))
    image_encoding = str(getattr(args, "image_encoding", "jpeg"))
    seed = int(meta.get("seed", 1000))
    max_steps = int(getattr(args, "max_steps", 20))
    max_turns = int(getattr(args, "max_turns", 6))

    active_env = env if env is not None else getattr(args, "_runtime_env", None)
    active_model = model if model is not None else getattr(args, "_runtime_model", None)
    if active_env is None or active_model is None:
        raise RuntimeError(
            "generate_rollout requires `env` and `model` (passed as kwargs or attached on args)"
        )

    keep_session = bool(getattr(args, "reuse_session", False))
    try:
        # 1) Create training session (offload sync RPC to worker thread for multi-Pod parallelism)
        session_ready = bool(getattr(args, "_session_ready", False))
        if not (keep_session and session_ready):
            await asyncio.to_thread(
                active_env.create_session,
                tasks=task_name,
                env_cfg_type=env_cfg_type,
                num_envs=1,
                terminate_on_success=True,
                action_type=action_type,
                reward_mode=getattr(args, "reward_mode", None),
                image_encoding=image_encoding,
                jpeg_quality=85,
                max_steps=max_steps,
                force=True,
            )
            if keep_session:
                args._session_ready = True

        # 2) Reset episode with deterministic seed
        rst = await asyncio.to_thread(active_env.reset, seeds=[seed])
        harness = Harness(active_model, max_turns=max_turns, sampling_params=sampling_params)
        ctx = build_context(
            active_env,
            reset_result=rst,
            episode_id=rollout_id,
            record_train_rewards=True,
        )
        ep_result = await harness.run_turn(ctx)

        # 3) The trainer reads the official score after the policy stops.
        env_signal = await asyncio.to_thread(
            query_env_score_signal, active_env, step_rewards=ep_result.step_rewards
        )

        if not keep_session:
            await asyncio.to_thread(active_env.close_session)

        # Defer scalar reward to --custom-rm-path when configured, else attach immediately.
        defer_rm = bool(getattr(args, "custom_rm_path", None))
        scalar_reward = (
            None
            if defer_rm
            else compute_signal_reward(env_signal, ep_result.tool_trace)
        )
        packed = pack_trajectory_to_slime_sample(
            ep_result,
            env_signal=env_signal,
            reward=scalar_reward,
            rollout_id=rollout_id,
            group_index=group_index,
            sample_cls=sample_cls,
        )
        return [packed]

    except Exception as exc:
        # Mark the failed sample so filter_group can drop its group.
        err_cls = classify_exception(exc)
        if keep_session and err_cls.fault_owner in ("infra", "sim"):
            # Force session recreation on the next rollout if the server reaped or restarted it.
            args._session_ready = False
        return [
            _build_sample(
                sample_cls,
                tokens=[],
                response_length=0,
                loss_mask=[],
                rollout_log_probs=[],
                reward=0.0,
                rollout_id=rollout_id,
                group_index=group_index,
                status="failed",
                remove_sample=True,
                metadata={
                    "failure_kind": "rollout_error",
                    "error": str(exc),
                    "error_code": err_cls.code.value if err_cls.code is not None else None,
                    "fault_owner": err_cls.fault_owner,
                    "retryable": err_cls.retryable,
                    "has_valid_reward": err_cls.has_valid_reward,
                },
            )
        ]


# ======================================================================
# Native Slime Hook 2: --custom-rm-path
# ======================================================================


async def compute_rm(args: Any, sample_or_samples: Any) -> float | list[float]:
    """Slime ``--custom-rm-path`` hook turning Env ``score()`` evidence into RL rewards."""
    del args

    def _score_one(s: Any) -> float:
        if getattr(s, "remove_sample", False):
            return 0.0
        meta = getattr(s, "metadata", None) or {}
        env_signal = meta.get("env_signal") or {}
        tool_trace = meta.get("tool_trace") or ()
        return compute_signal_reward(env_signal, tool_trace)

    if isinstance(sample_or_samples, (list, tuple)):
        return [_score_one(s) for s in sample_or_samples]
    return _score_one(sample_or_samples)


# ======================================================================
# Native Slime Hook 3: --dynamic-sampling-filter-path
# ======================================================================


def filter_group(args: Any, samples: Sequence[Any]) -> bool:
    """Slime ``--dynamic-sampling-filter-path`` hook dropping failed/invalid GRPO groups."""
    if not samples:
        return False
    for s in samples:
        if getattr(s, "remove_sample", False):
            return False
        if not getattr(s, "tokens", None) or not getattr(s, "response_length", 0):
            return False
        if not any(getattr(s, "loss_mask", ())):
            return False
    if getattr(args, "filter_zero_variance_groups", False) and len(samples) > 1:
        rewards = [float(getattr(s, "reward", 0.0) or 0.0) for s in samples]
        if float(np.std(rewards)) < 1e-6:
            return False
    return True
