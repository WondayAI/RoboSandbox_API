"""Single-slot Slime hooks. See slime_rollout.py for a local example."""

import asyncio
import os
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np

from robosandbox_api.base_env.errors import raise_for_sim_crash
from demos.common.robot_harness import Agent, Episode
from demos.common.robot_harness.sglang import SGLangModel


async def rollout(env, agent, *, seed, sampling_params=None):
    """Run one episode in an existing training session. Success can end it early."""
    reset = env.reset(seeds=[seed])
    frame = env.get_obs()
    if frame["dones"][0]:
        raise RuntimeError(f"Episode {reset['episode_id']} has no active slot after reset with seed={seed}")
    instruction = frame["observations"][0]["instruction"]
    episode = await agent.run_episode(
        env,
        {0: instruction},
        episode_id=reset["episode_id"],
        sampling_params=sampling_params,
    )
    result = env.finish()
    raise_for_sim_crash(result)
    return episode, result["scores"][0]


def pack_trajectory(episode: Episode):
    """Keep sampled tokens in place. Tool results and image patches have zero loss."""
    turns = episode.turns
    prompt_len = len(turns[0].prompt_token_ids)
    last = turns[-1]
    tokens = last.prompt_token_ids + last.output_token_ids
    length = len(tokens) - prompt_len
    mask = [0] * length
    log_probs = [0.0] * length
    topk = {}
    if last.topk_token_ids is not None:
        # Slime expects a row for every position, including masked tool and image tokens.
        k = last.topk_token_ids.shape[1]
        topk = {
            "rollout_topk_token_ids": np.tile(np.arange(k, dtype=np.int32), (length, 1)),
            "rollout_topk_log_probs": np.full((length, k), -np.log(k), dtype=np.float32),
        }
    for i, turn in enumerate(turns):
        start = len(turn.prompt_token_ids)
        end = start + len(turn.output_token_ids)
        if tokens[start:end] != turn.output_token_ids or len(turn.logprobs) != end - start:
            raise ValueError(
                f"Turn {i} has misaligned sampled tokens or log probabilities at [{start}, {end})"
            )
        span = slice(start - prompt_len, end - prompt_len)
        mask[span] = [1] * (end - start)
        log_probs[span] = turn.logprobs
        if topk:
            topk["rollout_topk_token_ids"][span] = turn.topk_token_ids
            topk["rollout_topk_log_probs"][span] = turn.topk_logprobs
    return {
        "tokens": list(tokens),
        "response_length": length,
        "loss_mask": mask,
        "rollout_log_probs": log_probs,
        "multimodal_train_inputs": last.multimodal_inputs,
        "weight_versions": list(
            dict.fromkeys(str(t.weight_version) for t in turns if t.weight_version is not None)
        ),
        **topk,
    }


@cache
def _model(router_url, checkpoint, top_k):
    return SGLangModel(
        router_url=router_url, model_dir=checkpoint, default_sampling_params={}, score_centering_top_k=top_k
    )


# Each worker owns one sandbox. Serialize samples that share that session endpoint.
_sandbox = asyncio.Lock()


async def generate_rollout(args, sample, sampling_params):
    """Slime custom generation hook for a worker with a dedicated RPC service."""
    from robosandbox_api import connect_rpc

    router = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
    model = _model(
        router, args.hf_checkpoint, args.score_centering_top_k if args.use_score_centering else None
    )
    token = Path(os.environ["TOKEN_FILE"]).read_text().strip()
    async with _sandbox:
        with connect_rpc(os.environ["SANDBOX_URL"], auth_token=token) as env:
            env.create_session(
                tasks=args.task_name,
                env_cfg_type=args.env_cfg_type,
                image_encoding="jpeg",
                max_steps=args.max_steps,
                terminate_on_success=True,
            )
            try:
                episode, score = await rollout(
                    env,
                    Agent(model, args.max_turns),
                    seed=sample.metadata["seed"],
                    sampling_params=sampling_params,
                )
            finally:
                env.close_session()
    status = (
        sample.Status.TRUNCATED if episode.turns[-1].finish_reason == "length" else sample.Status.COMPLETED
    )
    return replace(
        sample,
        **pack_trajectory(episode),
        status=status,
        response=" -> ".join(episode.tool_trace),
        metadata={**sample.metadata, "env_score": score},
    )


async def compute_rm(args, sample):
    """Use the official score as the per-sample reward."""
    return sample.metadata["env_score"]
