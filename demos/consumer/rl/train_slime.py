"""Train with the Robot Harness and the rollout, reward and filter hooks in slime_hooks.

Run ``python demos/consumer/rl/train_slime.py`` for the CPU example.
For model serving, actor updates and cluster settings, see
``demos/consumer/README.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demos.common.env_factory import (  # noqa: E402
    add_provider_args,
    open_env_from_args,
    resolve_auth_token,
    resolve_default_env_cfg_type,
    resolve_default_task,
    resolve_rpc_urls,
)
from demos.common.robot_harness import (  # noqa: E402
    MockReActModel,
    ReActModel,
    SGLangReActModel,
    ShmFrameWriter,
    SimpleVLMCodec,
)
from demos.consumer.rl.slime_hooks import (  # noqa: E402
    compute_rm,
    filter_group,
    generate_rollout,
    resolve_sample_cls,
)


def compute_grpo_advantages(samples: list[Any]) -> np.ndarray:
    """Group-relative advantage normalization directly over Env score() rewards."""
    raw = np.array([float(s.reward or 0.0) for s in samples], dtype=np.float64)
    std = float(raw.std())
    if std < 1e-6:
        # When all rollouts tie at identical score, center around zero (or use turn-efficiency tie-break).
        lens = np.array([float(sum(s.loss_mask)) for s in samples], dtype=np.float64)
        if float(lens.std()) > 1e-6:
            return -(lens - lens.mean()) / (lens.std() + 1e-6)
        return np.zeros_like(raw)
    return (raw - raw.mean()) / (std + 1e-6)


def mock_grpo_update_step(samples: list[Any], advantages: np.ndarray) -> dict[str, Any]:
    """Lightweight CPU policy-gradient verification when running without a GPU actor."""
    total_active = sum(int(sum(s.loss_mask)) for s in samples)
    mean_lp = float(
        np.mean(
            [
                lp
                for s in samples
                for lp, m in zip(s.rollout_log_probs, s.loss_mask)
                if m
            ]
        )
    )
    surrogate_loss = float(
        -np.mean(
            [
                advantages[i]
                * np.mean([lp for lp, m in zip(s.rollout_log_probs, s.loss_mask) if m])
                for i, s in enumerate(samples)
            ]
        )
    )
    return {
        "backend": "mock_cpu_grpo",
        "used_samples": len(samples),
        "active_tokens": total_active,
        "mean_rollout_logp": round(mean_lp, 5),
        "surrogate_loss": round(surrogate_loss, 5),
    }


def slime_actor_update_step(
    actor: Any,
    samples: list[Any],
    advantages: np.ndarray,
    *,
    image_token_id: int,
    num_layers: int,
    device: str = "cuda:0",
    lr: float = 2e-5,
) -> dict[str, Any]:
    """Real GPU GRPO policy update using Slime's TIS + Score Centering loss."""
    import torch
    from slime.utils.ppo_utils import importance_weights
    from slime.utils.score_centering import (
        get_score_centering_is_config,
        score_centering_correction,
    )

    slime_args = Namespace(
        use_tis=True, custom_tis_function_path=None, tis_clip_low=0.0, tis_clip=2.0
    )
    sc_cfg = get_score_centering_is_config(slime_args)

    # Update the final 2 transformer blocks + norm + lm_head (fits comfortably on 1x 24GB 4090).
    tail_layers = (f"layers.{num_layers - 2}.", f"layers.{num_layers - 1}.", "norm.", "lm_head.")
    trainable = []
    for name, param in actor.named_parameters():
        keep = any(tag in name for tag in tail_layers)
        param.requires_grad_(keep)
        if keep:
            trainable.append(param)
    assert trainable, f"No trainable parameters matched {tail_layers}"

    actor.train()
    actor.gradient_checkpointing_enable()
    actor.zero_grad(set_to_none=True)

    all_abs_diff, all_is, all_k3, all_sc_diff = [], [], [], []
    used = 0

    for idx, sample in enumerate(samples):
        if sample.remove_sample or not sample.tokens or not sample.response_length:
            continue
        tokens = sample.tokens
        resp_len = int(sample.response_length)
        prompt_len = len(tokens) - resp_len
        loss_mask_t = torch.tensor(sample.loss_mask, dtype=torch.bool, device=device)
        if not loss_mask_t.any():
            continue

        input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
        fwd_kwargs: dict[str, Any] = {"input_ids": input_ids}
        mm_raw = sample.multimodal_train_inputs or {}
        if mm_raw:
            fwd_kwargs["mm_token_type_ids"] = (input_ids == image_token_id).long()
            for k, v in mm_raw.items():
                fwd_kwargs[k] = (
                    v.to(device)
                    if isinstance(v, torch.Tensor)
                    else torch.as_tensor(v, device=device)
                )

        hidden = actor.model(use_cache=False, **fwd_kwargs).last_hidden_state[0]
        act_hidden = hidden[prompt_len - 1 : prompt_len - 1 + resp_len][loss_mask_t]
        act_logits = actor.lm_head(act_hidden).float()
        log_probs_vocab = torch.log_softmax(act_logits, dim=-1)
        resp_ids = torch.tensor(tokens[prompt_len:], dtype=torch.long, device=device)[loss_mask_t]
        act_train_lp = log_probs_vocab.gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)
        act_sgl_lp = torch.tensor(
            sample.rollout_log_probs, dtype=torch.float32, device=device
        )[loss_mask_t]

        log_ratio = act_train_lp - act_sgl_lp
        ratio = log_ratio.detach().exp()
        tis_w = importance_weights(ratio, **sc_cfg)

        if sample.rollout_topk_token_ids is not None and sample.rollout_topk_log_probs is not None:
            tk_ids = torch.as_tensor(
                sample.rollout_topk_token_ids, dtype=torch.long, device=device
            )[loss_mask_t]
            tk_sgl_lp = torch.as_tensor(
                sample.rollout_topk_log_probs, dtype=torch.float32, device=device
            )[loss_mask_t]
            tk_train_lp = log_probs_vocab.gather(-1, tk_ids)
            sc_corr, q_mass, p_mass = score_centering_correction(tk_train_lp, tk_sgl_lp, **sc_cfg)
            all_sc_diff.append((q_mass - p_mass).abs().detach().cpu().numpy())
        else:
            sc_corr = 0.0

        adv = float(advantages[idx])
        pg_loss = -(adv * (tis_w * act_train_lp + sc_corr)).mean() / max(len(samples), 1)
        pg_loss.backward()
        used += 1

        with torch.no_grad():
            ad = (act_train_lp - act_sgl_lp).abs().cpu().numpy()
            r_np = ratio.cpu().numpy()
            k3_np = (r_np - 1.0) - log_ratio.detach().cpu().numpy()
            all_abs_diff.append(ad)
            all_is.append(r_np)
            all_k3.append(k3_np)

        del hidden, act_hidden, act_logits, log_probs_vocab, act_train_lp, pg_loss
        torch.cuda.empty_cache()

    torch.cuda.synchronize(0)
    grad_sq = 0.0
    max_dw = 0.0
    with torch.no_grad():
        for p in trainable:
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), "Non-finite gradient detected!"
                grad_sq += float(torch.linalg.vector_norm(p.grad, dtype=torch.float32).item()) ** 2
        grad_norm = float(grad_sq**0.5)
        step_sz = lr * min(1.0, 1.0 / (grad_norm + 1e-8))
        for p in trainable:
            if p.grad is not None:
                max_dw = max(max_dw, step_sz * float(p.grad.abs().max().item()))
                p.sub_(p.grad, alpha=step_sz)
    actor.zero_grad(set_to_none=True)
    actor.eval()
    torch.cuda.synchronize(0)

    ad_c = np.concatenate(all_abs_diff)
    is_c = np.concatenate(all_is)
    k3_c = np.concatenate(all_k3)
    sc_diff_mean = round(float(np.concatenate(all_sc_diff).mean()), 5) if all_sc_diff else None
    return {
        "backend": "slime_tito_hf_actor",
        "used_samples": used,
        "active_tokens": int(ad_c.size),
        "grad_norm": round(grad_norm, 4),
        "max_dw": round(max_dw, 7),
        "abs_diff_mean": round(float(ad_c.mean()), 5),
        "is_mean": round(float(is_c.mean()), 5),
        "k3_kl": round(float(k3_c.mean()), 6),
        "sc_diff": sc_diff_mean,
    }


def _save_ckpt_to_shm(actor: Any, model_dir: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(dest.parent).free / (1024**3)
    if free_gib < 2.0:
        raise RuntimeError(
            f"Insufficient free space in {dest.parent} ({free_gib:.2f} GiB free) to stage "
            "SGLang weight-sync checkpoint. Mount a larger /dev/shm (e.g. Docker --shm-size=32g "
            "or K8s emptyDir sizeLimit: 32Gi) or pass --ckpt-dir <dir_with_16GiB_free>."
        )
    if free_gib < 12.0:
        print(
            f"[RL WARN] Only {free_gib:.1f} GiB free in {dest.parent}; BF16 4B weight sync needs ~9 GiB. "
            "Consider passing --ckpt-dir or increasing /dev/shm to >= 32 GiB.",
            flush=True,
        )
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    # Skip files that actor.save_pretrained() rewrites; symlinking them from a
    # read-only model mount (:ro PVC) causes OSError(EROFS) on save_pretrained().
    _rewritten = {
        "model.safetensors.index.json",
        "config.json",
        "generation_config.json",
    }
    for item in Path(model_dir).iterdir():
        if not item.name.endswith(".safetensors") and item.name not in _rewritten:
            os.symlink(item, dest / item.name)
    actor.save_pretrained(dest, safe_serialization=True, max_shard_size="5GB")
    return dest


async def _sync_weights_to_sglang(
    worker_urls: list[str], ckpt_dir: Path, version: int, admin_key: str
) -> None:
    import aiohttp

    headers = {"Authorization": f"Bearer {admin_key}"} if admin_key else {}
    payload = {
        "model_path": str(ckpt_dir),
        "weight_version": str(version),
        "flush_cache": True,
        "abort_all_requests": False,
    }
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=180), headers=headers
    ) as sess:
        async def _post(url: str) -> None:
            async with sess.post(f"{url.rstrip('/')}/update_weights_from_disk", json=payload) as r:
                txt = await r.text()
                assert r.status == 200, f"Weight sync failed on {url}: {r.status} {txt}"
                data = json.loads(txt)
                assert data.get("success") is True, data

        await asyncio.gather(*(_post(u) for u in worker_urls))


async def run_slime_rl_demo(args: argparse.Namespace) -> dict[str, Any]:
    live_mode = bool(args.sglang_router)
    frame_writer: ShmFrameWriter | None = None
    actor = None
    image_token_id = 151655
    num_layers = 0

    if live_mode:
        if not args.model_dir:
            raise ValueError("--sglang-router requires --model-dir <hf_checkpoint>")
        import torch
        from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

        frame_writer = ShmFrameWriter("/dev/shm/robosandbox_slime_demo")
        codec = SimpleVLMCodec.from_checkpoint(args.model_dir, frame_writer=frame_writer)
        model: ReActModel = SGLangReActModel(
            router_url=args.sglang_router,
            codec=codec,
            score_centering_top_k=args.score_centering_top_k,
            default_sampling_params={
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "max_new_tokens": args.max_new_tokens,
            },
        )
        cfg = AutoConfig.from_pretrained(args.model_dir)
        image_token_id = int(cfg.image_token_id)
        tc = getattr(cfg, "text_config", cfg)
        num_layers = int(tc.num_hidden_layers)
        print(f"[RL] Loading BF16 Actor from {args.model_dir} (layers={num_layers})...", flush=True)
        actor = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda:0")
        actor.eval()
    else:
        model = MockReActModel(action_turns=2, seed=args.seed)

    sample_cls = resolve_sample_cls()
    worker_urls = [u.strip() for u in (args.sglang_workers or "").split(",") if u.strip()]
    ckpt_root = Path(getattr(args, "ckpt_dir", Path("/dev/shm/robosandbox_slime_ckpts")))
    step_reports: list[dict[str, Any]] = []
    rpc_urls = resolve_rpc_urls(args) if args.provider == "rpc" else []
    use_multi_pod = len(rpc_urls) > 1
    raw_tasks = [t.strip() for t in (getattr(args, "tasks", None) or "").split(",") if t.strip()]

    try:
        if use_multi_pod:
            from adapters.wondersim import WonderSimRpcEnv
            from robosandbox_api import connect_rpc

            token = resolve_auth_token(args)
            # Probe first reachable Pod to discover default task / env_cfg_type.
            first_env = None
            for probe_url in rpc_urls:
                try:
                    first_env = connect_rpc(
                        probe_url,
                        auth_token=token,
                        request_timeout_s=1200.0,
                        env_cls=WonderSimRpcEnv,
                    )
                    first_env.connect()
                    break
                except Exception:
                    if first_env is not None:
                        try:
                            first_env.close()
                        except Exception:
                            pass
                        first_env = None
            if first_env is None:
                raise RuntimeError(f"No reachable WonderSim RPC Pod among {rpc_urls}")
            try:
                default_env_cfg = resolve_default_env_cfg_type(first_env, args.env_cfg_type)
                default_task = resolve_default_task(first_env, args.task)
            finally:
                first_env.close()

            # Support "task_name" or "task_name@env_cfg_type" entries in --tasks.
            task_specs_pool: list[tuple[str, str]] = []
            for entry in raw_tasks or [default_task]:
                if "@" in entry:
                    t_id, t_cfg = entry.split("@", 1)
                    task_specs_pool.append((t_id.strip(), t_cfg.strip()))
                else:
                    task_specs_pool.append((entry, default_env_cfg))

            print(
                f"=== [Slime RL Demo] provider=rpc_pool pods={len(rpc_urls)} "
                f"tasks={len(task_specs_pool)} default_env_cfg={default_env_cfg} "
                f"mode={'live_sglang_slime' if live_mode else 'mock_cpu'} "
                f"sample_cls={sample_cls.__module__}.{sample_cls.__name__} ===",
                flush=True,
            )
            pod_queue: asyncio.Queue[str] = asyncio.Queue()
            for u in rpc_urls:
                pod_queue.put_nowait(u)

            sampling_params = {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "max_new_tokens": args.max_new_tokens,
            }
            filter_hook_args = Namespace(filter_zero_variance_groups=False)

            async def _rollout_on_pool(
                rl_step: int, rep: int, task_name: str, task_cfg: str, seed: int
            ) -> list[Any]:
                pod_url = await pod_queue.get()
                penv = connect_rpc(
                    pod_url,
                    auth_token=token,
                    request_timeout_s=1200.0,
                    env_cls=WonderSimRpcEnv,
                )
                h_args = Namespace(
                    task_name=task_name,
                    env_cfg_type=task_cfg,
                    image_encoding=args.image_encoding,
                    max_steps=args.max_steps,
                    max_turns=args.max_turns,
                    reuse_session=False,
                    custom_rm_path="demos.consumer.rl.slime_hooks.compute_rm",
                    filter_zero_variance_groups=False,
                    sample_cls=sample_cls,
                )
                try:
                    await asyncio.to_thread(penv.connect)
                    req = sample_cls()
                    req.group_index = rl_step
                    req.prompt = f"{task_name} seed={seed}"
                    req.metadata = {
                        "rollout_id": f"step{rl_step}_g{rep}_s{seed}",
                        "task": task_name,
                        "env_cfg_type": task_cfg,
                        "seed": seed,
                        "pod_url": pod_url,
                    }
                    produced = await generate_rollout(
                        h_args, req, sampling_params, env=penv, model=model
                    )
                    for s in produced:
                        s.metadata["pod_url"] = pod_url
                    return produced
                except Exception as exc:
                    from robosandbox_api import classify_exception

                    err_cls = classify_exception(exc)
                    stub = sample_cls()
                    stub.rollout_id = f"step{rl_step}_g{rep}_s{seed}"
                    stub.group_index = rl_step
                    stub.reward = 0.0
                    stub.remove_sample = True
                    stub.metadata = {
                        "pod_url": pod_url,
                        "failure_kind": "connect_error",
                        "error": str(exc),
                        "error_code": err_cls.code.value if err_cls.code is not None else None,
                        "fault_owner": err_cls.fault_owner,
                        "retryable": err_cls.retryable,
                        "has_valid_reward": err_cls.has_valid_reward,
                    }
                    return [stub]
                finally:
                    try:
                        await asyncio.to_thread(penv.close)
                    except Exception:
                        pass
                    pod_queue.put_nowait(pod_url)

            for rl_step in range(args.rl_steps):
                t_roll0 = time.perf_counter()
                task_name, task_cfg = task_specs_pool[rl_step % len(task_specs_pool)]
                nested = await asyncio.gather(
                    *[
                        _rollout_on_pool(
                            rl_step, rep, task_name, task_cfg, args.seed + rl_step * 100 + rep
                        )
                        for rep in range(args.group_size)
                    ]
                )
                group_samples = [s for sub in nested for s in sub]
                rollout_s = time.perf_counter() - t_roll0

                rewards = await compute_rm(filter_hook_args, group_samples)
                assert isinstance(rewards, list)
                for s, r in zip(group_samples, rewards):
                    s.reward = r

                kept = filter_group(filter_hook_args, group_samples)
                if not kept:
                    step_reports.append(
                        {
                            "rl_step": rl_step,
                            "task": task_name,
                            "env_cfg": task_cfg,
                            "group_kept": False,
                            "rollout_s": round(rollout_s, 3),
                            "errors": [
                                {
                                    "pod": s.metadata.get("pod_url"),
                                    "fault_owner": s.metadata.get("fault_owner"),
                                    "error_code": s.metadata.get("error_code"),
                                    "has_valid_reward": s.metadata.get("has_valid_reward"),
                                    "error": s.metadata.get("error"),
                                }
                                for s in group_samples
                                if getattr(s, "remove_sample", False)
                            ],
                        }
                    )
                    print(
                        f"[RL step {rl_step}] task={task_name} ({task_cfg}) group filtered out "
                        f"(invalid rollout dropped cleanly, errors={step_reports[-1]['errors']})",
                        flush=True,
                    )
                    continue

                advantages = compute_grpo_advantages(group_samples)
                t_tr0 = time.perf_counter()
                if live_mode and actor is not None:
                    train_metrics = slime_actor_update_step(
                        actor,
                        group_samples,
                        advantages,
                        image_token_id=image_token_id,
                        num_layers=num_layers,
                        lr=args.lr,
                    )
                else:
                    train_metrics = mock_grpo_update_step(group_samples, advantages)
                train_s = time.perf_counter() - t_tr0

                sync_s = 0.0
                if live_mode and actor is not None and worker_urls:
                    t_sy0 = time.perf_counter()
                    ckpt_dir = _save_ckpt_to_shm(
                        actor, args.model_dir, ckpt_root / f"v{rl_step + 1}"
                    )
                    await _sync_weights_to_sglang(
                        worker_urls, ckpt_dir, rl_step + 1, args.sglang_admin_key
                    )
                    shutil.rmtree(ckpt_dir, ignore_errors=True)
                    sync_s = time.perf_counter() - t_sy0

                step_summary = {
                    "rl_step": rl_step,
                    "task": task_name,
                    "env_cfg": task_cfg,
                    "pods_used": [s.metadata.get("pod_url") for s in group_samples],
                    "weight_version_after": rl_step + 1,
                    "rollout_s": round(rollout_s, 3),
                    "train_s": round(train_s, 3),
                    "sync_s": round(sync_s, 3),
                    "group_kept": kept,
                    "env_signals": [s.metadata.get("env_signal") for s in group_samples],
                    "rewards": [float(s.reward) for s in group_samples],
                    "advantages": [round(float(a), 5) for a in advantages.tolist()],
                    "tool_traces": [
                        [t["tool"] for t in (s.metadata.get("tool_trace") or [])]
                        for s in group_samples
                    ],
                    "train_metrics": train_metrics,
                }
                step_reports.append(step_summary)
                print(
                    f"[RL step {rl_step}] task={task_name} ({task_cfg}) rollout={rollout_s:.2f}s "
                    f"train={train_s:.2f}s sync={sync_s:.2f}s rewards={step_summary['rewards']} "
                    f"metrics={train_metrics}",
                    flush=True,
                )
        else:
            with open_env_from_args(args) as env:
                task_name = resolve_default_task(env, args.task)
                env_cfg_type = resolve_default_env_cfg_type(env, args.env_cfg_type)
                print(
                    f"=== [Slime RL Demo] provider={args.provider} task={task_name} "
                    f"env_cfg={env_cfg_type} "
                    f"mode={'live_sglang_slime' if live_mode else 'mock_cpu'} "
                    f"sample_cls={sample_cls.__module__}.{sample_cls.__name__} ===",
                    flush=True,
                )

                hook_args = Namespace(
                    task_name=task_name,
                    env_cfg_type=env_cfg_type,
                    image_encoding=args.image_encoding,
                    max_steps=args.max_steps,
                    max_turns=args.max_turns,
                    reuse_session=True,
                    custom_rm_path="demos.consumer.rl.slime_hooks.compute_rm",
                    filter_zero_variance_groups=False,
                    sample_cls=sample_cls,
                )
                sampling_params = {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "max_new_tokens": args.max_new_tokens,
                }

                for rl_step in range(args.rl_steps):
                    t_roll0 = time.perf_counter()
                    group_samples = []
                    for rep in range(args.group_size):
                        seed = args.seed + rl_step * 100 + rep
                        req = sample_cls()
                        req.group_index = rl_step
                        req.prompt = f"{task_name} seed={seed}"
                        req.metadata = {
                            "rollout_id": f"step{rl_step}_g{rep}_s{seed}",
                            "task": task_name,
                            "env_cfg_type": env_cfg_type,
                            "seed": seed,
                        }
                        # 1) Slime custom generate hook: ReAct Harness -> Env score()/finish()
                        produced = await generate_rollout(
                            hook_args, req, sampling_params, env=env, model=model
                        )
                        group_samples.extend(produced)
                    rollout_s = time.perf_counter() - t_roll0

                    # 2) Slime custom RM hook: turn Env score() signal into scalar rewards
                    rewards = await compute_rm(hook_args, group_samples)
                    assert isinstance(rewards, list)
                    for s, r in zip(group_samples, rewards):
                        s.reward = r

                    # 3) Slime dynamic filter hook: drop failed groups
                    kept = filter_group(hook_args, group_samples)
                    if not kept:
                        raise RuntimeError(f"RL step {rl_step}: group filtered out: {group_samples}")

                    # 4) GRPO advantage & policy gradient step
                    advantages = compute_grpo_advantages(group_samples)
                    t_tr0 = time.perf_counter()
                    if live_mode and actor is not None:
                        train_metrics = slime_actor_update_step(
                            actor,
                            group_samples,
                            advantages,
                            image_token_id=image_token_id,
                            num_layers=num_layers,
                            lr=args.lr,
                        )
                    else:
                        train_metrics = mock_grpo_update_step(group_samples, advantages)
                    train_s = time.perf_counter() - t_tr0

                    # 5) Weight sync to SGLang workers (live mode)
                    sync_s = 0.0
                    if live_mode and actor is not None and worker_urls:
                        t_sy0 = time.perf_counter()
                        ckpt_dir = _save_ckpt_to_shm(actor, args.model_dir, ckpt_root / f"v{rl_step + 1}")
                        await _sync_weights_to_sglang(
                            worker_urls, ckpt_dir, rl_step + 1, args.sglang_admin_key
                        )
                        shutil.rmtree(ckpt_dir, ignore_errors=True)
                        sync_s = time.perf_counter() - t_sy0

                    step_summary = {
                        "rl_step": rl_step,
                        "weight_version_after": rl_step + 1,
                        "rollout_s": round(rollout_s, 3),
                        "train_s": round(train_s, 3),
                        "sync_s": round(sync_s, 3),
                        "group_kept": kept,
                        "env_signals": [s.metadata.get("env_signal") for s in group_samples],
                        "rewards": [float(s.reward) for s in group_samples],
                        "advantages": [round(float(a), 5) for a in advantages.tolist()],
                        "tool_traces": [
                            [t["tool"] for t in (s.metadata.get("tool_trace") or [])]
                            for s in group_samples
                        ],
                        "train_metrics": train_metrics,
                    }
                    step_reports.append(step_summary)
                    print(
                        f"[RL step {rl_step}] rollout={rollout_s:.2f}s train={train_s:.2f}s "
                        f"sync={sync_s:.2f}s rewards={step_summary['rewards']} "
                        f"metrics={train_metrics}",
                        flush=True,
                    )

                if getattr(hook_args, "_session_ready", False):
                    env.close_session()
    finally:
        if frame_writer is not None:
            frame_writer.close()
        shutil.rmtree(ckpt_root, ignore_errors=True)

    return {
        "status": "PASS",
        "mode": "slime_rl_live" if live_mode else "slime_rl_mock",
        "provider": args.provider,
        "sample_class": f"{sample_cls.__module__}.{sample_cls.__name__}",
        "steps": step_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train with Slime and the Robot Harness"
    )
    add_provider_args(parser)
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Optional comma-separated task list to rotate across RL steps in multi-Pod pool mode",
    )
    parser.add_argument("--seed", type=int, default=2001)
    parser.add_argument("--rl-steps", type=int, default=2, help="Number of RL update steps")
    parser.add_argument("--group-size", type=int, default=2, help="GRPO samples per step")
    parser.add_argument("--max-turns", type=int, default=6, help="Max ReAct turns per episode")
    parser.add_argument("--sglang-router", type=str, default=None, help="SGLang router URL (omit for mock CPU mode)")
    parser.add_argument("--sglang-workers", type=str, default=None, help="Comma-separated SGLang worker URLs for weight sync")
    parser.add_argument("--sglang-admin-key", type=str, default="", help="Optional Bearer API key for SGLang /update_weights_from_disk")
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("/dev/shm/robosandbox_slime_ckpts"),
        help="Temporary directory for SGLang weight sync checkpoints (needs >= 16 GiB free for 4B BF16)",
    )
    parser.add_argument("--model-dir", type=str, default=None, help="HF checkpoint dir")
    parser.add_argument("--score-centering-top-k", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = asyncio.run(run_slime_rl_demo(args))
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
