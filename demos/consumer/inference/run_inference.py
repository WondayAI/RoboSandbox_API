"""Evaluate one task with a trusted, in-process Robot Harness policy.

Run ``python demos/consumer/inference/run_inference.py`` with the built-in
environment and model. For a separate candidate process, see
``demos/consumer/evaluation/examiner.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demos.common.env_factory import (  # noqa: E402
    add_provider_args,
    open_env_from_args,
    resolve_default_env_cfg_type,
    resolve_default_task,
)
from demos.common.robot_harness import (  # noqa: E402
    Harness,
    MockReActModel,
    ReActModel,
    SGLangReActModel,
    ShmFrameWriter,
    SimpleVLMCodec,
    build_context,
)
from robosandbox_api import ErrorCode, SandboxEnv, SandboxError  # noqa: E402
from robosandbox_api.access import SessionLink, exam_view  # noqa: E402


def verify_closed_book_isolation(policy_view: SessionLink) -> dict[str, Any]:
    """Check the public view surface for accidental exposure."""
    blocked_apis: list[str] = []
    for forbidden in ("create_session", "reset", "score", "finish", "abort", "close_session"):
        try:
            getattr(policy_view, forbidden)
            raise AssertionError(f"SessionLink unexpectedly exposed control method {forbidden!r}")
        except AttributeError:
            blocked_apis.append(forbidden)

    hidden_attrs: list[str] = []
    for internal in ("_step_fn", "_env", "_auth_token", "_secret_reward_weights"):
        try:
            getattr(policy_view, internal)
            raise AssertionError(f"SessionLink unexpectedly exposed internal attr {internal!r}")
        except AttributeError:
            hidden_attrs.append(internal)

    try:
        snap = policy_view.get_obs(env_ids=[0])
    except SandboxError as exc:
        if exc.code != ErrorCode.UNSUPPORTED_OPERATION:
            raise
        snap = None
    if snap is not None and ("rewards" in snap or "reward_breakdown" in snap):
        raise AssertionError("SessionLink.get_obs() leaked reward fields!")
    return {
        "blocked_apis": blocked_apis,
        "hidden_attrs": hidden_attrs,
        "get_obs_reward_free": True if snap is not None else None,
    }


async def run_infer_episode(
    examiner_env: SandboxEnv,
    *,
    model: ReActModel,
    task_name: str,
    env_cfg_type: str = "arx_x5",
    action_type: str = "ee",
    image_encoding: str = "jpeg",
    seed: int = 1001,
    max_steps: int = 20,
    max_turns: int = 6,
    sampling_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the policy through a local session link and score it from the full environment."""
    harness = Harness(model, max_turns=max_turns, sampling_params=sampling_params)
    examiner_env.create_session(
        tasks=task_name,
        env_cfg_type=env_cfg_type,
        num_envs=1,
        action_type=action_type,
        image_encoding=image_encoding,
        jpeg_quality=85,
        max_steps=max_steps,
        terminate_on_success=False,
        force=True,
    )
    try:
        examiner_env.reset(seeds=[seed])
        with exam_view(env=examiner_env) as view:
            isolation_check = verify_closed_book_isolation(view)
            ctx = build_context(view, episode_id=f"eval_{task_name}_s{seed}")
            ep_result = await harness.run_turn(ctx)

        examiner_env.score(final_check=True)
        finish_report = examiner_env.finish()
    finally:
        examiner_env.close_session()

    scores = finish_report["scores"]
    goal_success = finish_report["goal_success"]

    return {
        "mode": "infer_eval",
        "episode_id": ep_result.episode_id,
        "task_name": task_name,
        "seed": seed,
        "instruction": ep_result.instruction,
        "isolation_verified": isolation_check,
        "harness": {
            "turns": len(ep_result.turns),
            "stop_reason": ep_result.stop_reason,
            "agent_finished": ep_result.agent_finished,
            "finish_status": ep_result.finish_status,
            "finish_summary": ep_result.finish_summary,
            "step_count": ep_result.step_count,
            "wall_s": ep_result.wall_s,
            "tool_trace": ep_result.tool_trace,
        },
        "examiner_evaluation": {
            "score": float(scores[0]),
            "goal_success": bool(goal_success[0]),
            "summary": finish_report.get("summary"),
            "reward_breakdown": (finish_report.get("reward_breakdown") or [{}])[0],
        },
    }


def _build_model(args: argparse.Namespace) -> tuple[ReActModel, ShmFrameWriter | None]:
    if not args.sglang_url:
        return MockReActModel(action_turns=2, seed=args.seed), None
    if not args.model_dir:
        raise ValueError("--sglang-url requires --model-dir <hf_checkpoint_dir> for tokenizer/processor")
    frame_writer = ShmFrameWriter("/dev/shm/robosandbox_infer_demo")
    codec = SimpleVLMCodec.from_checkpoint(args.model_dir, frame_writer=frame_writer)
    model = SGLangReActModel(
        router_url=args.sglang_url,
        codec=codec,
        default_sampling_params={
            "temperature": args.temperature,
            "top_p": 0.95,
            "max_new_tokens": args.max_new_tokens,
        },
    )
    return model, frame_writer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trusted policy through a local exam link with Robot Harness"
    )
    add_provider_args(parser)
    parser.add_argument("--seed", type=int, default=1001, help="Episode reset seed")
    parser.add_argument("--max-turns", type=int, default=6, help="Max ReAct agent turns")
    parser.add_argument("--sglang-url", type=str, default=None, help="SGLang router URL (omit for MockReActModel)")
    parser.add_argument("--model-dir", type=str, default=None, help="HF checkpoint dir for tokenizer/image processor")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    model, frame_writer = _build_model(args)
    try:
        with open_env_from_args(args) as env:
            task_name = resolve_default_task(env, args.task)
            env_cfg_type = resolve_default_env_cfg_type(env, args.env_cfg_type)
            print(
                f"=== [Infer Demo] provider={args.provider} task={task_name} env_cfg={env_cfg_type} "
                f"model={'SGLang' if args.sglang_url else 'MockReActModel'} ===",
                flush=True,
            )
            report = asyncio.run(
                run_infer_episode(
                    env,
                    model=model,
                    task_name=task_name,
                    env_cfg_type=env_cfg_type,
                    action_type=args.action_type,
                    image_encoding=args.image_encoding,
                    seed=args.seed,
                    max_steps=args.max_steps,
                    max_turns=args.max_turns,
                )
            )
    finally:
        if frame_writer is not None:
            frame_writer.close()

    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
