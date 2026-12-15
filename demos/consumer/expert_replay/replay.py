"""Replay recorded actions and compare the official score with a hold baseline.

Use ``--trace`` for an action trace or ``--bundle-dir`` for a trusted directory
containing ``traj_joint_path.pkl`` and ``alignment.json``. The default trace
requires the pi_x5_mobile task listed in ``demos/consumer/README.md``.
Pass ``--verify-nop`` to check the hold baseline before replay.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from copy import copy
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demos.common.env_factory import add_provider_args, open_env_from_args  # noqa: E402

DEFAULT_TRACE = Path(__file__).resolve().parent / "assets" / "sample_211_pi_x5_ee_trace.json"


def _load_trace_actions(trace_path: Path) -> dict[str, Any]:
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("actions"), list):
        raise ValueError(f"Invalid trace file {trace_path}: expected dict with 'actions' list")
    return data


def _load_bundle_joint_actions(
    bundle_dir: Path,
    act_joint_names: list[str],
    q0: np.ndarray,
    *,
    settle_steps: int = 15,
    warmup_steps: int = 5,
) -> list[dict[str, Any]]:
    align = json.loads((bundle_dir / "alignment.json").read_text(encoding="utf-8"))
    pkl = pickle.loads((bundle_dir / "traj_joint_path.pkl").read_bytes())
    jp = pkl["joint_path"]
    ticks = [t for t in align["action_native_ticks"] if isinstance(t, int) and 0 <= t < len(jp)]

    def _to_act(qpos: dict[str, float]) -> dict[str, Any]:
        vec = np.asarray(q0, dtype=np.float32).copy()
        for i, jn in enumerate(act_joint_names):
            if jn in qpos:
                vec[i] = float(qpos[jn])
        return {"joint_pos": vec}

    actions = [_to_act(jp[0][0]["qpos"])] * max(0, warmup_steps)
    actions.extend(_to_act(jp[t][0]["qpos"]) for t in ticks)
    if actions and settle_steps > 0:
        actions.extend([actions[-1]] * settle_steps)
    return actions


def _maybe_save_frame(obs: dict[str, Any], out_dir: Path | None, idx: int, cam: str) -> None:
    if out_dir is None:
        return
    vision = obs.get("vision") or {}
    entry = vision.get(cam)
    if not isinstance(entry, dict) or entry.get("color") is None:
        return
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(entry["color"], dtype=np.uint8)).save(out_dir / f"frame_{idx:04d}.png")


def run_demo(args: argparse.Namespace) -> dict[str, Any]:
    trace_data: dict[str, Any] | None = None
    if args.bundle_dir is None:
        trace_path = args.trace or DEFAULT_TRACE
        trace_data = _load_trace_actions(trace_path)

    task_name = args.task or (trace_data["task_name"] if trace_data else None)
    env_cfg_type = args.env_cfg_type or (trace_data["env_cfg_type"] if trace_data else "pi_x5_mobile")
    action_type = (
        args.action_type
        if args.action_type_explicit
        else (trace_data["action_type"] if trace_data else "joint")
    )
    seed = args.seed if args.seed is not None else int(trace_data.get("seed", 42) if trace_data else 42)
    if not task_name:
        raise ValueError("--task is required when using --bundle-dir")

    report: dict[str, Any] = {
        "task_name": task_name,
        "env_cfg_type": env_cfg_type,
        "action_type": action_type,
        "seed": seed,
        "nop_baseline": None,
        "replay": None,
    }

    # WonderSim selects the robot at Docker startup, before create_session().
    provider_args = copy(args)
    provider_args.env_cfg_type = env_cfg_type
    with open_env_from_args(provider_args) as env:
        # Optional Nop = 0 baseline sanity check
        if args.verify_nop:
            print(f"=== [1/2] Nop=0 Baseline ({task_name} | {env_cfg_type} | seed={seed}) ===", flush=True)
            env.create_session(
                tasks=task_name,
                env_cfg_type=env_cfg_type,
                num_envs=1,
                terminate_on_success=True,
                action_type=action_type,
                reward_mode="sparse",
                image_encoding=args.image_encoding,
                max_steps=30,
                force=True,
            )
            rst_nop = env.reset(seeds=[seed])
            obs_nop = rst_nop["observations"][0]
            if action_type == "ee":
                hold_act: dict[str, Any] = {
                    "left_ee_pose": np.asarray(obs_nop["state"]["left_ee_pose"], dtype=np.float32),
                    "left_ee_aperture": 1.0,
                    "right_ee_pose": np.asarray(obs_nop["state"]["right_ee_pose"], dtype=np.float32),
                    "right_ee_aperture": 1.0,
                }
            else:
                hold_act = {"joint_pos": np.asarray(obs_nop["state"]["joint_pos"], dtype=np.float32)}
            for _ in range(5):
                env.step([hold_act])
            env.score(final_check=True)
            fin_nop = env.finish()
            env.close_session()
            report["nop_baseline"] = {
                "score": float(fin_nop["scores"][0]),
                "goal_success": bool(fin_nop["goal_success"][0]),
                "steps": int(fin_nop["step_counts"][0]),
            }
            print(f"  Nop=0 result: {report['nop_baseline']}", flush=True)
            assert report["nop_baseline"]["score"] == 0.0 and not report["nop_baseline"]["goal_success"]

        # Closed-box terminate_on_success=True expert trajectory replay
        print(f"=== Closed-Box Replay ({task_name} | {env_cfg_type} | action_type={action_type} | seed={seed}) ===", flush=True)
        t0 = time.perf_counter()
        expected_len = len(trace_data["actions"]) if trace_data else 400
        env.create_session(
            tasks=task_name,
            env_cfg_type=env_cfg_type,
            num_envs=1,
            terminate_on_success=True,
            action_type=action_type,
            reward_mode="sparse",
            image_encoding=args.image_encoding,
            max_steps=expected_len + args.settle_steps + 40,
            force=True,
        )
        rst = env.reset(seeds=[seed])
        obs0 = rst["observations"][0]
        _maybe_save_frame(obs0, args.save_frames_dir, 0, args.camera)

        sc_init = env.score(final_check=False)
        init_score = float(sc_init["scores"][0])
        init_ok = bool(sc_init["goal_success"][0])
        print(f"  Initial score={init_score} goal_success={init_ok}", flush=True)

        if trace_data is not None:
            actions = list(trace_data["actions"])
            if args.settle_steps > 0 and actions:
                actions.extend([actions[-1]] * args.settle_steps)
        else:
            meta = obs0.get("metadata") or {}
            act_names = list((meta.get("action_spec") or meta.get("robot_spec") or {}).get("joint_names") or ())
            q0 = np.asarray(obs0["state"]["joint_pos"], dtype=np.float32)
            actions = _load_bundle_joint_actions(
                args.bundle_dir, act_names, q0, settle_steps=args.settle_steps
            )

        max_reward = 0.0
        first_success_step: int | None = None
        for idx, act in enumerate(actions, start=1):
            res = env.step([act])
            obs = res["observations"][0]
            if args.save_frames_dir is not None and (idx % args.frame_stride == 0 or res["dones"][0]):
                _maybe_save_frame(obs, args.save_frames_dir, idx, args.camera)
            step_cnt = int(res["step_counts"][0])
            r_val = float(res["rewards"][0])
            bd = (res.get("reward_breakdown") or [{}])[0]
            g_ok = bool(bd.get("goal_success", False))
            max_reward = max(max_reward, r_val)
            if (r_val >= 1.0 or g_ok) and first_success_step is None:
                first_success_step = step_cnt
                print(
                    f"  [PASS] reward transitioned 0.0 -> {r_val:.1f} (goal_success={g_ok}) at step {step_cnt}!",
                    flush=True,
                )
            if res["dones"][0]:
                print(
                    f"  Episode done at step {step_cnt}: reason={(res.get('terminal_reasons') or [None])[0]} reward={r_val}",
                    flush=True,
                )
                break

        sc_final = env.score(final_check=True)
        fin = env.finish()
        env.close_session()
        wall_s = round(time.perf_counter() - t0, 2)

        report["replay"] = {
            "initial_score": init_score,
            "final_score_check": float(sc_final["scores"][0]),
            "final_score": float(fin["scores"][0]),
            "goal_success": bool(fin["goal_success"][0]),
            "max_reward": max_reward,
            "first_success_step": first_success_step,
            "total_steps": int(fin["step_counts"][0]),
            "terminal_reason": (fin.get("terminal_reasons") or [None])[0],
            "wall_s": wall_s,
        }
        print("  Replay summary:", json.dumps(report["replay"], ensure_ascii=False), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay an expert trajectory and check its score"
    )
    add_provider_args(parser)
    parser.add_argument("--trace", type=Path, default=None, help=f"Closed-box JSON action trace (default: {DEFAULT_TRACE.name})")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Optional traj_joint_path.pkl + alignment.json directory")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic reset seed (default from trace or 42)")
    parser.add_argument("--settle-steps", type=int, default=0, help="Extra final-pose hold steps after trajectory end")
    parser.add_argument("--verify-nop", action="store_true", help="Also run a 5-step Nop=0 baseline before replaying")
    parser.add_argument("--save-frames-dir", type=Path, default=None, help="Optional directory to save RGB PNG frames")
    parser.add_argument("--frame-stride", type=int, default=2, help="Save every Nth frame when --save-frames-dir is set")
    parser.add_argument("--camera", type=str, default="cam_head", help="Camera name when saving frames")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    # Track whether --action-type was explicitly passed by caller
    raw_argv = sys.argv[1:]
    args = parser.parse_args(raw_argv)
    args.action_type_explicit = "--action-type" in raw_argv

    if args.provider == "source":
        parser.error(
            "The bundled source demo cannot replay expert trajectories. "
            "Select a provider with the matching task and robot, e.g. --provider rpc --url ws://HOST:19100."
        )
    report = run_demo(args)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not report["replay"]["goal_success"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
