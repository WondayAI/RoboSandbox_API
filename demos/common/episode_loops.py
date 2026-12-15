"""Run training and evaluation loops against a SandboxEnv or a SessionLink."""

from __future__ import annotations

from typing import Any

import numpy as np

from robosandbox_api import SandboxEnv
from robosandbox_api.access import SessionLink, exam_view


def _dummy_action_from_obs(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Build a valid dict action matching whatever joint/ee keys the env reports."""
    state = obs.get("state") or {}
    if "joint_pos" in state:
        action: dict[str, np.ndarray] = {
            "joint_pos": np.asarray(state["joint_pos"], dtype=np.float32)
        }
        if "base_twist_b" in state:
            action["base_twist_b"] = np.zeros(3, dtype=np.float32)
        return action
    action = {
        k: np.asarray(v, dtype=np.float32)
        for k, v in state.items()
        if k.endswith("_joint_state")
    }
    return action if action else {"arm_joint_state": np.zeros(6, dtype=np.float32)}


def run_rl_rollout(
    env: SandboxEnv,
    *,
    tasks: str | dict[str, int] = "align_blocks",
    env_cfg_type: str = "arx_x5",
    num_envs: int | None = None,
    image_encoding: str = "raw",
    max_steps: int = 4,
) -> dict[str, Any]:
    """RL training consumer (control connection): receives rewards, supports chunk & partial reset."""
    caps = env.capabilities()
    print(f"[RL] capabilities: tasks={caps.get('task_ids')}, observe={caps.get('supports_observe')}")

    sess = env.create_session(
        tasks=tasks,
        env_cfg_type=env_cfg_type,
        num_envs=num_envs,
        terminate_on_success=True,
        reward_mode="progress_delta",
        image_encoding=image_encoding,
        max_steps=max_steps,
        force=True,
    )
    n = int(sess["num_envs"])
    print(f"[RL] session={sess['session_id']} num_envs={n} tasks={sess['task_names']}")

    rst = env.reset(seeds=[100 + i for i in range(n)])
    obs_list = rst["observations"]

    # 1) Single-step rollout
    actions = [_dummy_action_from_obs(o) for o in obs_list]
    step_res = env.step(actions)
    print(f"[RL] step 1: step_counts={step_res['step_counts']} rewards={step_res.get('rewards')}")

    # 2) Action-chunk rollout (when supported by backend)
    if caps.get("supports_action_chunk"):
        chunks = [[_dummy_action_from_obs(o), _dummy_action_from_obs(o)] for o in step_res["observations"]]
        chunk_res = env.step_chunk(chunks, return_intermediate_obs=False)
        print(
            f"[RL] step_chunk(2): step_counts={chunk_res['step_counts']} "
            f"chunk_rewards={chunk_res.get('chunk_rewards')}"
        )

    # 3) Partial slot reset on slot 0 (when supported by backend)
    if caps.get("supports_independent_reset") and n > 1:
        pr = env.reset(env_ids=[0], seeds=[500])
        print(f"[RL] partial reset env_ids={pr['env_ids']} returned_obs={len(pr['observations'])}")

    fin = env.finish()
    print(f"[RL] finish: scores={fin.get('scores')} summary={fin.get('summary')}")
    env.close_session()
    return fin


def run_policy_with_isolated_view(policy_env: SessionLink) -> None:
    """Run a policy with the observation and action methods of a SessionLink."""
    obs_list = policy_env.get_obs()
    print(
        f"[Policy] SessionLink num_envs={policy_env.num_envs} "
        f"tasks={policy_env.task_names} initial_obs={len(obs_list)}"
    )

    while not policy_env.is_done:
        actions = [_dummy_action_from_obs(o) for o in policy_env.get_obs()]
        res = policy_env.step(actions)
        assert "rewards" not in res, "exam links must never leak rewards"
        assert "reward_breakdown" not in res, "exam links must never leak reward_breakdown"

    print(f"[Policy] finished episode loop, final step_counts={policy_env.step_counts}")

    # The public link omits environment management and scoring.
    for name in ("reset", "score", "finish", "create_session", "_env", "_auth_token"):
        assert not hasattr(policy_env, name)
    print("[Policy] verified: the link exposes no control API or backend")


def run_closed_book_eval(
    examiner_env: SandboxEnv,
    *,
    task_name: str = "align_blocks",
    env_cfg_type: str = "arx_x5",
    num_envs: int = 2,
    image_encoding: str = "raw",
    max_steps: int = 3,
) -> dict[str, Any]:
    """Run a trusted policy in process and let the examiner call finish()."""
    examiner_env.create_session(
        tasks=task_name,
        env_cfg_type=env_cfg_type,
        num_envs=num_envs,
        image_encoding=image_encoding,
        max_steps=max_steps,
        force=True,
    )
    examiner_env.reset(seeds=[1000 + i for i in range(num_envs)])

    with exam_view(env=examiner_env) as policy_env:
        run_policy_with_isolated_view(policy_env)

    report = examiner_env.finish()
    print(f"[Examiner] official score report: scores={report.get('scores')} summary={report.get('summary')}")
    examiner_env.close_session()
    return report
