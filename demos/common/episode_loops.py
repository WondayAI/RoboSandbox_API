"""Run training and evaluation loops against a SandboxEnv or a SessionLink."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from robosandbox_api import Action, SandboxEnv, hold_action
from robosandbox_api.access import SessionLink, exam_view


def hold_all(env: SandboxEnv | SessionLink, observations: Sequence[dict[str, Any]]) -> list[Action]:
    """Keep every slot where it is, using each slot's own action spec."""
    specs = env.task_specs
    return [
        hold_action(
            obs,
            ((specs[i].get("metadata") or {}).get("action_spec") if i < len(specs) else None)
            or env.action_spec
            or {},
        )
        for i, obs in enumerate(observations)
    ]


def run_rl_rollout(
    env: SandboxEnv,
    *,
    tasks: str | dict[str, int] = "align_blocks",
    env_cfg_type: str = "arx_x5",
    num_envs: int | None = None,
    image_encoding: str = "raw",
    max_steps: int = 4,
) -> dict[str, Any]:
    """RL training consumer (control connection): step, action chunk and partial reset."""
    caps = env.capabilities()
    print(f"[RL] capabilities: tasks={caps.get('task_ids')}, get_obs={caps.get('supports_get_obs')}")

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
    names = [spec["task_name"] for spec in sess["task_specs"]]
    print(f"[RL] session={sess['session_id']} num_envs={n} tasks={names}")

    env.reset(seeds=[100 + i for i in range(n)])
    obs_list = env.get_obs()["observations"]

    # 1) Single-step rollout
    actions = hold_all(env, obs_list)
    step_res = env.take_action(actions)
    print(f"[RL] step 1: step_counts={step_res['step_counts']} executed={step_res['executed']}")

    # 2) Action-chunk rollout (when supported by backend)
    if caps.get("supports_action_chunk"):
        chunks = [[action, action] for action in actions]
        chunk_res = env.take_action_chunk(chunks)
        print(
            f"[RL] take_action_chunk(2): step_counts={chunk_res['step_counts']} "
            f"executed_steps={chunk_res['executed_steps']} cancelled={chunk_res['cancelled']}"
        )

    # 3) Partial slot reset on slot 0 (when supported by backend)
    if caps.get("supports_independent_reset") and n > 1:
        pr = env.reset(env_ids=[0], seeds=[500])
        print(f"[RL] partial reset of slot 0: seeds={pr['seeds']}")

    fin = env.finish()
    print(f"[RL] finish: scores={fin.get('scores')} summary={fin.get('summary')}")
    env.close_session()
    return fin


def run_policy_with_isolated_view(policy_env: SessionLink) -> None:
    """Run a policy with the observation and action methods of a SessionLink."""
    obs_list = policy_env.get_obs()["observations"]
    print(
        f"[Policy] SessionLink num_envs={policy_env.num_envs} "
        f"tasks={policy_env.task_names} initial_obs={len(obs_list)}"
    )

    while not policy_env.is_done:
        res = policy_env.take_action(hold_all(policy_env, obs_list))
        assert "rewards" not in res, "exam links must never leak rewards"
        assert "reward_breakdown" not in res, "exam links must never leak reward_breakdown"
        obs_list = policy_env.get_obs()["observations"]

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
