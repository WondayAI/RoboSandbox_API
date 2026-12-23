[RoboSandbox_API](../README.md) › [Docs](README.md) › **Consumer Guide**

# Consumer Guide: Run Policies Across Any Environment

As an **Environment Consumer**, you call one [`SandboxEnv`](../src/robosandbox_api/base_env/protocol.py) protocol (`reset`, `get_obs`, `take_action`, `finish`) across local Python classes, WebSocket RPC servers, Docker containers, and isolated evaluation links. Every task self-describes its observations and actions via **Robot Data Format v2.0**.

**Jump to:** [First episode](#run-a-first-episode) · [Write a policy](#write-a-policy) · [Connect](#connect-to-an-environment) · [Reuse the loop](#reuse-the-same-episode-loop) · [Inspect inputs/outputs](#check-the-robots-inputs-and-outputs) · [Remaining slots](#run-only-the-remaining-slots) · [Batch policy](#drive-a-batch-policy) · [Join an evaluation](#join-an-evaluation)

---

## Run a first episode

Run a 1-DoF slider task on CPU (Python 3.10+, no simulator or GPU required):

```bash
python -m pip install -e .
python demos/consumer/first_episode.py          # moves +1 cm x 3 -> Goal True, Score 1.0
python demos/consumer/first_episode.py --hold   # stays at 0 cm   -> Goal False, Score 0.0
```

The [slider task](../demos/provider/reach_target.py) gives 5 moves to reach 3 cm and stops early on success. Notice that both runs end with `dones[0] == True`: **Done** means the attempt ended; **Success** (`goal_success`) means the goal was reached.

---

## Write a policy

A policy takes one observation dict and returns one action dict mapping robot parts to fields. Wrap it in a list when calling `take_action` because the protocol always operates on **slots** (parallel environment copies):

```python
from demos.provider.reach_target import ReachTargetEnv
from robosandbox_api import SandboxEnv, open_source

TARGET_M = 0.03


def policy(obs):
    position_m = obs["state"]["arm"]["joint_state"][0]
    move_cm = max(-1, min(1, round((TARGET_M - position_m) * 100)))
    return {"arm": {"joint_state": [move_cm / 100]}}


def run_episode(env: SandboxEnv, task, policy):
    env.create_session(tasks=task, num_envs=1, terminate_on_success=True)
    try:
        env.reset()
        while True:
            obs = env.get_obs()["observations"][0]
            result = env.take_action([policy(obs)])
            if result["dones"][0]:
                break
        return env.finish()
    finally:
        env.close_session()


if __name__ == "__main__":
    with open_source(ReachTargetEnv) as env:
        report = run_episode(env, "reach_target", policy)
        print(report["goal_success"][0], report["scores"][0])  # True 1.0
```

<details>
<summary><strong>Step-by-step payload trace of the first move</strong></summary>

| Stage | Value |
| --- | --- |
| `obs["state"]` after `reset()` | `{"arm": {"joint_state": [0.0]}}` (meters) |
| `policy(obs)` | `{"arm": {"joint_state": [0.01]}}` (`delta` of +1 cm) |
| Argument to `take_action()` | `[{"arm": {"joint_state": [0.01]}}]` (outer list = slots) |
| Return value of `take_action()` | `{"step_counts": [1], "dones": [False], "executed": [True]}` |
| Next `obs["state"]` from `get_obs()` | `{"arm": {"joint_state": [0.01]}}` |

- Call `score()` to inspect progress mid-episode without ending it.
- Call `finish()` for the final report, or `abort()` to discard the attempt.
- To run multiple episodes in one session, call `reset()` again and call `close_session()` once at the end.

</details>

---

## Connect to an environment

Install `python -m pip install -e '.[rpc]'` for RPC, Docker, or remote evaluations.

| What you have | Entry point & next step |
| --- | --- |
| A local `BaseEnv` Python class | `open_source(EnvClass)` |
| A running RPC service URL + token | `connect_rpc(url, auth_token=token)` · [Local RPC walkthrough](../demos/README.md#local-rpc-walkthrough) |
| A compatible Docker image | `open_docker(DockerConfig(...))` · [Docker inspection](../demos/consumer/basic/inspect_docker.py) |
| A WonderSim service or container | `WonderSimRpcEnv` · [WonderSim Guide](wondersim.md#run-the-bundled-episode) |
| A candidate credential (`SessionAuth`) | `link_session(auth=auth)` · [Join an evaluation](#join-an-evaluation) |

---

## Reuse the same episode loop

Swap both the robot (from slider to a two-arm mock robot) and the transport (from local Python to WebSocket RPC) without changing `run_episode`. Start `python demos/provider/serve.py` in Terminal 1, then run:

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import SandboxEnv, connect_rpc, hold_action, open_source
from run_policy import run_episode  # from the snippet above


def evaluate(env: SandboxEnv):
    return run_episode(env, "align_blocks", lambda obs: hold_action(obs, env.action_spec))["scores"]


with open_source(DemoSourceRobotEnv) as env:
    print("Local", evaluate(env))   # Local [1.0]

with connect_rpc("ws://127.0.0.1:19100") as env:
    print("RPC", evaluate(env))     # RPC [1.0]
```

---

## Check the robot's inputs and outputs

Before connecting a policy to a new robot or task, inspect its `action_spec`, `state_spec`, `get_doc()`, and `get_robot_description()`:

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import iter_fields, open_source

with open_source(DemoSourceRobotEnv) as env:
    print("Tasks:", env.capabilities()["task_ids"])
    session = env.create_session(tasks="align_blocks", num_envs=1)
    try:
        spec = session["task_specs"][0]
        for part, name, field in iter_fields(spec["metadata"]["action_spec"]):
            print(f"{part}/{name}", field["shape"], field.get("unit"), field.get("mode"))
        env.reset()
        obs = env.get_obs()["observations"][0]
        print("Left arm joints:", obs["state"]["left_arm"]["joint_state"].shape)  # (6,)
        print("Head camera:", obs["vision"]["cam_head"]["color"].shape)          # (24, 24, 3)
        env.abort(reason="Inspection complete")
    finally:
        env.close_session()
```

- **Mutually exclusive fields:** If a part declares both `joint_state` and `ee_pose`, send **exactly one** per step.
- **Multiple slots:** Each slot has its own spec at `env.task_specs[i]["metadata"]["action_spec"]` (`env.action_spec` is slot 0 only).
- **Action chunks:** When `capabilities().get("supports_action_chunk")` is `True`, send `env.take_action_chunk([[a, b, c]])` (indexed `[slot][step]`).
- **Full vocabulary:** See [Robot Data Format v2.0](base-env-api.md#robot-data-format-v20) and the [dual-arm replay example](base-env-api.md#dual-arm-replay-example).

---

## Run only the remaining slots

When slots finish at different times (`auto_reset=False`), keep an active `ids` list and pass it to both `get_obs` and `take_action`:

```python
ids = list(range(len(env.task_specs)))
while ids:
    frames = env.get_obs(env_ids=ids)["observations"]
    actions = [policy(obs) for obs in frames]
    result = env.take_action(actions, env_ids=ids)
    if not all(result["executed"][slot] for slot in ids):
        raise RuntimeError("An active slot skipped its action")
    ids = [slot for slot in ids if not result["dones"][slot]]
```

| Call with `ids = [2, 0]` (slot 1 already done) | Slot 2 | Slot 0 |
| --- | --- | --- |
| `get_obs(env_ids=ids)` — **request order** | `frames[0]` | `frames[1]` |
| `take_action(actions, env_ids=ids)` — **request order** | `actions[0]` | `actions[1]` |
| `result["executed"]`, `result["dones"]`, `result["step_counts"]` — **full session order (`0..N-1`)** | `result["dones"][2]` | `result["dones"][0]` |

> For portability across providers (including shared-clock simulators), pass **every unfinished slot** in `env_ids` unless `capabilities().get("supports_independent_step")` is `True`.

---

## Drive a batch policy

Run `python demos/consumer/evaluation/demo_policy.py --stagger` to see a standalone XPolicyLab-style batch policy loop running over a [session link](session-access.md) on CPU.

| Policy need | Where to read it on `view` |
| --- | --- |
| Session size & remaining slots | `view.num_envs`, `view.active_env_ids` (updated after each `take_action`) |
| Benchmark, task, robot config | `view.task_specs[i]` (`bench_name`, `task_name`, `env_cfg_type`) |
| Robot layout & action shapes | `view.get_robot_description(env_ids=[i])[0]["parts"]`, `view.task_specs[i]["metadata"]["action_spec"]` |
| Image decoding | Call `decode_obs_images(observations)` once (decodes JPEG bytes in place; leaves raw RGB arrays untouched) |

<details>
<summary><strong>How <code>eval_episode</code> keeps multi-step predictions aligned across staggered slots</strong></summary>

1. Reset policy memory once; loop while `ids = view.active_env_ids` is non-empty.
2. Read `frames = view.get_obs(env_ids=ids)["observations"]`, decode JPEG frames with `decode_obs_images(frames)`, and call `update_obs` on every step (even between predictions).
3. When the current action horizon is exhausted, predict `action_horizon` steps per slot via `get_action(ids)` and key each sequence by its original slot ID.
4. Pop one action per active slot, call `view.take_action(actions, env_ids=ids)`, verify `result["executed"][slot]`, and drop unused actions for any slot that became done while preserving surviving slots' queues.

See the expected trace in [Consumer Demos](../demos/consumer/README.md#run-a-batch-policy).

</details>

---

## Join an evaluation

When an examiner provides a `SessionAuth` credential, join the already-reset episode with `link_session(auth=auth)`. Only the examiner sees seeds, scores, and `privileged_info`:

```python
from demos.consumer.evaluation.demo_policy import DemoPolicy, eval_episode
from robosandbox_api.access import link_session


def candidate(auth):
    with link_session(auth=auth) as view:
        eval_episode(view, DemoPolicy(view.action_spec))
```

Try the end-to-end two-process demo (`pip install -e '.[rpc]'`):

```bash
python demos/consumer/evaluation/examiner.py   # launches candidate.py -> Examiner scores [0.5]
```

---

## Next steps

- [Environments & Transports](environments.md) — Source, RPC, Docker, and `AsyncPodPool` controls
- [Session Access & Isolation](session-access.md) — Candidate credentials, views, and public-field filtering
- [Consumer Demos](../demos/consumer/README.md) — SGLang inference, Slime RL, and WonderSim replay
- [Complete API & Data Format Reference](base-env-api.md) — All signatures, Robot Data Format v2.0, and error codes
