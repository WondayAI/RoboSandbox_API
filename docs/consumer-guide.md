# Use robot environments through one protocol

As an **Environment Consumer**, you use the [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) to run a policy, evaluate a model or train an agent. The same `reset()`, `get_obs()` and `take_action()` calls work across environments. Each task describes the observations you can read and the actions you can send.

[Run a first episode](#run-a-first-episode) · [Write a policy](#write-a-policy) · [Connect to an environment](#connect-to-an-environment) · [Reuse the loop](#reuse-the-same-episode-loop) · [Inspect a robot](#check-the-robots-inputs-and-outputs) · [Join an evaluation](#join-an-evaluation)

## Run a first episode

From the repository root, run the same task with two policies. You need Python 3.10+ and a CPU.

```bash
python -m pip install -e .
python demos/consumer/first_episode.py
python demos/consumer/first_episode.py --hold
```

The [task](../demos/provider/reach_target.py) gives the robot five moves to slide from 0 cm to 3 cm. The [demo](../demos/consumer/first_episode.py) stops early on success.

| Policy | Moves in cm | Steps | Goal reached | Score |
| --- | --- | --- | --- | --- |
| Move toward the target | +1, +1, +1 | 3 | True | 1.0 |
| Hold still | 0, 0, 0, 0, 0 | 5 | False | 0.0 |

Both runs end with `dones[0] == True`. **Done** means the attempt ended. **Success** means the robot reached the goal.

## Write a policy

Save this as `run_policy.py` in the repository root and run `python run_policy.py`. The policy receives one observation and returns one action dictionary. The action maps the robot part `arm` to its field `joint_state`. The loop wraps it in a list because the environment expects one action per parallel copy of the task, called a **slot**.

```python
from demos.provider.reach_target import ReachTargetEnv
from robosandbox_api import SandboxEnv, open_source

TARGET_M = 0.03  # From the instruction "Move the slider to 0.03 m."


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
            action = policy(obs)
            result = env.take_action([action])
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

**Try a different policy.** Replace the body of `policy` with `return {"arm": {"joint_state": [0.0]}}`. Run it again to get `False 0.0`. The task and scoring rules stay the same.

| During the first move | Value |
| --- | --- |
| `obs["state"]` from `get_obs()` after reset | `{"arm": {"joint_state": [0.0]}}`, the slider position in meters |
| `policy(obs)` | `{"arm": {"joint_state": [0.01]}}`, a move of 1 cm |
| Argument to `take_action()` | `[{"arm": {"joint_state": [0.01]}}]` |
| `result` from `take_action()` | `{"step_counts": [1], "dones": [False], "executed": [True]}` |
| `env.get_obs()["observations"][0]["state"]` | `{"arm": {"joint_state": [0.01]}}` |

The task's `action_spec` declares `arm/joint_state` as a `delta` in meters. Print `env.get_doc()` to read every field with its shape, unit and mode.

Use `score()` to check progress mid-run. Use `finish()` for the final report or `abort()` to discard the attempt. To compare several policies in one session, call `reset()` after each `finish()` and save `close_session()` for the end. The example above releases its session after one attempt.

## Connect to an environment

Choose the entry point that matches what the Provider gave you. Install `python -m pip install -e '.[rpc]'` for RPC, Docker or an evaluation over the network.

| What you have | How to start |
| --- | --- |
| A Python environment class | Pass the class to `open_source(EnvClass)`, as in the example above. |
| A service URL and control credential | Use `connect_rpc(url, auth_token=token)`. [Inspect a running service](wondersim.md#inspect-a-running-service) or [try RPC locally](../demos/README.md#local-rpc-walkthrough). |
| A Docker image | With Docker running, try `python demos/consumer/basic/inspect_docker.py --image "$SANDBOX_IMAGE"`. See [the client code](../demos/consumer/basic/inspect_docker.py) for `open_docker`. |
| A WonderSim sandbox | [Replay a recorded episode](wondersim.md#run-the-bundled-episode) before replacing the recording with your policy. |
| A candidate credential (`SessionAuth`) | [Join the examiner's episode](#join-an-evaluation). The examiner controls reset and scoring. |

## Reuse the same episode loop

Switch from the slider to a two-arm robot. The robot accepts absolute joint targets, so replace the slider policy with `hold_action`, which sends each reading back as the target at the same path. Keep `run_episode` from [`run_policy.py`](#write-a-policy) unchanged.

Run `python demos/provider/serve.py` in one terminal after installing `.[rpc]`. In a second terminal, run the following Python from the repository root. It uses the same [mock robot adapter](../demos/provider/mock_robot.py) locally and over RPC.

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import SandboxEnv, connect_rpc, hold_action, open_source
from run_policy import run_episode


def evaluate(env: SandboxEnv):
    spec = env.describe_task("align_blocks", action_type="joint")
    action_spec = spec["metadata"]["action_spec"]
    return run_episode(env, "align_blocks", lambda obs: hold_action(obs, action_spec))["scores"]


with open_source(DemoSourceRobotEnv) as env:
    print("Local", evaluate(env))

with connect_rpc("ws://127.0.0.1:19100") as env:
    print("RPC", evaluate(env))
```

Expect `Local [1.0]` and `RPC [1.0]`. The mock robot scores the fraction of its step budget used. Both runs take all four steps. Stop the demo server with Ctrl+C.

## Check the robot's inputs and outputs

Before switching robots, find out what your policy will receive and which actions it can send. Run this example with the [two-arm mock robot](../demos/provider/mock_robot.py) to see the action paths, a joint reading and a camera frame.

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import iter_fields, open_source

with open_source(DemoSourceRobotEnv) as env:
    print(env.capabilities()["task_ids"])
    spec = env.describe_task("align_blocks", action_type="joint")
    for part, name, field in iter_fields(spec["metadata"]["action_spec"]):
        print(f"{part}/{name}", field["shape"], field.get("unit"), field.get("mode"))
    env.create_session(tasks="align_blocks", action_type="joint", num_envs=1)
    try:
        env.reset()
        obs = env.get_obs()["observations"][0]
        print(obs["state"]["left_arm"]["joint_state"].shape)  # (6,)
        print(obs["vision"]["cam_head"]["color"].shape)  # (24, 24, 3)
        env.abort(reason="Inspection complete")
    finally:
        env.close_session()
```

The mock robot accepts six joint targets and one gripper opening per arm, for example `left_arm/joint_state [6] rad absolute`. Its action paths match its state paths, so the [hold policy](../demos/consumer/basic/hold_joints.py) can send the current readings back with `hold_action`. Check each new task's paths, shapes, units and frames before reusing that policy. `env.get_doc()` explains them in text and `env.get_robot_description()` lists the joint order and links behind each path.

If your recording combines both arms in one vector, follow the [dual-arm replay example](base-env-api.md#dual-arm-replay-example) to map it to the fields this robot accepts. [Robot Data Format v2.0](base-env-api.md#robot-data-format-v20) lists every part and field an environment can declare.

- **One slot.** Read `env.action_spec` after creating the session. To control end-effectors, use `action_type="ee"` in both `describe_task` and `create_session` if supported.
- **Several slots.** Send `env.take_action([a, b])` for two robots. Check `result["executed"][i]` and read `env.get_obs()["observations"][i]` for slot `i`. Each slot can have its own task and `env.task_specs[i]["metadata"]["action_spec"]`.
- **Several steps.** If `supports_action_chunk` is enabled, send `env.take_action_chunk([[a, b, c]])` for three moves in one slot. Check `executed_steps` and `cancelled` for early stops as in the [two-slot example](base-env-api.md#two-slot-example). Call `get_obs()` to read the current frames.

## Join an evaluation

If an examiner gave you a candidate credential, join with `link_session(auth=auth)`. The examiner has already started the episode. Your policy reads `view.get_obs()["observations"]`, sends actions with `view.take_action(...)` and stops when `view.is_done` or when it chooses to exit. Only the examiner receives the score.

Run `python demos/consumer/evaluation/examiner.py` to launch a [candidate](../demos/consumer/evaluation/candidate.py) locally. It takes two steps. The examiner prints `Examiner scores [0.5]`. See [session access](session-access.md) for credentials and visible sensor data.

## Next steps

[Run model inference](../demos/consumer/README.md#run-inference) · [Train with RL](../demos/consumer/README.md#rl-training) · [Replay a trajectory](../demos/consumer/README.md#expert-replay) · [Look up API fields](base-env-api.md) · [Troubleshoot errors](base-env-api.md#errors)
