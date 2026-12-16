# Use robot environments through one protocol

As an **Environment Consumer**, you use the [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) to run a policy, evaluate a model or train an agent. The same `reset()` and `step()` calls work across environments. Each task describes the observations you can read and the actions you can send.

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

Save this as `run_policy.py` in the repository root and run `python run_policy.py`. The policy receives one observation and returns one action dictionary. The loop wraps it in a list because the environment expects one action per parallel copy of the task, called a **slot**.

```python
from demos.provider.reach_target import ReachTargetEnv
from robosandbox_api import SandboxEnv, open_source


def policy(obs):
    state = obs["state"]
    distance = state["target_cm"] - state["position_cm"]
    return {"delta_cm": [max(-1, min(1, distance))]}


def run_episode(env: SandboxEnv, task, policy):
    env.create_session(tasks=task, num_envs=1, terminate_on_success=True)
    try:
        obs = env.reset()["observations"][0]
        while True:
            action = policy(obs)
            result = env.step([action])
            obs = result["observations"][0]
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

**Try a different policy.** Replace the body of `policy` with `return {"delta_cm": [0]}`. Run it again to get `False 0.0`. The task and scoring rules stay the same.

| During the first move | Value |
| --- | --- |
| `obs["state"]` from `reset()` | `{"position_cm": 0, "target_cm": 3}` |
| `policy(obs)` | `{"delta_cm": [1]}` |
| Argument to `step()` | `[{"delta_cm": [1]}]` |
| `result["observations"][0]["state"]` | `{"position_cm": 1, "target_cm": 3}` |
| `result["rewards"][0]` | `0.0` because the slider has yet to reach the target |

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

Switch from the slider to a two-arm robot. The robot accepts joint targets, so replace the slider policy with one that holds each joint at its current position. Keep `run_episode` from [`run_policy.py`](#write-a-policy) unchanged.

Run `python demos/provider/serve.py` in one terminal after installing `.[rpc]`. In a second terminal, run the following Python from the repository root. It uses the same [mock robot adapter](../demos/provider/mock_robot.py) locally and over RPC.

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import SandboxEnv, connect_rpc, open_source
from run_policy import run_episode


def evaluate(env: SandboxEnv):
    spec = env.describe_task("align_blocks", action_type="joint")
    keys = spec["action_schema"]["keys"]

    def hold(obs):
        return {key: obs["state"][key] for key in keys}

    return run_episode(env, "align_blocks", hold)["scores"]


with open_source(DemoSourceRobotEnv) as env:
    print("Local", evaluate(env))

with connect_rpc("ws://127.0.0.1:19100") as env:
    print("RPC", evaluate(env))
```

Expect `Local [1.0]` and `RPC [1.0]`. The mock robot scores the fraction of its step budget used. Both runs take all four steps. Stop the demo server with Ctrl+C.

## Check the robot's inputs and outputs

Before switching robots, find out what your policy will receive and which actions it can send. Run this example with the [two-arm mock robot](../demos/provider/mock_robot.py) to see a camera frame and the dimensions of a joint action.

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import open_source

with open_source(DemoSourceRobotEnv) as env:
    print(env.capabilities()["task_ids"])
    spec = env.describe_task("align_blocks", action_type="joint")
    print(spec["action_schema"]["keys"])
    env.create_session(tasks="align_blocks", action_type="joint", num_envs=1)
    try:
        obs = env.reset()["observations"][0]
        print(obs["state"]["left_arm_joint_state"].shape)  # (6,)
        print(obs["vision"]["cam_head"]["color"].shape)  # (24, 24, 3)
        env.abort(reason="Inspection complete")
    finally:
        env.close_session()
```

The mock robot accepts six joint targets and one gripper value per arm. Its action keys match the state keys, so the [hold policy](../demos/consumer/basic/hold_joints.py) can send the current readings back as targets. Check each new task's field names, dimensions, units and coordinate frames before reusing that policy.

If your recording combines both arms in one vector, follow the [dual-arm replay example](base-env-api.md#dual-arm-replay-example) to split it into the fields this robot accepts. Check the task's live schema to see which [recommended fields](base-env-api.md#robot-schemas-for-future-integrations) your environment supports.

- **One slot.** Read `env.task_specs[0]["action_schema"]` after creating the session. To control end-effectors, use `action_type="ee"` in both `describe_task` and `create_session` if supported.
- **Several slots.** Send `env.step([a, b])` for two robots. Read `result["observations"][i]` for slot `i`. Each slot can have its own task and action schema.
- **Several steps.** If `supports_action_chunk` is enabled, send `env.step_chunk([[a, b, c]])` for three moves in one slot. Check `executed_steps` for early stops. The [two-slot example](base-env-api.md#two-slot-example) also shows how to read intermediate frames.

## Join an evaluation

If an examiner gave you a candidate credential, join with `link_session(auth=auth)`. The examiner has already started the episode. Your policy reads `view.get_obs()`, sends actions with `view.step(...)` and stops when `view.is_done` or when it chooses to exit. Only the examiner receives the score.

Run `python demos/consumer/evaluation/examiner.py` to launch a [candidate](../demos/consumer/evaluation/candidate.py) locally. It takes two steps. The examiner prints `Examiner scores [0.5]`. See [session access](session-access.md) for credentials and visible sensor data.

## Next steps

[Run model inference](../demos/consumer/README.md#run-inference) · [Train with RL](../demos/consumer/README.md#rl-training) · [Replay a trajectory](../demos/consumer/README.md#expert-replay) · [Look up API fields](base-env-api.md) · [Troubleshoot errors](base-env-api.md#errors)
