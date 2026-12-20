<h1 align="center">RoboSandbox_API</h1>

<p align="center">
  <strong>A standard protocol for robot environments</strong><br>
  RoboSandbox_API defines how to reset an environment, send actions and read observations.
</p>

<p align="center">
  <a href="#run-your-first-episode">Quick start</a> ·
  <a href="#how-it-works">Protocol</a> ·
  <a href="docs/base-env-api.md">BaseEnv API</a> ·
  <a href="#wondersim-quick-start">WonderSim</a> ·
  <a href="docs/wondersim.md#choose-a-deployment">Deployment</a> ·
  <a href="demos/README.md">Demos</a>
</p>

| 🛠️ **Environment Provider** | 🤖 **Environment Consumer** |
| :---: | :---: |
| Write one adapter for your simulator or benchmark. Reuse it for inference, evaluation and training.<br>[**Provider guide →**](docs/provider-guide.md) | Use the same Python calls across environments, whether they run locally, over RPC or in Docker.<br>[**Consumer guide →**](docs/consumer-guide.md) |

![The environment provider sends observations and the environment consumer sends actions through the same protocol.](docs/images/robosandbox_api.svg)

<a name="run-your-first-episode"></a>

## ⚡ Run your first episode

Move a slider from **0 cm to 3 cm**. The [Benchmark Provider](demos/provider/reach_target.py) sets the goal and scores each attempt. The [Benchmark Consumer](demos/consumer/first_episode.py) chooses each move. Both run on your CPU with Python 3.10+.

```bash
# From the repository root
python -m pip install -e .
python demos/consumer/first_episode.py
```

```text
Start 0 cm, target 3 cm
Move +1 cm -> position 1 cm
Move +1 cm -> position 2 cm
Move +1 cm -> position 3 cm
Target reached True
Score 1.0
```

**Follow the first move.** The consumer calls `env.take_action([{"arm": {"joint_state": [0.01]}}])`. The provider moves the slider by 1 cm. Read the new position in meters from `env.get_obs()["observations"][0]["state"]["arm"]["joint_state"]`.

Try `python demos/consumer/first_episode.py --hold`. The same benchmark now scores **0.0** because the policy stays at 0 cm for all five steps.

### Run a batch policy on a CPU

Try the [policy-driven evaluation demo](demos/consumer/evaluation/demo_policy.py) with the same installation. An examiner resets three mock robots. A policy reads observations and predicts two actions per robot, then sends one step at a time.

```bash
python demos/consumer/evaluation/demo_policy.py --stagger
```

Slot 1 starts one step ahead. Watch `env_ids` shrink from `[0, 1, 2]` to `[0, 2]` in the middle of the last prediction. The examiner prints `Examiner scores [1.0, 1.0, 1.0]` when all three slots reach four steps. [Trace the loop](docs/consumer-guide.md#drive-a-batch-policy) or [try one robot in pose mode](demos/consumer/README.md#run-a-batch-policy).

<a name="how-it-works"></a>

## 🧭 How the protocol works

The [`SandboxEnv` protocol](src/robosandbox_api/base_env/protocol.py) defines the calls and their [input and output formats](docs/base-env-api.md). Providers implement those calls with a [`BaseEnv` adapter](docs/provider-guide.md). Consumers can [reuse the same episode loop](docs/consumer-guide.md#reuse-the-same-episode-loop) when they switch environments.

For both the slider and the two-arm robot, call `result = env.take_action([action])` to execute the action. Check `result["executed"][0]` and read the next frame with `env.get_obs()["observations"][0]`. Observations and actions follow [Robot Data Format v2.0](docs/base-env-api.md#robot-data-format-v20): an action maps robot parts such as `arm` or `left_ee` to fields such as `joint_state`. The slider takes a move in meters, while the robot can take joint angles in radians. Check `env.task_specs` or `get_doc()` for field names, units and coordinate frames, and `get_robot_description()` for the joint order and links.

A **session** reserves one or more copies of an environment. Each copy is a **slot**. An **episode** is one attempt in a slot.

For parallel episodes, `env.take_action(actions)` takes one action per slot in session order. As slots finish, pass the remaining IDs to both `get_obs(env_ids=ids)` and `take_action(actions, env_ids=ids)`. Observations and actions follow the requested order. The [step result](docs/base-env-api.md#take_action) still covers every slot in session order. On a [session link](docs/session-access.md), read `view.active_env_ids` before each step.

| Consumer call | Provider implementation | What comes back |
| --- | --- | --- |
| [`capabilities()`](docs/base-env-api.md#capabilities) | `capabilities` | Available tasks and features |
| [`create_session()`](docs/base-env-api.md#create_session) | `_on_create_session` | Session ID and per-slot `TaskSpec`s (goal, robot, state, action and camera specs) |
| [`get_doc()`](docs/base-env-api.md#get_doc) | Built in from `task_specs` | Text explanation of every field and call |
| [`reset()`](docs/base-env-api.md#reset) | `_on_reset` | Episode ID, partial reset flag, step limits and seeds |
| [`get_obs()`](docs/base-env-api.md#get_obs) | Built in or `_on_get_obs` | Observations, control-step counts and done flags |
| [`take_action()`](docs/base-env-api.md#take_action) | `_on_take_action` | Step counts, done flags and whether each action ran |
| [`finish()`](docs/base-env-api.md#finish) | `_on_score` by default | Final scores and success flags |

[**Full BaseEnv reference**](docs/base-env-api.md) · [Action and observation formats](docs/base-env-api.md#data-formats) · [Session lifecycle](docs/base-env-api.md#call-order) · [Common errors](docs/base-env-api.md#errors)

<a name="providers"></a>

## 🛠️ Providers · Connect your environment

Follow the [Provider guide](docs/provider-guide.md) to build a one-button task, or [trace the slider example](demos/provider/README.md). Both implement the five methods in the table above.

1. **Describe your task.** Subclass [`BaseEnv`](src/robosandbox_api/base_env/source.py). Declare the controls, units, coordinate frames and available sensors in [`TaskSpec`](docs/base-env-api.md#taskspec) returned by `_on_create_session`.
2. **Connect your simulator.** Implement the session, reset, take-action and scoring hooks. Test a success and a failure with `open_source(YourEnv)`. The [mock robot](demos/provider/mock_robot.py) adds cameras, parallel slots and action sequences.
3. **Share your environment.** Give Consumers the Python class, [serve it over RPC](demos/README.md#local-rpc-walkthrough) or [provide a Docker image](docs/wondersim.md#start-a-local-container). Only the host running the environment needs the simulator.

### Start from an existing adapter

| Adapter | Example task | Use it to see how to… |
| --- | --- | --- |
| [RoboDojo](adapters/robodojo/env.py) · Isaac Sim / PhysX | `align_blocks` | Run several copies of one task and reset them together. |
| [RoboTwin](adapters/robotwin/env.py) · SAPIEN | `beat_block_hammer` | Run one slot with joint targets or end-effector poses. |

[Adapter setup and assets](adapters/README.md) · [Optional hooks](docs/provider-guide.md#optional-methods) · [Provider demos](demos/provider/README.md)

<a name="consumers"></a>

## 🤖 Consumers · Use an environment

Follow the [Consumer guide](docs/consumer-guide.md) to run a policy locally, then use the same loop with a second environment over RPC.

### Choose a connection

For RPC or Docker, install `python -m pip install -e '.[rpc]'` first.

| What you have | Python entry point | Try it |
| --- | --- | --- |
| A Python environment class | `open_source(EnvClass)` | [Local example](demos/consumer/first_episode.py) |
| A service URL and control credential | `connect_rpc(url, auth_token=token)` | [Two-terminal RPC walkthrough](demos/README.md#local-rpc-walkthrough) |
| A compatible Docker image | `open_docker(config)` | [Start and inspect a container](demos/consumer/basic/inspect_docker.py) |
| A candidate credential for an evaluation | `link_session(auth=auth)` | [Join the examiner's episode](docs/session-access.md#candidate) |

### Plug in your policy

1. [Inspect the robot](docs/consumer-guide.md#check-the-robots-inputs-and-outputs) to find its sensors, action names, units and dimensions.
2. [Write a policy](docs/consumer-guide.md#write-a-policy) that takes one observation and returns one action. Call `env.take_action([action])` for a single robot.
3. Check `dones[0]` to know when to stop. Call `finish()` for the final score. With a [candidate credential](docs/consumer-guide.md#join-an-evaluation), the examiner handles reset and scoring.

<a name="wondersim-quick-start"></a>

### WonderSim quick start

Replay [one recorded episode](docs/wondersim.md#run-the-bundled-episode) without model weights. For a running service, set `SANDBOX_URL` to its WebSocket address and `TOKEN_FILE` to the **path** of your control credential file.

```bash
python -m pip install -e '.[rpc]'
python demos/consumer/wondersim.py --run
```

<details>
<summary><strong>Start WonderSim with Docker on a GPU host</strong></summary>

Set `SANDBOX_IMAGE` to your OVRTX image tag. Replace the sample paths with your [task packages, robot models and writable cache](docs/wondersim.md#start-a-local-container).

```bash
python demos/consumer/wondersim.py --image "$SANDBOX_IMAGE" --renderer ovrtx \
  --wspkg-dir /data/wondersim --robots-dir /data/wondersim/shared_assets/Robots \
  --cache-dir /data/wondersim-cache --run
```

The script removes its container on exit. Replace `--run` with `--dry-run` to preview the Docker command.

</details>

Both routes print the step count, score and success flag. Omit `--run` to check readiness and available tasks without loading the scene.

## 📚 Guides and examples

| I want to… | Go to |
| --- | --- |
| Read sensors or send an action sequence | [Environment guide](docs/environments.md) · [Basic API demos](demos/consumer/README.md#basic-api-calls) |
| Run a model or replay recorded actions | [Inference](demos/consumer/README.md#run-inference) · [Expert replay](demos/consumer/README.md#expert-replay) |
| Evaluate a policy while keeping scores private | [Session access](docs/session-access.md) · [Examiner and candidate demos](demos/consumer/README.md#evaluate-a-candidate) |
| Train an agent or collect parallel rollouts | [RL training](demos/consumer/README.md#rl-training) · [Multi-GPU WonderSim](docs/wondersim.md#run-parallel-episodes) |
| Connect over RPC or launch a container | [RPC and Docker demos](demos/consumer/README.md#connect-to-an-environment) · [WonderSim setup](docs/wondersim.md) |

<details>
<summary><strong>Repository layout, installation options and tests</strong></summary>

| Directory | Contents |
| --- | --- |
| [`src/robosandbox_api/base_env/`](src/robosandbox_api/base_env/) | [`SandboxEnv` interface](src/robosandbox_api/base_env/protocol.py), `BaseEnv`, RPC and Docker |
| [`src/robosandbox_api/access/`](src/robosandbox_api/access/) | Candidate views and session credentials |
| [`adapters/`](adapters/) | RoboDojo and RoboTwin integrations |
| [`demos/`](demos/README.md) | Runnable Consumer and Provider examples |

Run these commands from the repository root. RPC clients and services must both support protocol `3.0`.

| Use case | Install |
| --- | --- |
| Local source examples | `python -m pip install -e .` |
| RPC, Docker, JPEG images or the robot harness | `python -m pip install -e '.[rpc]'` |
| Simulator adapters and their RPC servers | `python -m pip install -e '.[adapters,rpc]'` |

The tests read configuration files from the simulator repositories and use test doubles for the simulator runtimes and Docker CLI.

```bash
python -m pip install -e '.[dev]'
git submodule update --init --depth 1 third_party/RoboDojo third_party/RoboTwin
python -m pytest -q
```

</details>
