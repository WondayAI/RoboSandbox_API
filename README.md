# RoboSandbox_API

**RoboSandbox_API connects robot policies to simulators and benchmarks.** Use its Python interface to send actions, read observations such as camera images and joint positions, and get a task score.

## WonderSim quick start

Run [wondersim.py](demos/consumer/wondersim.py) from the repository root. Install the client once with `python -m pip install -e '.[rpc]'`.

**Start WonderSim with Docker** on a GPU host. Set `SANDBOX_IMAGE` to your OVRTX image tag and replace the paths with your [task packages, robot models and writable local cache](docs/wondersim.md#start-a-local-container).

```bash
python demos/consumer/wondersim.py --image "$SANDBOX_IMAGE" --renderer ovrtx \
  --wspkg-dir /data/wondersim --robots-dir /data/wondersim/shared_assets/Robots \
  --cache-dir /data/wondersim-cache --run
```

To check startup without loading the scene, omit `--run`. Look for `WonderSim ready` and the number of available tasks.

**Connect to an existing sandbox** with its WebSocket address in `SANDBOX_URL` and control credential file path in `TOKEN_FILE`.

```bash
python demos/consumer/wondersim.py --run
```

Both commands replay [one recorded episode](docs/wondersim.md#run-the-bundled-episode) and print the step count, score and success flag. The Docker command removes its container on exit.

[Try the CPU demo without a sandbox](#run-your-first-episode)

## How it works

![Three layers of RoboSandbox_API. Inference, evaluation and RL training use a shared environment interface backed by local source code, Docker or RPC.](docs/images/robosandbox_api.svg)

| Your goal | Start here |
| --- | --- |
| Run a policy, evaluate a model or train an agent | [Consumers](#consumers) · [Consumer demos](demos/consumer/README.md) |
| Make a robot, simulator or benchmark available to others | [Providers](#providers) · [Provider guide](docs/provider-guide.md) · [Provider demos](demos/provider/README.md) |

## Consumers

### Run your first episode

Run these commands from the repository root with Python 3.10 or later. The built-in environment needs only NumPy and a CPU.

```bash
python -m pip install -e .
python demos/consumer/first_episode.py
```

Watch the slider move from 0 cm to 3 cm. The [consumer](demos/consumer/first_episode.py) reads the position and chooses a move. The [provider](demos/provider/reach_target.py) applies it and checks whether the slider reached the target.

```text
Start 0 cm, target 3 cm
Move +1 cm -> position 1 cm
Move +1 cm -> position 2 cm
Move +1 cm -> position 3 cm
Target reached True
Score 1.0
```

Run `python demos/consumer/first_episode.py --hold` to try a different policy. The slider stays at 0 cm for five steps and scores `0.0`.

### Connect your policy

Choose the entry point that matches what the provider gave you. Each returns an environment with the same methods. For RPC or Docker, install `python -m pip install -e '.[rpc]'` first.

| What you have | Python entry point | Example |
| --- | --- | --- |
| A Python environment class | `open_source(EnvClass)` | [Run in the current process](demos/consumer/first_episode.py) |
| A running service and its address | `connect_rpc(url, auth_token=token)` | [Connect to a service](demos/README.md#local-rpc-walkthrough) |
| A compatible Docker image | `open_docker(config)` | [Start and stop a container](demos/consumer/basic/inspect_docker.py) |

A **session** reserves the environment for a task. An **episode** is one attempt at that task.

1. Call `create_session()` to choose the task. Call `reset()` for the first observation.
2. Use the observation to choose an action. Call `step()` and repeat until the episode ends.
3. Call `finish()` to get the score. Use `reset()` to try again or `close_session()` to release the environment.

When switching robots, [inspect the task](demos/consumer/basic/inspect_task.py) first. Action names, dimensions and units can differ. See the [environment guide](docs/environments.md) for observation formats and sensor options.

## Providers

A provider defines the tasks, the actions a robot accepts, the observations it returns and how each attempt is scored. The Python adapter translates these calls into simulator operations.

Start with the **[`BaseEnv` provider guide](docs/provider-guide.md)**. Run a one-button example, then check the six required methods, optional hooks, input and output formats, and session lifecycle.

The [slider walkthrough](demos/provider/README.md) pairs each consumer call with its implementation in [`ReachTargetEnv`](demos/provider/reach_target.py). For a robot with two arms and a camera, see [the mock robot](demos/provider/mock_robot.py).

### Existing simulator adapters

| Provider | Example task | What the adapter demonstrates |
| --- | --- | --- |
| [RoboDojo](adapters/robodojo/env.py) · Isaac Sim / PhysX | `align_blocks` | Run multiple instances of one task in parallel and reset them together. |
| [RoboTwin](adapters/robotwin/env.py) · SAPIEN | `beat_block_hammer` | Run one task per instance and control the robot using joint targets or end-effector poses. |

See [adapter setup](adapters/README.md) for dependencies, assets and service launch commands. Only the machine running the environment needs the simulator.

## Repository guide

| Directory | What lives here |
| --- | --- |
| [`src/robosandbox_api/base_env/`](src/robosandbox_api/base_env/) | The [`SandboxEnv` interface](src/robosandbox_api/base_env/protocol.py), the `BaseEnv` class and the RPC and Docker backends |
| [`src/robosandbox_api/access/`](src/robosandbox_api/access/) | Optional [session access](docs/session-access.md) for evaluations where a candidate can act but the examiner controls scoring |
| [`adapters/`](adapters/) | Integrations with RoboDojo and RoboTwin |
| [`demos/`](demos/README.md) | Runnable examples for both roles, including [inference, RL training and expert replay](demos/consumer/README.md) |

For remote deployments, the client and server must both support RPC protocol `2.0`. See [WonderSim deployment](docs/wondersim.md) for Docker images, task packages and multi-GPU training.

<details>
<summary>Installation options and tests</summary>

Run these commands from the repository root in the Python environment that will run the example.

| Use case | Install |
| --- | --- |
| Local source examples | `python -m pip install -e .` |
| RPC, Docker, JPEG images or the robot harness | `python -m pip install -e '.[rpc]'` |
| Simulator adapters and their RPC servers | `python -m pip install -e '.[adapters,rpc]'` |

The test suite uses the two simulator repositories for configuration files. It uses test doubles for the simulator runtimes and Docker CLI.

```bash
python -m pip install -e '.[dev]'
git submodule update --init --depth 1 third_party/RoboDojo third_party/RoboTwin
python -m pytest -q
```

</details>
