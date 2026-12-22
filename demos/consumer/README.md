[RoboSandbox_API](../../README.md) › [Demos](../README.md) › **Consumer Demos**

# Consumer Demos

Start with the [Consumer Guide](../../docs/consumer-guide.md) to write a policy and compare its score with a baseline. The examples below cover specific tasks and deployments.

[Batch policy](#run-a-batch-policy) · [Basic API](#basic-api-calls) · [RPC & Docker](#connect-to-an-environment) · [Inference](#run-inference) · [Evaluation](#evaluate-a-candidate) · [RL training](#rl-training) · [Expert replay](#expert-replay)

**WonderSim** · With `SANDBOX_URL` and `TOKEN_FILE` set, run `python demos/consumer/wondersim.py --run`. See [the script](wondersim.py) for the control loop and [the walkthrough](../../docs/wondersim.md#run-the-bundled-episode) for setup, Docker and using your own policy.

**Local CPU** · Run `python demos/consumer/first_episode.py` from the repository root to move a slider to its target. The [first run guide](../README.md#start-on-a-cpu-without-a-sandbox) shows how to install the package and compare two policies.

The local examples use a [mock robot](../provider/mock_robot.py) with two arms and a camera. It scores the fraction of steps completed, so you can check the control loop on a CPU. Install `python -m pip install -e '.[rpc]'` for RPC and Docker, including the separate-process examiner.

## Run a batch policy

The [standalone evaluation loop](evaluation/demo_policy.py) follows the same pattern as XPolicyLab's `demo_policy`. It needs only the base SDK and runs without XPolicyLab, a simulator or model weights. From the SDK root, run

```bash
python -m pip install -e .
python demos/consumer/evaluation/demo_policy.py --stagger
python demos/consumer/evaluation/demo_policy.py --num-envs 1
```

The first command after installation gives slot 1 one extra step before the policy joins. The last prediction spans two steps. When slot 1 finishes, the policy keeps the second action for each remaining slot by its original ID.

```text
Chunk step 1/2  env_ids=[0, 1, 2]  counts=[3, 4, 3]
Chunk step 2/2  env_ids=[0, 2]  counts=[4, 4, 4]
Examiner scores [1.0, 1.0, 1.0]
```

The second run holds one robot at its current joint positions. Expect `Examiner scores [1.0]`. Use `--action-horizon 1` to predict on every step. The [consumer guide](../../docs/consumer-guide.md#drive-a-batch-policy) explains how to replace the policy and read the effective session settings.

To exercise JPEG transport on the same CPU, install the RPC dependencies for Pillow and run

```bash
python -m pip install -e '.[rpc]'
python demos/consumer/evaluation/demo_policy.py --image-encoding jpeg --stagger
```

The mock camera emits JPEG bytes. The loop decodes each frame to an RGB array before calling `update_obs`. The IDs, step counts and scores match the raw run above.

## Basic API calls

| What to try | Command from the repository root | Expected result |
| --- | --- | --- |
| [Inspect a task](basic/inspect_task.py) | `python demos/consumer/basic/inspect_task.py` | Action names, dimensions, units and observation fields |
| [Hold the current joint positions](basic/hold_joints.py) | `python demos/consumer/basic/hold_joints.py` | Four steps, `Scores [1.0]` |
| [Send three actions at once](basic/take_action_chunk.py) | `python demos/consumer/basic/take_action_chunk.py` | `Executed steps [3]` and `Scores [0.75]` |

For one robot, `take_action([action])` executes one action. In parallel runs, use [`take_action(actions, env_ids=ids)`](../../docs/consumer-guide.md#run-only-the-remaining-slots) to send one action per remaining slot in the requested order. In `take_action_chunk([[a, b, c]])`, the inner list is the sequence for one robot. The outer list still has one entry per parallel environment.

## Connect to an environment

| I have… | Run this first | When I need more |
| --- | --- | --- |
| A running RPC service | [connect_rpc.py](basic/connect_rpc.py) runs one action on `align_blocks`. Try the [two-terminal walkthrough](../README.md#local-rpc-walkthrough). | [rpc_sessions.py](deployment/rpc_sessions.py) runs two slots with an async client and starts its own server by default. |
| A Docker image | [inspect_docker.py](basic/inspect_docker.py) starts the image, prints a task description and removes the container. | [docker_rollouts.py](deployment/docker_rollouts.py) runs two WonderSim slots. Add `--persistent` to connect a candidate with an episode grant. |

Try the advanced RPC example and preview the Docker command on a CPU.

```bash
python demos/consumer/deployment/rpc_sessions.py
python demos/consumer/deployment/docker_rollouts.py --dry-run
```

For a live Docker run, start the Docker daemon and set `SANDBOX_IMAGE` to a compatible simulator image. Run `python demos/consumer/basic/inspect_docker.py --image "$SANDBOX_IMAGE"`. See [WonderSim deployment](../../docs/wondersim.md#check-the-mounts-before-launch) for task packages and external robot models.

## Run inference

```bash
python demos/consumer/inference/tool_calling.py
python demos/consumer/inference/run_inference.py
```

[tool_calling.py](inference/tool_calling.py) prints each tool the model calls. [run_inference.py](inference/run_inference.py) adds a choice of environment, model, seed, step limit and output file.

Both use a scripted model that takes two actions. The mock robot scores two of four steps in the first script (`0.5`) and two of twenty in the second (`0.1`). See [how the model loop works](../common/README.md) to replace the model.

To exercise the same loop on [RoboTwin](../../adapters/README.md#robotwin), run the following command in the simulator environment with assets installed under `third_party/RoboTwin/assets/`. The task configuration selects the robot. The scripted hold policy checks observation, action and scoring calls. A zero task score is expected.

```bash
python demos/consumer/inference/run_inference.py --provider robotwin \
  --task beat_block_hammer --seed 0 --max-steps 4
```

Start `python demos/provider/serve.py` in a separate terminal. Then run the inference demo against the local RPC service.

```bash
python demos/consumer/inference/run_inference.py --provider rpc --url ws://127.0.0.1:19100
```

Use an idle instance. Session creation fails if another session is active.

For a simulator with its own dependencies, see [how to start RoboDojo or RoboTwin and connect a client](../../adapters/README.md#run-the-simulator-as-an-rpc-service).

<details>
<summary>Use a deployed model with SGLang and WonderSim</summary>

For a deployed model, set `SANDBOX_URL` to the WebSocket address, `TOKEN_FILE` to the control credential file, and `MODEL_DIR` to the model directory. The examples below use WonderSim and Qwen3.5. They require a running SGLang service and compatible versions of `aiohttp`, `torch` and `transformers`.

```bash
python demos/consumer/inference/run_inference.py \
  --provider rpc --url "$SANDBOX_URL" --token-file "$TOKEN_FILE" \
  --env-cfg-type dual_yam --max-turns 5 \
  --sglang-url http://127.0.0.1:30100 --model-dir "$MODEL_DIR"
```

For a managed Docker container, use the same episode function inside `open_docker`. The [Docker example](deployment/docker_rollouts.py) shows how to configure mounts and start the container.

```python
import asyncio
from robosandbox_api import DockerConfig, open_docker
from demos.common.robot_harness import MockModel
from demos.consumer.inference.run_inference import run_infer_episode

with open_docker(DockerConfig(image="my-simulator:latest")) as env:
    task = env.capabilities()["task_ids"][0]
    print(asyncio.run(run_infer_episode(env, model=MockModel(), task_name=task)))
```

See [WonderSim deployment](../../docs/wondersim.md#check-the-mounts-before-launch) for external robot models and OVRTX rendering.

</details>

## Evaluate a candidate

The examiner creates the session and scores the episode. The candidate receives a limited view and chooses actions.

```bash
python demos/consumer/evaluation/local_exam.py
python demos/consumer/evaluation/examiner.py
```

Use [local_exam.py](evaluation/local_exam.py) for a trusted policy in the same process. [examiner.py](evaluation/examiner.py) launches [candidate.py](evaluation/candidate.py) automatically and passes a short-lived credential through standard input. The candidate takes two of four steps. The examiner revokes the credential and prints `Examiner scores [0.5]`.

Untrusted code also needs process and file isolation. See [session access](../../docs/session-access.md).

## RL training

Run both examples on a CPU after installing the RPC extras.

```bash
python demos/consumer/rl/slime_rollout.py
python demos/consumer/rl/parallel_rollouts.py --task cover_blocks
```

[slime_rollout.py](rl/slime_rollout.py) collects two trajectories with a scripted model. Two steps earn `0.5` and four earn `1.0`. Compare the assistant token count with the full response length. Only the assistant's sampled tokens contribute to the training loss. This example does no weight updates or checkpoint I/O.

[parallel_rollouts.py](rl/parallel_rollouts.py) runs six episodes on two local RPC servers by default. `succeeded=6/6` counts completed rollouts. Each line also shows the task score. Supply `--urls ws://pod-0:19100,ws://pod-1:19100` or a StatefulSet to use existing instances.

```bash
python demos/consumer/rl/parallel_rollouts.py \
  --statefulset-name wondersim-server --headless-service wondersim-headless \
  --namespace default --replicas 4 --token-file "$TOKEN_FILE" \
  --task manual_88f3f176_8bf3_4c28_8dca_786b9fa5e170 --env-cfg pi_x5_mobile
```

### Connect Slime

Use [slime_recipe.yaml](rl/slime_recipe.yaml) with Slime's `train.py` via `--custom-config-path`. Keep your usual Slime model, data, SGLang and training settings. Run with the repository root on `PYTHONPATH` and the SDK with RPC extras installed on each rollout worker.

- Set `SANDBOX_URL` and `TOKEN_FILE` on the worker. Give each worker a dedicated RPC service. The example runs one episode at a time per worker.
- Edit `task_name` and `env_cfg_type` to match that service. Include an integer `seed` in each sample's metadata, for example `{"prompt":"align_blocks","metadata":{"seed":42}}`. The environment provides the actual robot instruction.
- [generate_rollout](rl/slime_hooks.py) uses Slime's router address, checkpoint and sampling parameters. It returns the sample with tokens, log probabilities, loss mask and image inputs. `compute_rm` returns the official episode score. Slime handles optimization and weight updates.

## Expert replay

[WonderSim](wondersim.py) uses the [bundled recording](expert_replay/assets/sample_211_pi_x5_ee_trace.json) by default. To use a custom recording, pass a JSON file with `task_name`, `env_cfg_type`, `seed` and a list of `actions`. The script reads the same robot configuration for container startup and session creation.

```bash
python demos/consumer/wondersim.py --hold
python demos/consumer/wondersim.py --run
python demos/consumer/wondersim.py --run --trace /path/to/trace.json
```

`--hold` keeps the current pose. `--run` replays the actions. Both use the recording's seed and step budget and stop on success. Compare `Score` and `Goal reached` across the two runs. See the [WonderSim guide](../../docs/wondersim.md) for service credentials and Docker options.
