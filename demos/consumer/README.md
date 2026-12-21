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

The second run uses one robot and end-effector poses. Expect `Examiner scores [1.0]`. Use `--action-horizon 1` to predict on every step. The [consumer guide](../../docs/consumer-guide.md#drive-a-batch-policy) explains how to replace the policy and read the effective session settings.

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
| A running RPC service | [connect_rpc.py](basic/connect_rpc.py) runs one action on `align_blocks`. Try the [two-terminal walkthrough](../README.md#local-rpc-walkthrough). | [rpc_sessions.py](deployment/rpc_sessions.py) starts its own server by default and demonstrates batched tasks, async clients and candidate credentials. |
| A Docker image | [inspect_docker.py](basic/inspect_docker.py) starts the image, prints a task description and removes the container. | [docker_rollouts.py](deployment/docker_rollouts.py) supports mounted packages, multi-slot rollouts and container reuse. |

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

Start `python demos/provider/serve.py` in a separate terminal. Then run the inference demo against the local RPC service.

```bash
python demos/consumer/inference/run_inference.py --provider rpc --url ws://127.0.0.1:19100
```

**Use an idle instance.** The inference demo calls `create_session` with `force=True`, which can replace an active session.

For a simulator with its own dependencies, see [how to start RoboDojo or RoboTwin and connect a client](../../adapters/README.md#run-the-simulator-as-an-rpc-service).

<details>
<summary>Use a deployed model with SGLang and WonderSim</summary>

For a deployed model, set `SANDBOX_URL` to the WebSocket address, `TOKEN_FILE` to the control credential file, `MODEL_DIR` to the model directory and `SANDBOX_IMAGE` to your OVRTX-enabled WonderSim image. The examples below use WonderSim and Qwen3.5. They require a running SGLang service and compatible versions of `aiohttp`, `torch` and `transformers`.

```bash
python demos/consumer/inference/run_inference.py \
  --provider rpc --url "$SANDBOX_URL" --token-file "$TOKEN_FILE" \
  --env-cfg-type dual_yam --max-turns 5 \
  --sglang-url http://127.0.0.1:30100 --model-dir "$MODEL_DIR"

python demos/consumer/inference/run_inference.py \
  --provider docker --image "$SANDBOX_IMAGE" --docker-renderer ovrtx \
  --wspkg-dir /data/wondersim --gpu 0 \
  --env-cfg-type dual_yam --max-turns 5 \
  --sglang-url http://127.0.0.1:30100 --model-dir "$MODEL_DIR"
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

The [Slime hooks](rl/slime_hooks.py) use the [shared model loop](../common/README.md) to record sampled tokens and their probabilities on each turn. The trainer gets rewards from `score()` and `finish()`. See the [Slime configuration](rl/slime_recipe.yaml) for a cluster example.

```bash
# Start two local RPC services and run rollouts in parallel.
python demos/consumer/rl/parallel_rollouts.py

# Simulate two training steps on a CPU with a scripted model.
python demos/consumer/rl/train_slime.py
```

[parallel_rollouts.py](rl/parallel_rollouts.py) runs six rollouts on two local servers. [train_slime.py](rl/train_slime.py) uses a scripted policy and simulated training metrics by default.

<details>
<summary>Run SGLang and train against a Kubernetes cluster</summary>

These commands require GPUs, model weights, Slime training dependencies and running simulator instances. Set `INFERENCE_GPU` and `TRAINING_GPU` to two available GPU IDs. Replace the model path, service names and tasks with values from your deployment.

```bash
# Start the SGLang inference worker and router.
CUDA_VISIBLE_DEVICES="$INFERENCE_GPU" python3 -m sglang.launch_server \
  --model-path /path/to/Qwen3.5-4B \
  --host 127.0.0.1 --port 30004 \
  --dtype bfloat16 --mem-fraction-static 0.72 --trust-remote-code &

python3 -m sglang_router.launch_router \
  --host 127.0.0.1 --port 30100 \
  --worker-urls http://127.0.0.1:30004 --policy cache_aware &

# Train against an existing StatefulSet.
# If /dev/shm is too small for weight updates, pass a shared directory with --ckpt-dir.
CUDA_VISIBLE_DEVICES="$TRAINING_GPU" python demos/consumer/rl/train_slime.py \
  --provider rpc \
  --statefulset-name wondersim-server \
  --headless-service wondersim-headless \
  --k8s-namespace default \
  --replicas 4 \
  --token-file /run/secrets/sim_auth_token \
  --tasks manual_88f3f176_8bf3_4c28_8dca_786b9fa5e170@pi_x5_mobile,manual_03f405cc_b3e0_4f9d_b831_7a20183cff28@dual_yam \
  --sglang-router http://127.0.0.1:30100 \
  --sglang-workers http://127.0.0.1:30004 \
  --model-dir /path/to/Qwen3.5-4B \
  --rl-steps 10 --group-size 4 --max-turns 4
```

</details>

## Expert replay

For a first run on a shared service, use [wondersim.py](wondersim.py). The advanced script below adds custom recordings, saved frames and a baseline check.

The [replay script](expert_replay/replay.py) includes an [end-effector trace for `pi_x5_mobile`](expert_replay/assets/sample_211_pi_x5_ee_trace.json). Use a simulator that supports task `manual_88f3f176_8bf3_4c28_8dca_786b9fa5e170`. The built-in Source demo does not provide this task.

`--verify-nop` first checks the score when the robot holds its pose. The script then replays the recorded actions and checks the official score.

Set `SANDBOX_URL` and `TOKEN_FILE` to the WebSocket address and control credential file of an idle service. Replay can replace an existing session.

```bash
python demos/consumer/expert_replay/replay.py \
  --provider rpc --url "$SANDBOX_URL" --token-file "$TOKEN_FILE" \
  --env-cfg-type pi_x5_mobile --verify-nop
```
