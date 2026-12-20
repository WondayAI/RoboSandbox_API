# RoboSandbox_API demos

## WonderSim quick start

Run [wondersim.py](consumer/wondersim.py) from the repository root. Install the client once with `python -m pip install -e '.[rpc]'`.

**Start WonderSim with Docker** on a GPU host. Set `SANDBOX_IMAGE` to your OVRTX image tag and replace the paths with your [task packages, robot models and writable local cache](../docs/wondersim.md#start-a-local-container).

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

Both commands replay [one recorded episode](../docs/wondersim.md#run-the-bundled-episode) and print the step count, score and success flag. The Docker command removes its container on exit.

## Start on a CPU without a sandbox

Writing a policy? Start with the [consumer](consumer/first_episode.py). Building a simulator? Open the matching [provider](provider/reach_target.py).

**Start with one robot and one goal.** Move a slider from 0 cm to 3 cm. This example runs on a CPU with Python 3.10+ and needs no simulator, server or model.

From the repository root, run the same task twice.

```bash
python -m pip install -e .
python demos/consumer/first_episode.py
python demos/consumer/first_episode.py --hold
```

| Run | What the robot does | Final score |
| --- | --- | --- |
| Default policy | Moves one centimeter per step, reaches 3 cm and stops. | `1.0` |
| `--hold` | Stays at 0 cm until the five-step limit. | `0.0` |

## Consumers

**You choose the action.** Open [first_episode.py](consumer/first_episode.py) and look at `policy(position_m, target_m)`. It reads the current position and the target. The loop sends the move with `env.take_action([action])` and reads the next position.

| I want to… | Start here |
| --- | --- |
| Write a policy and compare scores | [Consumer guide](../docs/consumer-guide.md) |
| Track active slots across a multi-step prediction on a CPU | [Batch policy demo](consumer/README.md#run-a-batch-policy) |
| Inspect a robot or send several actions | [Basic API calls](consumer/README.md#basic-api-calls) |
| Use a running service or Docker image | [Connect to an environment](consumer/README.md#connect-to-an-environment) |
| Let a model choose actions | [Run inference](consumer/README.md#run-inference) |
| Evaluate a policy without showing it the score | [Evaluate a candidate](consumer/README.md#evaluate-a-candidate) |
| Train with Slime or collect rollouts in parallel | [RL training](consumer/README.md#rl-training) |
| Replay a recorded trajectory | [Expert replay](consumer/README.md#expert-replay) |

## Providers

**You decide what the action does and how to score it.** Open [reach_target.py](provider/reach_target.py) beside the consumer script. `_on_take_action` moves the slider and `_on_score` reports whether it reached the target.

| I want to… | Start here |
| --- | --- |
| Connect my simulator to `BaseEnv` | [Provider guide](../docs/provider-guide.md) with a runnable example, required and optional methods, data formats and session lifecycle |
| Trace a single action from consumer to provider | [Slider walkthrough](provider/README.md) |
| Add cameras, multiple robots or a simulator backend | [Mock robot](provider/mock_robot.py) · [RoboDojo and RoboTwin adapters](../adapters/README.md) |

## Local RPC walkthrough

Run the two sides in separate terminals to see how a client talks to a server. This example uses the mock robot, which offers `align_blocks` and `cover_blocks`. Use the same virtual environment and the repository root in both terminals.

**Terminal 1 · Provider** — Start the [server](provider/serve.py) and wait for `Listening on ws://127.0.0.1:19100`.

```bash
python -m pip install -e '.[rpc]'
python demos/provider/serve.py
```

**Terminal 2 · Consumer** — Run the [client](consumer/basic/connect_rpc.py).

```bash
python demos/consumer/basic/connect_rpc.py
```

```text
Tasks ['align_blocks', 'cover_blocks']
Scores [1.0]
```

The client holds the joints still for one step. The mock robot scores completed steps. Press Ctrl+C in terminal 1 to stop the server.

If port 19100 is busy, use `--port 19101` on the server and `--url ws://127.0.0.1:19101` on the client. To try authentication, pass `--token-file /path/to/secret` to both commands with the same nonempty file.

The [common directory](common/README.md) contains the code shared by the advanced examples. You can skip it when learning the API.
