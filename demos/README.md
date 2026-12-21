[RoboSandbox_API](../README.md) › [Docs](../docs/README.md) › **Demos**

# RoboSandbox_API Demos

Runnable examples organized by role. Run all commands from the repository root.

[CPU quick start](#start-on-a-cpu-without-a-sandbox) · [WonderSim quick start](#wondersim-quick-start) · [Choose a demo](#choose-a-demo) · [Local RPC walkthrough](#local-rpc-walkthrough)

---

## Start on a CPU without a sandbox

No simulator, GPU, or model weights needed (Python 3.10+). Move a slider from 0 cm to 3 cm using the [consumer](consumer/first_episode.py) and [provider](provider/reach_target.py):

```bash
python -m pip install -e .
python demos/consumer/first_episode.py          # reaches 3 cm -> Score 1.0
python demos/consumer/first_episode.py --hold   # stays at 0 cm -> Score 0.0
```

## WonderSim quick start

Install RPC/Docker support once (`python -m pip install -e '.[rpc]'`), then replay the [bundled episode](../docs/wondersim.md#run-the-bundled-episode):

```bash
# Connect to an existing sandbox (set SANDBOX_URL and TOKEN_FILE)
python demos/consumer/wondersim.py --run

# Or launch a local OVRTX Docker container on a GPU host
python demos/consumer/wondersim.py --image "$SANDBOX_IMAGE" --renderer ovrtx \
  --wspkg-dir /data/wondersim --robots-dir /data/wondersim/shared_assets/Robots \
  --cache-dir /data/wondersim-cache --run
```

Omit `--run` to verify readiness and task discovery without loading a scene.

---

## Choose a demo

### Consumer demos ([`demos/consumer/`](consumer/README.md))

| Goal | Start here |
| --- | --- |
| Write a policy and compare scores | [Consumer Guide](../docs/consumer-guide.md) |
| Run a multi-slot batch policy on CPU | [Batch policy demo](consumer/README.md#run-a-batch-policy) |
| Inspect specs, hold joints, or send chunks | [Basic API calls](consumer/README.md#basic-api-calls) |
| Connect via RPC or Docker | [Connect to an environment](consumer/README.md#connect-to-an-environment) |
| Run model tool-calling / inference | [Run inference](consumer/README.md#run-inference) |
| Evaluate a candidate privately | [Evaluate a candidate](consumer/README.md#evaluate-a-candidate) |
| Collect parallel rollouts or train with Slime | [RL training](consumer/README.md#rl-training) |
| Replay recorded trajectories | [Expert replay](consumer/README.md#expert-replay) |

### Provider demos ([`demos/provider/`](provider/README.md))

| Goal | Start here |
| --- | --- |
| Connect your simulator to `BaseEnv` | [Provider Guide](../docs/provider-guide.md) |
| Trace one action end-to-end on a minimal task | [Slider walkthrough](provider/README.md) |
| Add cameras, multi-slot batching, or action chunks | [Mock robot](provider/mock_robot.py) · [Simulator Adapters](../adapters/README.md) |

### Shared harness ([`demos/common/`](common/README.md))

- Shared environment factory (`env_factory.py`), rollout helpers (`episode_loops.py`), and the LLM tool-calling harness (`robot_harness/`). See [common README](common/README.md).

---

## Local RPC walkthrough

Run a mock provider and consumer in two terminals from the repository root (same virtual environment):

```bash
# Terminal 1 · Provider
python -m pip install -e '.[rpc]'
python demos/provider/serve.py
# -> Listening on ws://127.0.0.1:19100

# Terminal 2 · Consumer
python demos/consumer/basic/connect_rpc.py
# -> Tasks ['align_blocks', 'cover_blocks']
# -> Scores [1.0]
```

Use `--port 19101` / `--url ws://127.0.0.1:19101` if port `19100` is busy, or pass `--token-file /path/to/secret` to both sides to enable authentication.
