[RoboSandbox_API](../README.md) › [Docs](README.md) › **WonderSim Guide**

# Running WonderSim with RoboSandbox_API

Start with [wondersim.py](../demos/consumer/wondersim.py). It uses `WonderSimRpcEnv` to replay a recorded episode on a WonderSim service or in a local container. The client needs no model weights. Run all commands from the repository root with a server or container that supports RPC protocol `3.0` and Robot Data Format `v2.0`.

[Bundled episode](#run-the-bundled-episode) · [Python integration](#complete-python-integration) · [Deployments](#choose-a-deployment) · [Local Docker](#start-a-local-container) · [Parallel K8s rollouts](#run-parallel-episodes)

## Run the bundled episode

Ask the service operator for the WebSocket address and a **control credential file**. Set `SANDBOX_URL` and `TOKEN_FILE` for an idle sandbox. The example uses a local address and a placeholder file path. Keep the credential itself out of the command line.

```bash
python -m pip install -e '.[rpc]'
export SANDBOX_URL='ws://127.0.0.1:19100'
export TOKEN_FILE='/path/to/control-token'
python demos/consumer/wondersim.py --run
```

Omit `--run` to check service readiness, task availability and the robot configuration without reserving a slot. You can also pass `--url` and `--token-file` directly. Use the operator's `wss://` address for a remote service.

| The [recording](../demos/consumer/expert_replay/assets/sample_211_pi_x5_ee_trace.json) specifies | Value |
| --- | --- |
| Task package | The recording's `task_name` must appear in `env.capabilities()["task_ids"]`. |
| Robot | `pi_x5_mobile` |
| Control mode | `ee`: `{side}_arm/ee_pose` and `{side}_ee/joint_state` (gripper opening) |
| Reset seed | `42` |
| Action budget | 267 recorded actions, stopping earlier if the episode ends |

The script never requests a forced session replacement. If another session is active, select a free instance. If the task is missing, check that the service loaded the matching `.wspkg` package. The [local mock server](../demos/README.md#local-rpc-walkthrough) has different tasks.

### Read the result

The script prints the instruction, camera names and action paths before running. Each recorded step moves one arm. The script fills the other fields from the latest observation, so the service must report `state` readings at the same paths as its absolute action fields. After `finish()`, it prints `Steps`, `Score` and `Goal reached`. The score comes from the simulator. A completed replay with `Goal reached False` exits with status 2. If a sandbox call fails, investigate the error before using the result for training. A failed request has no episode score.

### Use your own policy

In [`run_episode`](../demos/consumer/wondersim.py), the consumer calls `reset()`, then calls `get_obs()` before each action and checks the done flag returned by `take_action()`. To run a policy on this task, change the call in `main()` to `run_episode(env, trace, policy=my_policy)`. Your function receives one observation and returns one action dictionary. The loop wraps it in a list for the single slot and releases the session in `finally`.

For a different task, create a session and read its `action_spec` or `env.get_doc()` first. See [model inference](../demos/consumer/README.md#run-inference) for a live model and [expert replay](../demos/consumer/README.md#expert-replay) for a custom recording or a hold baseline.

### Complete Python integration

Use `WonderSimRpcEnv` for every direct WonderSim connection. The following is the minimal control-client loop. It creates one slot, reads the normalized metadata and robot description, resets the episode, sends actions in the public nested format, finishes the episode and releases the session.

```python
import os
from pathlib import Path

from adapters.wondersim import WonderSimRpcEnv
from robosandbox_api import connect_rpc, hold_action


URL = os.environ["SANDBOX_URL"]
TOKEN = Path(os.environ["TOKEN_FILE"]).read_text(encoding="utf-8").strip()
TASK = os.environ["WONDERSIM_TASK"]
ROBOT = os.environ["WONDERSIM_ROBOT"]


def run_episode(env: WonderSimRpcEnv):
    session = env.create_session(
        tasks=TASK,
        env_cfg_type=ROBOT,
        num_envs=1,
        max_steps=200,
        terminate_on_success=True,
        force=False,
    )
    try:
        task_spec = session["task_specs"][0]
        metadata = env.get_meta_info()[0]
        robot = env.get_robot_description()[0]
        print("Instruction:", task_spec.get("instruction"))
        print("Max steps:", task_spec.get("max_steps"))
        print("Action spec:", metadata["action_spec"])
        print("Robot:", robot.get("name"))

        env.reset()
        while True:
            observation = env.get_obs()["observations"][0]
            action = hold_action(observation, env.action_spec)
            result = env.take_action([action])
            if result["dones"][0]:
                break
        return env.finish()
    finally:
        env.close_session()


with connect_rpc(
    URL,
    auth_token=TOKEN,
    request_timeout_s=1200,
    env_cls=WonderSimRpcEnv,
) as env:
    print(env.capabilities()["task_ids"])
    report = run_episode(env)
    print("Steps:", report["step_counts"][0])
    print("Score:", report["scores"][0])
```

Set `WONDERSIM_TASK` and `WONDERSIM_ROBOT` to values reported by `capabilities()`. The runnable [WonderSim demo](../demos/consumer/wondersim.py) uses this same lifecycle and adds readiness checks, the bundled recording, action completion for untouched fields and the Docker launch path.

### Provider data contract

The WonderSim provider converts its native task descriptions and observations to Robot Data Format v2.0 before returning them to `RpcEnvServer`. The RPC server only validates the standard task and action specs, records episode snapshots and applies access-policy filtering. It does not inspect WonderSim field names or camera conventions.

The provider must return the effective session `task_specs` directly in the format. Each slot includes a complete `metadata.action_spec`, `metadata.state_spec` and `metadata.robot_spec`, including `robot_spec.is_mobile` and `base_link` when applicable. Each part declares its supported control fields, and a consumer selects one mutually exclusive field per part in each action.

Every observation, including `infos[*].final_observation`, uses the same standard metadata vocabulary. Camera frames carry standard color and depth buffers. Calibrated `extrinsics` use OpenCV axes and are only included when the provider can publish the session-authorized reference frame. The provider must return copies when converting native observations so simulator-owned state is not mutated.

A handler that does not return standard Robot Data Format v2.0 payloads is invalid for `RpcEnvServer`. Conversion belongs in the provider implementation, where the native task and camera semantics are available.

## Choose a deployment

| Deployment | Entry point | Who starts the simulator? |
| --- | --- | --- |
| Existing service | `connect_rpc(..., env_cls=WonderSimRpcEnv)` or `connect_rpc_async(..., async_env_cls=AsyncWonderSimRpcEnv)` | The service operator |
| Single GPU workstation | `open_docker(..., env_cls=WonderSimRpcEnv)` | The Python client starts and removes a container |
| Kubernetes cluster | `AsyncPodPool(..., async_env_cls=AsyncWonderSimRpcEnv)` | The cluster operator runs a StatefulSet behind a headless Service |

## Inspect a running service

Set `SANDBOX_URL` to the WebSocket address and `TOKEN_FILE` to the path of the control token. This example lists tasks without starting or replacing a session.

```python
import os
from pathlib import Path
from adapters.wondersim import WonderSimRpcEnv
from robosandbox_api import connect_rpc

token = Path(os.environ["TOKEN_FILE"]).read_text().strip()
with connect_rpc(
    os.environ["SANDBOX_URL"],
    auth_token=token,
    request_timeout_s=1200,
    env_cls=WonderSimRpcEnv,
) as env:
    caps = env.capabilities()
    print(caps["task_ids"])
    print(caps.get("available_env_cfgs", []))
```

Choose a task and robot configuration supported by the service. Example configurations include `dual_yam`, `tianji_wujihand2` and `pi_x5_mobile`. Use a free instance for the [inference demo](../demos/consumer/inference/run_inference.py), which requests `force=True` and can replace an existing session.

## Start a local container

Set `SANDBOX_IMAGE` to an OVRTX-enabled image such as `<your-registry>/wondersim:<version>-ovrtx`. If you start from the public base image, build the OVRTX layer with `deploy/Dockerfile.ovrtx` from the matching WonderSim release bundle first.

Use a host with Docker and NVIDIA GPU support. Install the client with `python -m pip install -e '.[rpc]'`. Set the paths below to existing directories. The task directory must contain the matching `.wspkg` file and the local cache must be writable by the container user (UID 2000 by default).

```bash
python demos/consumer/wondersim.py --image "$SANDBOX_IMAGE" --renderer ovrtx --run \
  --wspkg-dir /data/wondersim \
  --robots-dir /data/wondersim/shared_assets/Robots \
  --cache-dir /data/wondersim-cache
```

Use `--robots-dir` for `config_only` images and omit it when the image includes the models. Docker uses the robot from the same recording as the session and generates its own credential. Without `--run`, this command still starts a temporary container for the service check. Use `--gpu` to choose a different GPU. The default is GPU 0.

The script runs `docker run -d` through `open_docker(..., env_cls=WonderSimRpcEnv)`, waits for service readiness and authenticates over RPC. Look for `WonderSim ready` and the number of available tasks. With `--run`, the first scene can take several minutes to load while GPU kernels compile. The script prints a message when it receives the first observation. It removes the container on exit.

The equivalent SDK setup below only lists tasks. Omit `volumes` if the image includes the robot assets.

```python
import os
from adapters.wondersim import WonderSimRpcEnv
from robosandbox_api import DockerConfig, open_docker

config = DockerConfig.for_wondersim(
    image=os.environ["SANDBOX_IMAGE"],
    wspkg_dir="/data/wondersim",
    cache_dir="/data/wondersim-cache",
    volumes={
        "/data/wondersim/shared_assets/Robots": "/opt/wondersim/builtin_shared_assets/Robots:ro",
    },
    renderer="ovrtx",
    env_cfg_type="pi_x5_mobile",
    gpu="0",
)

with open_docker(config, request_timeout_s=1200, env_cls=WonderSimRpcEnv) as env:
    print(env.capabilities()["task_ids"])
```

The SDK mounts the `.wspkg` directory read-only at `/wondersim`. Put the writable renderer cache on a local SSD if available. The defaults are `renderer="ovrtx"` and `tmpfs_size="8g"`.

By default, the SDK binds the port to the loopback address, generates a credential and waits for the service to become ready. The example gives the client 1,200 seconds per request to allow for cold starts. Check the server timeout separately. The WonderSim reference deployment uses `ROBOSANDBOX_SIM_CALL_TIMEOUT_S=1200`.

### Check the mounts before launch

Replace `--run` with `--dry-run` to check the mount paths and print the Docker command without starting a container. The preview uses placeholders for the port, container name and temporary credential file. Omit `--robots-dir` for images that already include the robot models.

```bash
python demos/consumer/wondersim.py --dry-run \
  --image "$SANDBOX_IMAGE" --renderer ovrtx --wspkg-dir /data/wondersim \
  --robots-dir /data/wondersim/shared_assets/Robots \
  --cache-dir /data/wondersim-cache
```

The [Docker rollout demo](../demos/consumer/deployment/docker_rollouts.py) uses the same WonderSim launch configuration. Use it to run two parallel environments on a supported task or choose another robot with `--env-cfg-type`. The quick start uses the recorded `pi_x5_mobile` robot and one slot.

The [inference and replay scripts](../demos/consumer/README.md) use `--provider docker` with different flags. Replay reads the robot configuration from the trace unless you supply `--env-cfg-type`.

| Setting | Deployment demo | Inference and replay |
| --- | --- | --- |
| External robot models | `--robots-dir /data/wondersim/shared_assets/Robots` | `--docker-volume /data/wondersim/shared_assets/Robots:/opt/wondersim/builtin_shared_assets/Robots:ro` |
| OVRTX rendering | `--renderer ovrtx` | `--docker-renderer ovrtx` |

## Run parallel episodes

Use a StatefulSet and a headless Service to give each simulator a stable address. Pass your deployment's StatefulSet name, Service name, replica count and namespace to `run_episode`. The pool assigns each rollout one Pod at a time.

```python
from adapters.wondersim import AsyncWonderSimRpcEnv
from robosandbox_api import AsyncPodPool

async def run_episode(task_id, policy, token, *, statefulset, service, replicas, namespace):
    async with AsyncPodPool.from_statefulset(
        statefulset, service, replicas=replicas, namespace=namespace, auth_token=token,
        async_env_cls=AsyncWonderSimRpcEnv,
    ) as pool:
        return await pool.run_rollout(
            episode_idx=0, task_name=task_id, env_cfg_type="dual_yam",
            policy_fn=policy,
        )
```

The policy receives one observation and the session's `action_spec`. Check `outcome.has_valid_reward` before using a rollout for training. If it is false, discard the sample and inspect `outcome.fault_owner` and `outcome.error_code`. For direct RPC calls, `SandboxError.retryable` indicates whether to retry.

- `infra` covers connection failures and busy instances.
- `sim` covers simulator crashes and timeouts.
- `policy` covers invalid actions, unknown tasks and authorization errors.

For a local test, run `python demos/consumer/rl/parallel_rollouts.py`.

---

## Next steps

- [Consumer Demos](../demos/consumer/README.md) — SGLang inference, Slime RL training, and expert replay commands
- [Environments & Transports](environments.md) — Message limits, sensors, and generic transport entry points
- [BaseEnv API Reference](base-env-api.md#errors) — Error classification (`fault_owner`, `retryable`, `has_valid_reward`)
