# Running WonderSim with RoboSandbox_API

Start with [wondersim.py](../demos/consumer/wondersim.py). It replays a recorded episode on a WonderSim service or in a local container. The client needs no model weights. Run all commands from the repository root with a server or container that supports RPC protocol `3.0` and Robot Data Format `v2.0`.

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

For a different task, read its `action_spec` or `env.get_doc(task_name)` first. See [model inference](../demos/consumer/README.md#run-inference) for a live model and [expert replay](../demos/consumer/README.md#expert-replay) for a custom recording or a hold baseline.

### How WonderSim data is converted

WonderSim runs as a low-level handler behind `RpcEnvServer`, which [converts](../src/robosandbox_api/data_format/normalize.py) its task descriptions and frames before any client, session link or generated document reads them:

- WonderSim declares the action fields of every control mode, either per part or under `parts` beside its controller settings. Each slot's `action_spec` keeps only the fields that `action_schema["keys"]` lists for the session's `action_type`, in the same order as WonderSim's flat vector. The schema sets each field's size, and it describes the fields of a slot that WonderSim could not describe.
- The units `m+wxyz` and `normalized_0_1` become `m` and `normalized`, and seven-value poses gain the component names `x, y, z, qw, qx, qy, qz`. The sources `simulation`, `simulation_estimated` and `simulation_gt` become `measured`, `estimated` and `ground_truth`.
- WonderSim's top-level `is_mobile` becomes `robot_spec.is_mobile` unless `robot_spec` declares it, so session links apply the mobile-robot rules.
- WonderSim's `control_mapping` is removed. `get_robot_description()` builds the mapping from the converted specs.
- Each frame repeats the task's `metadata` with the same names, but without its `action_spec` and `control_mapping`, which cover every control mode. The session's action fields are in `task_specs`.
- Each frame's `metadata` also says how its camera `extrinsics` were measured. A camera keeps them only when the frame declares them measured from its `camera_spec` `reference_link`, or from `robot_spec.base_link` when it names none. OpenGL axes become OpenCV axes.

`create_session` closes the new session when its slot list has a gap, a slot's specs cannot be read or its action fields fall outside the format. If WonderSim supplies a schema for a slot, clients can read it at `session["task_specs"][i]["action_schema"]`.

## Choose a deployment

| Deployment | Entry point | Who starts the simulator? |
| --- | --- | --- |
| Existing service | `connect_rpc` or `connect_rpc_async` | The service operator |
| Single GPU workstation | `open_docker` | The Python client starts and removes a container |
| Kubernetes cluster | `AsyncPodPool` | The cluster operator runs a StatefulSet behind a headless Service |

## Inspect a running service

Set `SANDBOX_URL` to the WebSocket address and `TOKEN_FILE` to the path of the control token. This example lists tasks without starting or replacing a session.

```python
import os
from pathlib import Path
from robosandbox_api import connect_rpc

token = Path(os.environ["TOKEN_FILE"]).read_text().strip()
with connect_rpc(os.environ["SANDBOX_URL"], auth_token=token, request_timeout_s=1200) as env:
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

The script runs `docker run -d` through `open_docker`, waits for service readiness and authenticates over RPC. Look for `WonderSim ready` and the number of available tasks. With `--run`, the first scene can take several minutes to load while GPU kernels compile. The script prints a message when it receives the first observation. It removes the container on exit.

The equivalent SDK setup below only lists tasks. Omit `volumes` if the image includes the robot assets.

```python
import os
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

with open_docker(config, request_timeout_s=1200) as env:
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
from robosandbox_api import AsyncPodPool

async def run_episode(task_id, policy, token, *, statefulset, service, replicas, namespace):
    async with AsyncPodPool.from_statefulset(
        statefulset, service, replicas=replicas, namespace=namespace, auth_token=token,
    ) as pool:
        return await pool.run_rollout(
            episode_idx=0, task_name=task_id, env_cfg_type="dual_yam",
            action_type="ee", policy_fn=policy,
        )
```

The policy receives one observation and the session's `action_spec`. Check `outcome.has_valid_reward` before using a rollout for training. If it is false, discard the sample and inspect `outcome.fault_owner` and `outcome.error_code`. For direct RPC calls, `SandboxError.retryable` indicates whether to retry.

- `infra` covers connection failures and busy instances.
- `sim` covers simulator crashes and timeouts.
- `policy` covers invalid actions, unknown tasks and authorization errors.

For a local test, run `python demos/consumer/rl/parallel_rollouts.py`. For model serving, Slime training and replay commands, see the [consumer guide](../demos/consumer/README.md).
