[RoboSandbox_API](../README.md) › [Docs](README.md) › **WonderSim Guide**

# Running WonderSim with RoboSandbox_API

**WonderSim** (by [WondayAI](https://wondayai.com/)) is the underlying high-fidelity robot simulation engine providing GPU physics, OVRTX rendering, and containerized scene execution. **RoboSandbox_API** sits on top as its unified client and rollout interface (`WonderSimRpcEnv` / `AsyncWonderSimRpcEnv`), letting you connect to a remote RPC service, launch a local OVRTX Docker container, or scale across a Kubernetes StatefulSet cluster with one RPC `3.0` protocol and **Robot Data Format `v2.0`**.

**Jump to:** [Bundled episode](#run-the-bundled-episode) · [Python integration](#complete-python-integration) · [Deployments](#choose-a-deployment) · [Inspect service](#inspect-a-running-service) · [Local Docker](#start-a-local-container) · [Parallel K8s rollouts](#run-parallel-episodes)

---

## Choose a deployment

| Deployment | Entry Point | Who Starts the Simulator? |
| --- | --- | --- |
| **Existing RPC service** | `connect_rpc(..., env_cls=WonderSimRpcEnv)` / `connect_rpc_async(..., async_env_cls=AsyncWonderSimRpcEnv)` | Service operator |
| **Single GPU workstation** | `open_docker(..., env_cls=WonderSimRpcEnv)` | Python client starts & removes container |
| **Kubernetes cluster (RL)** | `AsyncPodPool.from_statefulset(..., async_env_cls=AsyncWonderSimRpcEnv)` | Cluster operator (`StatefulSet` + headless `Service`) |

---

## Run the bundled episode

Replay the bundled `pi_x5_mobile` expert recording ([`sample_211_pi_x5_ee_trace.json`](../demos/consumer/expert_replay/assets/sample_211_pi_x5_ee_trace.json), 267 EE actions, seed `42`) with no model weights required:

```bash
python -m pip install -e '.[rpc]'
export SANDBOX_URL='ws://127.0.0.1:19100'
export TOKEN_FILE='/path/to/control-token'

python demos/consumer/wondersim.py         # readiness & task check only (no slot reserved)
python demos/consumer/wondersim.py --run   # replay bundled recording -> prints Score & Goal reached
python demos/consumer/wondersim.py --hold  # hold baseline with same seed & step budget
```

> Pass `--trace /path/to/trace.json` for a custom recording, or `--url` / `--token-file` directly. Keep raw tokens out of CLI arguments; use `wss://` for remote services. The script never passes `force=True` — always select an idle sandbox.

<details>
<summary><strong>Bundled recording details &amp; plugging in your own policy</strong></summary>

- **Task & robot:** Recording specifies `task_name` (must exist in `env.capabilities()["task_ids"]`), robot `pi_x5_mobile`, EE control (`{side}_arm/ee_pose` + `{side}_ee/joint_state`), seed `42`, and up to 267 steps.
- **Output:** Prints instruction, cameras, action paths, and after `finish()`, prints `Steps`, `Score`, and `Goal reached` (exits with status `2` if a completed replay ends with `Goal reached False`).
- **Custom policy:** In [`demos/consumer/wondersim.py`](../demos/consumer/wondersim.py), pass `policy=my_policy` to `run_episode(env, trace, policy=my_policy)` where `my_policy(obs)` returns one nested action dict. For live LLM/VLA inference, see [Consumer Demos](../demos/consumer/README.md#run-inference).

</details>

---

## Complete Python integration

Use `WonderSimRpcEnv` for every direct WonderSim connection:

```python
import os
from pathlib import Path
from adapters.wondersim import WonderSimRpcEnv
from robosandbox_api import connect_rpc, hold_action

URL = os.environ["SANDBOX_URL"]
TOKEN = Path(os.environ["TOKEN_FILE"]).read_text(encoding="utf-8").strip()
TASK = os.environ["WONDERSIM_TASK"]
ROBOT = os.environ["WONDERSIM_ROBOT"]  # e.g. "dual_yam", "tianji_wujihand2", "pi_x5_mobile"

with connect_rpc(URL, auth_token=TOKEN, request_timeout_s=1200, env_cls=WonderSimRpcEnv) as env:
    session = env.create_session(
        tasks=TASK, env_cfg_type=ROBOT, num_envs=1, max_steps=200, terminate_on_success=True, force=False,
    )
    try:
        print("Instruction:", session["task_specs"][0].get("instruction"))
        print("Action spec:", env.get_meta_info()[0]["action_spec"])
        print("Robot:", env.get_robot_description()[0].get("name"))

        env.reset()
        while True:
            obs = env.get_obs()["observations"][0]
            result = env.take_action([hold_action(obs, env.action_spec)])
            if result["dones"][0]:
                break
        report = env.finish()
        print("Steps:", report["step_counts"][0], "Score:", report["scores"][0])
    finally:
        env.close_session()
```

### Inspect a running service

List available tasks and robot configs without reserving a slot:

```python
import os
from pathlib import Path
from adapters.wondersim import WonderSimRpcEnv
from robosandbox_api import connect_rpc

token = Path(os.environ["TOKEN_FILE"]).read_text().strip()
with connect_rpc(os.environ["SANDBOX_URL"], auth_token=token, request_timeout_s=1200, env_cls=WonderSimRpcEnv) as env:
    caps = env.capabilities()
    print("Tasks:", caps["task_ids"])
    print("Robots:", caps.get("available_env_cfgs", []))
```

<details>
<summary><strong>Provider data contract notes</strong></summary>

WonderSim providers convert native task descriptions and observations to **Robot Data Format v2.0** before returning them to `RpcEnvServer`. Each slot exposes complete `metadata.action_spec`, `metadata.state_spec`, and `metadata.robot_spec` (including `is_mobile` and `base_link`). Camera `extrinsics` use OpenCV axes and are published only when authorized for the session's reference frame.

</details>

---

## Start a local container

Requires Docker with NVIDIA GPU support, an OVRTX-enabled image (`SANDBOX_IMAGE`), a `.wspkg` task directory, and a cache directory writable by container UID `2000`:

```bash
python demos/consumer/wondersim.py --image "$SANDBOX_IMAGE" --renderer ovrtx --run \
  --wspkg-dir /data/wondersim \
  --robots-dir /data/wondersim/shared_assets/Robots \
  --cache-dir /data/wondersim-cache
```

Omit `--robots-dir` when the image already embeds robot assets. Pass `--gpu <id>` to pick a GPU (default `0`). Cold-starting the first scene can take several minutes while GPU kernels compile; containers are removed automatically on exit.

### Check the mounts before launch

Replace `--run` with `--dry-run` to validate host paths and print the exact `docker run` command without starting a container:

```bash
python demos/consumer/wondersim.py --dry-run --image "$SANDBOX_IMAGE" --renderer ovrtx \
  --wspkg-dir /data/wondersim --robots-dir /data/wondersim/shared_assets/Robots --cache-dir /data/wondersim-cache
```

<details>
<summary><strong>Equivalent Python SDK launch (<code>DockerConfig.for_wondersim</code>)</strong></summary>

```python
import os
from adapters.wondersim import WonderSimRpcEnv
from robosandbox_api import DockerConfig, open_docker

config = DockerConfig.for_wondersim(
    image=os.environ["SANDBOX_IMAGE"],
    wspkg_dir="/data/wondersim",
    cache_dir="/data/wondersim-cache",
    volumes={"/data/wondersim/shared_assets/Robots": "/opt/wondersim/builtin_shared_assets/Robots:ro"},
    renderer="ovrtx",
    env_cfg_type="pi_x5_mobile",
    gpu="0",
)

with open_docker(config, request_timeout_s=1200, env_cls=WonderSimRpcEnv) as env:
    print(env.capabilities()["task_ids"])
```

Defaults: `renderer="ovrtx"`, `tmpfs_size="8g"`, read-only `.wspkg` mount at `/wondersim`, loopback binding, auto-generated token. Match server timeout via `ROBOSANDBOX_SIM_CALL_TIMEOUT_S=1200`.

</details>

---

## Run parallel episodes

For multi-Pod RL clusters, deploy WonderSim as a Kubernetes `StatefulSet` behind a headless `Service` and lease Pods exclusively via `AsyncPodPool`:

```python
from adapters.wondersim import AsyncWonderSimRpcEnv
from robosandbox_api import AsyncPodPool

async def run_episode(task_id, policy, token, *, statefulset, service, replicas, namespace):
    async with AsyncPodPool.from_statefulset(
        statefulset, service, replicas=replicas, namespace=namespace, auth_token=token,
        async_env_cls=AsyncWonderSimRpcEnv,
    ) as pool:
        return await pool.run_rollout(
            episode_idx=0, task_name=task_id, env_cfg_type="dual_yam", policy_fn=policy,
        )
```

Always check `outcome.has_valid_reward` before training on a rollout. When `False`, discard the sample and inspect `outcome.fault_owner` (`infra` = connection/busy, `sim` = crash/timeout, `policy` = invalid action/task/auth) and `outcome.error_code`. Test locally on CPU with `python demos/consumer/rl/parallel_rollouts.py`.

---

## Next steps

- [Consumer Demos](../demos/consumer/README.md) — SGLang inference, Slime RL training, and Docker rollouts
- [Environments & Transports](environments.md) — Generic transport controls and message limits
- [Error Handling & Action Feedback](error-handling.md#6-native-adapter-boundaries) — WonderSim IK error behavior and RPC recovery
- **Data & Partnerships:** Contact [partnerships@wondayai.com](mailto:partnerships@wondayai.com) (research & technical inquiries: [research@wondayai.com](mailto:research@wondayai.com)).
