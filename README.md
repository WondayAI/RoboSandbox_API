<div align="center">

<h1>RoboSandbox_API</h1>

<p><strong>One Standard Protocol and Data Format for Robot Environments</strong></p>

<p>
  <code>Protocol v3.0</code> · <code>Robot Data Format v2.0</code> · <code>Python 3.10+</code> ·
  Built by <a href="https://wondayai.com/"><strong>WondayAI</strong></a>
</p>

<p>
  <a href="#-quick-start">Quick Start</a> |
  <a href="docs/wondersim.md">WonderSim</a> |
  <a href="#-minimal-samples">Minimal Samples</a> |
  <a href="#-standard-data-formats">Data Formats</a> |
  <a href="#-api--protocol-overview">API Overview</a> |
  <a href="docs/base-env-api.md">Complete Reference</a> |
  <a href="docs/README.md">Docs</a> |
  <a href="demos/README.md">Demos</a>
</p>

<img src="docs/images/robosandbox_api.svg" alt="Environment provider and consumer communicating through the RoboSandbox_API protocol." width="100%"/>

<p><em>Connecting N policies, evaluators, and RL trainers to M robot environments — write one loop, run across local Python, WebSocket RPC, Docker, and Kubernetes.</em></p>

</div>

**RoboSandbox_API** is the unified environment SDK and protocol layer between **Consumers** (policies, benchmarks, evaluation harnesses, RL trainers) and **Providers** (simulators, containerized sandboxes, real-robot controllers), developed by **[WondayAI](https://wondayai.com/)**. It serves as the official client and rollout interface on top of **[WonderSim](docs/wondersim.md)** — the underlying high-fidelity robot simulation engine (physics, OVRTX rendering, and containerized GPU execution) — while keeping simulator dependencies decoupled behind a single [`SandboxEnv`](src/robosandbox_api/base_env/protocol.py) protocol (`v3.0`) and **Robot Data Format v2.0** that also supports any custom `BaseEnv` simulator or real-robot backend.

> **Looking for the full spec in one file?** Jump straight to [**`docs/base-env-api.md`**](docs/base-env-api.md) for every API signature, entry point, error code, and the complete **Robot Data Format v2.0** specification.

---

## 📚 Contents

- [What RoboSandbox_API Enables](#-what-robosandbox_api-enables)
- [Supported Environments & Transports](#-supported-environments--transports)
- [Quick Start](#-quick-start)
- [Minimal Samples](#-minimal-samples)
- [Standard Data Formats](#-standard-data-formats)
- [API & Protocol Overview](#-api--protocol-overview)
- [Documentation Map & Guided Tracks](#-documentation-map--guided-tracks)
- [Repository Layout, Installation & Tests](#-repository-layout-installation--tests)
- [Contact](#-contact)

---

## 🚀 What RoboSandbox_API Enables

- **Transport-agnostic execution**: run the exact same episode loop against in-process Python classes (`open_source`), remote WebSocket RPC services (`connect_rpc`), managed Docker containers (`open_docker`), and Kubernetes StatefulSet pools (`AsyncPodPool`).
- **One portable schema (`Robot Data Format v2.0`)**: hierarchical, self-describing `state/`, `action/`, `vision/`, and `metadata/` specs spanning single-arm, dual-arm, dexterous-hand, mobile, and humanoid robots — with built-in action validation (`check_action`) and runtime introspection (`get_doc()`, `get_robot_description()`).
- **Batched slots & action chunks**: step parallel slots together or selectively via `env_ids`, execute multi-step `take_action_chunk()` sequences with cooperative `cancel_chunk()`, and read live snapshots concurrently via `get_obs()`.
- **Built-in evaluation isolation**: examiners keep seeds, rewards, scores, and `privileged_info` private while delegating fixed-length episodes to candidates via `exam_view` (same-process) or token-scoped `link_session` (separate-process / remote).
- **Fault-aware RL recovery**: structured `ErrorCode`, `fault_owner` (`infra` / `sim` / `policy`), `write_state`, `has_valid_reward`, and idempotent RPC action recovery (`recover_action`) ensure infrastructure or simulator failures are never misattributed as zero-reward policy failures.

---

## 🌐 Supported Environments & Transports

### Choose Your Role

| 🤖 **Consumer** (Policy / Eval / RL) | 🛠️ **Provider** (Simulator / Benchmark) |
| --- | --- |
| Run one episode loop across local classes, RPC services, Docker sandboxes, and isolated exam links.<br>**Start here:** [Consumer Guide →](docs/consumer-guide.md) | Subclass `BaseEnv` and implement 6 required methods once. Reuse for inference, exams, and distributed RL.<br>**Start here:** [Provider Guide →](docs/provider-guide.md) |

### Supported Backends

| Backend | Runtime | Highlights | Guide |
| --- | --- | --- | --- |
| **WonderSim** *(underlying simulation engine)* | WonderSim RPC / OVRTX / K8s | Primary simulation backend (physics & OVRTX rendering); accessed via `WonderSimRpcEnv` / `AsyncWonderSimRpcEnv`, `DockerConfig.for_wondersim`, and Kubernetes `AsyncPodPool` | [**WonderSim Guide →**](docs/wondersim.md) |
| **Mock / Reference** | Pure Python (CPU) | [`ReachTargetEnv`](demos/provider/reach_target.py) (1-slot slider) & [`DemoSourceRobotEnv`](demos/provider/mock_robot.py) (multi-slot dual-arm + camera + chunks) | [Demos Hub](demos/README.md) |
| **Custom `BaseEnv`** | Any simulator or robot | Subclass `BaseEnv` (6 required hooks), then expose locally (`open_source`) or over WebSocket (`serve`) | [Provider Guide](docs/provider-guide.md) |

> Additional optional adapters for RoboDojo and RoboTwin are also available under [`adapters/`](adapters/README.md).

### Transport & Access Modes

| Mode | Sync / Async Entry Point | Best For | Docs |
| --- | --- | --- | --- |
| **Local Source** | `open_source(EnvClass)` | In-process debugging, unit tests, zero-overhead Python simulators | [Environments](docs/environments.md) |
| **WebSocket RPC (`3.0`)** | `connect_rpc(url, ...)` / `connect_rpc_async(...)` | Separate Python/Conda envs, cross-machine serving (`serve(env)`) | [Environments](docs/environments.md) |
| **Docker Sandbox** | `open_docker(config)` / `open_docker_async(...)` | Reproducible containerized GPU simulators with hardened isolation | [WonderSim](docs/wondersim.md#start-a-local-container) |
| **Multi-Pod Pool** | `AsyncPodPool(urls, ...)` / `.from_statefulset(...)` | Distributed RL rollouts (e.g., Slime / GRPO) across K8s Pods | [WonderSim](docs/wondersim.md#run-parallel-episodes) |
| **Session Access** | `exam_view(env=...)` / `link_session(auth=...)` | Private benchmarking where candidates cannot see seeds/scores/truth | [Session Access](docs/session-access.md) |

---

## ⚡ Quick Start

### 1. Run WonderSim (RPC Service or Local OVRTX Docker)

Install RPC/Docker extras once, then check readiness or replay the [bundled WonderSim episode](docs/wondersim.md#run-the-bundled-episode) (`pi_x5_mobile`, no model weights required):

```bash
python -m pip install -e '.[rpc]'
export SANDBOX_URL='ws://127.0.0.1:19100'
export TOKEN_FILE='/path/to/control-token'

python demos/consumer/wondersim.py         # inspect tasks & robot configs (no slot reserved)
python demos/consumer/wondersim.py --run   # replay bundled recording -> Score & Goal reached
```

<details>
<summary><strong>Or launch WonderSim locally with Docker (GPU / OVRTX) or scale on Kubernetes</strong></summary>

Launch a local OVRTX container (`--dry-run` previews mounts without starting a container):

```bash
python demos/consumer/wondersim.py --image "$SANDBOX_IMAGE" --renderer ovrtx \
  --wspkg-dir /data/wondersim --robots-dir /data/wondersim/shared_assets/Robots \
  --cache-dir /data/wondersim-cache --run
```

For multi-Pod RL rollouts on a Kubernetes `StatefulSet`, use `AsyncPodPool.from_statefulset(..., async_env_cls=AsyncWonderSimRpcEnv)` — see the full [**WonderSim Guide**](docs/wondersim.md).

</details>

### 2. Try Locally on CPU (No GPU or Simulator Needed)

Requires Python 3.10+. Run the built-in [slider](demos/provider/reach_target.py) and multi-slot batch demos on CPU:

```bash
python -m pip install -e .
python demos/consumer/first_episode.py                    # reaches 3 cm -> Score 1.0
python demos/consumer/first_episode.py --hold             # stays at 0 cm -> Score 0.0
python demos/consumer/evaluation/demo_policy.py --stagger # multi-slot batching demo
```

<details>
<summary><strong>Two-terminal local RPC walkthrough (CPU)</strong></summary>

```bash
# Terminal 1 — start the mock robot RPC server
python demos/provider/serve.py
# -> Listening on ws://127.0.0.1:19100

# Terminal 2 — connect from a separate process
python demos/consumer/basic/connect_rpc.py
# -> Tasks ['align_blocks', 'cover_blocks']
# -> Scores [1.0]
```

</details>

---

## 🧩 Minimal Samples

### Minimal WonderSim Client (RPC / Docker)

Connect to a WonderSim service with `WonderSimRpcEnv` (or swap `connect_rpc` for `open_docker(DockerConfig.for_wondersim(...), env_cls=WonderSimRpcEnv)` without changing the loop):

```python
import os
from pathlib import Path
from adapters.wondersim import WonderSimRpcEnv
from robosandbox_api import connect_rpc, hold_action

token = Path(os.environ["TOKEN_FILE"]).read_text(encoding="utf-8").strip()
with connect_rpc(os.environ["SANDBOX_URL"], auth_token=token, request_timeout_s=1200, env_cls=WonderSimRpcEnv) as env:
    env.create_session(tasks=os.environ["WONDERSIM_TASK"], env_cfg_type="pi_x5_mobile", num_envs=1, max_steps=200, terminate_on_success=True)
    try:
        env.reset(seeds=[42])
        while True:
            obs = env.get_obs()["observations"][0]               # Robot Data Format v2.0
            action = hold_action(obs, env.action_spec)           # replace with your policy(obs)
            step = env.take_action([action])                     # outer list = slots (even for 1 slot)
            if step["dones"][0]:
                break
        report = env.finish()
        print("Score:", report["scores"][0], "Success:", report["goal_success"][0])
    finally:
        env.close_session()
```

<details>
<summary><strong>Minimal Local CPU Consumer (no WonderSim server required)</strong></summary>

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import hold_action, open_source

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks="align_blocks", num_envs=1, max_steps=4)
    try:
        env.reset(seeds=[42])
        while True:
            obs = env.get_obs()["observations"][0]
            action = hold_action(obs, env.action_spec)
            step = env.take_action([action])
            if step["dones"][0]:
                break
        report = env.finish()
        print(report["scores"], report["goal_success"])          # [1.0] [True]
    finally:
        env.close_session()
```

</details>

<details>
<summary><strong>Minimal Provider — wrap your own simulator in ~35 lines (<code>BaseEnv</code>)</strong></summary>

Subclass `BaseEnv` and implement the 6 required methods (`capabilities`, `_on_create_session`, `_on_reset`, `_on_take_action`, `_on_score`, `_on_finish`):

```python
import time
from robosandbox_api import (
    DATA_FORMAT_VERSION, PROTOCOL_VERSION, BaseEnv, ErrorCode,
    RequestRejected, check_action, field_spec, open_source,
)

class ButtonEnv(BaseEnv):
    def capabilities(self):
        return {"api_version": PROTOCOL_VERSION, "task_ids": ["button"], "max_slots": 1, "supports_get_obs": True}

    def _on_create_session(self, params):
        spec = {
            "data_format_version": DATA_FORMAT_VERSION,
            "task_name": "button",
            "instruction": "Press the button (0.01 m) in one move.",
            "max_steps": 1,
            "metadata": {
                "robot_spec": {"name": "plunger", "embodiment": "single_arm", "is_mobile": False,
                               "parts": {"arm": {"kind": "arm", "joint_names": ["plunger"]}}},
                "state_spec": {"arm": {"joint_state": field_spec(1, unit="m", source="measured", names=["plunger"])}},
                "action_spec": {"arm": {"joint_state": field_spec(1, unit="m", mode="absolute", bounds=[0.0, 0.01], names=["plunger"])}},
            },
        }
        return {"num_envs": 1, "task_specs": [spec], "max_steps_per_env": [1]}

    def _obs(self):
        return {"data_format_version": DATA_FORMAT_VERSION, "time": {"timestamp_ns": time.time_ns()},
                "state": {"arm": {"joint_state": [0.01 if self.pressed else 0.0]}}}

    def _on_reset(self, session_id, params):
        self.pressed, self.steps = False, 0
        return {"observations": [self._obs()]}

    def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
        travel = float(check_action(actions[0], self.action_spec)["arm"]["joint_state"][0])
        if travel not in (0.0, 0.01):
            raise RequestRejected(ErrorCode.INVALID_ACTION, "Expected 0.0 or 0.01 m")
        self.pressed, self.steps = (travel == 0.01), 1
        return {"observations": [self._obs()], "step_counts": [1], "dones": [True], "executed": [True]}

    def _on_score(self, session_id, *, batch_id=None, final_check=False, env_ids=None):
        return {"scores": [float(self.pressed)], "goal_success": [self.pressed], "dones": [self.steps == 1],
                "step_counts": [self.steps], "reward_breakdown": [{"total": float(self.pressed)}]}

    def _on_finish(self, session_id, *, batch_id=None):
        res = self._on_score(session_id, batch_id=batch_id, final_check=True)
        res["summary"] = {"num_envs": 1, "mean_score": res["scores"][0], "success_rate": float(self.pressed)}
        return res
```

Expose it over WebSocket RPC in one line: `from robosandbox_api import serve; serve(ButtonEnv())`. See the full [Provider Guide](docs/provider-guide.md).

</details>

<details>
<summary><strong>Minimal Multi-Slot Batch Loop (handling early-finishing slots)</strong></summary>

```python
ids = list(range(len(env.task_specs)))
while ids:
    frames = env.get_obs(env_ids=ids)["observations"]             # ordered by `ids`
    actions = [policy(obs) for obs in frames]                     # ordered by `ids`
    result = env.take_action(actions, env_ids=ids)                # result lists are ALWAYS full session order (0..N-1)
    ids = [slot for slot in ids if not result["dones"][slot]]
```

</details>

<details>
<summary><strong>Minimal Isolated Evaluation (Examiner &amp; Candidate)</strong></summary>

```python
from robosandbox_api import hold_action, open_source
from robosandbox_api.access import exam_view
from demos.provider.mock_robot import DemoSourceRobotEnv

# Examiner controls session, seeds, and scoring; candidate only sees public obs/actions.
with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks="align_blocks", num_envs=1, max_steps=3)  # terminate_on_success=False
    env.reset(seeds=[42])
    with exam_view(env=env) as view:
        while not view.is_done:
            obs = view.get_obs()["observations"][0]
            view.take_action([hold_action(obs, view.action_spec)])
    print("Official score:", env.finish()["scores"])
```

For untrusted separate-process candidates over RPC, issue a scoped token with `issue_token(env)` and connect via `link_session(auth=auth)`. See [Session Access & Isolation](docs/session-access.md).

</details>

---

## 📐 Standard Data Formats

All observations, actions, task specs, and offline recordings share **Robot Data Format v2.0** (`DATA_FORMAT_VERSION = "v2.0"`). One path names a value everywhere: `state/left_arm/joint_state` is `obs["state"]["left_arm"]["joint_state"]`, declared at `task_spec["metadata"]["state_spec"]["left_arm"]["joint_state"]`, and recorded under the same path. Online frames omit the time axis; parts a robot does not have are omitted.

### Supported Robot Morphologies

| Morphology | Standard Parts | Typical State Fields | Typical Action Fields |
| --- | --- | --- | --- |
| **Single-arm** | `arm`, `ee` | `arm/joint_state`, `arm/ee_pose`, `ee/joint_state` | `arm/joint_state` or `arm/ee_pose`, plus `ee/joint_state` |
| **Dual-arm / Dexterous** | `left_arm`, `right_arm`, `left_ee`, `right_ee` | `{side}_arm/*`, `{side}_ee/joint_state`, `fingertip_pose`, `contact` | Joint or pose target per arm, plus gripper `[0, 1]` or hand angles (`rad`) |
| **Mobile manipulator** | `base`, `torso`, `head`, arms & EEs | `base/pose` (`odom`), `base/twist`, `torso/lift`, `torso/pitch`, `head/*` | `base/twist` or `base/pose`, plus arm / `torso` / `head` targets |
| **Humanoid** | `base`, `torso`, `head`, `{left,right}_{arm,ee,leg,foot}` | Full-body `joint_state`, pelvis `base/pose`, `foot/ee_pose`, `foot/contact` | Full-body `joint_state` targets and/or `foot/ee_pose` |

> **Key conventions**: `pose` = `[x, y, z, qw, qx, qy, qz]` (m + unit quaternion), `twist` = `[vx, vy, vz, wx, wy, wz]`, `wrench` = `[fx, fy, fz, tx, ty, tz]`, images are RGB `uint8 (H, W, 3)` (or JPEG `bytes` before decoding), grippers use `[0, 1]` (0 closed, 1 open), and camera `extrinsics` is `T_base_cam` in OpenCV axes (`x` right, `y` down, `z` forward).

<details>
<summary><strong>Complete Robot Data Format v2.0 Tree (every possible part, field, sensor &amp; metadata key)</strong></summary>

Online frames omit the time axis (`T`, `A`, `V`); recorded episodes include it. Marks: `[req]` required, `[cfg]` configuration-dependent, `[opt]` optional, `[low]` low priority.

```text
/
├── data_format_version                   str                 [req] "v2.0"
├── instruction                           str                 [opt] task / episode instruction
│
├── metadata/                                                 [req] static episode config (TaskSpec.metadata)
│   ├── frequency_hz                      float64             [opt] control rate (Hz)
│   ├── physics_dt_s                      float64             [cfg] physics step (s)
│   ├── decimation                        int32               [cfg] physics steps per control step
│   ├── robot_spec                        JSON                [req] name, embodiment, is_mobile, base_link, parts
│   ├── state_spec                        JSON                [req] shape, dtype, unit, frame, source, names, bounds
│   ├── action_spec                       JSON                [cfg] same + mode ("absolute" | "delta" | "velocity")
│   └── camera_spec/{cam_name}/                               [opt] sensor_type ("camera" | "visuotactile"), shape [H,W,C],
│                                                                   mount_link, reference_link, reference_color, distortion_*
├── time/
│   ├── timestamp_ns                      int64[T]            [req] state timestamp (ns)
│   ├── action_timestamp_ns               int64[A]            [cfg] applied action timestamp (ns)
│   ├── sim_step                          int64[T]            [cfg] physics steps since reset
│   └── sim_time_s                        float64[T]          [low] simulation time (s)
│
├── vision/{cam_name}/                                        [opt] cam_head, cam_chest, cam_top, cam_third_view,
│   │                                                               cam_{side}wrist, cam_{side}tactile_{pad_0,pad_1,thumb,...,palm}
│   ├── timestamp_ns                      int64[V]            [opt] capture timestamp (ns)
│   ├── color                             uint8[V,H,W,3]      [cfg] RGB image (or JPEG bytes in online RPC/local)
│   ├── depth                             float32[V,H,W]      [opt] depth in meters (SensorConfig(depth=True))
│   ├── approximate_depth                 uint16[V,H,W]       [low] quantized depth in mm
│   ├── intrinsics                        float64[V,3,3]      [opt] 3x3 pinhole matrix (SensorConfig(calibration=True))
│   ├── extrinsics                        float64[V,4,4]      [opt] T_base_cam in OpenCV axes (withheld on mobile exam links)
│   ├── displacement_px                   float32[V,H,W,2]    [low] visuotactile pixel displacement (px)
│   └── indentation                       float32[V,H,W]      [low] visuotactile indentation (m)
│
├── state/                                                    [req] robot readings
│   ├── {left_,right_,""}arm/             joint_state [J], joint_vel [J], joint_effort [J], ee_pose [7], tcp_pose [7], ee_wrench [6]
│   ├── {left_,right_,""}ee/              joint_state [J], joint_vel [J], joint_pos [M,3], fingertip_pose [F,7], contact [R], normal_force [R]
│   ├── base/                             pose [7] (odom), twist [6]
│   ├── torso/                            joint_state [J], pose [7], lift [1], pitch [1]
│   ├── head/                             joint_state [J], pose [7]
│   ├── {left_,right_}leg/                joint_state [J]
│   └── {left_,right_}foot/               ee_pose [7], contact [1]
│
├── action/                                                   [cfg] control targets (mutually exclusive fields per part)
│   ├── {left_,right_,""}arm/             joint_state [U] | ee_pose [7] | tcp_pose [7]
│   ├── {left_,right_,""}ee/              joint_state [U]     (gripper: [0, 1]; dexterous hand: rad)
│   ├── base/                             pose [7] | twist [K] (K = 2, 3, or 6)
│   ├── torso/                            joint_state [U] | pose [7] | lift [1] | pitch [1]
│   ├── head/                             joint_state [U] | pose [7]
│   ├── {left_,right_}leg/                joint_state [U]
│   └── {left_,right_}foot/               ee_pose [7]
│
├── privileged_info/                                          [opt] simulator ground truth (NEVER sent to exam links)
│   ├── vision/{cam_name}/gt_depth        float32[V,H,W]      [opt] ground-truth depth
│   ├── object_ids                        str[N]              [cfg] object names in order
│   └── object_poses                      float64[T,N,7]      [opt] ground-truth object poses in `env`
│
└── extensions/                                               [low] provider-specific data (NEVER sent to exam links)
```

</details>

<details>
<summary><strong>Concrete Observation &amp; Action Payload Examples</strong></summary>

```python
# One slot Observation (online — no time axis)
obs = {
    "data_format_version": "v2.0",
    "instruction": "Align the two blocks on the mat.",
    "time": {"timestamp_ns": 1734900000000000000, "sim_step": 40, "sim_time_s": 0.16},
    "state": {
        "left_arm":  {"joint_state": np.zeros(6), "ee_pose": np.array([0.3, 0.2, 0.4, 1, 0, 0, 0])},
        "left_ee":   {"joint_state": np.array([1.0])},
        "right_arm": {"joint_state": np.zeros(6), "ee_pose": np.array([0.3, -0.2, 0.4, 1, 0, 0, 0])},
        "right_ee":  {"joint_state": np.array([1.0])},
    },
    "vision": {
        "cam_head": {"timestamp_ns": 1734900000000000000, "color": np.zeros((480, 640, 3), dtype=np.uint8)},
    },
}

# One slot Action (choose ONE mutually exclusive field per part, e.g. joint_state OR ee_pose)
action_joint = {
    "left_arm":  {"joint_state": [0.0, 0.1, -0.2, 0.0, 0.3, 0.0]},
    "left_ee":   {"joint_state": [0.8]},
    "right_arm": {"joint_state": [0.0, 0.1, -0.2, 0.0, 0.3, 0.0]},
    "right_ee":  {"joint_state": [0.8]},
}
# Send as a list of slots: env.take_action([action_joint])
```

</details>

<details>
<summary><strong>Coordinate Frames &amp; Built-in Data Helpers</strong></summary>

**Frames**: `env` (fixed scene origin) · `odom` (fixed horizontal origin at first base pose) · `base` (`robot_spec.base_link`, moves with robot) · `heading` (base origin, yaw-only) · `ee` (end flange) · `tcp` (tool center point) · `camera` (OpenCV optical center).

**Helpers** (`from robosandbox_api import ...`):
- **Spec builders**: `field_spec()`, `joint_spec()`, `pose_spec()`, `gripper_spec()`, `parse_urdf()`, `robot_description()`
- **Action & inspection**: `check_action()`, `hold_action()`, `flatten_action()`, `unflatten_action()`, `action_dim()`, `iter_fields()`, `get_field()`
- **Images & cloning**: `decode_obs_images()`, `encode_rgb_jpeg()`, `decode_rgb_jpeg()`, `clone_data()`

</details>

For every field attribute, `TaskSpec` / `RobotDescription` schema, URDF structure, and candidate visibility rule, see [**`docs/base-env-api.md#robot-data-format-v20`**](docs/base-env-api.md#robot-data-format-v20).

---

## 🔌 API & Protocol Overview

Every environment implements [`SandboxEnv`](src/robosandbox_api/base_env/protocol.py) (and async peers implement `AsyncSandboxEnv`). A **session** reserves `N` **slots**; each attempt is an **episode** grouped into a **batch**.

```text
health() / capabilities()
  └─► create_session()                              # reserves N slots -> session_id, task_specs
        ├─ get_meta_info() / get_robot_description() / get_doc()
        ├─► reset()                                 # starts episode -> episode_id, max_steps_per_env, seeds
        │     ├─ get_obs()                          # read observations (does not advance simulation)
        │     ├─ take_action() / take_action_chunk() # advance robots (optional cancel_chunk())
        │     ├─ score()                            # inspect progress without ending the batch
        │     └─ finish()  |  abort()               # finalize & report scores, or discard attempt
        │     (call reset() again to reuse the session)
        └─► close_session() -> close()              # release slots and shut down transport
```

| Consumer Call | Provider Hook (`BaseEnv`) | Returns |
| --- | --- | --- |
| [`health()`](docs/base-env-api.md#health) / [`capabilities()`](docs/base-env-api.md#capabilities) | `_on_health` / **`capabilities`** *(req)* | Readiness status; available tasks, `max_slots`, and feature flags |
| [`create_session()`](docs/base-env-api.md#create_session) | **`_on_create_session`** *(req)* | `session_id`, `num_envs`, per-slot [`TaskSpec`](docs/base-env-api.md#taskspec), `sensors`, limits |
| [`get_meta_info()`](docs/base-env-api.md#get_meta_info) / [`get_robot_description()`](docs/base-env-api.md#get_robot_description) / [`get_doc()`](docs/base-env-api.md#get_doc) | Built-in *(overridable)* | Static `EpisodeMetadata`, robot layout/URDF, Markdown docs |
| [`reset()`](docs/base-env-api.md#reset) | **`_on_reset`** *(req)* | `episode_id`, `is_partial`, `max_steps_per_env`, `seeds` |
| [`get_obs()`](docs/base-env-api.md#get_obs) | Built-in or `_on_get_obs` | `observations`, `step_counts`, `dones` (in requested `env_ids` order) |
| [`take_action()`](docs/base-env-api.md#take_action) / [`take_action_chunk()`](docs/base-env-api.md#take_action_chunk) | **`_on_take_action`** *(req)* / `_on_take_action_chunk` | Full-session `step_counts`, `dones`, `executed`/`executed_steps`, optional `info` |
| [`cancel_chunk()`](docs/base-env-api.md#cancel_chunk) | Built-in (`is_cancel_requested()`) | `ok` (cooperative stop at next step boundary) |
| [`score()`](docs/base-env-api.md#score) / [`finish()`](docs/base-env-api.md#finish) / [`abort()`](docs/base-env-api.md#abort) | **`_on_score`** *(req)* / **`_on_finish`** *(req)* / `_on_abort` | `scores`, `goal_success`, `reward_breakdown`, `summary` (at finish) |
| [`close_session()`](docs/base-env-api.md#close_session) / [`close()`](docs/base-env-api.md#close) | `_on_close_session` / `_on_close` | Releases reservation and transport/container resources |

<details>
<summary><strong>Slot Ordering &amp; Error Recovery At a Glance</strong></summary>

- **Slot ordering rule**: `get_obs(env_ids=[2, 0])` and `reset(env_ids=[2, 0])` return lists in **requested order** (`[slot 2, slot 0]`). `take_action([a, b], env_ids=[2, 0])` accepts actions in **requested order**, but ALWAYS returns `step_counts`, `dones`, and `executed` in **full session order** (`0..N-1`).
- **Errors & recovery**: failures raise `SandboxError` with `code` (`ErrorCode`), `source`, `write_state` (`"unchanged"` | `"pending"` | `"lost"`), `fault_owner` (`"infra"` | `"sim"` | `"policy"`), `retryable`, and `has_valid_reward`. Local non-fatal issues (e.g. `TargetNotApplied` on IK failure) return in `result["info"]` while keeping the episode alive. On a `pending` RPC action, call `env.recover_action(exc.details["request_id"])` to fetch the original result without re-dispatching.

See the complete contract in [**`docs/base-env-api.md`**](docs/base-env-api.md) and deep recovery design in [**`docs/error-handling.md`**](docs/error-handling.md).

</details>

---

## 🧭 Documentation Map & Guided Tracks

Browse the full index in [**`docs/README.md`**](docs/README.md), or follow the track for your role:

| If You Want To… | Follow This Path |
| --- | --- |
| **Run WonderSim (RPC, OVRTX Docker, or K8s RL rollouts)** | [**WonderSim Guide**](docs/wondersim.md) → [Environments & Transports](docs/environments.md) → [Consumer Demos](demos/consumer/README.md) |
| **Run policies, evaluate models, or build RL loops** | [Consumer Guide](docs/consumer-guide.md) → [Error Handling](docs/error-handling.md) → [Consumer Demos](demos/consumer/README.md) |
| **Run private / isolated benchmark evaluations** | [Session Access & Isolation](docs/session-access.md) → [Evaluation Demos](demos/consumer/README.md#evaluate-a-candidate) |
| **Integrate your own simulator or real robot** | [Provider Guide](docs/provider-guide.md) → [Complete API & Data Reference](docs/base-env-api.md) → [Provider Demos](demos/provider/README.md) |
| **Look up every API signature, data field, and error code** | [**Complete API & Data Format v2.0 Reference (`docs/base-env-api.md`)**](docs/base-env-api.md) · [Error Handling Design](docs/error-handling.md) |

---

## 📦 Repository Layout, Installation & Tests

<details>
<summary><strong>Click to expand directory structure, pip extras, and pytest commands</strong></summary>

### Directory Structure

| Directory | Contents |
| --- | --- |
| [`src/robosandbox_api/base_env/`](src/robosandbox_api/base_env/) | `SandboxEnv` / `AsyncSandboxEnv`, `BaseEnv`, RPC `3.0` client/server, `AsyncPodPool`, Docker launcher, errors |
| [`src/robosandbox_api/access/`](src/robosandbox_api/access/) | `exam_view`, `link_session`, `SessionAuth` grants (`issue_token` / `revoke_token`), public-field filtering |
| [`src/robosandbox_api/data_format/`](src/robosandbox_api/data_format/) | Robot Data Format `v2.0` types, vocabulary, spec builders, action checks, `hold_action`, URDF parser |
| [`adapters/`](adapters/README.md) | WonderSim RPC client (`WonderSimRpcEnv` / `AsyncWonderSimRpcEnv`), plus optional adapters for RoboDojo and RoboTwin |
| [`demos/`](demos/README.md) | Runnable [Consumer](demos/consumer/README.md), [Provider](demos/provider/README.md), and [Robot Harness](demos/common/README.md) examples |
| [`docs/`](docs/README.md) | User guides, architecture, deployment docs, and the single-file complete API/data specification |

### Installation Options

| Use Case | Install Command |
| --- | --- |
| WonderSim / RPC client, Docker launcher, JPEG decoding, robot harness | `python -m pip install -e '.[rpc]'` |
| Local `BaseEnv` / Source environments only (NumPy only) | `python -m pip install -e .` |
| Optional simulator adapters + RPC serving | `python -m pip install -e '.[adapters,rpc]'` |
| Full development & test suite | `python -m pip install -e '.[dev]'` |

### Running Tests

```bash
# Core SDK tests (CPU, no simulator submodules required)
python -m pytest -q --ignore=tests/base_env/test_adapters.py --ignore=tests/base_env/test_robodojo_runtime.py

# Full test suite (requires RoboDojo and RoboTwin submodules)
git submodule update --init --depth 1 third_party/RoboDojo third_party/RoboTwin
python -m pytest -q
```

</details>

---

## 📬 Contact

- **Research & Technical Inquiries**: [research@wondayai.com](mailto:research@wondayai.com)
- **Data & Partnerships**: [partnerships@wondayai.com](mailto:partnerships@wondayai.com)
- **Website**: [https://wondayai.com/](https://wondayai.com/)
