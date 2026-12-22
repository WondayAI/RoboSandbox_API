<h1 align="center">RoboSandbox_API</h1>

<p align="center">
  <strong>One standard protocol for robot environments</strong><br>
  Reset, observe, act, and score across local Python, WebSocket RPC, and Docker with Robot Data Format v2.0.
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#documentation-map">Docs</a> ·
  <a href="#protocol-at-a-glance">Protocol</a> ·
  <a href="docs/base-env-api.md">API Reference</a> ·
  <a href="docs/wondersim.md">WonderSim</a> ·
  <a href="demos/README.md">Demos</a>
</p>

| 🤖 **Consumer** (Policy / Eval / RL) | 🛠️ **Provider** (Simulator / Benchmark) |
| :---: | :---: |
| Run the same episode loop across local classes, RPC services, Docker sandboxes, and isolated candidate links.<br>[**Consumer Guide →**](docs/consumer-guide.md) | Implement the required `BaseEnv` methods once. Reuse for inference, evaluation, and distributed RL.<br>[**Provider Guide →**](docs/provider-guide.md) |

![Environment provider and consumer communicating through the RoboSandbox_API protocol.](docs/images/robosandbox_api.svg)

---

## Quick start

### 1. Run a first episode on CPU (Python 3.10+)

Move a slider from **0 cm to 3 cm** with the [slider provider](demos/provider/reach_target.py) and [consumer](demos/consumer/first_episode.py):

```bash
python -m pip install -e .
python demos/consumer/first_episode.py          # reaches 3 cm -> Score 1.0
python demos/consumer/first_episode.py --hold   # stays at 0 cm -> Score 0.0
```

Try the multi-slot batch evaluation demo on the same CPU (slot 1 finishes early while remaining slots stay aligned):

```bash
python demos/consumer/evaluation/demo_policy.py --stagger
```

### 2. Replay WonderSim over RPC or Docker

Install RPC/Docker extras once, then replay the [bundled WonderSim episode](docs/wondersim.md#run-the-bundled-episode):

```bash
python -m pip install -e '.[rpc]'
export SANDBOX_URL='ws://127.0.0.1:19100'
export TOKEN_FILE='/path/to/control-token'
python demos/consumer/wondersim.py --run
```

<details>
<summary><strong>Or launch WonderSim locally with Docker on a GPU host</strong></summary>

```bash
python demos/consumer/wondersim.py --image "$SANDBOX_IMAGE" --renderer ovrtx \
  --wspkg-dir /data/wondersim --robots-dir /data/wondersim/shared_assets/Robots \
  --cache-dir /data/wondersim-cache --run
```

Replace `--run` with `--dry-run` to preview mounts and the Docker command. Full setup: [WonderSim Guide](docs/wondersim.md#start-a-local-container).

</details>

---

## Documentation map

Browse the full index in [**`docs/README.md`**](docs/README.md), or jump directly by task:

| Track | Document | What it covers |
| --- | --- | --- |
| **Guides** | [Consumer Guide](docs/consumer-guide.md) | Write a policy, inspect robot specs, run batched slots, join exams |
| | [Provider Guide](docs/provider-guide.md) | Subclass `BaseEnv`, implement required & optional hooks, serve RPC |
| | [Environments & Transports](docs/environments.md) | `open_source`, `connect_rpc`, `open_docker`, limits, sensors |
| **Evaluation** | [Session Access & Isolation](docs/session-access.md) | `exam_view`, `SessionAuth` (`link_session`), public-field filtering |
| **Deployment** | [WonderSim Guide](docs/wondersim.md) | `WonderSimRpcEnv`, Docker/OVRTX, Kubernetes `AsyncPodPool` |
| | [Simulator Adapters](adapters/README.md) | RoboDojo & RoboTwin setup and RPC serving |
| **Reference** | [BaseEnv API & Data Format v2.0](docs/base-env-api.md) | Full signatures, slot order, error semantics, vocabulary |
| **Examples** | [Demos Hub](demos/README.md) | Walkthroughs for [Consumers](demos/consumer/README.md), [Providers](demos/provider/README.md), and [Harness](demos/common/README.md) |

---

## Protocol at a glance

Every environment implements [`SandboxEnv`](src/robosandbox_api/base_env/protocol.py). A **session** reserves one or more **slots**; each attempt in a slot is an **episode**.

```text
capabilities() -> create_session() -> [reset() -> get_obs() / take_action() -> finish() | abort()]* -> close_session()
```

| Consumer call | Provider hook | Returns |
| --- | --- | --- |
| [`capabilities()`](docs/base-env-api.md#capabilities) | `capabilities` | Tasks, slot limit, and advertised features |
| [`create_session()`](docs/base-env-api.md#create_session) | `_on_create_session` | `session_id` and per-slot [`TaskSpec`](docs/base-env-api.md#taskspec) |
| [`get_meta_info()`](docs/base-env-api.md#get_meta_info) / [`get_robot_description()`](docs/base-env-api.md#get_robot_description) / [`get_doc()`](docs/base-env-api.md#get_doc) | Built in (overridable) | Static metadata, robot layout/URDF, and Markdown reference |
| [`reset()`](docs/base-env-api.md#reset) | `_on_reset` | `episode_id`, partial flag, step limits, and seeds |
| [`get_obs()`](docs/base-env-api.md#get_obs) | Built in or `_on_get_obs` | Observations, `step_counts`, and `dones` |
| [`take_action()`](docs/base-env-api.md#take_action) | `_on_take_action` | Full-session `step_counts`, `dones`, and `executed` |
| [`finish()`](docs/base-env-api.md#finish) / [`score()`](docs/base-env-api.md#score) | `_on_finish` / `_on_score` | Scores and `goal_success`, plus a summary at finish |

### Choose a connection

| Entry point | Use when you have… | Next step |
| --- | --- | --- |
| `open_source(EnvClass)` | A local `BaseEnv` Python class | [First episode](demos/consumer/first_episode.py) |
| `connect_rpc(url, auth_token=...)` | A running RPC service (protocol `3.0`) | [Local RPC walkthrough](demos/README.md#local-rpc-walkthrough) |
| `open_docker(config)` | A compatible simulator container image | [Docker inspection](demos/consumer/basic/inspect_docker.py) |
| `link_session(auth=auth)` | A candidate credential from an examiner | [Session Access](docs/session-access.md#run-the-candidate-in-a-separate-process) |

---

<details>
<summary><strong>Repository layout, installation options, and tests</strong></summary>

| Directory | Contents |
| --- | --- |
| [`src/robosandbox_api/base_env/`](src/robosandbox_api/base_env/) | `SandboxEnv` protocol, `BaseEnv`, RPC client/server, `AsyncPodPool`, Docker |
| [`src/robosandbox_api/access/`](src/robosandbox_api/access/) | `exam_view`, `link_session`, `SessionAuth` grants, public-field filtering |
| [`src/robosandbox_api/data_format/`](src/robosandbox_api/data_format/) | Robot Data Format v2.0 specs, action checks, `hold_action`, URDF parser |
| [`adapters/`](adapters/) | RoboDojo, RoboTwin, and WonderSim client adapters |
| [`demos/`](demos/README.md) | Runnable Consumer, Provider, and model-harness examples |
| [`docs/`](docs/README.md) | Guides, deployment docs, and API reference |

| Use case | Install command |
| --- | --- |
| Local source environments | `python -m pip install -e .` |
| RPC, Docker, JPEG decoding, robot harness | `python -m pip install -e '.[rpc]'` |
| Simulator adapters and RPC servers | `python -m pip install -e '.[adapters,rpc]'` |
| Development & test suite | `python -m pip install -e '.[dev]'` |

```bash
# Run core SDK tests
python -m pytest -q --ignore=tests/base_env/test_adapters.py --ignore=tests/base_env/test_robodojo_runtime.py

# Run all tests (requires simulator submodules)
git submodule update --init --depth 1 third_party/RoboDojo third_party/RoboTwin
python -m pytest -q
```

</details>
