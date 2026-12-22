[RoboSandbox_API](../README.md) › **Docs**

# Documentation

RoboSandbox_API unifies robot simulators behind one [`SandboxEnv`](../src/robosandbox_api/base_env/protocol.py) protocol (RPC `3.0`) and **Robot Data Format `v2.0`**. Pick the track that matches your goal.

## Start by role

| Role | Goal | Start here |
| --- | --- | --- |
| **Consumer** | Run policies, inspect specs, step batches, evaluate or train | [Consumer Guide](consumer-guide.md) |
| **Provider** | Wrap a simulator or benchmark behind `BaseEnv` | [Provider Guide](provider-guide.md) |
| **Operator** | Connect over RPC, launch Docker containers, or scale on Kubernetes | [Environments & Transports](environments.md) · [WonderSim Guide](wondersim.md) |
| **Evaluator** | Keep reset seeds, scores, and privileged state private from candidates | [Session Access & Isolation](session-access.md) |

## Documentation map

### 1. Core guides
- [Consumer Guide](consumer-guide.md) — First episode, writing a policy, switching transports, inspecting specs, multi-slot batching, joining evaluations.
- [Provider Guide](provider-guide.md) — Minimal `BaseEnv` subclass, required methods, session lifecycle, optional capabilities, testing checklist.
- [Environments & Transports](environments.md) — Source, RPC, and Docker entry points, message size limits, sensors, and runtime inspection (`get_meta_info`, `get_robot_description`, `get_doc`).

### 2. Evaluation & isolation
- [Session Access & Isolation](session-access.md) — Same-process `exam_view` vs. separate-process `SessionAuth` (`link_session`), public-field filtering, and credential revocation.

### 3. Deployments & simulators
- [WonderSim Guide](wondersim.md) — Bundled episode replay, `WonderSimRpcEnv`, Docker/OVRTX setup, and multi-Pod RL rollouts via `AsyncPodPool`.
- [Simulator Adapters](../adapters/README.md) — RoboDojo and RoboTwin setup, native evaluation notes, and serving adapters over RPC.

### 4. API & data specification
- [Error handling and action feedback](error-handling.md) — Request rejection, partial progress, RPC recovery and link visibility (Chinese).
- [BaseEnv API Reference](base-env-api.md) — Complete method signatures, call order, slot indexing rules, error semantics, and [Robot Data Format v2.0](base-env-api.md#robot-data-format-v20).

### 5. Runnable examples
- [Demos Hub](../demos/README.md) — CPU quick starts, two-terminal RPC walkthrough, and links to [Consumer](../demos/consumer/README.md), [Provider](../demos/provider/README.md), and [Harness](../demos/common/README.md) examples.

---

**Recommended reading order:**
- **Policy developer**: [README](../README.md) → [Consumer Guide](consumer-guide.md) → [Session Access](session-access.md) → [BaseEnv API](base-env-api.md)
- **Simulator developer**: [README](../README.md) → [Provider Guide](provider-guide.md) → [BaseEnv API](base-env-api.md) → [Demos](../demos/provider/README.md)
- **WonderSim / RL user**: [README](../README.md) → [WonderSim Guide](wondersim.md) → [Consumer Demos](../demos/consumer/README.md)
