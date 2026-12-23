[RoboSandbox_API](../README.md) › **Docs**

# Documentation Hub

**RoboSandbox_API** (by [WondayAI](https://wondayai.com/)) is the unified client and protocol SDK (`SandboxEnv` `v3.0` + **Robot Data Format `v2.0`**) built on top of **[WonderSim](wondersim.md)** — the underlying robot simulation engine — and extensible to any custom simulator or real-robot backend. Pick the track that matches your goal.

> **Want every API signature, data format field, and error code in one file?** Open the [**Complete API & Data Format v2.0 Reference**](base-env-api.md).

---

## Start by role

| Role | Your Goal | Start Here |
| --- | --- | --- |
| 🚀 **WonderSim / RL Operator** | Connect to WonderSim over RPC, launch local OVRTX Docker, or scale on Kubernetes `AsyncPodPool` | [**WonderSim Guide**](wondersim.md) · [Environments & Transports](environments.md) |
| 🤖 **Consumer** | Run policies, inspect robot specs, step batched slots, join exams | [Consumer Guide](consumer-guide.md) |
| 🔒 **Evaluator** | Keep seeds, scores, and `privileged_info` hidden from candidates | [Session Access & Isolation](session-access.md) |
| 🛠️ **Provider** | Wrap your own simulator or robot behind `BaseEnv` and serve RPC | [Provider Guide](provider-guide.md) |

---

## Complete documentation index

| Track | Document | What It Covers |
| --- | --- | --- |
| **Core Guides** | [Consumer Guide](consumer-guide.md) | First CPU episode, writing a policy, switching transports, inspecting specs, multi-slot batching, joining evaluations |
| | [Provider Guide](provider-guide.md) | Minimal `BaseEnv` subclass, 6 required hooks, session lifecycle, optional hooks, RPC serving |
| | [Environments & Transports](environments.md) | `open_source`, `connect_rpc`, `open_docker`, `AsyncPodPool`, sensors, limits, runtime introspection |
| **Isolation & Reliability** | [Session Access & Isolation](session-access.md) | Same-process `exam_view` vs separate-process `link_session` (`SessionAuth`), public-field filtering, revocation |
| | [Error Handling & Action Feedback](error-handling.md) | `SandboxError`, `write_state`, partial action diagnostics (`info`), RPC `recover_action`, and native adapter boundaries |
| **WonderSim & Deployment** | [**WonderSim Guide**](wondersim.md) | Bundled episode replay, `WonderSimRpcEnv`, local Docker/OVRTX setup, Kubernetes `AsyncPodPool` |
| | [Optional Simulator Adapters](../adapters/README.md) | Optional RoboDojo & RoboTwin adapters and RPC servers |
| **Single-File Spec** | [Complete API & Data Format v2.0 Reference](base-env-api.md) | Every entry point, `SandboxEnv` / `BaseEnv` signature, `SessionLink` API, 21 `ErrorCode`s, and full Data Format `v2.0` schema |
| **Runnable Demos** | [Demos Hub](../demos/README.md) | CPU quick starts, two-terminal RPC walkthrough, [Consumer](../demos/consumer/README.md), [Provider](../demos/provider/README.md), and [Harness](../demos/common/README.md) demos |

---

## Recommended reading paths

- **WonderSim / RL operator:** [README](../README.md) → [WonderSim Guide](wondersim.md) → [Error Handling](error-handling.md) → [Consumer Demos](../demos/consumer/README.md)
- **Policy developer:** [README](../README.md) → [Consumer Guide](consumer-guide.md) → [Session Access](session-access.md) → [API & Data Reference](base-env-api.md)
- **Simulator integrator:** [README](../README.md) → [Provider Guide](provider-guide.md) → [API & Data Reference](base-env-api.md) → [Provider Demos](../demos/provider/README.md)
