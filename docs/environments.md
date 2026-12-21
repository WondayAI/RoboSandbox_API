[RoboSandbox_API](../README.md) › [Docs](README.md) › **Environments & Transports**

# Environments & Transports

Quick reference for connecting to an environment across **Source**, **RPC**, and **Docker**, inspecting its specs at runtime, and configuring transport limits.

For a step-by-step policy tutorial, start with the [Consumer Guide](consumer-guide.md). For full signatures, see the [BaseEnv API Reference](base-env-api.md).

---

## 1. Choose a transport

Install `python -m pip install -e .` for Source environments, or `python -m pip install -e '.[rpc]'` for RPC and Docker.

| Transport | Sync entry point | Async entry point | Cleanup on context exit |
| --- | --- | --- | --- |
| **Source** (in-process) | `open_source(EnvClass)` | — | Closes session and environment |
| **RPC** (remote server) | `connect_rpc(url, auth_token=...)` | `connect_rpc_async(url, auth_token=...)` | Disconnects client (call `close_session()` explicitly) |
| **Docker** (local container) | `open_docker(config)` | `open_docker_async(config)` | Stops and removes container |
| **Multi-Pod pool** (K8s) | — | `AsyncPodPool(urls, auth_token=...)` | Releases leases and closes sessions |

All four expose the same episode loop:

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import hold_action, open_source

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks="align_blocks", num_envs=1, max_steps=4)
    try:
        env.reset(seeds=[42])
        while True:
            obs = env.get_obs()["observations"][0]
            result = env.take_action([hold_action(obs, env.action_spec)])
            if all(result["dones"]):
                break
        print(env.finish()["scores"])
    finally:
        env.close_session()
```

Replace `open_source(...)` with `connect_rpc(...)` or `open_docker(...)` without changing the loop. Pass `env_cls` / `async_env_cls` when a benchmark provides a specialized client subclass (for example `WonderSimRpcEnv`).

---

## 2. Inspect specs at runtime

Before reserving slots, call `env.capabilities()` (or `env.get_doc()`) to list available tasks. After `create_session()`, inspect metadata, robot descriptions, or human-readable docs:

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import open_source

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks="align_blocks")
    try:
        meta = env.get_meta_info()[0]
        print(meta["action_spec"]["left_arm"]["ee_pose"])    # shape [7], unit m, frame base
        print(meta["state_spec"]["left_arm"]["joint_state"]) # shape [6], unit rad, measured

        robot = env.get_robot_description()[0]
        print(robot["control_mapping"][0]["path"])           # left_arm/ee_pose
        print(robot["parts"]["left_arm"]["joint_dim"])       # 6
    finally:
        env.close_session()
```

- `get_meta_info(env_ids=None)` and `get_robot_description(env_ids=None)` return lists in the requested slot order (or all slots when omitted), on both control connections and [session links](session-access.md).
- `state_spec` describes `obs["state"][part][field]`, `action_spec` describes valid actions per part, and `camera_spec` describes `obs["vision"][camera]`. See [Robot Data Format v2.0](base-env-api.md#robot-data-format-v20).

---

## 3. Runtime & transport controls

- **Episode termination**: `create_session(..., terminate_on_success=False)` records success and runs to `max_steps` (required for candidate links). Set `True` to stop early on success.
- **Sensors & encoding**: Request `sensors=SensorConfig(depth=True, calibration=True)` and `image_encoding="jpeg"` (check `capabilities()` first). RPC decodes JPEG frames to RGB `uint8` arrays by default (`decode_images=True`).
- **Message size limits**: RPC and Docker clients accept responses up to **1 GiB** by default (`max_message_bytes`); servers limit requests to **64 MiB**. Oversized responses raise `SandboxError(ErrorCode.CAPACITY_EXCEEDED)` without retrying.
- **Concurrent reads & cancellation**: Call `get_obs()` during a long action to read the latest committed snapshot, and `cancel_chunk(env_ids=None)` to stop a chunk at the next step boundary.
- **Batch lifecycle**: `score()` checks progress without ending the episode; `finish()` finalizes and scores it; `abort()` discards it. Call `reset()` to start a fresh episode in the same session.

---

## Next steps

- [Consumer Guide](consumer-guide.md) — Write policies and drive multi-slot batches
- [Session Access & Isolation](session-access.md) — Delegate an episode to an untrusted candidate
- [WonderSim Guide](wondersim.md) — Run WonderSim over RPC, Docker, or Kubernetes
- [BaseEnv API Reference](base-env-api.md) — Exact method contracts and error codes
