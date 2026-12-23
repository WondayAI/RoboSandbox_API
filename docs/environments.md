[RoboSandbox_API](../README.md) › [Docs](README.md) › **Environments & Transports**

# Environments & Transports

Switch seamlessly between **Source** (in-process), **WebSocket RPC (`3.0`)**, **Docker**, and **Kubernetes `AsyncPodPool`** without changing your policy loop.

For a policy walkthrough, start with the [Consumer Guide](consumer-guide.md). For full config fields and method contracts, see the [Complete API & Data Format Reference](base-env-api.md).

---

## 1. Choose a transport

Install `python -m pip install -e .` for Source environments, or `python -m pip install -e '.[rpc]'` for RPC, Docker, and `AsyncPodPool`.

| Transport | Sync Entry Point | Async Entry Point | Context Exit Cleanup |
| --- | --- | --- | --- |
| **Source** (in-process) | `open_source(EnvClass)` | — | Closes session and environment |
| **RPC** (remote server) | `connect_rpc(url, auth_token=...)` | `connect_rpc_async(url, auth_token=...)` | Disconnects client (call `close_session()` explicitly) |
| **Docker** (local container) | `open_docker(config)` | `open_docker_async(config)` | Disconnects client, stops and removes container |
| **Multi-Pod Pool** (K8s) | — | `AsyncPodPool(urls, auth_token=...)` | Releases Pod leases and closes sessions |

All four share the identical episode loop:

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

Replace `open_source(...)` with `connect_rpc(...)` or `open_docker(...)` without changing anything inside the `with` block. Pass `env_cls` / `async_env_cls` for benchmark-specific clients (e.g. `WonderSimRpcEnv` / `AsyncWonderSimRpcEnv`).

---

## 2. Inspect specs at runtime

Call `env.capabilities()` (or `env.get_doc()`) before reserving slots. After `create_session()`, inspect structured specs or robot kinematics:

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import open_source

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks="align_blocks")
    try:
        meta = env.get_meta_info()[0]
        print(meta["action_spec"]["left_arm"]["ee_pose"])     # shape [7], unit m, frame base
        print(meta["state_spec"]["left_arm"]["joint_state"])  # shape [6], unit rad, measured

        robot = env.get_robot_description()[0]
        print(robot["control_mapping"][0]["path"])            # left_arm/ee_pose
        print(robot["parts"]["left_arm"]["joint_dim"])        # 6
    finally:
        env.close_session()
```

- `get_meta_info(env_ids=None)` and `get_robot_description(env_ids=None)` return lists in requested slot order on both control connections and [session links](session-access.md).
- `state_spec`, `action_spec`, and `camera_spec` follow [Robot Data Format v2.0](base-env-api.md#robot-data-format-v20).

---

## 3. Runtime & transport controls

| Control | Behavior & Defaults |
| --- | --- |
| **Episode termination** | `terminate_on_success=False` (default) records success and runs to `max_steps` (required for candidate links). Set `True` to stop early on success. |
| **Sensors & JPEG** | Request `sensors=SensorConfig(depth=True, calibration=True)` and `image_encoding="jpeg"` (check `capabilities()` first). RPC decodes JPEG frames to RGB `uint8` by default (`decode_images=True`). |
| **Message size limits** | Clients accept responses up to **1 GiB** (`max_message_bytes`); servers cap requests at **64 MiB**. Oversized frames raise `CAPACITY_EXCEEDED` without retrying. |
| **Concurrent reads & cancel** | Call `get_obs()` during a long action/chunk for the latest committed snapshot; call `cancel_chunk(env_ids=None)` to stop a chunk at the next step boundary. |
| **Action recovery** | On a `pending` RPC timeout/disconnect, the client auto-queries once; call `env.recover_action(exc.details["request_id"])` if still pending. See [Error Handling](error-handling.md). |
| **Batch lifecycle** | `score()` inspects without ending; `finish()` finalizes & scores; `abort()` discards. Call `reset()` to start another episode in the same session. |

<details>
<summary><strong>Docker hardened defaults &amp; environment variable contract</strong></summary>

`open_docker(DockerConfig(...))` / `start_docker(...)` launches containers with read-only rootfs, dropped Linux capabilities, `no-new-privileges`, `127.0.0.1` loopback binding, auto-generated auth token, and waits for HTTP `/healthz` and `/readyz` before connecting. Canonical injected keys (`STANDARD_CONTAINER_ENV_KEYS`): `ROBOSANDBOX_HOST`, `ROBOSANDBOX_PORT`, `ROBOSANDBOX_REQUIRE_AUTH`, `ROBOSANDBOX_AUTH_TOKEN`, `ROBOSANDBOX_AUTH_TOKEN_FILE`, `ROBOSANDBOX_OUTPUT_DIR`.

</details>

---

## Next steps

- [Consumer Guide](consumer-guide.md) — Write policies and drive multi-slot batches
- [Session Access & Isolation](session-access.md) — Delegate episodes to isolated candidates
- [WonderSim Guide](wondersim.md) — Run WonderSim over RPC, Docker/OVRTX, or Kubernetes
- [Complete API & Data Format Reference](base-env-api.md) — All config fields, signatures, and error codes
