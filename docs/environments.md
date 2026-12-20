# Using RoboSandbox_API environments

For a first policy, follow the [Consumer guide](consumer-guide.md). For exact argument and return types, see the [BaseEnv API reference](base-env-api.md).

Run `python -m pip install -e .` from the repository root to try the Source examples on this page. For RPC or Docker, install `python -m pip install -e '.[rpc]'`. Docker also requires a working Docker CLI and an image that serves the RoboSandbox_API RPC protocol.

## Hold the joints of a mock robot

For a smaller example, try the [slider task](../demos/README.md) first. The example below uses the [two-arm mock robot](../demos/provider/mock_robot.py).

```python
from robosandbox_api import hold_action, open_source
from demos.provider.mock_robot import DemoSourceRobotEnv

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks="align_blocks", action_type="joint", num_envs=1, max_steps=4)
    try:
        env.reset(seeds=[42])
        obs = env.get_obs()["observations"][0]
        while True:
            action = hold_action(obs, env.action_spec)
            result = env.take_action([action])
            if all(result["dones"]):
                break
            obs = env.get_obs()["observations"][0]
        print(env.finish()["scores"])
    finally:
        env.close_session()
```

The policy holds the robot still by sending its current joint positions back as targets. The demo environment scores each step and prints `[1.0]` after four steps. For other robots, build each action from the task's `action_spec`.

Run the [joint control demo](../demos/consumer/basic/hold_joints.py) to try this loop. Call `reset()` after each completed episode to reuse the session. Call `close_session()` when you finish all episodes.

The loop stays the same when you switch providers. Use `with connect_rpc(url, auth_token=token) as env` to connect to a service or `with open_docker(config) as env` to launch a local container. Asynchronous clients can use `connect_rpc_async` and `open_docker_async`.

RPC and Docker clients accept responses of up to **1 GiB** by default. This limit covers all cameras and slots in a single response. Both synchronous and asynchronous clients accept a positive `max_message_bytes` value in bytes. For example, `open_docker(config, max_message_bytes=2 * 1024**3)` sets a 2 GiB limit. If the response is too large, the client raises `SandboxError` with `ErrorCode.CAPACITY_EXCEEDED` and skips automatic retries. The server has a separate request limit of 64 MiB by default.

## Send actions and read results

- `create_session(..., terminate_on_success=False)` records success and continues to the step limit by default. Set it to `True` to stop on success.
- Select a `reward_mode` supported by the adapter. A control connection can read all available data.
- Pass `sensors=SensorConfig(depth=True, calibration=True)` to collect depth and camera calibration data. Check `capabilities()` for sensor support first.
- Call `get_obs()` during a long action to read the latest snapshot. Use `cancel_chunk(env_ids=None)` to request a stop at the next step boundary, optionally for selected slots.
- `score()` reads the current score and lets you keep acting. `finish()` closes out the episode and `abort()` discards it. Call `reset()` before sending more actions.

## Inspect actions and observations

Before creating a session, call `env.describe_task(task_name, action_type="ee")` to inspect an end-effector task, or `env.get_doc(task_name, action_type="ee")` for the same information as text. After creation, read `env.task_specs[slot_idx]` for the task assigned to each slot. A candidate can read `view.task_specs`, which describes only the fields visible in each slot.

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import open_source

with open_source(DemoSourceRobotEnv) as env:
    spec = env.describe_task("align_blocks", action_type="ee")
    metadata = spec["metadata"]
    print(metadata["action_spec"]["left_arm"]["ee_pose"])  # shape [7], unit m, frame base
    print(metadata["state_spec"]["left_arm"]["joint_state"])  # shape [6], unit rad, measured
    print(env.get_robot_description()["control_mapping"][0])  # joint order for left_arm
```

`state_spec` describes `obs["state"][part][field]` and `camera_spec` describes `obs["vision"][camera]`. Each field states its `shape`, `dtype`, `unit`, `frame`, `source`, component `names` and `bounds`. Action fields also state `mode`. See [Robot Data Format v2.0](base-env-api.md#robot-data-format-v20) for all parts, fields and frames.

Both simulator adapters report end-effector poses as `[x, y, z, qw, qx, qy, qz]` in the `base` frame. RoboDojo measures them from the origin of each parallel environment and declares `base_link` as `env`. RoboTwin measures them from the root link of a robot built as one body, and from the world origin for two separately mounted arms.

## Implement an environment

Subclass `BaseEnv`, report the supported devices and tasks, and collect sensor data according to `params["sensors"]`. For fixed-length episodes with `terminate_on_success=False`, record success and keep executing actions through the step limit.

Run `serve(backend, auth_token_file=path)` on the simulator's main thread to offer RPC access. See the [slider environment](../demos/provider/reach_target.py) and the [simulator adapters](../adapters/README.md) for examples.
