# Connect a simulator to RoboSandbox_API

A **provider** wraps a simulator in a `BaseEnv` adapter. The adapter describes tasks, creates sessions, resets the simulator, applies actions and reports scores. The SDK handles RPC connections and session access. To build your own adapter, start with the [slider environment](../demos/provider/reach_target.py). The [example server](../demos/provider/serve.py) shows how to host a more detailed [mock robot](../demos/provider/mock_robot.py).

The adapters below use optional Git submodules in `third_party/`. Each simulator keeps its own code and dependencies. Call `capabilities()` to check what a particular instance supports.

| Adapter | Simulator | Tasks and parallelism | Features |
| --- | --- | --- | --- |
| [RoboTwin](robotwin/env.py) | SAPIEN | One task and one slot per instance | Joint (`joint`) and end-effector (`ee`) control, `take_action_chunk`, `get_obs` and JPEG images |
| [RoboDojo](robodojo/env.py) | Isaac Sim / PhysX | Multiple slots run the same task and reset together. The default limit is 10 slots. | `progress_delta`, `progress` and `sparse` rewards, `take_action_chunk`, `get_obs` and JPEG images |

## Prepare the simulator

If you only connect to a running service, skip the submodules and go to [Connect from a client](#connect-from-a-client). To run a simulator locally, install `python -m pip install -e '.[adapters,rpc]'` from the repository root in the simulator's Python environment.

Initialize only the submodule you need. Omit `--recursive` to skip the nested `XPolicyLab` repository.

```bash
# Initialize RoboTwin.
git submodule update --init --depth 1 third_party/RoboTwin

# Initialize RoboDojo.
git submodule update --init --depth 1 third_party/RoboDojo
```

The submodules include source code and configuration. Install the simulator runtime and download the 3D assets separately.

- **RoboTwin** uses `third_party/RoboTwin` from `RoboTwin-Platform/RoboTwin`. Follow the upstream instructions for `third_party/RoboTwin/scripts/_download_assets.sh`.
- **RoboDojo** uses `third_party/RoboDojo` from `RoboDojo-Benchmark/RoboDojo`. Prepare the `Assets/` directory and set `ROBODOJO_ASSETS_ROOT=/path/to/Assets`.

## Run in the simulator's Python process

### RoboTwin

Open a single task and read its initial observation. Insert your policy loop before `finish()`, as in the [environment guide](../docs/environments.md).

```python
from adapters.robotwin import RoboTwinEnv
from robosandbox_api import open_source

with open_source(RoboTwinEnv, task_config="demo_clean") as env:
    env.create_session(tasks="beat_block_hammer", action_type="joint")
    env.reset(seeds=[0])
    obs = env.get_obs()["observations"]
    # Run your policy here.
    report = env.finish()
```

### RoboDojo

Run four copies of `align_blocks`. This example sends each robot its current joint positions as its first action. Replace the hold action with your policy's output when you are ready.

```python
from adapters.robodojo import RoboDojoEnv
from robosandbox_api import hold_action

with RoboDojoEnv(assets_root="/path/to/RoboDojo/Assets", headless=True) as env:
    env.create_session(tasks="align_blocks", env_cfg_type="arx_x5", num_envs=4, terminate_on_success=True)
    env.reset(seeds=[0, 1, 2, 3])
    obs = env.get_obs()["observations"]
    actions = [hold_action(slot, env.action_spec) for slot in obs]
    res = env.take_action(actions)
    summary = env.finish()
```

Both adapters report [Robot Data Format v2.0](../docs/base-env-api.md#robot-data-format-v20). Arm parts are `arm` for one arm or `left_arm` and `right_arm` for two, each with a matching `ee` part for its gripper. In `joint` mode an action sets `{arm}/joint_state`, in `ee` mode `{arm}/ee_pose` in the `base` frame, and both set `{ee}/joint_state` to an opening between 0 (closed) and 1 (open). Gripper readings are the last commanded opening. `env.get_doc()` lists the fields and the adapter's notes. With the robot assets installed, `env.get_robot_description()` adds the parsed URDF.

## Run the simulator as an RPC service

Use RPC when the policy and simulator need different Python environments. Set `TOKEN_FILE` to the path of a nonempty control credential file. Run one of the commands below in the simulator's environment. The server runs simulation operations on the main thread and checks [candidate credentials](../docs/session-access.md) on behalf of the adapter.

```bash
# Run in the RoboTwin environment.
python adapters/robotwin/serve.py --host 127.0.0.1 --port 19100 --auth-token-file "$TOKEN_FILE"

# Alternatively, run in the RoboDojo environment.
python adapters/robodojo/serve.py \
  --assets-root /path/to/RoboDojo/Assets \
  --host 127.0.0.1 --port 19100 --auth-token-file "$TOKEN_FILE"
```

### Connect from a client

Install `python -m pip install -e '.[rpc]'` in the client's Python environment. Run the [inference demo](../demos/consumer/inference/run_inference.py) on an idle service using the same control credential. The demo selects the first task reported by the service unless you pass `--task`.

```bash
python demos/consumer/inference/run_inference.py --provider rpc \
  --url ws://127.0.0.1:19100 --token-file "$TOKEN_FILE" --action-type joint
```
