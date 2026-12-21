[RoboSandbox_API](../README.md) › [Docs](../docs/README.md) › **Simulator Adapters**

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
- **RoboDojo** uses `third_party/RoboDojo` from `RoboDojo-Benchmark/RoboDojo`. The pinned simulator reads `<RoboDojo>/Assets` directly. Make the assets available there, using a symlink for an external directory, and point `ROBODOJO_ASSETS_ROOT` at the same assets.

## Run in the simulator's Python process

### RoboTwin

Open a single task and read its initial observation. Insert your policy loop before `finish()`, as in the [environment guide](../docs/environments.md).

The example replays an exact seed. For native evaluation, construct `RoboTwinEnv(native_evaluation=True, native_num_episodes=N)` and pass the first candidate seed to `reset`. The adapter enables evaluation mode, runs the expert privately and rebuilds an accepted scene with its generated instruction. Use the returned `seeds[0] + 1` as the next candidate. XPolicyLab starts the search at `100000 * (1 + seed)`. Both arms must use the same target field at each step.

The native serial launcher defaults to 100 trials. Match its trial count when comparing prompts. A failure before the first completed motion lets the examiner abort the grant and retry from the next seed, up to five consecutive failures. Later simulator errors keep the verdict reached so far. A restricted link still runs to its public step limit. Pass a `check_stop` callback that raises `InterruptedError` to interrupt expert search between native calls.

```python
from adapters.robotwin import RoboTwinEnv
from robosandbox_api import open_source

with open_source(RoboTwinEnv, task_config="demo_clean") as env:
    env.create_session(tasks="beat_block_hammer")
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
    env.reset(seeds=[0] * 4, layout_ids=[0, 1, 2, 3])
    ids = list(range(len(env.task_specs)))
    obs = env.get_obs(env_ids=ids)["observations"]
    actions = [hold_action(slot, env.action_spec) for slot in obs]
    res = env.take_action(actions, env_ids=ids)
    summary = env.finish()
```

The example replays the first four `align_blocks` layouts from `Assets/Eval_Layout/RoboDojo/arx_x5/0/`. With explicit layout indices, each seed selects a directory. Interactive tasks require one shared directory. With only `seeds`, the adapter treats them as indices in directory `0`. Call `env.evaluation_limits("align_blocks", "arx_x5", 0)` before startup to read the native task budget and available layout count. Random tasks ending in `_random` respect the simulator's `clutter_env_limit` (default 5).

Missing layouts and wholly unstable batches fail the reset. For a partial final batch, use `None` in `layout_ids` to pad unused slots. Unstable and padded slots are done and excluded from the mean. `finish()["summary"]` reports `invalid_env_ids` and `valid_count`. The per-slot lists keep their original order, with zero placeholders for excluded slots. A fixed-length exam continues accepting controls after a native success or failure. The adapter freezes that slot's score and stops evaluating its support arm at the terminal step.

Both modes validate every active action sequence before the first step and interpolate arm and gripper commands over the first 80% of each control interval. An unsolved inverse kinematics target rejects the whole step by default. With `RoboDojoEnv(native_evaluation=True)`, RoboDojo skips that arm's target and still applies the gripper command. This mode also synchronizes Kit rendering, rebuilds the stage between batches and enables the native PhysX monitor for articulation tasks. The local controller can use `consume_physx_error()` after a `SIMULATOR_CRASHED` error to identify broken slots or a fatal GPU fault. As in native RoboDojo, the monitor can exit the process with status 99 if the simulator hangs after a fatal error.

RoboDojo accepts explicit `env_ids` on `get_obs`, `take_action`, `take_action_chunk`, `cancel_chunk`, and `score` (while Isaac Sim still advances a shared physics clock across slots). RoboTwin has one slot. The [CPU example](../docs/consumer-guide.md#drive-a-batch-policy) shows how to keep action sequences aligned when a slot finishes early.

Both adapters report [Robot Data Format v2.0](../docs/base-env-api.md#robot-data-format-v20). Arm parts are `arm` for one arm or `left_arm` and `right_arm` for two, each with a matching `ee` part for its gripper. For each arm, an action sets either `{arm}/joint_state` or `{arm}/ee_pose` in the `base` frame (mutually exclusive), and sets `{ee}/joint_state` to an opening between 0 (closed) and 1 (open). Gripper readings are the last commanded opening. `env.get_doc()` returns the RoboDojo evaluation API reference. With the robot assets installed, `env.get_robot_description()` adds the parsed URDF.

## Read the policy configuration

After reset, a session link exposes each slot's `bench_name`, `task_name`,
`env_cfg_type` in `link.task_specs[slot]`. RoboDojo reports
the selected configuration, such as `arx_x5`. RoboTwin reports the resolved
embodiment in the same spelling used by checkpoints, such as `aloha_agilex`. In direct replay, `arx_x5` selects `ARX-X5`. With `native_evaluation=True`, the task YAML selects the simulated robot. The adapter validates the requested profile against its arm and gripper widths and stores the profile in `metadata.requested_profile`. Both default YAML configurations use `aloha-agilex` with the `arx_x5` profile.
The examiner retains the seeds, scores and provider extensions.

Read `link.get_robot_description(env_ids=[slot])[0]["parts"]` for the robot's dimensions.
Each arm's `joint_dim` stays the same when switching from joint targets to
seven-value poses. Each hand or gripper's `control_dim` counts independent
commands. For example, a pair of coupled fingers takes one opening value.
For older providers the SDK uses the declared `joint_state` vector width,
preferring the action field to the state field. Unknown widths stay absent.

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
  --url ws://127.0.0.1:19100 --token-file "$TOKEN_FILE"
```
