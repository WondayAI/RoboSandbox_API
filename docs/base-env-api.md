[RoboSandbox_API](../README.md) › [Docs](README.md) › **BaseEnv API Reference**

# BaseEnv API reference

The [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) defines the public methods **environment consumers** call across local Python, RPC and Docker. **Environment providers** subclass [`BaseEnv`](../src/robosandbox_api/base_env/source.py) and implement the five methods marked **required**. Each section shows what the caller sends, what the Provider receives and which fields the base class supplies.

[Call order](#call-order) · [Slot order](#slot-order) · [Data formats](#data-formats) · [Robot Data Format v2.0](#robot-data-format-v20) · [Session properties](#session-properties) · [Two-slot example](#two-slot-example) · [Errors](#errors)

| Consumer call | Provider method | Result |
| --- | --- | --- |
| [`health()`](#health) | `_on_health` | `HealthStatus` |
| [`capabilities()`](#capabilities) | **Required** · `capabilities` | `Capabilities` |
| [`get_meta_info()`](#get_meta_info) | Built in from active `task_specs` | `list[EpisodeMetadata]` |
| [`get_robot_description()`](#get_robot_description) | `_on_get_robot_description` | `list[RobotDescription]` |
| [`get_doc()`](#get_doc) | `_on_get_doc` | `str` |
| [`create_session()`](#create_session) | **Required** · `_on_create_session` | `CreateSessionResult` |
| [`reset()`](#reset) | **Required** · `_on_reset` | `ResetResult` |
| [`take_action()`](#take_action) | **Required** · `_on_take_action` | `TakeActionResult` |
| [`take_action_chunk()`](#take_action_chunk) | `_on_take_action_chunk` | `TakeActionChunkResult` |
| [`get_obs()`](#get_obs) | `_on_get_obs` | `GetObsResult` |
| [`cancel_chunk()`](#cancel_chunk) | Built in · check [`is_cancel_requested()`](#is_cancel_requested) | `CancelChunkResult` |
| [`score()`](#score) | **Required** · `_on_score` | `ScoreResult` |
| [`finish()`](#finish) | `_on_finish` delegates to `_on_score` by default | `FinishResult` |
| [`abort()`](#abort) | `_on_abort` | `AbortResult` |
| [`close_session()`](#close_session) | `_on_close_session` | `CloseSessionResult` |
| [`close()`](#close) | `_on_close` | `None` |

For a first implementation, follow the [Provider tutorial](provider-guide.md). To run a policy, start with the [Consumer guide](consumer-guide.md).

## Call order

```text
health() / capabilities()                        inspect before reserving slots
create_session()                                 reserve slots and receive task_specs
get_meta_info() / get_doc()                      read metadata and the formats
get_robot_description()                          read the robot descriptions
    reset()                                      start a batch
    get_obs()                                    read the initial frames
        take_action() / take_action_chunk()      advance the robots
        get_obs() / score()                      inspect without advancing
    finish() or abort()                          end the batch
    reset() …                                    optionally reuse the session
close_session()                                  release the slots
close()                                          shut down this environment
```

A **session** reserves slots. A **slot** runs one copy of a task. An **episode** is one attempt in that slot. A **batch** groups the attempts being controlled together. A slot reporting `done` can still be scored. The batch stays open until you finish, abort, reset or release it.

| Identifier | Where to read it | How to use it |
| --- | --- | --- |
| `session_id: str` | `create_session()` or `env.session_id` | Select the active reservation. Omit it to use the current session. |
| `batch_id: str` | The RPC client's `batch_id` after reset | Pass it to guard against acting on a different batch. Omit it to use the current batch. A partial reset can reuse it. |
| `episode_id: str` | `reset()` | Identifies this reset, even when the batch ID is reused. Every reset invalidates previous session links. Public `BaseEnv` methods take no `episode_id` argument. |

**Reading the signatures.** The signatures omit `self`. Parameters after `*` are keyword-only. In hooks, `session_id` is the resolved string and `batch_id` is a string when a batch is active. Hooks return ordinary dictionaries unless specified otherwise. The [Python result types](../src/robosandbox_api/base_env/types.py) use `TypedDict`. Every field of `CreateSessionResult`, `ResetResult`, `GetObsResult`, `TakeActionResult`, `TakeActionChunkResult` and `ScoreResult` is required. The tables distinguish Provider fields from values supplied by `BaseEnv`. Check optional keys with `.get()`.

This reference describes the full environment. [Candidate access](#candidate-access) exposes a smaller set of operations and fields. The [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) also defines the client interface for RPC and Docker. Hook behavior here refers to local `BaseEnv`.

### Slot order

Let `N` be the number of slots, `M` the number selected by `env_ids`, `K` the number of requested steps in a chunk and `D` the action dimension for one slot. Slot IDs start at zero.

| Call | Input order | Result order |
| --- | --- | --- |
| `reset(env_ids=[2, 0])` | Seeds and layouts for slot 2, then slot 0 | `max_steps_per_env` and any reported `seeds` follow the `M` requested IDs. |
| `get_obs(env_ids=[2, 0])` | Slot 2, then slot 0 | `observations`, `step_counts` and `dones` follow the `M` requested IDs. |
| `take_action([a, b], env_ids=[2, 0])` | `a` for slot 2, `b` for slot 0 | `step_counts`, `dones` and `executed` cover all `N` slots in session order. |
| `take_action(actions)` | `actions[slot]` for all `N` slots | Same full-session result. |
| `take_action_chunk(action_chunks)` | `action_chunks[slot][time]` for all `N` slots and `K` steps | `step_counts`, `dones` and `executed_steps` cover all `N` slots. `cancelled` applies to the chunk. |

With `ids = [2, 0]`, read slot 2's frame at `env.get_obs(env_ids=ids)["observations"][0]`. After `result = env.take_action([a, b], env_ids=ids)`, check `result["dones"][2]` for that same slot. Only `get_obs()` returns fresh frames.

Even with one slot, keep the outer list. In `[{"arm": {"joint_state": [0.01]}}]` the outer list selects the slot, the dictionary maps the part `arm` to its field `joint_state` and the inner list holds that field's values. See the [two-slot example](#two-slot-example) for a partial reset.

## Inspect a benchmark

### `health()`

```text
health() -> HealthStatus
_on_health() -> dict[str, Any]
```

Takes no arguments. The default hook reports the local environment's state. An adapter can override it to report simulator startup or failure.

| Output | Type | Default or meaning |
| --- | --- | --- |
| `ok`, `ready` | `bool` each | Both are `True` until `close()` and `False` afterwards. |
| `status` | `str` | `"ready"` or `"closed"` by default. |
| `active_session_id` | `str` or `None` | Current reservation, if any. |
| `protocol_version` | `str` | `PROTOCOL_VERSION`, currently `"3.0"`. |
| `details`, `server_instance_id`, `uptime_s` | `dict[str, Any]`, `str`, `float` | Optional diagnostics, server identifier and uptime in seconds. |

`health()` returns a copy of the hook result. A custom hook can start with `super()._on_health()` to retain the defaults.

### `capabilities()`

```text
capabilities() -> Capabilities
```

Takes no arguments. Implement this method directly. The [slider](../demos/provider/reach_target.py) returns `{"api_version": "3.0", "task_ids": ["reach_target"], "max_slots": 1, "supports_get_obs": True}`. Advertise only features the adapter can honor. Consumers can use `caps.get("supports_action_chunk", False)` to check a feature.

| Output | Type | Meaning |
| --- | --- | --- |
| `task_ids`, `max_slots` | `list[str]`, `int` | Task names accepted by `create_session` and the slot limit. |
| `backend` | `str` | Adapter identifier when provided, for example `"robodojo"`. Use the slot's `TaskSpec` for policy configuration. |
| `available_env_cfgs`, `default_env_cfg_type` | `list[str]`, `str` or `None` | Robot or environment configurations and the default selection. |
| `api_version`, `protocol_version`, `server_instance_id` | `str` each | API version, transport version and server identity when provided. |
| `preloaded_task`, `active_session_id` | `str` or `None` each | Preloaded task and active reservation, if any. |
| `reset_mode` | `str` | Provider description of reset behavior. |
| `supports_heterogeneous_tasks`, `supports_independent_reset`, `supports_auto_reset` | `bool` each | Mix tasks, reset selected slots or start a new attempt automatically. |
| `supports_independent_step` | `bool` | Allow `take_action` to leave some unfinished slots idle. If absent or false, send an action for every unfinished slot. |
| `supports_partial_score` | `bool` | The benchmark can report partial credit. |
| `supports_action_chunk`, `supports_cancel_chunk`, `supports_get_obs` | `bool` each | Execute sequences, interrupt them or read a live snapshot. |
| `supports_depth`, `supports_camera_meta` | `bool` each | Support for depth and camera calibration capture. |
| `supports_video_recording`, `supports_seed_layout` | `bool` each | Recording and seed/layout selection at reset. |
| `supported_reward_modes` | `list[str]` | Supported subset of `"progress_delta"`, `"progress"` and `"sparse"`, in default preference order. |
| `supported_image_encodings` | `list[str]` | Supported subset of `"raw"` and `"jpeg"`. |

The [mock robot](../demos/provider/mock_robot.py) can mix tasks, reset individual slots and advance them independently. [RoboDojo](../adapters/robodojo/env.py) runs copies of one task on a shared physics clock (reset all slots together; `env_ids` selects which slots receive actions or scores). [RoboTwin](../adapters/robotwin/env.py) runs one slot per instance. Both simulator adapters support action chunks and cancellation and require manual reset.

### `TaskSpec`

Each slot in `create_session()["task_specs"]` (also exposed as `env.task_specs[slot]`) is a `TaskSpec` describing that slot's task, robot, observations and actions.

| Field | Type | Meaning |
| --- | --- | --- |
| `data_format_version` | `str` | `DATA_FORMAT_VERSION`, currently `"v2.0"`. |
| `bench_name`, `env_cfg_type` | `str` each | Optional benchmark name and resolved environment configuration. The [simulator adapters](../adapters/README.md#read-the-policy-configuration) also expose both on session links. |
| `task_name`, `task_id`, `instruction` | `str` each | Task name, identifier and public goal. |
| `max_steps` | `int` | Default control-step budget. |
| `metadata` | `EpisodeMetadata` | Timing, `robot_spec`, `state_spec`, `action_spec` and `camera_spec` for this slot. See [specs](#specs). |
| `extensions` | `dict[str, Any]` | Optional Provider-specific data. Candidates never receive it. |

Run `python demos/consumer/basic/inspect_task.py` to create a session and inspect the specs of the [mock robot](../demos/provider/mock_robot.py).

### `get_meta_info()`

```text
get_meta_info(env_ids: Sequence[int] | None = None) -> list[EpisodeMetadata]
```

Returns copies of the static metadata for the selected active session slots.
Calling it outside a session raises `SESSION_NOT_FOUND`; invalid or repeated `env_ids` raise `INVALID_ACTION`. Session links return the same metadata after applying their public-field policy.

### `get_robot_description()`

```text
get_robot_description(env_ids: Sequence[int] | None = None) -> list[RobotDescription]
_on_get_robot_description(spec: TaskSpec, env_cfg_type: str | None) -> dict[str, Any]
```

Describes the selected robots of the active session. Omit `env_ids` to return all slots in session order. Calling it outside a session raises `SESSION_NOT_FOUND`; invalid or repeated IDs raise `INVALID_ACTION`. The default hook builds each result from that slot's `metadata`. Adapters can add parsed URDFs when assets are available. On a [session link](session-access.md), `view.get_robot_description(env_ids=None)` uses only public specs.

| Output | Type | Meaning |
| --- | --- | --- |
| `name`, `embodiment`, `is_mobile`, `base_link` | `str`, `str`, `bool`, `str` | Copied from `robot_spec`. `base_link` anchors the `base` frame and is `env` for a robot of separately mounted parts. |
| `parts` | `dict[str, PartSpec]` | A part can report its `kind`, `joint_names` in vector order, `base_link`, `ee_link`, `tcp_link` and its `joint_dim` or `control_dim`. |
| `camera_links` | `dict[str, str]` | Camera name to the link it is mounted on, from `camera_spec[cam].mount_link`. |
| `control_mapping` | `list[ControlMapping]` | One row per state or action path: `path`, `part`, `field`, `in_state`, `in_action`, component `names`, the part's `joints`, the pose `link`, `frame`, `reference_link`, `unit` and action `mode`. Component `i` of a vector belongs to `names[i]`. |
| `urdf` | `UrdfInfo` | Optional `file`, `robot_name`, `root_link`, `links` and `joints` with type, parent, child, axis, origin, limits and mimic relations. `parse_urdf(path)` builds it. |

An arm's `joint_dim` counts joint coordinates even when the policy sends seven-value poses. A gripper's `control_dim` counts independent commands. Two coupled fingers can share one command. When a provider omits a dimension, the SDK checks the part's `joint_state` shape in `action_spec`, then `state_spec`. Unknown dimensions stay absent.

### `get_doc()`

```text
get_doc() -> str
_on_get_doc(task_specs: list[TaskSpec], robot: RobotDescription | None) -> str
```

Returns Markdown that explains every observation and action field with its shape, dtype, unit, frame, source or mode, an example action, the robot and control mapping, the conventions and the calls this environment supports. During an active session it documents the session's `task_specs`; outside a session it lists the tasks advertised by `capabilities()`. Adapters override the hook to append benchmark notes through `render_doc(..., notes=...)`.

## Data formats

Observations, actions and specs follow **Robot Data Format v2.0** (`DATA_FORMAT_VERSION = "v2.0"`). One path names a value everywhere. `state/left_arm/joint_state` is `obs["state"]["left_arm"]["joint_state"]`, it is described by `task_spec["metadata"]["state_spec"]["left_arm"]["joint_state"]` and a recording stores it under the same path. Online data has no time axis. Parts the robot lacks are omitted. The [format reference](#robot-data-format-v20) lists every part and field.

### Observation

`get_obs()` returns `observations: list[Observation]`. One slider observation after its first move is `{"data_format_version": "v2.0", "time": {"timestamp_ns": …}, "state": {"arm": {"joint_state": [0.01]}}}`.

| `Observation` field | Type | Meaning |
| --- | --- | --- |
| `data_format_version`, `instruction` | `str` each | Format version and optional current instruction. The instruction can depend on the selected layout. |
| `time` | `TimeInfo` | `timestamp_ns` (required), `action_timestamp_ns` when the action producing this frame was applied, `sim_step` and `sim_time_s`. |
| `state` | `dict[str, dict[str, Any]]` | Readings by part and field, for example `state["left_arm"]["joint_state"]`. |
| `vision` | `dict[str, CameraFrame]` | Camera name to frame, for example `obs["vision"]["cam_head"]`. |
| `privileged_info` | `PrivilegedInfo` | Simulation truth: `vision[cam]["gt_depth"]`, `object_ids` and `object_poses` `(N, 7)` in `env`. Never sent to candidates. |
| `extensions` | `dict[str, Any]` | Optional Provider-specific data. Never sent to candidates. |

| `CameraFrame` field | Type and shape | Meaning |
| --- | --- | --- |
| `timestamp_ns` | `int` | Capture time in nanoseconds. |
| `color` | RGB `uint8 (H, W, 3)` after decoding | A JPEG source or undecoded RPC response carries `bytes`. |
| `depth`, `approximate_depth` | `float32 (H, W)` in m, `uint16 (H, W)` in mm | Collected with `SensorConfig(depth=True)`. |
| `intrinsics`, `extrinsics` | `float64 (3, 3)`, `float64 (4, 4)` | Collected with `SensorConfig(calibration=True)`. `extrinsics` is the camera pose in the robot's `base` frame, `T_base_cam`, or relative to the camera's `reference_link`, with the OpenCV axes of `intrinsics`: x right, y down, z forward. |
| `displacement_px`, `indentation` | `float32 (H, W, 2)` in px, `float32 (H, W)` in m | Visuotactile pixel displacement and surface indentation. |

For JPEG, install `.[rpc]`. The RPC client uses `decode_images=True` by default. For local JPEG output or `decode_images=False`, `decode_obs_images(observations)` converts color bytes to RGB arrays **in place** on the supplied observation or list. Use `clone_data` first if you need the encoded copy.

### Specs

`TaskSpec.metadata` describes one slot. A recording stores the same dictionary once per episode under `metadata/`.

| `metadata` field | Type | Meaning |
| --- | --- | --- |
| `frequency_hz`, `physics_dt_s`, `decimation` | `float`, `float`, `int` | Control rate, physics step in seconds and physics steps per control step. |
| `robot_spec` | `RobotSpec` | `name`, `embodiment`, `is_mobile`, `base_link` and `parts`. `base_link` anchors the `base` frame and is `env` when the robot's parts are mounted separately. Each part has a `kind` and its `joint_names` in vector order. |
| `state_spec` | `dict[str, dict[str, FieldSpec]]` | Required. One entry per `state/{part}/{field}` the slot reports. |
| `action_spec` | `dict[str, dict[str, ActionFieldSpec]]` | Supported control fields per part in declaration order. Mutually exclusive fields on the same part (such as `joint_state` and `ee_pose`) require providing exactly one. |
| `camera_spec` | `dict[str, CameraSpec]` | Per camera: `sensor_type` (`camera` or `visuotactile`), `shape` `[H, W, C]`, `mount_link`, the `reference_link` its `extrinsics` are measured from when it is not the base link, `distortion_model`, `distortion_coefficients` and, for visuotactile sensors, the no-contact `reference_color`. |

| `FieldSpec` attribute | Type | Meaning |
| --- | --- | --- |
| `shape`, `dtype` | `list[int]`, `str` | Dimensions of one value without slot or time axes, and its element type. |
| `unit`, `frame` | `str` each | For example `rad`, `m`, `normalized`, and a [frame](#conventions) for poses, twists and wrenches. |
| `reference_link` | `str` | The link a `base`-frame value is measured from when it is not `robot_spec.base_link`, such as an arm's own base. |
| `source` | `str` | `measured`, `estimated`, `commanded` or `ground_truth`. |
| `names` | `list[str]` | Component labels, such as joint names in vector order. |
| `bounds` | Two floats or two lists | Lower and upper limits, overall or per component. |
| `description`, `privileged` | `str`, `bool` | Free text, and `True` to withhold a field from candidates. |
| `mode` | `str` | Action fields only: `absolute` target, `delta` from the current value or `velocity`. |

Providers build fields with `field_spec`, `joint_spec`, `pose_spec` and `gripper_spec`. For example, `joint_spec(names, source="measured")` describes a measured `joint_state` in radians and `pose_spec("base", mode="absolute")` a pose target in the base frame.

### Actions

An action for one slot maps parts to fields: `{"left_arm": {"joint_state": [...]}, "left_ee": {"joint_state": [1.0]}}`. Every part in the slot's `action_spec` is required; mutually exclusive control fields on the same part (such as `joint_state` and `ee_pose`) require providing exactly one. Flat vectors, flat keys such as `left_arm_joint_state`, unknown parts or fields, conflicting exclusive fields, wrong sizes and non-finite values raise `INVALID_ACTION`. Providers validate with `check_action(action, action_spec)`, which returns `float64` arrays in spec order. Bounds are left to the Provider. Other encodings that a Provider may also accept are not portable.

An absolute action field and the state field at the same path share shape, unit and frame, so a reading can be sent back as a target.

| Helper | Use |
| --- | --- |
| `hold_action(obs, action_spec)` | Keep the robot where it is. Absolute fields copy the reading at the same path. Delta and velocity fields are zero, and a pose increment keeps the identity rotation. Raises `ValueError` when a reading is missing. |
| `flatten_action(action, spec)`, `unflatten_action(vector, spec)`, `action_dim(spec)` | `action_dim` reports the default field widths. Use `len(flatten_action(action, spec))` for the fields in one action. Use a spec with the chosen fields for an unambiguous round trip. |
| `iter_fields(spec)`, `get_field(data, path)` | Walk `(part, field, field_spec)` in order, or read `"state/left_arm/joint_state"`. |

The slider takes one `arm/joint_state` value in meters (`mode="delta"`), such as `{"arm": {"joint_state": [0.01]}}`, `[0.0]` or `[-0.01]`. On the mock robot, each arm accepts either a six-value `joint_state` (`action_dim == 14` with both grippers) or a seven-value `ee_pose` (`16` values flattened with both grippers).

**Check the frame before replaying a pose.** Both bundled adapters report and accept poses and camera extrinsics in `base`. [RoboDojo](../adapters/robodojo/env.py) measures them from each parallel environment's origin, so its `base_link` is `env`. [RoboTwin](../adapters/robotwin/env.py) measures them from the root link of a robot built as one body, and from the world origin for two separately mounted arms. A matching path and size alone cannot establish that the same numbers describe the same pose.

### Candidate access

The tables on this page describe the full environment controlled by the examiner. A candidate joins an existing fixed-length episode through [`exam_view` or `link_session`](session-access.md). On the link, `get_obs()` reads the current visible snapshot. `get_doc()` and `get_robot_description(env_ids=None)` describe what the link can see.

- **Providers** declare `robot_spec.is_mobile` and each state field's `frame` and `source`. A slot that does not declare `is_mobile` counts as mobile once its specs or frames contain a `base` part. Mark readings derived from simulation truth with `source="ground_truth"` or `privileged=True`, and put simulator-only data under `privileged_info` or `extensions`.
- **Examiners** select cameras through the benchmark configuration. Depth and calibration must be available on the robot, collected by the session and granted to the candidate.
- **Candidates** receive `state/{part}/{field}` only when the slot's `state_spec` declares it with a standard part and field name, it is not privileged and its source is not `ground_truth`. On a mobile robot only fields in `odom`, `base`, `heading`, `ee`, `tcp` or `camera` pass, because a pose fixed to the scene reveals where the robot is. A field measured from `env` is withheld as well: one whose `reference_link` is `env`, or a `base` value when `robot_spec.base_link` is `env`. A pose without a `frame` is in its [default frame](#conventions). Links of a mobile robot also never receive camera `extrinsics`, because the pose of a scene camera relative to the moving base reveals the base's motion. Frames carry `instruction`, `time`, and per camera `color`, timestamps and tactile fields, plus depth and calibration when granted.

The [shared policy](../src/robosandbox_api/access/policy.py) applies these rules to the initial snapshot, later frames, `infos[i]["final_observation"]` and each slot's `TaskSpec`. `privileged_info`, `extensions`, seeds, rewards, scores, success flags and terminal reasons stay with the examiner.

## Reserve slots

### `create_session()`

```text
create_session(
    *, tasks=None, task_name=None, env_cfg_type=None, num_envs=None,
    sensors=None, reward_mode=None,
    image_encoding="raw", jpeg_quality=95, max_steps=None,
    auto_reset=False, terminate_on_success=False,
    output_subdir=None, force=False, extra=None
) -> CreateSessionResult

_on_create_session(params: dict[str, Any]) -> dict[str, Any]
```

Call on an open environment. Supply at least one of `tasks` and `task_name`. Prefer a single form so the task selection is unambiguous. The hook receives **one dictionary**. Unless a default is described below, arguments set to `None` are omitted.

| Consumer argument | Type | What arrives in `params` |
| --- | --- | --- |
| `tasks` | `str`, `Sequence[str]` or `Mapping[str, int]` | A name, a list of names in slot order, or a dictionary of task counts. |
| `task_name` | `str` | Alternative single-task selector. The key stays `task_name`. |
| `env_cfg_type`, `num_envs` | `str`, `int` | Requested robot configuration and slot count. Use `num_envs` to repeat one name. |
| `sensors` | `SensorConfig` | Always a dictionary of booleans, defaulting to `{"calibration": False, "depth": False}`. |
| `reward_mode` | `RewardMode` | One of `supported_reward_modes`. If omitted, the first advertised mode is used. If none are advertised the key is absent. |
| `image_encoding`, `jpeg_quality` | `ImageEncoding`, `int` | `"raw"` or `"jpeg"` and the requested JPEG quality, default `95`. |
| `max_steps` | `int`, `Sequence[int]` or `Mapping[str, int]` | One limit, a list in slot order or a dictionary keyed by task name. Providers can support a subset of these forms. |
| `auto_reset` | `bool` | If supported and enabled, the adapter starts another attempt when a slot ends. Default `False`. |
| `terminate_on_success` | `bool` | Default `False` records success and continues until a stopping condition. `True` asks the adapter to stop on success. |
| `output_subdir` | `str` | Optional output subdirectory for the Provider. |
| `force` | `bool` | `False` rejects an occupied session with `SLOT_BUSY`. `True` requests replacement. |
| `extra` | `Mapping[str, Any]` | Entries are merged into `params` at the top level. Duplicating an already populated key raises `INVALID_FRAME`. |

For example, `tasks="align_blocks", num_envs=2` requests two copies. On a Provider supporting mixed tasks, `tasks=["align_blocks", "cover_blocks"]` assigns one task to each slot. `tasks={"align_blocks": 2, "cover_blocks": 1}` requests three slots. Read `[spec["task_name"] for spec in session["task_specs"]]` to confirm the final order.

To collect depth and calibration, pass `sensors=SensorConfig(depth=True, calibration=True)`. `BaseEnv` checks both capability flags and any explicit reward mode before calling the hook. The Provider checks task names, slot capacity, encoding, reset support and limits. With `force=True` the hook may run without a preceding `_on_close_session`. Release old resources when replacing a session.

<details>
<summary><strong>Follow one create_session call from the Consumer to the Provider</strong></summary>

The Consumer calls `env.create_session(tasks="reach_target", terminate_on_success=True)`. The slider's `_on_create_session(params)` receives this dictionary.

```text
{
    "tasks": "reach_target",
    "sensors": {"calibration": False, "depth": False},
    "image_encoding": "raw",
    "jpeg_quality": 95,
    "auto_reset": False,
    "terminate_on_success": True,
    "force": False
}
```

The slider advertises no reward modes, so `reward_mode` is absent. The hook returns `{"num_envs": 1, "task_specs": [spec], "max_steps_per_env": [self.step_limit]}`. `BaseEnv` generates a session ID and fills in the session settings.

</details>

**Output · `CreateSessionResult`**

Local and RPC clients receive the same seven required fields. Both lists follow slot order and have length `num_envs`.

| Field | Type | Meaning |
| --- | --- | --- |
| `session_id` | `str` | Session identifier supplied by the Provider or generated by `BaseEnv`. |
| `num_envs` | `int` | Actual number of slots. |
| `task_specs` | `list[TaskSpec]` | Task description for each slot, including its declared action fields. |
| `sensors` | `SensorConfig` | Capture settings. Read `session["sensors"].depth` and `session["sensors"].calibration`. |
| `auto_reset` | `bool` | Whether the Provider resets finished slots automatically. |
| `terminate_on_success` | `bool` | Whether success ends the episode early. |
| `max_steps_per_env` | `list[int]` | Effective session step limit for each slot. A later `reset` can override it for one attempt. |

For slot `i`, read `spec = session["task_specs"][i]`. The key `task_name` identifies the task. The bundled simulator adapters also report `bench_name` and the resolved `env_cfg_type`. Build actions from `spec["metadata"]["action_spec"]`. The shortcut `env.action_spec` describes slot 0 only. Check `env.capabilities().get("supports_independent_reset", False)` for partial reset support.

**How the Provider result is resolved**

1. `BaseEnv` uses the hook's `task_specs` in slot order. Each returned slot keeps its own task description and action declaration.
2. The Provider reports the effective step limits in `max_steps_per_env`, one integer per slot.
3. The new session is closed if either list is incomplete, a task description cannot be resolved or a slot declares an action field outside the [format](#parts-and-fields). This preserves the correspondence between slots and actions.

### Session properties

Read these attributes without parentheses. `finish()` and `abort()` leave them in place. `close_session()` and `close()` clear them.

| Property | During a session | Before creation or after release |
| --- | --- | --- |
| `env.session_id` | `str` | `None` |
| `env.action_spec` | Copy of slot 0's `ActionSpec` or `None` | `None` |
| `env.task_specs` | Tuple of copied `TaskSpec` dictionaries in slot order | `()` |

## Run a batch

### `reset()`

```text
reset(*, env_ids=None, seeds=None, layout_ids=None, max_steps=None,
      record_video=False, hard_reset=False, video_tag=None,
      session_id=None, batch_id=None) -> ResetResult

_on_reset(session_id: str, params: dict[str, Any]) -> dict[str, Any]
```

Requires a session. Start with a full reset before stepping or resetting a subset of slots. A later reset can replace the current attempt. Use `finish()` first if you need its report.

The SDK checks slot IDs and per-slot argument lengths before calling the reset hook. If that check fails, the current episode remains usable. Once the hook starts, the previous links expire even when the hook fails or returns a malformed result. Recover with a full reset. If a forced session replacement fails inside the provider, create a fresh session.

After a reset times out or is cancelled, complete a full reset before issuing more commands. A partial reset can reuse the batch ID even when the episode has changed.

For RoboDojo and RoboTwin, set a single integer `max_steps` at session creation. Both accept `seeds` on reset. Native RoboDojo replays saved layouts. With `layout_ids`, seeds select directories and indices select layouts within each directory. Without `layout_ids`, seeds select indices in directory `0`. Interactive tasks share one directory. A `None` entry in a RoboDojo layout list pads an unused slot. In RoboTwin native evaluation the requested seed starts the expert search and the returned seed identifies the accepted scene. Check `reset()["max_steps_per_env"]` for the effective limits of this attempt.

| Consumer argument | Type | Hook input |
| --- | --- | --- |
| `session_id` | `str` or `None` | Resolved and passed separately from `params`. |
| `env_ids` | `Sequence[int]` | List of selected slot IDs. Omit for all slots. Check `supports_independent_reset` for a subset. |
| `seeds`, `layout_ids` | `Sequence[int]`, `Sequence[str \| int \| None]` | Lists in selected slot order. Use one seed or layout ID per selected slot when supported. |
| `max_steps` | `int`, `Sequence[int]` or `Mapping[str, int]` | Per-attempt override, serialized as in [session creation](#create_session). |
| `record_video`, `hard_reset` | `bool` each | Always present. Request recording or a full simulator reinitialization if supported. |
| `video_tag` | `str` | Optional recording label. |
| `batch_id` | `str` or `None` | If supplied, forwarded in `params`. To use this ID the hook must return it. |

**Output · `ResetResult`**

All four fields are required. For a partial reset, lists follow the order of the requested `env_ids`.

| Field | Type | Meaning |
| --- | --- | --- |
| `episode_id` | `str` | Fresh identifier for this reset, even when a partial reset reuses the batch. |
| `is_partial` | `bool` | Whether the Provider reset selected slots independently. |
| `max_steps_per_env` | `list[int]` | Effective limits for the reset slots. A Provider override applies to this attempt. Otherwise the session limits apply. |
| `seeds` | `list[int]` | Seeds reported by the Provider in slot order, or an empty list when no seeds are reported. |

The Provider supplies the initial frames to the internal snapshot. The reset hook may also supply `dones` with one boolean per reset slot. Slots already marked done are absent from the initial active IDs. By default all reset slots start active. Read the frames with `get_obs()`. For example, the slider starts at zero.

```python
result = env.reset(max_steps=3)
assert result["max_steps_per_env"] == [3]
obs = env.get_obs()["observations"][0]
assert obs["state"]["arm"]["joint_state"] == [0.0]
```

### `take_action()`

```text
take_action(actions: Any, env_ids: Sequence[int] | None = None, *,
            session_id: str | None = None, batch_id: str | None = None) -> TakeActionResult

_on_take_action(session_id: str, actions: Any, *, batch_id: str | None = None,
                env_ids: list[int] | None = None) -> dict[str, Any]
```

Requires an active batch. Each [action](#actions) maps parts to fields as declared by its slot's `action_spec`. Keep the outer list even for a single slot.

- Omit `env_ids` or pass `None` to supply `N` actions in session order.
- To select slots, pass a list of `M` actions and a nonempty sequence of `M` distinct Python `int` IDs. `actions[i]` targets `env_ids[i]`. Empty selections, repeated IDs, booleans, non-integers, IDs outside `0..N-1` and mismatched lengths raise `SandboxError` with `INVALID_ACTION` before any slot advances.
- Include every unfinished slot when portability across providers is required; providers with `supports_independent_step=True` (including RoboDojo and the mock robot) also allow advancing a subset of slots via `env_ids`.

The three result lists always have length `N` in session order. With explicit IDs, unselected and previously finished slots keep their counts and report `executed=False`. For example, if slot 1 has finished in a three-slot session, `take_action([a, b], env_ids=[2, 0])` executes `a` on slot 2 and `b` on slot 0, yielding `executed=[True, False, True]`.

**RPC compatibility.** The client checks `supports_take_action_env_ids` in the server's `hello_ack` before sending an explicit selection. With older servers, an explicit selection raises `UNSUPPORTED_OPERATION` before dispatch. Full batches sent without `env_ids` still work.

After a reset, the first slider move returns the following result.

```python
result = env.take_action([{"arm": {"joint_state": [0.01]}}])
assert result == {"step_counts": [1], "dones": [False], "executed": [True]}
obs = env.get_obs()["observations"][0]
```

| Field | Type | Meaning |
| --- | --- | --- |
| `step_counts` | `list[int]` | Cumulative control steps since each slot's latest reset. |
| `dones` | `list[bool]` | Whether the slot has stopped after this call. |
| `executed` | `list[bool]` | Whether the slot ran its action on this call, including a hold command. |

An action that ends the episode has `executed=True` and `done=True`. A previously stopped slot skipped by the adapter has `executed=False` and `done=True`. Invalid actions can raise `SandboxError`. Read fresh frames with `get_obs()` and episode scores with `score()` or `finish()`.

The [Provider hook](provider-guide.md#reset-and-take-action) can supply frames for the internal snapshot. Validate each selected active slot's action with `check_action` and your bounds before moving any robot. With `env_ids`, callers can omit finished slots. With a full batch, follow the adapter's rules for placeholders such as `None`.

Local examiners can read `BaseEnv.control_status()` for the last confirmed `step_counts` and `dones` without copying camera frames. An action failure that leaves motion uncertain invalidates the episode. Abort it or perform a full reset.

After a disconnect the RPC client can retrieve a cached or pending action result from a compatible server. If the result is unavailable, the call fails. Repeating the command manually may move the robot twice.

### `take_action_chunk()`

```text
take_action_chunk(action_chunks: Any, env_ids: Sequence[int] | None = None, *,
           session_id: str | None = None,
           batch_id: str | None = None) -> TakeActionChunkResult

_on_take_action_chunk(session_id: str, action_chunks: Any, *,
               batch_id: str | None = None, env_ids: list[int] | None = None) -> dict[str, Any]
```

Requires an active batch. Check `supports_action_chunk`. The default hook raises `UNSUPPORTED_OPERATION`. Pass one list of `K >= 1` actions per selected slot, ordered by [slot then time](#slot-order). For a single slot use `env.take_action_chunk([[a, b, c]])`. A provider supporting subsets receives the same selection for the whole chunk. Use repeated `take_action` calls to change the selection between steps.

Validate every command before moving. If a failed hook may have executed a prefix, the SDK retires the episode to prevent further actions against a stale snapshot. The owner can recover with a full reset.

All four fields are required. The lists follow session slot order.

| Field | Type | Meaning |
| --- | --- | --- |
| `step_counts` | `list[int]` | Cumulative control steps since each slot's latest reset. |
| `dones` | `list[bool]` | Whether each slot has stopped after this call. |
| `executed_steps` | `list[int]` | Actions each slot ran during this call. A slot that was already done runs zero actions. |
| `cancelled` | `bool` | `True` if a cancellation request stopped the chunk. Finishing early on its own leaves this `False`. |

Read current frames with `get_obs()`. The Provider hook can supply the last frames for the internal snapshot. If the hook omits `cancelled`, `BaseEnv` supplies `False`.

### `get_obs()`

```text
get_obs(*, env_ids: Sequence[int] | None = None, session_id: str | None = None,
        batch_id: str | None = None) -> GetObsResult

_on_get_obs(session_id: str, *, batch_id: str | None = None,
            env_ids: list[int] | None = None) -> dict[str, Any] | None
```

Requires an active batch. Reading does not advance the simulation. The default hook returns `None`, so `BaseEnv` reads the latest committed snapshot. A custom hook receives `env_ids` as a list of integers or `None` and can supply a live snapshot.

Local environments, RPC clients and session links return exactly three required lists. All three follow the requested slot order. For example, `env_ids=[1, 0]` puts slot 1 first. Omit `env_ids` to read all slots in session order.

| Field | Type | Meaning |
| --- | --- | --- |
| `observations` | `list[Observation]` | One frame per selected slot. |
| `step_counts` | `list[int]` | Control steps since each slot's last reset. |
| `dones` | `list[bool]` | Whether each slot has stopped as of the same snapshot. |

`get_obs()` can run during `take_action()` or `take_action_chunk()`. Providers should publish a consistent snapshot of the latest completed step. `BaseEnv` checks the episode again after the read and raises `STALE_EPISODE` if it changed.

### `cancel_chunk()`

```text
cancel_chunk(*, env_ids: Sequence[int] | None = None,
             session_id: str | None = None,
             batch_id: str | None = None) -> CancelChunkResult
```

From another thread, request that the selected slots stop at the next step boundary. Omit `env_ids` to cancel every slot in the active chunk. Requires an active batch. Check `supports_cancel_chunk` for cooperative cancellation. This operation keeps the batch open and has no Provider hook.

The return value contains only the `ok` flag. It acknowledges that the cancellation signal was accepted. Check the original `take_action_chunk()` result for `executed_steps` and `cancelled` to learn what actually ran.

### `is_cancel_requested()`

```text
is_cancel_requested(env_id: int | None = None) -> bool
```

**Provider helper.** Call `self.is_cancel_requested(slot)` for each slot between steps. A request with no `env_ids` applies to every slot. Skip selected slots while allowing other slots to continue, stop when no runnable slots remain, set `cancelled=True`, and return the actual counts and done flags. `BaseEnv` clears the signal on entry to and exit from `take_action_chunk`. Calling `cancel_chunk()` before a future chunk cannot pre-cancel it.

### Two-slot example

Run this from the repository root after `python -m pip install -e .`. The [mock robot](../demos/provider/mock_robot.py) accepts its current readings as hold targets and scores the fraction of the four-step budget used.

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import hold_action, open_source

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks=["align_blocks", "cover_blocks"], max_steps=4)
    try:
        start = env.reset()
        holds = [
            hold_action(obs, spec["metadata"]["action_spec"])
            for spec, obs in zip(env.task_specs, env.get_obs()["observations"])
        ]

        result = env.take_action_chunk([[a, a, a] for a in holds])
        assert result == {
            "step_counts": [3, 3],
            "dones": [False, False],
            "executed_steps": [3, 3],
            "cancelled": False,
        }

        partial = env.reset(env_ids=[1])
        assert partial["is_partial"] and partial["max_steps_per_env"] == [4]
        assert partial["episode_id"] != start["episode_id"]
        assert env.get_obs(env_ids=[1, 0])["step_counts"] == [0, 3]
        result = env.take_action([holds[1], holds[0]], env_ids=[1, 0])
        assert result["dones"] == [True, False]
        result = env.take_action([holds[1]], env_ids=[1])
        assert result["executed"] == [False, True]
        assert result["step_counts"] == [4, 2]
        print(env.finish()["scores"])  # [1.0, 0.5] in session order
    finally:
        env.close_session()
```

## Score or end a batch

### `score()`

```text
score(*, final_check: bool = False, session_id: str | None = None,
      batch_id: str | None = None) -> ScoreResult

_on_score(session_id: str, *, batch_id: str | None = None,
          final_check: bool = False) -> dict[str, Any]
```

Requires an active batch. `final_check=True` asks the Provider to run its final success checks. Even with that flag, `score()` keeps the batch open and does not take another control step.

The result contains exactly five required fields.

| `ScoreResult` field | Type | Meaning |
| --- | --- | --- |
| `scores` | `list[float]` | One score per slot. |
| `goal_success` | `list[bool]` | Task-specific success flags. If omitted by the Provider, each defaults to `score >= 1.0`. |
| `dones` | `list[bool]` | Whether each slot has stopped. Missing values default to `False` for every score. |
| `step_counts` | `list[int]` | Actual control counts. Missing values default to zero for every score. |
| `reward_breakdown` | `list[RewardBreakdown]` | One normalized breakdown per score. |

Read the [session and batch identifiers](#call-order) separately. `score()` omits `final_check` and any extra Provider fields.

A hook returning only scores and step counts receives generated `goal_success`, `dones` and reward breakdown values. Return one entry per slot for every list. Supplied scores must be finite real numbers, step counts must be nonnegative integers and verdicts and completion flags must be booleans. Source and RPC providers validate these vectors before converting scalar types.

### Reward details

A `RewardBreakdown` describes one slot. The normalization below applies to `score()` and `finish()`.

| Field | Type | Default when scoring |
| --- | --- | --- |
| `total`, `progress` | `float` each | The slot's score. |
| `success`, `goal_success` | `bool` each | The slot's `goal_success`. |
| `task_name`, `mode` | `str` each | Optional task and reward mode. |
| `terminal_reason` | `TerminalReason` or `None` | Optional reason for stopping. |

If the breakdown is missing, `BaseEnv` constructs fresh entries. An intermediate `score()` also uses these defaults for a length mismatch. At `finish()`, a supplied breakdown must contain one mapping per slot so normalization cannot discard a reported simulator crash.

`TerminalReason` can be `"success"`, `"timeout"`, `"unstable"`, `"violation"`, `"failed"`, `"finished"`, `"aborted"` or `"sim_crash"`. A slot still running can have a reason of `None`.

### `finish()`

```text
finish(*, session_id: str | None = None, batch_id: str | None = None) -> FinishResult
_on_finish(session_id: str, *, batch_id: str | None = None) -> dict[str, Any]
```

Requires an active batch. The default hook calls `_on_score(session_id, batch_id=batch_id, final_check=True)`. A custom hook can finalize recordings and return the score fields together with artifacts. `BaseEnv` applies [score normalization](#score), performs the final check, fills missing summary values and ends the batch.

For final results, omitted `dones` and `step_counts` come from the episode's last confirmed control step. Explicit values remain available for consistency checks. A `sim_crash` terminal reason makes the rollout ineligible for scoring. A normal task failure can still earn zero.

| Additional output | Type | Meaning |
| --- | --- | --- |
| `summary.num_envs` | `int` | Defaults to the number of scores. |
| `summary.mean_score` | `float` | Mean of the slot scores, or `0.0` if empty. |
| `summary.success_rate` | `float` | Count of successful slots divided by the number of scores, or `0.0` if empty. |
| `summary.by_task` | `dict[str, dict[str, Any]]` | Optional Provider-supplied aggregates keyed by task. |
| `artifacts`, `video_paths` | `dict[str, Any]`, `list[str]` | Optional output metadata and recording paths. |

`summary` is a `FinishSummary` dictionary. For a successful one-slot slider run, `report["summary"]` is `{"num_envs": 1, "mean_score": 1.0, "success_rate": 1.0}`. Call `reset()` to try again or `close_session()` to release the reservation.

### `abort()`

```text
abort(*, reason: str = "", session_id: str | None = None,
      batch_id: str | None = None) -> AbortResult

_on_abort(session_id: str, *, batch_id: str | None = None,
          reason: str = "") -> dict[str, Any]
```

Discards the attempt without producing a score. An active session is required. If a batch exists, `BaseEnv` signals cancellation before waiting for the write lock. The hook receives the reason string and the supplied or active batch ID. With a session but no batch, the local default permits `batch_id=None`.

For `env.abort(reason="operator stop")` the default result is shown below. `ok` is a boolean, `aborted_batch_id` is a string or `None`, `terminal_reason` is a `TerminalReason` and `reason` echoes the input.

```text
{
    "ok": True, "aborted_batch_id": "batch-…",
    "terminal_reason": "aborted", "reason": "operator stop"
}
```

A custom hook supplies the whole result. On return the batch has ended. The session can be reused with `reset()`.

## Release resources

### `close_session()`

```text
close_session(session_id: str | None = None) -> CloseSessionResult
_on_close_session(session_id: str) -> dict[str, Any]
```

Pass the active session ID or omit it. The hook releases per-session resources. `BaseEnv` fills missing fields with `{"ok": True, "session_id": sid}` (`bool` and `str`). A successful close clears the batch and [session properties](#session-properties) and allows a new `create_session()`. An explicit `ok=False` keeps the session available for a cleanup retry. Finish first if you need a report.

### `close()`

```text
close() -> None
_on_close() -> None
```

Takes no arguments. On the first call, `BaseEnv` marks the environment closed, calls `_on_close_session(sid)` if needed, clears session state and calls `_on_close()` for shared resources. Both the hook and the public method return `None`. Further `close()` calls do nothing.

### Construction and context management

| Interface | Input | Output and behavior |
| --- | --- | --- |
| `BaseEnv.__init__()` | No arguments beyond `self` | Initializes lifecycle state and returns `None`. Subclasses with a constructor call `super().__init__()`. |
| `open_source(factory, *args, **kwargs)` | Concrete `BaseEnv` subclass and its constructor arguments | Returns `factory(*args, **kwargs)` in the current process. |
| `__enter__()` | No arguments beyond `self` | Returns the environment itself. |
| `__exit__(exc_type, exc, tb)` | Exception type, value and traceback, all `None` on a normal exit | Calls `close()` and returns `None`. Exceptions propagate. |

Use `with open_source(EnvClass) as env:` for local cleanup. With a remote service, `close_session()` releases the reservation and closing the RPC client disconnects it. A managed `open_docker` context also removes its container on exit. See [RPC and Docker examples](../demos/consumer/README.md#connect-to-an-environment).

## Errors

Catch `SandboxError` and inspect `exc.code` (an `ErrorCode`), `exc.message` and `exc.details`. Providers should raise a specific error before applying invalid inputs. Local Python argument conversion can also raise `TypeError` or `ValueError`.

| Error | Typical cause | What to check |
| --- | --- | --- |
| `INVALID_FRAME` | Missing task, duplicate session option or malformed sensor settings | Check argument names and use boolean sensor flags. |
| `TASK_NOT_FOUND`, `CAPACITY_EXCEEDED` | Unknown task or too many slots | Read `task_ids` and `max_slots`. |
| `SLOT_BUSY` | Another session is active | Release your own session or choose a free instance. |
| `SESSION_NOT_FOUND` | Missing or mismatched session, or environment already closed | Use the current session or open a fresh environment. |
| `STALE_EPISODE` | No current batch, old batch ID or expired episode | Check the last reset, finish or abort. A candidate needs a fresh link after a reset. |
| `INVALID_ACTION` | Invalid slot IDs, wrong action count, missing field, flat vector, bad shape or invalid value | Match each action to its slot ID and that slot's `action_spec`. |
| `UNSUPPORTED_OPERATION` | Missing a required running slot, unsupported RPC selection, unavailable sensor, reward mode or optional hook | Check `capabilities()`, [RPC compatibility](#take_action) and the Provider's supported combinations. |

For training, inspect `fault_owner`, `retryable` and `has_valid_reward` before using a failed rollout. See [error definitions](../src/robosandbox_api/base_env/errors.py) and [parallel rollouts](../demos/consumer/rl/parallel_rollouts.py).

- **Timeouts & cancellation**: Dispatched `take_action` / `take_action_chunk` calls that hit `TIMEOUT` or `ENV_TIMEOUT` report `retryable=False` because the robot may already have moved; pre-dispatch timeouts (`sim_lock` or `hung_operation`) remain `retryable=True`. Cancelling an async action before it starts prevents execution (0 steps); cancelling an already-transmitted action preserves late replies on `AsyncSessionLink`.
- **`AsyncPodPool`**: Rejects duplicate Pod URLs at construction, reuses a single-slot session only when `(task_name, env_cfg_type, image_encoding, max_steps)` matches, fails over across Pods on retryable/timeout faults, and requires a confirmed terminal step with matching final counts for a valid reward. Closing the pool wakes waiting borrowers, stops new leases, and retries pending session releases.

## Robot Data Format v2.0

This is the full vocabulary shared by observations, actions, specs and recordings. Providers choose the parts and fields their hardware and controller support and declare them in [`metadata`](#specs). Consumers read the declarations from [`task_specs`](#taskspec), [`get_doc()`](#get_doc) or [`get_robot_description()`](#get_robot_description).

The RPC `protocol_version` (`"3.0"`) and the data's `data_format_version` (`"v2.0"`) are independent.

[Tree](#data-tree) · [Parts and fields](#parts-and-fields) · [Conventions](#conventions) · [Robot types](#choose-a-robot-type) · [Examples](#single-arm-provider-example)

### Data tree

The tree shows one recorded episode. Online data omits the time axis, so `state/left_arm/joint_state` is `(J,)` in an observation and `(T, J)` in a recording. Each part defines its own dimensions, and parts the robot lacks are omitted.

- Marks: **[req]** required, **[cfg]** used when the robot configuration or control mode has it, **[opt]** optional, **[low]** low priority.
- Axes: `T` state frames, `A` action frames, `V` image frames, `J` joint-state dimension, `U` control dimension, `F` fingertips, `M` physical joints, `R` contact regions, `N` objects, `D` distortion coefficients.

```text
/
├── data_format_version         str                [req] "v2.0"
├── instruction                 str                [opt] task instruction
│
├── metadata/                                      [req] static configuration of the episode
│   ├── frequency_hz            float64            [opt] sampling rate, Hz
│   ├── physics_dt_s            float64            [cfg] simulation physics step, s
│   ├── decimation              int32              [cfg] physics steps per control step
│   ├── robot_spec              JSON               [req] structure, parts, joint names and order, reference origin
│   ├── state_spec              JSON               [req] dimensions, units, frames and sources of state/
│   ├── action_spec             JSON               [cfg] dimensions, modes and frames of action/
│   └── camera_spec/{cam_name}/
│       ├── sensor_type         str                [cfg] camera / visuotactile
│       ├── shape               int32[3]           [req] [H, W, C]
│       ├── mount_link          str                [opt] link the sensor is mounted on
│       ├── reference_color     uint8[H,W,3]       [low] visuotactile reference image without contact
│       ├── distortion_model    str                [opt] distortion model
│       └── distortion_coefficients float64[D]     [opt] distortion coefficients
│
├── time/
│   ├── timestamp_ns            int64[T]           [req] state timestamp
│   ├── action_timestamp_ns     int64[A]           [cfg] action timestamp
│   ├── sim_step                int64[T]           [cfg] simulation step index
│   └── sim_time_s              float64[T]         [low] simulation time, s
│
├── vision/{cam_name}/                             [opt] camera and visuotactile data
│   ├── timestamp_ns            int64[V]           [opt] capture timestamp of this sensor
│   ├── color                   uint8[V,H,W,3]     [cfg] RGB image, JPEG or MP4 in a recording
│   ├── depth                   float32[V,H,W]     [opt] depth, m, simulated or estimated
│   ├── approximate_depth       uint16[V,H,W]      [low] quantized depth, mm
│   ├── intrinsics              float64[V,3,3]     [opt] camera intrinsics
│   ├── extrinsics              float64[V,4,4]     [opt] camera extrinsics, T_base_cam
│   ├── displacement_px         float32[V,H,W,2]   [low] visuotactile pixel displacement
│   └── indentation             float32[V,H,W]     [low] visuotactile surface indentation, m
│
├── state/                                         [req] robot readings
│   ├── {left_,right_,""}arm/
│   │   ├── joint_state         float64[T,J]       [cfg] joint positions, rad / m
│   │   ├── joint_vel           float64[T,J]       [low] joint velocities
│   │   ├── joint_effort        float64[T,J]       [low] joint torques or forces
│   │   ├── ee_pose             float64[T,7]       [opt] end flange pose
│   │   ├── tcp_pose            float64[T,7]       [opt] tool center point pose
│   │   └── ee_wrench           float64[T,6]       [low] end-effector force and torque
│   ├── {left_,right_,""}ee/
│   │   ├── joint_state         float64[T,J]       [cfg] gripper: [0, 1]; dexterous hand: rad
│   │   ├── joint_vel           float64[T,J]       [low] joint velocities
│   │   ├── joint_pos           float64[T,M,3]     [low] position of each physical joint origin
│   │   ├── fingertip_pose      float64[T,F,7]     [opt] fingertip poses
│   │   ├── contact             bool[T,R]          [opt] contact state per region
│   │   └── normal_force        float64[T,R]       [low] normal contact force, N
│   ├── base/
│   │   ├── pose                float64[T,7]       [opt] chassis or pelvis pose in odom
│   │   └── twist               float64[T,6]       [low] body linear and angular velocity
│   ├── torso/
│   │   ├── joint_state         float64[T,J]       [opt] torso joint positions
│   │   ├── pose                float64[T,7]       [opt] torso pose
│   │   ├── lift                float64[T,1]       [opt] lift travel, m
│   │   └── pitch               float64[T,1]       [opt] forward pitch, rad
│   ├── head/
│   │   ├── joint_state         float64[T,J]       [opt] head joint positions
│   │   └── pose                float64[T,7]       [opt] head pose
│   ├── {left_,right_}leg/
│   │   └── joint_state         float64[T,J]       [opt] leg joint positions
│   └── {left_,right_}foot/
│       ├── ee_pose             float64[T,7]       [opt] foot pose
│       └── contact             bool[T,1]          [opt] foot ground contact
│
├── action/                                        [cfg] policy or teleoperation targets
│   ├── {left_,right_,""}arm/
│   │   ├── joint_state         float64[A,U]       [cfg] joint position targets
│   │   ├── ee_pose             float64[A,7]       [cfg] end flange pose target
│   │   └── tcp_pose            float64[A,7]       [cfg] tool center point pose target
│   ├── {left_,right_,""}ee/
│   │   └── joint_state         float64[A,U]       [cfg] gripper: [0, 1]; dexterous hand: rad
│   ├── base/
│   │   ├── pose                float64[A,7]       [cfg] pose target or increment
│   │   └── twist               float64[A,K]       [cfg] velocity target, K = 2, 3 or 6
│   ├── torso/
│   │   ├── joint_state         float64[A,U]       [cfg] joint position targets
│   │   ├── pose                float64[A,7]       [cfg] torso pose target
│   │   ├── lift                float64[A,1]       [cfg] lift travel target, m
│   │   └── pitch               float64[A,1]       [cfg] forward pitch target, rad
│   ├── head/
│   │   ├── joint_state         float64[A,U]       [cfg] joint position targets
│   │   └── pose                float64[A,7]       [cfg] head pose target
│   ├── {left_,right_}leg/
│   │   └── joint_state         float64[A,U]       [cfg] leg joint position targets
│   └── {left_,right_}foot/
│       └── ee_pose             float64[A,7]       [cfg] foot pose target
│
├── privileged_info/                               [opt] simulation truth
│   ├── vision/{cam_name}/gt_depth float32[V,H,W]  [opt] ground-truth depth
│   ├── object_ids              str[N]             [cfg] object names in order
│   └── object_poses            float64[T,N,7]     [opt] ground-truth object poses in env
│
└── extensions/                                    [low] system identification, low-level control, non-imaging touch
```

Cameras are named `cam_head`, `cam_chest`, `cam_top`, `cam_third_view` and `cam_{side}wrist`. Visuotactile sensors are `cam_{side}tactile_pad_0`, `cam_{side}tactile_pad_1` and `cam_{side}tactile_{thumb,index,middle,ring,little,palm}`, where `{side}` is empty, `left_` or `right_`.

### Parts and fields

`arm` and `ee` take an optional `left_` or `right_` prefix. `leg` and `foot` require one. `base`, `torso` and `head` have none. `action_spec` declares only action fields from the [tree](#data-tree), because a [candidate](#candidate-access) must be able to send every one. `state_spec` may describe other readings for full clients, and a candidate never receives them.

`joint_state` is a position vector in the order of `names`, in rad for revolute and m for prismatic joints. A gripper's `ee/joint_state` is one normalized opening and a dexterous hand's is one angle per finger joint. `ee/joint_pos` lists the origins of the hand's `M` physical joints, which can differ from its `J` controlled joints. `base/pose` is the chassis or pelvis pose relative to the first frame. Each action field declares `mode`: an `absolute` target, a `delta` from the current value or a `velocity`.

### Conventions

- `pose` = `[x, y, z, qw, qx, qy, qz]`, `twist` = `[vx, vy, vz, wx, wy, wz]` and `wrench` = `[fx, fy, fz, tx, ty, tz]`. Units are SI unless a field states otherwise.
- Part poses default to `base`. `base/pose` defaults to `odom` and `base/twist` to the base axes. `state_spec` and `action_spec` state the frame of each field. A `base` value is measured from `robot_spec.base_link`, or from the field's `reference_link`, such as an arm's own base.
- Each part configures its actions independently as `absolute`, `delta` or `velocity` through `mode` in `action_spec`.
- Grippers use `joint_state` with 0 closed and 1 fully open. Dexterous hands use `joint_state` in rad.
- Camera `extrinsics` is `T_base_cam`, the camera pose in `base`, or relative to `camera_spec[cam].reference_link` when declared, with the OpenCV axes of `intrinsics`: x right, y down, z forward. `intrinsics` is the 3x3 pinhole matrix.

| Frame | Origin and axes |
| --- | --- |
| `env` | Fixed origin of the current task environment |
| `odom` | Fixed horizontal frame set by the base position in the first frame |
| `base` | Current origin of `robot_spec.base_link`, moving with the robot |
| `heading` | Current base origin, rotating only with the base yaw |
| `ee` | End flange origin of an arm |
| `tcp` | Tool center point, where the tool acts |
| `camera` | Optical center of a camera |

**Timing.** `metadata` records `frequency_hz`, `physics_dt_s` and `decimation`, with `frequency_hz = 1 / (physics_dt_s * decimation)`. Each frame records `time/timestamp_ns`, and simulators add `sim_step` (physics steps since reset) and `sim_time_s`. A recording at every physics step sets `decimation = 1`. Controller-side logs such as actuator commands for system identification belong under `extensions/` with Provider-defined names.

### Choose a robot type

The outer list in [`take_action([action])`](#take_action) selects slots. Each action holds the fields of the slot's `action_spec`.

| Robot | Typical state | Typical actions |
| --- | --- | --- |
| Fixed arm with a gripper | `arm/joint_state`, `arm/ee_pose`, `ee/joint_state` | `arm/joint_state` or `arm/ee_pose`, plus `ee/joint_state` |
| Two arms with grippers or hands | `left_arm/*`, `right_arm/*`, `left_ee/joint_state`, `right_ee/joint_state` | Joint or pose targets per arm, plus an opening per gripper or one angle per hand joint |
| Wheeled or rail-mounted robot | `base/pose` in `odom`, `base/twist`, plus arm, `torso` and `head` readings | `base/twist`, plus arm, `torso` or `head` targets |
| Humanoid | `joint_state` of each part, the pelvis as `base/pose`, `left_foot/ee_pose` and `left_foot/contact` | Full-body `joint_state` targets, including `left_leg` and `right_leg` |

**Evaluation access.** Apply the [candidate access rules](#candidate-access) before exposing a field through `exam_view` or `link_session`. Recording a field gives no permission to share it.

### Single-arm Provider example

Suppose a new robot has six rotary arm joints and a parallel gripper with two coupled fingers. The policy sends six angles and one opening, so the complete action has **seven** values. A Provider declares those fields with the builders.

```python
from robosandbox_api import action_dim, gripper_spec, joint_spec, pose_spec

joints = [f"joint{i}" for i in range(1, 7)]
metadata = {
    "frequency_hz": 25.0,
    "physics_dt_s": 0.004,
    "decimation": 10,
    "robot_spec": {
        "name": "my_arm",
        "embodiment": "single_arm",
        "is_mobile": False,
        "base_link": "base_link",
        "parts": {
            "arm": {"kind": "arm", "joint_names": joints, "joint_dim": 6,
                    "base_link": "base_link", "ee_link": "link6"},
            "ee": {"kind": "gripper", "joint_names": ["finger_left", "finger_right"], "control_dim": 1},
        },
    },
    "state_spec": {
        "arm": {
            "joint_state": joint_spec(joints, source="measured"),
            "ee_pose": pose_spec("base", source="estimated"),
        },
        "ee": {"joint_state": gripper_spec(source="measured")},
    },
    "action_spec": {
        "arm": {"joint_state": joint_spec(joints, mode="absolute", bounds=[-3.14, 3.14])},
        "ee": {"joint_state": gripper_spec(mode="absolute")},
    },
    "camera_spec": {
        "cam_head": {"sensor_type": "camera", "shape": [480, 640, 3]},
        "cam_wrist": {
            "sensor_type": "camera", "shape": [480, 640, 3], "mount_link": "wrist_camera_link",
        },
    },
}
assert action_dim(metadata["action_spec"]) == 7
```

Include this dictionary as `metadata` in each slot's [`TaskSpec`](#taskspec) returned by `_on_create_session`. In `_on_take_action`, call `check_action(actions[i], action_spec)` and expand the opening into two calibrated finger targets. The format describes the action. The Provider implements the conversion.

### Dual-arm replay example

A recording in this format replays path by path when joint names, units and frames match the destination. Otherwise map each component by name. The sample below stores both arms in one vector, **right arm first**, and the [mock robot](../demos/provider/mock_robot.py) expects separate arms. Run it from the repository root.

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import open_source

# One recorded frame: both arms in one vector with its joint names, plus two openings.
names = [f"right_joint{i}" for i in range(1, 7)] + [f"left_joint{i}" for i in range(1, 7)]
targets = dict(zip(names, [0.1] * 6 + [-0.2] * 6))
openings = {"left_ee": [0.8], "right_ee": [0.3]}

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks="align_blocks", num_envs=1)
    try:
        env.reset()
        action = {
            part: {"joint_state": openings.get(part) or [targets[n] for n in fields["joint_state"]["names"]]}
            for part, fields in env.action_spec.items()
        }
        result = env.take_action([action])
        print(result["step_counts"])  # [1]
        env.finish()
    finally:
        env.close_session()
```

The left arm receives six targets of −0.2 rad and the right arm receives six of 0.1 rad. The mock environment counts the step without simulating joint motion. A real replay also needs the recording's timing and the destination controller's limits. When the recorded vector already follows the destination's spec order, `unflatten_action(vector, env.action_spec)` builds the action directly.

[Back to the method index](#baseenv-api-reference) · [Provider tutorial](provider-guide.md) · [Consumer guide](consumer-guide.md) · [Repository home](../README.md)
