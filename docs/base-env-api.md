# BaseEnv API reference

The [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) defines the public methods **environment consumers** call across local Python, RPC and Docker. **Environment providers** subclass [`BaseEnv`](../src/robosandbox_api/base_env/source.py) and implement the six methods marked **required**. Each section shows what the caller sends, what the Provider receives and which fields the base class supplies.

[Call order](#call-order) · [Slot order](#slot-order) · [Data formats](#data-formats) · [Robot Data Format v2.0](#robot-data-format-v20) · [Session properties](#session-properties) · [Two-slot example](#two-slot-example) · [Errors](#errors)

| Consumer call | Provider method | Result |
| --- | --- | --- |
| [`health()`](#health) | `_on_health` | `HealthStatus` |
| [`capabilities()`](#capabilities) | **Required** · `capabilities` | `Capabilities` |
| [`describe_task()`](#describe_task) | **Required** · `describe_task` | `TaskSpec` |
| [`get_robot_description()`](#get_robot_description) | `_on_get_robot_description` | `RobotDescription` |
| [`get_doc()`](#get_doc) | `_on_get_doc` | `str` |
| [`create_session()`](#create_session) | **Required** · `_on_create_session` | `CreateSessionResult` |
| [`reset()`](#reset) | **Required** · `_on_reset` | `ResetResult` |
| [`step()`](#step) | **Required** · `_on_step` | `StepResult` |
| [`step_chunk()`](#step_chunk) | `_on_step_chunk` | `StepChunkResult` |
| [`observe()`](#observe) | `_on_observe` | `ObserveResult` |
| [`cancel_chunk()`](#cancel_chunk) | Built in · check [`is_cancel_requested()`](#is_cancel_requested) | `CancelChunkResult` |
| [`score()`](#score) | **Required** · `_on_score` | `ScoreResult` |
| [`finish()`](#finish) | `_on_finish` delegates to `_on_score` by default | `FinishResult` |
| [`abort()`](#abort) | `_on_abort` | `AbortResult` |
| [`close_session()`](#close_session) | `_on_close_session` | `CloseSessionResult` |
| [`close()`](#close) | `_on_close` | `None` |

For a first implementation, follow the [Provider tutorial](provider-guide.md). To run a policy, start with the [Consumer guide](consumer-guide.md).

## Call order

```text
health() / capabilities() / describe_task()      inspect before reserving slots
get_doc() / get_robot_description()              read the formats, calls and robot
create_session()                                 reserve slots
    reset()                                      start a batch
        step() / step_chunk()                    advance the robots
        observe() / score()                      inspect without advancing
    finish() or abort()                          end the batch
    reset() …                                    optionally reuse the session
close_session()                                  release the slots
close()                                          shut down this environment
```

A **session** reserves slots. A **slot** runs one copy of a task. An **episode** is one attempt in that slot. A **batch** groups the attempts being controlled together. A slot reporting `done` can still be scored. The batch stays open until you finish, abort, reset or release it.

| Identifier | Where to read it | How to use it |
| --- | --- | --- |
| `session_id: str` | `create_session()` or `env.session_id` | Select the active reservation. Omit it to use the current session. |
| `batch_id: str` | `reset()` | Pass it to guard against acting on a different batch. Omit it to use the current batch. A partial reset can reuse it. |
| `episode_id: str` | `reset()` | Identifies this reset, even when the batch ID is reused. Every reset invalidates previous session links. Public `BaseEnv` methods take no `episode_id` argument. |

**Reading the signatures.** The signatures omit `self`. Parameters after `*` are keyword-only. In hooks, `session_id` is the resolved string and `batch_id` is a string when a batch is active. Hooks return ordinary dictionaries unless specified otherwise. The [Python result types](../src/robosandbox_api/base_env/types.py) use `TypedDict(total=False)`. The tables distinguish Provider fields from values supplied by `BaseEnv`. Check optional keys with `.get()`.

This reference describes the full environment. [Candidate access](#candidate-access) exposes a smaller set of operations and fields. The [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) also defines the client interface for RPC and Docker. Hook behavior here refers to local `BaseEnv`.

### Slot order

Let `N` be the number of slots, `M` the number selected by a reset or observation, `K` the number of requested steps in a chunk and `D` the action dimension for one slot. Slot IDs start at zero.

| Value | Indexing | Example |
| --- | --- | --- |
| `step(actions)` | `actions[slot]` | `[a, b]` sends one action to each of two slots. |
| `step_chunk(action_chunks)` | `action_chunks[slot][time]` | `[[a0, a1, a2], [b0, b1, b2]]` sends three steps to each slot. |
| `intermediate_observations` | `[time][slot]` | `[2][1]` is the frame for slot 1 after the third step. |
| `reset(env_ids=[2, 0])` or `observe(env_ids=[2, 0])` | `observations[position]` | The first entry is slot 2 and the second is slot 0. A subsequent `step` still uses all `N` slots in session order. |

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

Takes no arguments. Implement this method directly. The [slider](../demos/provider/reach_target.py) returns `{"api_version": "3.0", "task_ids": ["reach_target"], "max_slots": 1}`. Advertise only features the adapter can honor. Consumers can use `caps.get("supports_observe", False)` to check a feature.

| Output | Type | Meaning |
| --- | --- | --- |
| `task_ids`, `max_slots` | `list[str]`, `int` | Task names accepted by `describe_task` and the slot limit. |
| `available_env_cfgs`, `default_env_cfg_type` | `list[str]`, `str` or `None` | Robot or environment configurations and the default selection. |
| `api_version`, `protocol_version`, `server_instance_id` | `str` each | API version, transport version and server identity when provided. |
| `preloaded_task`, `active_session_id` | `str` or `None` each | Preloaded task and active reservation, if any. |
| `reset_mode` | `str` | Provider description of reset behavior. |
| `supports_heterogeneous_tasks`, `supports_independent_reset`, `supports_auto_reset` | `bool` each | Mix tasks, reset selected slots or start a new attempt automatically. |
| `supports_partial_score` | `bool` | The benchmark can report partial credit. |
| `supports_action_chunk`, `supports_cancel_chunk`, `supports_observe` | `bool` each | Execute sequences, interrupt them or read a live snapshot. |
| `supports_depth`, `supports_camera_meta` | `bool` each | Support for depth and camera calibration capture. |
| `supports_video_recording`, `supports_seed_layout` | `bool` each | Recording and seed/layout selection at reset. |
| `supported_reward_modes` | `list[str]` | Supported subset of `"progress_delta"`, `"progress"` and `"sparse"`, in default preference order. |
| `supported_image_encodings` | `list[str]` | Supported subset of `"raw"` and `"jpeg"`. |

### `describe_task()`

```text
describe_task(task_name: str, env_cfg_type: str | None = None,
              *, action_type: ActionType | None = None) -> TaskSpec
```

Implement this method directly. Pass a `task_name` from `task_ids`, an optional robot configuration and an optional control mode (`"joint"` or `"ee"` for end-effector control). With `action_type=None` the Provider selects its default. Use the same configuration and mode when creating the session.

| Output | Type | Meaning |
| --- | --- | --- |
| `data_format_version` | `str` | `DATA_FORMAT_VERSION`, currently `"v2.0"`. |
| `task_name`, `task_id`, `instruction` | `str` each | Task name, identifier and public goal. |
| `max_steps` | `int` | Default control-step budget. |
| `action_type`, `action_types` | `ActionType`, `list[ActionType]` | Control mode described by `metadata.action_spec` and the modes the task supports. |
| `metadata` | `EpisodeMetadata` | Timing, `robot_spec`, `state_spec`, `action_spec` and `camera_spec` for this slot. See [specs](#specs). |
| `extensions` | `dict[str, Any]` | Optional Provider-specific data. Candidates never receive it. |

Run `python demos/consumer/basic/inspect_task.py` to compare the two action modes of the [mock robot](../demos/provider/mock_robot.py). A Provider can raise `TASK_NOT_FOUND` for an unknown task or `UNSUPPORTED_OPERATION` for a configuration it cannot run.

### `get_robot_description()`

```text
get_robot_description(env_cfg_type: str | None = None) -> RobotDescription
_on_get_robot_description(spec: TaskSpec, env_cfg_type: str | None) -> dict[str, Any]
```

Describes the robot of the active session, or the robot of `env_cfg_type` using the first advertised task. The default hook builds the result from the slot's `metadata`. Adapters override it to add a parsed URDF.

| Output | Type | Meaning |
| --- | --- | --- |
| `name`, `embodiment`, `is_mobile`, `base_link` | `str`, `str`, `bool`, `str` | Copied from `robot_spec`. `base_link` anchors the `base` frame and is `env` for a robot of separately mounted parts. |
| `parts` | `dict[str, PartSpec]` | Per part: `kind`, `joint_names` in vector order, `base_link`, `ee_link` and `tcp_link`. |
| `camera_links` | `dict[str, str]` | Camera name to the link it is mounted on, from `camera_spec[cam].mount_link`. |
| `control_mapping` | `list[ControlMapping]` | One row per state or action path: `path`, `part`, `field`, `in_state`, `in_action`, component `names`, the part's `joints`, the pose `link`, `frame`, `reference_link`, `unit` and action `mode`. Component `i` of a vector belongs to `names[i]`. |
| `urdf` | `UrdfInfo` | Optional `file`, `robot_name`, `root_link`, `links` and `joints` with type, parent, child, axis, origin, limits and mimic relations. `parse_urdf(path)` builds it. |

### `get_doc()`

```text
get_doc(task_name: str | None = None, env_cfg_type: str | None = None,
        *, action_type: ActionType | None = None) -> str
_on_get_doc(task_specs: list[TaskSpec], robot: RobotDescription | None) -> str
```

Returns Markdown that explains every observation and action field with its shape, dtype, unit, frame, source or mode, an example action, the robot and control mapping, the conventions and the calls this environment supports. With `task_name` it documents that task. Otherwise it documents the active session or lists the tasks. Adapters override the hook to append benchmark notes through `render_doc(..., notes=...)`.

## Data formats

Observations, actions and specs follow **Robot Data Format v2.0** (`DATA_FORMAT_VERSION = "v2.0"`). One path names a value everywhere. `state/left_arm/joint_state` is `obs["state"]["left_arm"]["joint_state"]`, it is described by `task_spec["metadata"]["state_spec"]["left_arm"]["joint_state"]` and a recording stores it under the same path. Online data has no time axis. Parts the robot lacks are omitted. The [format reference](#robot-data-format-v20) lists every part and field.

### Observation

`reset`, `step`, `observe` and `step_chunk` return `observations: list[Observation]`. One slider observation after its first move is `{"data_format_version": "v2.0", "time": {"timestamp_ns": …}, "state": {"arm": {"joint_state": [0.01]}}}`.

| `Observation` field | Type | Meaning |
| --- | --- | --- |
| `data_format_version`, `instruction` | `str` each | Format version and the current instruction. The instruction can depend on the selected layout. |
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
| `action_spec` | `dict[str, dict[str, ActionFieldSpec]]` | The fields of one action in the session's `action_type`, in declaration order. |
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

An action for one slot maps parts to fields: `{"left_arm": {"joint_state": [...]}, "left_ee": {"joint_state": [1.0]}}`. Every field in the slot's `action_spec` is required. Flat vectors, flat keys such as `left_arm_joint_state`, unknown parts or fields, wrong sizes and non-finite values raise `INVALID_ACTION`. Providers validate with `check_action(action, action_spec)`, which returns `float64` arrays in spec order. Bounds are left to the Provider. Other encodings that a Provider may also accept are not portable.

An absolute action field and the state field at the same path share shape, unit and frame, so a reading can be sent back as a target.

| Helper | Use |
| --- | --- |
| `hold_action(obs, action_spec)` | Keep the robot where it is. Absolute fields copy the reading at the same path. Delta and velocity fields are zero, and a pose increment keeps the identity rotation. Raises `ValueError` when a reading is missing. |
| `flatten_action(action, spec)`, `unflatten_action(vector, spec)`, `action_dim(spec)` | Convert between an action and a `float64` vector in spec order. |
| `iter_fields(spec)`, `get_field(data, path)` | Walk `(part, field, field_spec)` in order, or read `"state/left_arm/joint_state"`. |

The slider takes one `arm/joint_state` value in meters (`mode="delta"`), such as `{"arm": {"joint_state": [0.01]}}`, `[0.0]` or `[-0.01]`. The mock robot's joint mode has two six-value arms and two one-value grippers (`action_dim == 14`). Its end-effector mode has two seven-value poses and the same grippers (`16`).

**Check the frame before replaying a pose.** Both bundled adapters report and accept poses and camera extrinsics in `base`. [RoboDojo](../adapters/robodojo/env.py) measures them from each parallel environment's origin, so its `base_link` is `env`. [RoboTwin](../adapters/robotwin/env.py) measures them from the root link of a robot built as one body, and from the world origin for two separately mounted arms. A matching path and size alone cannot establish that the same numbers describe the same pose.

### Candidate access

The tables on this page describe the full environment controlled by the examiner. A candidate joins an existing fixed-length episode through [`exam_view` or `link_session`](session-access.md). On the link, `get_obs()` copies the last delivered observations and `observe()` asks the Provider for a current snapshot. `get_doc()` and `get_robot_description(slot=0)` describe what the link can see.

- **Providers** declare `robot_spec.is_mobile` and each state field's `frame` and `source`. A slot that does not declare `is_mobile` counts as mobile once its specs or frames contain a `base` part. Mark readings derived from simulation truth with `source="ground_truth"` or `privileged=True`, and put simulator-only data under `privileged_info` or `extensions`.
- **Examiners** select cameras through the benchmark configuration. Depth and calibration must be available on the robot, collected by the session and granted to the candidate.
- **Candidates** receive `state/{part}/{field}` only when the slot's `state_spec` declares it with a standard part and field name, it is not privileged and its source is not `ground_truth`. On a mobile robot only fields in `odom`, `base`, `heading`, `ee`, `tcp` or `camera` pass, because a pose fixed to the scene reveals where the robot is. A field measured from `env` is withheld as well: one whose `reference_link` is `env`, or a `base` value when `robot_spec.base_link` is `env`. A pose without a `frame` is in its [default frame](#conventions). Links of a mobile robot also never receive camera `extrinsics`, because the pose of a scene camera relative to the moving base reveals the base's motion. Frames carry `instruction`, `time`, and per camera `color`, timestamps and tactile fields, plus depth and calibration when granted.

The [shared policy](../src/robosandbox_api/access/policy.py) applies these rules to the initial snapshot, later frames, intermediate frames, `infos[i]["final_observation"]` and each slot's `TaskSpec`. `privileged_info`, `extensions`, seeds, rewards, scores, success flags and terminal reasons stay with the examiner.

## Reserve slots

### `create_session()`

```text
create_session(
    *, tasks=None, task_name=None, env_cfg_type=None, num_envs=None,
    sensors=None, action_type="joint", reward_mode=None,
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
| `action_type` | `ActionType` | `"joint"` by default or `"ee"`. |
| `reward_mode` | `RewardMode` | One of `supported_reward_modes`. If omitted, the first advertised mode is used. If none are advertised the key is absent. |
| `image_encoding`, `jpeg_quality` | `ImageEncoding`, `int` | `"raw"` or `"jpeg"` and the requested JPEG quality, default `95`. |
| `max_steps` | `int`, `Sequence[int]` or `Mapping[str, int]` | One limit, a list in slot order or a dictionary keyed by task name. Providers can support a subset of these forms. |
| `auto_reset` | `bool` | If supported and enabled, the adapter starts another attempt when a slot ends. Default `False`. |
| `terminate_on_success` | `bool` | Default `False` records success and continues until a stopping condition. `True` asks the adapter to stop on success. |
| `output_subdir` | `str` | Optional output subdirectory for the Provider. |
| `force` | `bool` | `False` rejects an occupied session with `SLOT_BUSY`. `True` requests replacement. |
| `extra` | `Mapping[str, Any]` | Entries are merged into `params` at the top level. Duplicating an already populated key raises `INVALID_FRAME`. |

For example, `tasks="align_blocks", num_envs=2` requests two copies. On a Provider supporting mixed tasks, `tasks=["align_blocks", "cover_blocks"]` assigns one task to each slot. `tasks={"align_blocks": 2, "cover_blocks": 1}` requests three slots. Read `task_names` in the response to confirm the final order.

To collect depth and calibration, pass `sensors=SensorConfig(depth=True, calibration=True)`. `BaseEnv` checks both capability flags and any explicit reward mode before calling the hook. The Provider checks task names, slot capacity, control mode, encoding, reset support and limits. With `force=True` the hook may run without a preceding `_on_close_session`. Release old resources when replacing a session.

<details>
<summary><strong>Follow one create_session call from the Consumer to the Provider</strong></summary>

The Consumer calls `env.create_session(tasks="reach_target", terminate_on_success=True)`. The slider's `_on_create_session(params)` receives this dictionary.

```text
{
    "tasks": "reach_target",
    "action_type": "joint",
    "sensors": {"calibration": False, "depth": False},
    "image_encoding": "raw",
    "jpeg_quality": 95,
    "auto_reset": False,
    "terminate_on_success": True,
    "force": False
}
```

The slider advertises no reward modes, so `reward_mode` is absent. The hook returns `{"task_names": ["reach_target"], "num_envs": 1, "task_spec": spec}`, where `spec` comes from `describe_task`. The Consumer also gets a generated `session_id`, the resolved `task_specs` and `action_spec`, and the session settings listed below.

</details>

**Output · `CreateSessionResult`**

| Field | Type | Supplied by |
| --- | --- | --- |
| `task_names`, `num_envs` | `list[str]`, `int` | Provider. Return one task name per slot and the actual count `N`. |
| `session_id` | `str` | Provider or generated by `BaseEnv` if absent. |
| `sensors`, `action_type` | `dict[str, bool]`, `ActionType` | Default to the resolved sensor settings and requested mode. |
| `auto_reset`, `terminate_on_success` | `bool` each | Default to the requested flags. |
| `task_specs`, `task_spec` | `list[TaskSpec]`, `TaskSpec` | Resolved below from the Provider's result. `BaseEnv` returns every slot in order. The singular form keeps the Provider's value and otherwise defaults to the first slot. |
| `action_spec` | `ActionSpec` | Set by `BaseEnv` to the first slot's `metadata.action_spec`. Providers declare action fields in each slot's `TaskSpec`, not here. |
| `max_steps_per_env` | `list[int]` | Optional effective limit for each slot. |
| `is_heterogeneous`, `supports_independent_reset` | `bool` each | Optional Provider flags for mixed tasks and partial resets. |
| `latency_ms` | `float` | Optional elapsed milliseconds. |

**How `BaseEnv` resolves missing specs**

1. Use a nonempty `task_specs` list, with one `TaskSpec` mapping per slot. Otherwise repeat `task_spec` across slots, or look up each distinct entry of `task_names` with `describe_task` and the session's `action_type`. A failed lookup can leave the session without specs.
2. Write the resolved slots into `task_specs` and set the session-level `action_spec` to the first slot's nonempty `metadata.action_spec`, replacing any values the Provider returned. `BaseEnv`, the RPC client and session links then report the same slots and spec. If an entry of `task_specs` is not a mapping, or a slot declares an action field outside the [format](#parts-and-fields), `create_session` closes the new session and raises `ValueError`. Skipping an entry would give later slots the wrong declarations.
3. For different robots or tasks, use `env.task_specs[i]["metadata"]["action_spec"]` for slot `i`. The session-level `action_spec` describes slot 0.

### Session properties

Read these attributes without parentheses. `finish()` and `abort()` leave them in place. `close_session()` and `close()` clear them.

| Property | During a session | Before creation or after release |
| --- | --- | --- |
| `env.session_id` | `str` | `None` |
| `env.action_type` | Requested `ActionType` | `None` |
| `env.action_spec` | Copy of slot 0's `ActionSpec` or `None` | `None` |
| `env.task_specs` | Tuple of copied `TaskSpec` dictionaries in slot order, empty if unresolved | `()` |

## Run a batch

### `reset()`

```text
reset(*, env_ids=None, seeds=None, layout_ids=None, max_steps=None,
      record_video=False, hard_reset=False, video_tag=None,
      session_id=None, batch_id=None) -> ResetResult

_on_reset(session_id: str, params: dict[str, Any]) -> dict[str, Any]
```

Requires a session. Call a full reset before stepping. A later reset can replace the current attempt. Use `finish()` first if you need its report.

| Consumer argument | Type | Hook input |
| --- | --- | --- |
| `session_id` | `str` or `None` | Resolved and passed separately from `params`. |
| `env_ids` | `Sequence[int]` | List of selected slot IDs. Omit for all slots. Check `supports_independent_reset` for a subset. |
| `seeds`, `layout_ids` | `Sequence[int]`, `Sequence[str \| int]` | Lists in selected slot order. Use one seed or layout ID per selected slot when supported. |
| `max_steps` | `int`, `Sequence[int]` or `Mapping[str, int]` | Per-attempt override, serialized as in [session creation](#create_session). |
| `record_video`, `hard_reset` | `bool` each | Always present. Request recording or a full simulator reinitialization if supported. |
| `video_tag` | `str` | Optional recording label. |
| `batch_id` | `str` or `None` | If supplied, forwarded in `params`. To use this ID the hook must return it. |

**Output · `ResetResult`**

| Field | Type | Meaning |
| --- | --- | --- |
| `observations` | `list[Observation]` | Provider returns `M` initial frames, in selected slot order. |
| `is_partial`, `env_ids` | `bool`, `list[int]` | For a subset, return `True` and the selected IDs in the same order as the frames. Absent `is_partial` is treated as a full reset. |
| `session_id`, `batch_id`, `episode_id` | `str` each | `BaseEnv` writes the active session ID and a fresh episode ID. It keeps a returned batch ID, otherwise reuses the active one for a partial reset or generates a new one. |
| `task_names`, `instructions` | `list[str]` each | Optional task names and instructions, one per reset slot. |
| `max_steps_per_env`, `seeds` | `list[int]` each | Optional effective limits and actual seeds. |
| `infos`, `latency_ms` | `list[dict[str, Any]]`, `float` | Optional per-slot details and total latency in milliseconds. |

The Provider clears counts, rewards and success state for the selected slots. `BaseEnv` merges a partial reset into its cached snapshot while returning just the hook's subset. It initializes missing counts and done flags internally. Consumers should read the initial state from `observations`.

For the slider, `env.reset()` calls `_on_reset(sid, {"record_video": False, "hard_reset": False})`. A full response looks like this, with IDs shortened.

```text
{
    "session_id": "sess-…", "batch_id": "batch-…", "episode_id": "…",
    "observations": [{"data_format_version": "v2.0", "time": {"timestamp_ns": …},
                      "state": {"arm": {"joint_state": [0.0]}}}]
}
```

### `step()`

```text
step(actions: Any, *, session_id: str | None = None,
     batch_id: str | None = None) -> StepResult

_on_step(session_id: str, actions: Any, *, batch_id: str | None = None) -> dict[str, Any]
```

Requires an active batch. Pass a list of `N` [actions](#actions), one per slot. `BaseEnv` forwards `actions` unchanged. Each action maps parts to fields, as declared by that slot's `action_spec`. RoboTwin expects a one-element outer list.

**Example** · After a reset, the slider call `env.step([{"arm": {"joint_state": [0.01]}}])` returns this `StepResult`.

```text
{
    "observations": [{"data_format_version": "v2.0", "time": {"timestamp_ns": …},
                      "state": {"arm": {"joint_state": [0.01]}}}],
    "step_counts": [1],
    "rewards": [0.0],
    "terminated": [False],
    "truncated": [False],
    "dones": [False]
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `observations` | `list[Observation]` | Frames after applying the actions. |
| `step_counts` | `list[int]` | Cumulative steps in each slot since its latest reset. |
| `rewards` | `list[float]` | Reward for this step. Read `score()` or `finish()` for the episode score. |
| `terminated`, `truncated` | `list[bool]` each | Task-level stop and external cutoff such as a step limit, respectively. The Provider sets these flags. |
| `dones` | `list[bool]` | Whether each attempt ended, usually `terminated[i] or truncated[i]`. Read `goal_success` separately when scoring. |
| `terminal_reasons` | `list[TerminalReason \| None]` | Optional stop reasons, one per slot. |
| `reward_breakdown` | `list[RewardBreakdown]` | Optional [reward details](#reward-details) for this step. |
| `infos` | `list[dict[str, Any]]` | Optional Provider details. When available, `infos[i]["final_observation"]` holds a terminal frame, for example before auto-reset. |
| `task_names`, `session_id`, `batch_id`, `latency_ms` | `list[str]`, `str`, `str`, `float` | Optional slot names, IDs and elapsed milliseconds. |

The hook supplies the step fields. `BaseEnv` updates its snapshot and returns a copy. It does not add IDs, calculate rewards or infer done flags for a step. Validate the slot count, then each active slot's action with `check_action` and your bounds before moving the robot. For a finished slot, follow the adapter's rules for placeholders such as `None`.

### `step_chunk()`

```text
step_chunk(action_chunks: Any, *, return_intermediate_obs: bool = False,
           session_id: str | None = None, batch_id: str | None = None) -> StepChunkResult

_on_step_chunk(session_id: str, action_chunks: Any, *, batch_id: str | None = None,
               return_intermediate_obs: bool = False) -> dict[str, Any]
```

Requires an active batch. Check `supports_action_chunk`. The default hook raises `UNSUPPORTED_OPERATION`. Pass `N` lists of `K >= 1` actions each, ordered by [slot then time](#slot-order). For a single slot use `env.step_chunk([[a, b, c]])`. Set `return_intermediate_obs=True` to request frames after each step.

The Provider returns the [`StepResult`](#step) fields for the last step plus the following fields. Early stops and cancellation can shorten the sequence.

| Field | Type | Meaning |
| --- | --- | --- |
| `executed_steps` | `list[int]` | Steps actually executed in this chunk per slot. `step_counts` remains cumulative. |
| `chunk_rewards` | `list[float]` | One total reward per slot for the steps executed in this chunk. |
| `cancelled` | `bool` | Set to `True` if the Provider stopped in response to cancellation. May be absent on a normal return. |
| `intermediate_observations` | `list[list[Observation]]` | When requested, one batch of frames per executed time step, indexed by `[time][slot]`. |

In the [two-slot example](#two-slot-example), each slot earns `0.25` per step. The three-step chunk returns `rewards=[0.25, 0.25]`, `chunk_rewards=[0.75, 0.75]` and `executed_steps=[3, 3]`.

### `observe()`

```text
observe(*, env_ids: Sequence[int] | None = None, session_id: str | None = None,
        batch_id: str | None = None) -> ObserveResult

_on_observe(session_id: str, *, batch_id: str | None = None,
            env_ids: list[int] | None = None) -> dict[str, Any]
```

Requires an active batch. Check `supports_observe`. The default hook raises `UNSUPPORTED_OPERATION`. Omit `env_ids` for all slots or pass a sequence such as `[1, 0]`. The hook receives a list of integers or `None`. Reading does not advance the simulation.

| Field | Type | Meaning |
| --- | --- | --- |
| `env_ids`, `observations` | `list[int]`, `list[Observation]` | Selected IDs and `M` corresponding frames in request order. |
| `step_counts`, `dones` | `list[int]`, `list[bool]` | Counts and stop flags from the same snapshot. |
| `task_names`, `session_id`, `batch_id` | `list[str]`, `str`, `str` or `None` | Optional selected task names and identifiers. |
| `timestamp_ns`, `latency_ms` | `int`, `float` | Optional snapshot time in nanoseconds and latency in milliseconds. |

The hook supplies the fields. `observe()` can run during `step()` or `step_chunk()`. Providers should publish a consistent snapshot of the latest completed step. `BaseEnv` checks the episode again after the read and raises `STALE_EPISODE` if it changed.

### `cancel_chunk()`

```text
cancel_chunk(*, session_id: str | None = None,
             batch_id: str | None = None) -> CancelChunkResult
```

From another thread, request that the active chunk stop at the next step boundary. Requires an active batch. Check `supports_cancel_chunk` for cooperative cancellation. This operation keeps the batch open and has no Provider hook.

The return value is `{"ok": True, "cancelled": True, "session_id": sid, "batch_id": bid}`. Both flags are booleans. The IDs identify the active session and batch. This acknowledges the signal. Check the original `step_chunk()` result for `executed_steps` and `cancelled` to learn what actually ran.

### `is_cancel_requested()`

```text
is_cancel_requested() -> bool
```

**Provider helper.** Takes no arguments. In `_on_step_chunk`, check `self.is_cancel_requested()` between steps. If it returns `True`, stop, set `cancelled=True` and return the last complete observations and actual counts. `BaseEnv` clears the signal on entry to and exit from `step_chunk`. Calling `cancel_chunk()` before a future chunk cannot pre-cancel it.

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
            for spec, obs in zip(env.task_specs, start["observations"])
        ]

        result = env.step_chunk(
            [[a, a, a] for a in holds], return_intermediate_obs=True
        )
        assert result["executed_steps"] == [3, 3]
        assert result["chunk_rewards"] == [0.75, 0.75]
        assert result["intermediate_observations"][2][1]["time"]["sim_step"] == 3

        partial = env.reset(env_ids=[1])
        assert partial["batch_id"] == start["batch_id"]
        assert partial["episode_id"] != start["episode_id"]
        assert env.observe(env_ids=[1, 0])["step_counts"] == [0, 3]
        print(env.finish()["scores"])  # [0.75, 0.0] in session order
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

Requires an active batch. `final_check=True` asks the Provider to run its final success checks. Even with that flag, `score()` keeps the batch open. It does not take another control step.

| `ScoreResult` field | Type | Provider value or `BaseEnv` default |
| --- | --- | --- |
| `scores` | `list[float]` | Return one score per slot. Values are converted to floats. Omitting the list produces an empty result. |
| `goal_success` | `list[bool]` | Return explicit success flags for task-specific criteria. If missing, each defaults to `score >= 1.0`. |
| `step_counts` | `list[int]` | Return actual counts. If missing, defaults to one zero per score. |
| `reward_breakdown` | `list[RewardBreakdown]` | Normalized to one [breakdown](#reward-details) per score. |
| `session_id`, `batch_id` | `str` each | Filled from the active session and batch if absent. |
| `final_check` | `bool` | Set to the value requested by the caller. |
| `dones`, `terminal_reasons` | `list[bool]`, `list[TerminalReason \| None]` | Optional stop flags and reasons from the Provider. |

For example, a hook returning `{"scores": [0.5], "step_counts": [2]}` yields `goal_success=[False]` and `reward_breakdown[0]["progress"] == 0.5`. Return one entry per slot for every list. The base class does not repair mismatched success or count lengths.

### Reward details

A `RewardBreakdown` describes one slot. The normalization below applies to `score()` and `finish()`. Step and chunk hooks control their own breakdowns.

| Field | Type | Default when scoring |
| --- | --- | --- |
| `total`, `progress` | `float` each | The slot's score. |
| `success`, `goal_success` | `bool` each | The slot's `goal_success`. |
| `task_name`, `mode` | `str` each | Optional task and reward mode. |
| `terminal_reason` | `TerminalReason` or `None` | Optional reason for stopping. |

If the breakdown is missing or has the wrong length, `BaseEnv` constructs fresh entries. Otherwise it preserves supplied values and fills missing defaults.

`TerminalReason` can be `"success"`, `"timeout"`, `"unstable"`, `"violation"`, `"failed"`, `"finished"`, `"aborted"` or `"sim_crash"`. A slot still running can have a reason of `None`.

### `finish()`

```text
finish(*, session_id: str | None = None, batch_id: str | None = None) -> FinishResult
_on_finish(session_id: str, *, batch_id: str | None = None) -> dict[str, Any]
```

Requires an active batch. The default hook calls `_on_score(session_id, batch_id=batch_id, final_check=True)`. A custom hook can finalize recordings and return the score fields together with artifacts. `BaseEnv` applies [score normalization](#score), sets `final_check=True`, fills missing summary values and ends the batch.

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

Pass the active session ID or omit it. The hook releases per-session resources. `BaseEnv` fills missing fields with `{"ok": True, "session_id": sid}` (`bool` and `str`), clears the batch and [session properties](#session-properties), and allows a new `create_session()`. Calling it again without a new session raises `SESSION_NOT_FOUND`. Finish first if you need a report.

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
| `INVALID_ACTION` | Wrong slot count, missing field, flat vector, bad shape or invalid value | Compare each action with that slot's `action_spec`, or call `get_doc()`. |
| `UNSUPPORTED_OPERATION` | Unavailable sensor, reward mode or optional hook | Check `capabilities()` and the Provider's supported combinations. |

For training, inspect `fault_owner`, `retryable` and `has_valid_reward` before using a failed rollout. See [error definitions](../src/robosandbox_api/base_env/errors.py) and [parallel rollouts](../demos/consumer/rl/parallel_rollouts.py).

## Robot Data Format v2.0

This is the full vocabulary shared by observations, actions, specs and recordings. Providers choose the parts and fields their hardware and controller support and declare them in [`metadata`](#specs). Consumers read the declarations with [`describe_task()`](#describe_task), [`get_doc()`](#get_doc) or [`get_robot_description()`](#get_robot_description).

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

The outer list in [`step([action])`](#step) selects slots. Each action holds the fields of the slot's `action_spec`.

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
            "arm": {"kind": "arm", "joint_names": joints, "base_link": "base_link", "ee_link": "link6"},
            "ee": {"kind": "gripper", "joint_names": ["finger_left", "finger_right"]},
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

Return this dictionary as `metadata` from [`describe_task()`](#describe_task) for `action_type="joint"`. In `_on_step`, call `check_action(actions[i], action_spec)` and expand the opening into two calibrated finger targets. The format describes the action. The Provider implements the conversion.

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
    env.create_session(tasks="align_blocks", action_type="joint", num_envs=1)
    try:
        env.reset()
        action = {
            part: {"joint_state": openings.get(part) or [targets[n] for n in fields["joint_state"]["names"]]}
            for part, fields in env.action_spec.items()
        }
        result = env.step([action])
        print(result["step_counts"])  # [1]
        env.finish()
    finally:
        env.close_session()
```

The left arm receives six targets of −0.2 rad and the right arm receives six of 0.1 rad. The mock environment counts the step without simulating joint motion. A real replay also needs the recording's timing and the destination controller's limits. When the recorded vector already follows the destination's spec order, `unflatten_action(vector, env.action_spec)` builds the action directly.

[Back to the method index](#baseenv-api-reference) · [Provider tutorial](provider-guide.md) · [Consumer guide](consumer-guide.md) · [Repository home](../README.md)
