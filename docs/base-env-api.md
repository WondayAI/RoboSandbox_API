# BaseEnv API reference

The [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) defines the public methods **environment consumers** call across local Python, RPC and Docker. **Environment providers** subclass [`BaseEnv`](../src/robosandbox_api/base_env/source.py) and implement the six methods marked **required**. Each section shows what the caller sends, what the Provider receives and which fields the base class supplies.

[Call order](#call-order) · [Slot order](#slot-order) · [Data formats](#data-formats) · [Robot schemas for future integrations](#robot-schemas-for-future-integrations) · [Session properties](#session-properties) · [Two-slot example](#two-slot-example) · [Errors](#errors)

| Consumer call | Provider method | Result |
| --- | --- | --- |
| [`health()`](#health) | `_on_health` | `HealthStatus` |
| [`capabilities()`](#capabilities) | **Required** · `capabilities` | `Capabilities` |
| [`describe_task()`](#describe_task) | **Required** · `describe_task` | `TaskSpec` |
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

Even with one slot, keep the outer list. In `[{"delta_cm": [1]}]` the outer list selects the slot and the inner list holds the single value of `delta_cm`. See the [two-slot example](#two-slot-example) for a partial reset.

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
| `protocol_version` | `str` | `PROTOCOL_VERSION`, currently `"2.0"`. |
| `details`, `server_instance_id`, `uptime_s` | `dict[str, Any]`, `str`, `float` | Optional diagnostics, server identifier and uptime in seconds. |

`health()` returns a copy of the hook result. A custom hook can start with `super()._on_health()` to retain the defaults.

### `capabilities()`

```text
capabilities() -> Capabilities
```

Takes no arguments. Implement this method directly. The [slider](../demos/provider/reach_target.py) returns `{"api_version": "2.0", "task_ids": ["reach_target"], "max_slots": 1}`. Advertise only features the adapter can honor. Consumers can use `caps.get("supports_observe", False)` to check a feature.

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
| `task_name`, `task_id`, `instruction` | `str` each | Task name, identifier and public goal. |
| `max_steps`, `control_hz` | `int`, `float` | Default control-step budget and control frequency in Hz. |
| `robot`, `embodiment`, `is_mobile` | `str`, `str`, `bool` | Robot configuration, embodiment and whether the base moves. Declare mobility per slot. |
| `cameras` | `list[str]` | Camera names used under `vision`. |
| `action_schema` | [`ActionSchema`](#action-schema) | Selected action format for this slot. |
| `action_keys`, `action_schemas` | `dict[str, int]`, `dict[str, ActionSchema]` | Field dimensions and schemas by control mode. |
| `observation_schema` | [`ObservationSchema`](#observation-schema) | Per-field descriptions for this slot's state and cameras. |
| `action_space`, `metadata`, `has_articulation` | `dict[str, Any]`, `dict[str, Any]`, `bool` | Provider-specific control details, task metadata and articulation flag. |

Run `python demos/consumer/basic/inspect_task.py` to compare the two action modes of the [mock robot](../demos/provider/mock_robot.py). A Provider can raise `TASK_NOT_FOUND` for an unknown task or `UNSUPPORTED_OPERATION` for a configuration it cannot run.

## Data formats

For an existing task, use the schemas returned by [`describe_task()`](#describe_task). For a new robot, see the [recommended robot schemas](#robot-schemas-for-future-integrations) for common field names, units, frames and examples.

### Action schema

An **action** describes one policy decision for one slot. The [slider](../demos/provider/reach_target.py) builds its `ActionSchema` with `build_action_schema("joint", {"delta_cm": 1})`. Below is the complete return value.

```text
{
    "action_type": "joint",
    "keys": {"delta_cm": 1},
    "fields": {"delta_cm": {"dim": 1}},
    "total_dim": 1,
    "accepts_flat_vector": False
}
```

| Field | Type | How to use it |
| --- | --- | --- |
| `action_type` | `"joint"` or `"ee"` | Selects joint or end-effector control. |
| `keys` | `dict[str, int]` | Each key names an action field. Its positive integer value is the number of components. |
| `fields` | `dict[str, ActionFieldSpec]` | `dim: int` mirrors `keys[name]`. Other attributes describe how to interpret the values. |
| `total_dim` | `int` | Sum of the dimensions, `D`. |
| `accepts_flat_vector` | `bool` | Defaults to `False` in the builder. If enabled, the adapter also accepts a vector of length `D` in its declared order. |

The slider accepts `{"delta_cm": [1]}`, `{"delta_cm": [0]}` or `{"delta_cm": [-1]}`. For a robot, consult `env.task_specs[i]["action_schema"]`. The mock robot's joint mode has two six-value arms and two one-value grippers (`D = 14`). Its end-effector mode has two seven-value poses and the same grippers (`D = 16`).

Providers can pass `fields=...` and `accepts_flat_vector=True` to `build_action_schema`. The helper fills in each `dim` and computes `total_dim`. An invalid mode or nonpositive dimension raises `ValueError`. The adapter still validates the actual action.

### Observation schema

An `ObservationSchema` describes **one frame from one slot**. Each entry in `state` maps a field name to an `ObservationFieldSpec`. In `vision`, each camera has its own mapping of field names to specs. A field's path in the schema matches its path in the observation.

| Schema path | Value path | Example from the mock robot |
| --- | --- | --- |
| `schema["state"]["left_arm_joint_state"]` | `obs["state"]["left_arm_joint_state"]` | `float32` array of shape `(6,)`, radians |
| `schema["vision"]["cam_head"]["color"]` | `obs["vision"]["cam_head"]["color"]` | Raw `uint8` RGB array of shape `(24, 24, 3)` |

Both action and observation fields can carry the following attributes. Omit unknown attributes. A missing schema gives no guarantee about units or coordinates.

| Attribute | Type | Example or meaning |
| --- | --- | --- |
| `dtype`, `semantic` | `str` each | `"float32"`, `"joint_position"` |
| `unit`, `bounds` | `str`, two floats as a list or tuple, or `None` for bounds | A `"normalized"` gripper target with `[0.0, 1.0]` limits. |
| `frame`, `representation` | `str` each | `"robot_base"` and `"xyz_wxyz"` mean `[x, y, z, qw, qx, qy, qz]` in robot coordinates. |
| `shape` | `list[int]` | Observation only. Dimensions of one value, without slot or time axes. |
| `privileged` | `bool` | Observation only. `True` withholds a field from candidates. See [candidate access](#candidate-access) before setting `False`. |

**Check the frame before replaying a pose.** [RoboDojo](../adapters/robodojo/env.py) uses `env_origin` (world axes relative to a parallel environment's origin). [RoboTwin](../adapters/robotwin/env.py) uses `world`. A matching field name and dimension alone cannot establish that the same numbers describe the same pose.

### Observation and camera frame

`reset`, `step`, `observe` and `step_chunk` return `observations: list[Observation]`. One slider observation after its first move is `{"step": 1, "state": {"position_cm": 1, "target_cm": 3}}`. Robots can also return camera frames.

| `Observation` field | Type | Meaning |
| --- | --- | --- |
| `env_idx`, `step` | `int` each | Slot ID and control step since reset. |
| `data_format_version`, `task_name`, `instruction` | `str` each | Observation format, task and current instruction. The instruction can depend on the selected layout. |
| `timestamp_ns` | `int` | Observation timestamp in nanoseconds, if available. |
| `state` | `dict[str, Any]` | Per-slot readings, for example joint positions, gripper openings or end-effector poses. |
| `vision` | `dict[str, CameraFrame]` | Camera name to frame, for example `obs["vision"]["cam_head"]`. |
| `extra_info` | `dict[str, Any]` | Optional Provider-specific data. |

| `CameraFrame` field | Type and shape | Meaning |
| --- | --- | --- |
| `color` | RGB `uint8` array `(H, W, 3)` after decoding | A JPEG source or undecoded RPC response can carry `bytes`. |
| `depth` | `np.ndarray` or `None` | Depth image when collected. Read shape, precision and units from the Provider. |
| `intrinsics`, `extrinsics`, `distortion` | `np.ndarray` or `None` each | Optional camera calibration. Check the transform direction and frame before use. |
| `timestamp_ns` | `int` | Capture timestamp in nanoseconds. |

For JPEG, install `.[rpc]`. The RPC client uses `decode_images=True` by default. For local JPEG output or `decode_images=False`, `decode_obs_images(observations)` converts color bytes to RGB arrays **in place** on the supplied observation or list. Use `clone_data` first if you need the encoded copy.

**Replaying a trajectory?** If it follows the [recommended schemas](#robot-schemas-for-future-integrations), read the policy targets from `action/`. The [dual-arm example](#dual-arm-replay-example) shows how to map them to the active slot's action keys. The [actuator logs](#actuator-commands-and-timing) in `command/` capture what the controller sent to the motors.

### Candidate access

The tables on this page describe the full environment controlled by the examiner. A candidate joins an existing fixed-length episode through [`exam_view` or `link_session`](session-access.md). On the link, `get_obs()` copies the last delivered observations. `observe()` asks the Provider for a current snapshot. `get_obs()` belongs to the link API.

- **Providers** declare `is_mobile` and the relevant `frame` on each slot's `TaskSpec`. For an otherwise public field derived from simulation ground truth, set `privileged=True`. Only set `privileged=False` after confirming the deployed robot can produce an equivalent reading at decision time. The field allowlist and sensor grants still apply.
- **Examiners** select RGB cameras through the benchmark configuration. Depth and calibration must be available on the robot, collected by the session and authorized for the candidate. For moving robots, check whether world-frame poses or moving camera transforms would reveal the base pose.
- **Candidates** can receive approved readings such as joint positions, wheel encoders and body-frame poses. The [shared policy](../src/robosandbox_api/access/policy.py) filters the initial snapshot, later frames, intermediate frames, `infos[i]["final_observation"]` and per-slot schema descriptions. Simulation truth such as `base_pose_env` and the current backend's `wheel_slip_ratio`, seeds, rewards, scores, success flags and terminal reasons stay with the examiner.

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

The slider advertises no reward modes, so `reward_mode` is absent. The hook returns `{"task_names": ["reach_target"], "num_envs": 1, "task_spec": spec}`, where `spec` comes from `describe_task`. The Consumer also gets a generated `session_id`, the resolved `task_specs` and `action_schema`, and the session settings listed below.

</details>

**Output · `CreateSessionResult`**

| Field | Type | Supplied by |
| --- | --- | --- |
| `task_names`, `num_envs` | `list[str]`, `int` | Provider. Return one task name per slot and the actual count `N`. |
| `session_id` | `str` | Provider or generated by `BaseEnv` if absent. |
| `sensors`, `action_type` | `dict[str, bool]`, `ActionType` | Default to the resolved sensor settings and requested mode. |
| `auto_reset`, `terminate_on_success` | `bool` each | Default to the requested flags. |
| `task_specs`, `task_spec` | `list[TaskSpec]`, `TaskSpec` | Provider or resolved below. The singular form defaults to the first slot. |
| `action_schema` | `ActionSchema` | Explicit session schema or the first slot's resolved schema, when available. |
| `max_steps_per_env` | `list[int]` | Optional effective limit for each slot. |
| `is_heterogeneous`, `is_mobile`, `supports_independent_reset` | `bool` each | Optional Provider flags for mixed tasks, mobility and partial resets. |
| `latency_ms` | `float` | Optional elapsed milliseconds. |

**How `BaseEnv` resolves missing schemas**

1. Use a nonempty `task_specs` list. Otherwise repeat `task_spec` across slots, or look up each distinct entry of `task_names` with `describe_task`. A failed lookup can leave the session without specs.
2. Prefer an explicit `action_schema` with nonempty `keys`. Otherwise try the first slot's `action_schema`, then `action_schemas[action_type]`, then build a schema from `action_keys`.
3. For different robots or tasks, use `env.task_specs[i]` for slot `i`. A session-level schema alone may describe only slot 0.

### Session properties

Read these attributes without parentheses. `finish()` and `abort()` leave them in place. `close_session()` and `close()` clear them.

| Property | During a session | Before creation or after release |
| --- | --- | --- |
| `env.session_id` | `str` | `None` |
| `env.action_type` | Requested `ActionType` | `None` |
| `env.action_schema` | Copy of the resolved `ActionSchema` or `None` | `None` |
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
    "observations": [{"step": 0, "state": {"position_cm": 0, "target_cm": 3}}]
}
```

### `step()`

```text
step(actions: Any, *, session_id: str | None = None,
     batch_id: str | None = None) -> StepResult

_on_step(session_id: str, actions: Any, *, batch_id: str | None = None) -> dict[str, Any]
```

Requires an active batch. Pass a list of `N` [actions](#action-schema), one per slot. `BaseEnv` forwards `actions` unchanged. A named action typically maps each field to a list or one-dimensional array. Some adapters also accept dense arrays. For example, RoboDojo accepts a `(N, D)` array. RoboTwin expects a one-element outer list.

**Example** · After a reset, the slider call `env.step([{"delta_cm": [1]}])` returns this `StepResult`.

```text
{
    "observations": [{"step": 1, "state": {"position_cm": 1, "target_cm": 3}}],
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

The hook supplies the step fields. `BaseEnv` updates its snapshot and returns a copy. It does not add IDs, calculate rewards or infer done flags for a step. Validate slot count, keys, dimensions, bounds and finite values before moving the robot. For a finished slot, follow the adapter's rules for placeholders such as `None`.

### `step_chunk()`

```text
step_chunk(action_chunks: Any, *, return_intermediate_obs: bool = False,
           session_id: str | None = None, batch_id: str | None = None) -> StepChunkResult

_on_step_chunk(session_id: str, action_chunks: Any, *, batch_id: str | None = None,
               return_intermediate_obs: bool = False) -> dict[str, Any]
```

Requires an active batch. Check `supports_action_chunk`. The default hook raises `UNSUPPORTED_OPERATION`. Pass `N` lists of `K >= 1` actions each, ordered by [slot then time](#slot-order). For a single slot use `env.step_chunk([[a, b, c]])`. RoboDojo also accepts a `(N, K, D)` array. Set `return_intermediate_obs=True` to request frames after each step.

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

Run this from the repository root after `python -m pip install -e .`. The [mock robot](../demos/provider/mock_robot.py) accepts its current joint readings as hold targets and scores the fraction of the four-step budget used.

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import open_source

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks=["align_blocks", "cover_blocks"], max_steps=4)
    try:
        start = env.reset()
        holds = []
        for spec, obs in zip(env.task_specs, start["observations"]):
            keys = spec["action_schema"]["keys"]
            holds.append({k: obs["state"][k] for k in keys})

        result = env.step_chunk(
            [[a, a, a] for a in holds], return_intermediate_obs=True
        )
        assert result["executed_steps"] == [3, 3]
        assert result["chunk_rewards"] == [0.75, 0.75]
        assert result["intermediate_observations"][2][1]["step"] == 3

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
| `INVALID_ACTION` | Wrong slot count, missing field, bad shape or invalid value | Compare each action with that slot's `action_schema`. |
| `UNSUPPORTED_OPERATION` | Unavailable sensor, reward mode or optional hook | Check `capabilities()` and the Provider's supported combinations. |

For training, inspect `fault_owner`, `retryable` and `has_valid_reward` before using a failed rollout. See [error definitions](../src/robosandbox_api/base_env/errors.py) and [parallel rollouts](../demos/consumer/rl/parallel_rollouts.py).

## Robot schemas for future integrations

> **Design reference for future integrations.** Providers can use these recommended field names, shapes, units and coordinate frames when adding a robot or recording an episode. Choose the fields your hardware and controller support. `BaseEnv` leaves these choices to the Provider.

**Using an existing environment?** Start with [`describe_task()`](#describe_task) and check `env.task_specs[i]` for each slot. The RPC `protocol_version` and the observation's `data_format_version` are independent. The [RoboDojo](../adapters/robodojo/env.py) and [RoboTwin](../adapters/robotwin/env.py) adapters use separate arm fields. `BaseEnv` does not convert between layouts automatically. See [how to map a recorded action to those fields](#dual-arm-replay-example).

[Robot types](#choose-a-robot-type) · [Joints and poses](#joints-grippers-and-poses) · [Mobile bases and humanoids](#mobile-bases-and-humanoids) · [Cameras](#cameras-and-calibration) · [Commands](#actuator-commands-and-timing) · [Examples](#single-arm-provider-example)

### Choose a robot type

A policy reads **state** and **vision** and sends an **action**. The controller turns that request into an actuator **command**. Paths such as `action/joint_pos` identify fields in a recording. If a single-slot environment declares only `joint_pos`, send `env.step([{"joint_pos": targets}])`.

The tables show one slot at one instant. A recording adds a leading time axis `T` to per-frame arrays. For example, `state/joint_pos` has shape `(D_all,)` online and `(T, D_all)` in a recording. The outer list in [`step([action])`](#step) selects slots.

| Robot | Typical observations | Policy targets |
| --- | --- | --- |
| Fixed arm with a gripper | `joint_pos`, `base_ee_pose`, `ee_aperture` | `joint_pos` or `base_ee_pose`, plus `ee_aperture` |
| Two arms with grippers or hands | One `joint_pos` vector for both arms and fingers, `left_base_ee_pose`, `right_base_ee_pose` | Arm joints or poses, plus aperture per gripper or individual finger targets |
| Floating hand or UMI | Finger positions, root pose and velocities | `base_ee_pose` or `base_twist_b`, plus grip or finger targets |
| Wheeled or rail-mounted robot | `base_twist_b`, `wheel_pos`, `wheel_vel`, `odom_pose`, steering if fitted | `base_twist_b` plus arm or head targets where applicable |
| Humanoid with a walking controller | Joint readings, body velocities, `projected_gravity_b`, foot poses | Upper-body targets plus `base_twist_b`, optionally `base_height`, `torso_rpy`, `gait_mode` |
| Humanoid with direct joint control | The same readings across the whole body | Full-body `joint_pos`, optionally `joint_vel`, including the legs |

**Evaluation access.** These tables cover the full environment. Apply [candidate access rules](#candidate-access) to each value and its schema before exposing it through `exam_view` or `link_session`. Keep simulator ground truth such as `base_pose_env`, simulated contacts and the current backend's `wheel_slip_ratio` on the examiner side. Recording a field gives no permission to share it.

### Joints, grippers and poses

Store the following descriptions once per episode in `metadata`. For an online adapter, describe the supported fields through [`TaskSpec`](#describe_task). Document the joint order for each vector so consumers can interpret it.

| Episode description | How to use it |
| --- | --- |
| `robot_spec` | `joint_names` orders all `D_all` physical joints, including fingers. Record `joint_units`, limits, `base_link`, quaternion order, end-effector calibration, actuators and mobile base geometry where applicable. |
| `action_spec` | `joint_names` orders the `D_act` joints targeted by the policy. Record the control mode, target semantics, default frame and supported base motions. |
| `joint_groups` in either spec | Index that spec's own vector. Use `arm`, `ee`, `left_arm`, `right_arm`, `left_ee`, `right_ee`, `waist`, `torso`, `head`, `leg`, `left_leg` or `right_leg` as applicable. |

The recommended numeric vectors below use `float64` unless indicated. Each pose contains `[x, y, z, qw, qx, qy, qz]` with translation in meters. Prefix `ee_pose`, `base_ee_pose` and `ee_aperture` with `left_` or `right_` for two arms.

| Field | Single-frame shape | Meaning |
| --- | --- | --- |
| `state/joint_pos`, `state/joint_vel`, `state/joint_effort` | `(D_all,)` each | Measured position (rad or m), velocity (rad/s or m/s), effort (N·m or N). |
| `action/joint_pos`, `action/joint_vel` | `(D_act,)` each | Requested positions and optional velocities in action order. |
| `state/ee_aperture`, `action/ee_aperture` | `(1,)` each | Gripper opening. Targets range from 0 to 1. A measurement can overshoot. |
| `state/base_ee_pose`, `action/base_ee_pose` | `(7,)` each | Measured or requested end-effector pose in the robot base frame. |
| `state/ee_pose` | `(7,)` | End-effector pose in the local environment frame. Converting to a base pose requires the transform at that instant. |
| `state/head_base_pose`, `action/head_base_pose` | `(7,)` each | Measured or requested head pose in the base frame. |

A controller may accept selected `joint_groups` or a hand target such as `right_ee_hand_joints` with one value per finger joint. Resolve each joint to one target. For example, reject a left-arm joint target and a left-hand pose that drive the same arm. Leave leg targets to the walking controller when it controls the legs.

### Mobile bases and humanoids

`N_drive` counts driven wheels or rail axes. `N_steer` counts steering joints. Declare the joint order for each group.

| Field | Single-frame shape | Meaning |
| --- | --- | --- |
| `state/base_twist_b`, `action/base_twist_b` | `(3,)` | Measured or requested body-frame `[vx, vy, wz]` at the control point in m/s, m/s and rad/s. |
| `state/base_lin_vel_b`, `state/base_ang_vel_b` | `(3,)` each | Body-frame linear (m/s) and angular (rad/s) velocity. |
| `state/wheel_pos`, `state/wheel_vel` | `(N_drive,)` each | Encoder readings in drive order, in rad and rad/s for wheels or m and m/s for rails. |
| `state/steer_pos`, `state/steer_vel` | `(N_steer,)` each | Steering angles (rad) and rates (rad/s) in steering joint order. |
| `state/odom_pose`, `state/odom_fused_pose` | `(3,)` each | Encoder or fused odometry `[x, y, yaw]` in m, m and rad relative to the odometry origin. |
| `state/base_pose_env`, `state/wheel_slip_ratio` | `(7,)`, scalar | Base or pelvis pose in environment coordinates and dimensionless wheel slip. Both use simulation truth in the current backend. |
| `state/projected_gravity_b`, `state/com_pos_b` | `(3,)` each | Gravity direction (unit vector) and center of mass (m) in the body frame. |
| `state/left_foot_base_pose`, `state/right_foot_base_pose`, `state/foot_contact` | Two `(7,)` poses and `bool (2,)` | Feet in the base frame and contact flags in left, right order. |
| `state/root_height`, `action/base_height` | `(1,)` each | Measured and requested pelvis height (m). |
| `action/torso_rpy`, `action/gait_mode` | `(3,)`, string | Roll, pitch and yaw (rad) and a supported gait such as `stand`, `walk` or `squat`. |

Describe the drive model, wheel radii, drive and steering joint names and control point in `robot_spec.mobile_base`. A differential drive cannot follow an arbitrary lateral request. Use `action_spec.base_capabilities` to describe lateral motion, turning in place and height or torso control.

### Cameras and calibration

Store static calibration under `metadata/camera_spec/<camera>` once per episode. Store images and moving transforms under `vision/<camera>`. Check the transform direction and the camera's reference frame before mapping to the current [`CameraFrame`](#observation-and-camera-frame).

| Camera field | Shape and type | Meaning |
| --- | --- | --- |
| `shape`, `intrinsic_matrix` | Three integers, `float64 (3, 3)` | Image size `[H, W, C]` and optional pinhole intrinsics. |
| `distortion_model`, `distortion_coefficients` | String, `float64 (N_coeff,)` | Lens model and its calibration coefficients. |
| `color` | `uint8 (H, W, 3)` | RGB pixels online. Recordings can store JPEG bytes or external video. |
| `depth`, `approximate_depth` | `float32 (H, W)`, `uint16 (H, W)` | Depth in meters and quantized depth in millimeters, respectively. |
| `extrinsic_matrix`, `extrinsic_base_matrix` | `float64 (4, 4)` each | Camera pose in the local environment or robot base frame, respectively. |

For a moving robot, a camera's environment transform or a pair of base-frame and environment-frame end-effector poses can reveal the robot's absolute pose. Check sensor availability, capture settings and access grants before sharing depth or calibration.

### Actuator commands and timing

For system identification (SysID), record what the controller actually sent at physics step `t`. Pair `command[t]` with `state[t]` at that same step. Never shift the commands to align policy actions with training labels. Keep these logs on the controller side. [`step()`](#step) accepts policy actions and has no separate `command` argument.

| Field under `command/` | Single-frame shape | Meaning |
| --- | --- | --- |
| `joint_pos_target`, `joint_vel_target`, `joint_effort_target` | `(D_all,)` each | Physical joint targets in `robot_spec` order after inverse kinematics, interpolation, limits and finger coupling. Units match the corresponding state fields. |
| `base_twist_cmd`, `base_twist_feasible` | `(3,)` each | Requested body velocity and the velocity after controller limits. |
| `wheel_vel_target`, `wheel_vel_cmd`, `wheel_effort_ff` | `(N_drive,)` each | Allocated drive velocity, velocity sent after actuator dynamics, and feedforward effort. |
| `steer_pos_target`, `parking_brake_engaged`, `drive_status` | `(N_steer,)`, `bool (N_drive,)`, `int8` scalar | Steering targets (rad), per-drive brake flags and drive controller status. |
| `root_vel_target`, `root_pose_target` | `(6,)`, `(7,)` | Floating end-effector velocity and pose targets. Document the frame and velocity component order. |

Use `additional_info/sim_step` (`int64`) and `additional_info/sim_time_s` (`float64`, seconds) for each sample. Store `frequency_hz`, `physics_dt_s` and `decimation` in `metadata` with `robot_spec.actuators` (stiffness, damping, armature, friction, limits and gravity mode). For a recording at every physics step, set `frequency_hz = 1 / physics_dt_s`. One policy step may span several physics steps.

### Single-arm Provider example

Suppose a new robot has six rotary arm joints and two coupled rotary gripper joints. Its sensors read eight angles (`D_all = 8`). The policy sends six angles (`D_act = 6`) and one opening, so the complete action has **seven** values. A Provider can describe those fields with the existing Python types.

```python
from robosandbox_api import build_action_schema

angle = {"dtype": "float64", "semantic": "joint_position", "unit": "rad"}
opening = {"dtype": "float64", "semantic": "gripper", "unit": "normalized"}

action_schema = build_action_schema(
    "joint",
    {"joint_pos": 6, "ee_aperture": 1},
    fields={
        "joint_pos": angle,
        "ee_aperture": {**opening, "bounds": [0.0, 1.0]},
    },
)
observation_schema = {
    "state": {
        "joint_pos": {**angle, "shape": [8]},
        "ee_aperture": {**opening, "shape": [1]},
    }
}
assert action_schema["total_dim"] == 7
```

Return these two schemas in [`describe_task()`](#describe_task). For this robot, `_on_step` would expand the requested opening into two calibrated finger targets. A recorder could then save all eight entries in `command/joint_pos_target`. The schema builder only describes the action. The Provider implements the conversion.

### Dual-arm replay example

For an existing adapter, first match **joint names, ordering, units and frames**. Then convert the values for the target slot. The following mappings apply to the bundled arm adapters when the corresponding fields are available.

| Recorded field | Current adapter field | Conversion |
| --- | --- | --- |
| `state/joint_pos` | `arm_joint_state` or `left_arm_joint_state` and `right_arm_joint_state` in `obs["state"]` | Select measured joints using `robot_spec.joint_groups`. |
| `action/joint_pos` | The corresponding arm keys in a joint action | Select targets using `action_spec.joint_groups` and reorder by joint name for the destination. |
| `ee_aperture` or its left and right variants | `ee_joint_state`, `left_ee_joint_state`, `right_ee_joint_state` | For a one-value gripper, verify the opening convention and send a one-element vector. A dexterous hand needs its own joint mapping. |
| `base_ee_pose` or its left and right variants | `ee_pose`, `left_ee_pose`, `right_ee_pose` in pose mode | Transform from the base frame to the declared frame. RoboDojo uses `env_origin` and RoboTwin uses `world`. |

Run this from the repository root with the [mock robot](../demos/provider/mock_robot.py). The sample action stores the **right arm first**. Within each arm the joint order matches the destination. The two aperture targets use the same convention as the mock grippers.

```python
import numpy as np
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import open_source

# One frame from action/ and the groups from metadata/action_spec.
groups = {"right_arm": [0, 1, 2, 3, 4, 5], "left_arm": [6, 7, 8, 9, 10, 11]}
frame = {
    "joint_pos": np.array([0.1] * 6 + [-0.2] * 6),
    "left_ee_aperture": [0.8],
    "right_ee_aperture": [0.3],
}
action = {}
for side in ("left", "right"):
    indices = groups[f"{side}_arm"]
    action[f"{side}_arm_joint_state"] = frame["joint_pos"][indices]
    action[f"{side}_ee_joint_state"] = frame[f"{side}_ee_aperture"]

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks="align_blocks", action_type="joint", num_envs=1)
    try:
        env.reset()
        keys = env.task_specs[0]["action_schema"]["keys"]
        assert {name: len(value) for name, value in action.items()} == keys
        result = env.step([action])
        print(result["step_counts"])  # [1]
        env.finish()
    finally:
        env.close_session()
```

The left arm receives six targets of −0.2 rad and the right arm receives six of 0.1 rad. The mock environment counts the step without simulating joint motion. A real replay also needs the recording's timing and the destination controller's limits.

[Back to the method index](#baseenv-api-reference) · [Provider tutorial](provider-guide.md) · [Consumer guide](consumer-guide.md) · [Repository home](../README.md)
