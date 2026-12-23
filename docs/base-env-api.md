[RoboSandbox_API](../README.md) › [Docs](README.md) › **Complete API & Data Format Reference**

# BaseEnv API & Data Format v2.0 Reference

This single document is the complete technical reference for **RoboSandbox_API** (RPC Protocol `3.0`, Robot Data Format `v2.0`). It covers every public entry point, `SandboxEnv` / `AsyncSandboxEnv` method, `BaseEnv` provider hook, `SessionLink` isolation API, `ErrorCode` classification, and every part, field, sensor, and convention in **Robot Data Format v2.0**.

> New to RoboSandbox_API? Start with the [Consumer Guide](consumer-guide.md) (to run policies) or the [Provider Guide](provider-guide.md) (to wrap a simulator).

## Contents

- [Entry points & transports](#entry-points--transports)
- [Call order & slot indexing](#call-order)
- [Inspect a benchmark](#inspect-a-benchmark) (`health`, `capabilities`, `TaskSpec`, `get_meta_info`, `get_robot_description`, `get_doc`)
- [Data formats overview](#data-formats) (`Observation`, `Specs`, `Actions`, `Candidate access`)
- [Reserve slots](#reserve-slots) (`create_session`, `Session properties`)
- [Run a batch](#run-a-batch) (`reset`, `take_action`, `take_action_chunk`, `get_obs`, `cancel_chunk`, `is_cancel_requested`)
- [Score or end a batch](#score-or-end-a-batch) (`score`, `Reward details`, `finish`, `abort`)
- [Release resources](#release-resources) (`close_session`, `close`, `Construction and context management`)
- [Session Access & Isolation API](#session-access--isolation-api) (`exam_view`, `link_session`, `issue_token`, `revoke_token`)
- [Errors & RPC recovery](#errors) (`ErrorCode`, `SandboxError`, `RequestRejected`, `Diagnostic`, `recover_action`)
- [Robot Data Format v2.0](#robot-data-format-v20) (Data tree, Parts & fields matrix, Conventions, Robot types, Helpers, Examples)

---

## Quick method index

The [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) defines the public methods **Consumers** call across local Python, RPC, and Docker (`AsyncSandboxEnv` provides `async def` equivalents). **Providers** subclass [`BaseEnv`](../src/robosandbox_api/base_env/source.py) and implement the methods marked **Required**.

| Consumer call | Provider method (`BaseEnv`) | Result |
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
| [`get_obs()`](#get_obs) | `_on_get_obs` (default: cached snapshot) | `GetObsResult` |
| [`cancel_chunk()`](#cancel_chunk) | Built in · check [`is_cancel_requested()`](#is_cancel_requested) | `CancelChunkResult` |
| [`score()`](#score) | **Required** · `_on_score` | `ScoreResult` |
| [`finish()`](#finish) | **Required** · `_on_finish` | `FinishResult` |
| [`abort()`](#abort) | `_on_abort` | `AbortResult` |
| [`close_session()`](#close_session) | `_on_close_session` | `CloseSessionResult` |
| [`close()`](#close) | `_on_close` | `None` |

---

## Entry points & transports

All top-level entry points are exported from `robosandbox_api` (RPC/Docker/Pool symbols are lazy-loaded and require `pip install -e '.[rpc]'`).

| Layer | Function / Class | Signature & Purpose |
| --- | --- | --- |
| **Local Source** | `open_source` | `open_source(factory: type[BaseEnv], *args, **kwargs) -> BaseEnv` — instantiate an in-process `BaseEnv` (use with `with`). |
| **RPC Client (sync)** | `connect_rpc` | `connect_rpc(url, *, auth_token=None, request_timeout_s=1200.0, decode_images=True, env_cls=RpcEnv, **kwargs) -> RpcEnv` (pass `env_cls=WonderSimRpcEnv` for WonderSim) |
| **RPC Client (async)** | `connect_rpc_async` | `connect_rpc_async(url, *, auth_token=None, request_timeout_s=1200.0, decode_images=True, async_env_cls=AsyncRpcEnv, **kwargs) -> AsyncRpcEnv` (pass `async_env_cls=AsyncWonderSimRpcEnv` for WonderSim) |
| **RPC Server** | `serve` | `serve(backend: BaseEnv \| Callable[[], BaseEnv], *, host="127.0.0.1", port=19100, auth_token=None, auth_token_file=None, require_auth=None, session_idle_timeout_s=None, sim_call_timeout_s=None, main_thread=True, parent_watch=False, on_ready=None) -> None` |
| **Docker (sync)** | `open_docker` / `start_docker` | `open_docker(config: DockerConfig, *, request_timeout_s=1200.0, decode_images=True, env_cls=RpcEnv, **rpc_kwargs)` — starts container, waits for `/readyz`, yields `RpcEnv`, removes container on exit. `start_docker(config)` returns a persistent `DockerSandbox`. |
| **Docker (async)** | `open_docker_async` | `open_docker_async(config: DockerConfig, *, request_timeout_s=1200.0, decode_images=True, async_env_cls=AsyncRpcEnv, **rpc_kwargs)` |
| **K8s Pod Pool** | `AsyncPodPool` / `statefulset_pod_urls` | `AsyncPodPool(urls, ...)` or `AsyncPodPool.from_statefulset(statefulset_name, headless_service, replicas, ...)` — exclusive Pod lease pool with fault-aware retries (`RolloutOutcome`, `PoolStats`). |

<details>
<summary><strong><code>RpcConfig</code> &amp; <code>DockerConfig</code> key fields</strong></summary>

**`RpcConfig`** (extra `**kwargs` accepted by `connect_rpc` / `connect_rpc_async`):
- `url: str`, `auth_token: str | None = None`
- `connect_timeout_s: float = 10.0`, `handshake_timeout_s: float = 10.0`, `request_timeout_s: float = 1200.0`
- `max_connect_attempts: int = 30`, `connect_retry_delay_s: float = 0.5`, `max_connect_seconds: float | None = 60.0`
- `ws_ping_interval_s: float | None = 20.0`, `ws_ping_timeout_s: float | None = 20.0`
- `decode_images: bool = True`, `max_message_bytes: int = 1024**3` (1 GiB client limit; servers cap requests at 64 MiB)

**`DockerConfig`** (also provides `DockerConfig.for_wondersim(...)`):
- `image: str`, `gpu: str | int | None = "0"`, `volumes: Mapping[str | Path, str]`, `output_dir`, `env`, `extra_args`
- Hardened defaults: `read_only=True`, `shm_size="4g"`, `tmpfs_size="1g"`, `user="2000:2000"`, `drop_all_caps=True`, `no_new_privileges=True`
- Networking & auth: `bind_host="127.0.0.1"`, `host_port=None` (auto-selected), `container_port=19100`, `auth_token` / `auth_token_file`, `startup_timeout_s=180.0`
- Canonical injected container env keys (`STANDARD_CONTAINER_ENV_KEYS`): `ROBOSANDBOX_HOST`, `ROBOSANDBOX_PORT`, `ROBOSANDBOX_REQUIRE_AUTH`, `ROBOSANDBOX_AUTH_TOKEN`, `ROBOSANDBOX_AUTH_TOKEN_FILE`, `ROBOSANDBOX_OUTPUT_DIR`

</details>

---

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

A **session** reserves slots. A **slot** runs one copy of a task. An **episode** is one attempt in that slot. A **batch** groups the attempts controlled together. A slot reporting `done` can still be scored. The batch stays open until you finish, abort, reset, or release it.

| Identifier | Where to read it | How to use it |
| --- | --- | --- |
| `session_id: str` | `create_session()` or `env.session_id` | Select the active reservation. Omit it to use the current session. |
| `batch_id: str` | The RPC client's `batch_id` after reset | Pass it to guard against acting on a different batch. Omit it to use the current batch. A partial reset can reuse it. |
| `episode_id: str` | `reset()` | Identifies this reset, even when the batch ID is reused. Every reset invalidates previous session links. Public `BaseEnv` methods take no `episode_id` argument. |

**Reading the signatures.** Signatures omit `self`. Parameters after `*` are keyword-only. In hooks, `session_id` is the resolved string and `batch_id` is a string when a batch is active. Result types in [`types.py`](../src/robosandbox_api/base_env/types.py) use `TypedDict`: every field of `CreateSessionResult`, `ResetResult`, `GetObsResult`, `TakeActionResult`, `TakeActionChunkResult`, and `ScoreResult` is required (`info` is optional on action results). Check optional keys with `.get()`.

### Slot order

Let `N` be the number of slots, `M` the number selected by `env_ids`, `K` the number of requested steps in a chunk, and `D` the action dimension for one slot. Slot IDs start at zero (`0..N-1`).

| Call | Input order | Result order |
| --- | --- | --- |
| `reset(env_ids=[2, 0])` | Seeds and layouts for slot 2, then slot 0 | `max_steps_per_env` and any reported `seeds` follow the `M` requested IDs. |
| `get_obs(env_ids=[2, 0])` | Slot 2, then slot 0 | `observations`, `step_counts`, and `dones` follow the `M` requested IDs. |
| `take_action([a, b], env_ids=[2, 0])` | `a` for slot 2, `b` for slot 0 | `step_counts`, `dones`, and `executed` cover **all `N` slots in session order**. |
| `take_action(actions)` | `actions[slot]` for all `N` slots | Same full-session result. |
| `take_action_chunk(action_chunks)` | `action_chunks[slot][time]` for all `N` slots and `K` steps | `step_counts`, `dones`, and `executed_steps` cover **all `N` slots**. `cancelled` applies to the chunk. |

With `ids = [2, 0]`, read slot 2's frame at `env.get_obs(env_ids=ids)["observations"][0]`. After `result = env.take_action([a, b], env_ids=ids)`, check `result["dones"][2]` for that same slot. Only `get_obs()` returns fresh frames. Even with one slot, keep the outer list: `[{"arm": {"joint_state": [0.01]}}]`.

---

## Inspect a benchmark

### `health()`

```text
health() -> HealthStatus
_on_health() -> dict[str, Any]
```

Takes no arguments. Returns a copy of the hook result. A custom hook can start with `super()._on_health()` to retain defaults.

| Output | Type | Default or meaning |
| --- | --- | --- |
| `ok`, `ready` | `bool` each | Both `True` until `close()`, then `False`. |
| `status` | `str` | `"ready"` or `"closed"` by default. |
| `active_session_id` | `str` or `None` | Current reservation, if any. |
| `protocol_version` | `str` | `PROTOCOL_VERSION`, currently `"3.0"`. |
| `details`, `server_instance_id`, `uptime_s` | `dict[str, Any]`, `str`, `float` | Optional diagnostics, server identifier, and uptime in seconds. |

### `capabilities()`

```text
capabilities() -> Capabilities
```

Takes no arguments. **Required** on `BaseEnv` (implement directly). Advertise only features the adapter honors; consumers check optional flags with `caps.get("supports_action_chunk", False)`.

| Output | Type | Meaning |
| --- | --- | --- |
| `task_ids`, `max_slots` | `list[str]`, `int` | Task names accepted by `create_session` and the slot limit. |
| `backend` | `str` | Optional adapter identifier (e.g. `"robodojo"`). Use `TaskSpec` for policy config. |
| `available_env_cfgs`, `default_env_cfg_type` | `list[str]`, `str` or `None` | Robot / environment configurations and default selection. |
| `api_version`, `protocol_version`, `server_instance_id` | `str` each | API version, transport version, and server identity. |
| `preloaded_task`, `active_session_id` | `str` or `None` each | Preloaded task and active reservation, if any. |
| `reset_mode` | `str` | Provider description of reset behavior. |
| `supports_heterogeneous_tasks`, `supports_independent_reset`, `supports_auto_reset` | `bool` each | Mix tasks, reset selected slots, or start a new attempt automatically. |
| `supports_independent_step` | `bool` | Allow `take_action` to leave some unfinished slots idle. If absent/false, include every unfinished slot. |
| `supports_partial_score` | `bool` | Benchmark can report partial credit. |
| `supports_action_chunk`, `supports_cancel_chunk`, `supports_get_obs` | `bool` each | Execute chunks, interrupt them, or read a live snapshot. |
| `supports_depth`, `supports_camera_meta` | `bool` each | Depth and camera calibration capture support. |
| `supports_video_recording`, `supports_seed_layout` | `bool` each | Recording and seed/layout selection at reset. |
| `supported_reward_modes` | `list[str]` | Supported subset of `"progress_delta"`, `"progress"`, and `"sparse"` (in default preference order). |
| `supported_image_encodings` | `list[str]` | Supported subset of `"raw"` and `"jpeg"`. |

### `TaskSpec`

Each slot in `create_session()["task_specs"]` (also exposed as `env.task_specs[slot]`) is a `TaskSpec` describing that slot's task, robot, observations, and actions.

| Field | Type | Meaning |
| --- | --- | --- |
| `data_format_version` | `str` | `DATA_FORMAT_VERSION`, currently `"v2.0"`. |
| `bench_name`, `env_cfg_type` | `str` each | Optional benchmark name and resolved environment configuration (also visible on session links for simulator adapters). |
| `task_name`, `task_id`, `instruction` | `str` each | Task name, identifier, and public goal instruction. |
| `max_steps` | `int` | Default control-step budget. |
| `metadata` | `EpisodeMetadata` | Timing, `robot_spec`, `state_spec`, `action_spec`, and `camera_spec`. See [Specs](#specs). |
| `extensions` | `dict[str, Any]` | Optional Provider-specific data. Candidates never receive it. |

### `get_meta_info()`

```text
get_meta_info(env_ids: Sequence[int] | None = None) -> list[EpisodeMetadata]
```

Returns copies of the static metadata (`TaskSpec["metadata"]`) for the selected active session slots. Calling outside a session raises `SESSION_NOT_FOUND`; invalid or repeated `env_ids` raise `INVALID_ACTION`. Session links return the same list after applying public-field filtering.

### `get_robot_description()`

```text
get_robot_description(env_ids: Sequence[int] | None = None) -> list[RobotDescription]
_on_get_robot_description(spec: TaskSpec, env_cfg_type: str | None) -> dict[str, Any]
```

Describes the selected robots of the active session (omit `env_ids` for all slots in session order). The default hook builds each result from `spec["metadata"]`; adapters can attach a parsed URDF via `robot_description(spec, urdf=parse_urdf(path))`. On a session link, uses only public specs and withholds host URDF files.

| Output | Type | Meaning |
| --- | --- | --- |
| `name`, `embodiment`, `is_mobile`, `base_link` | `str`, `str`, `bool`, `str` | Copied from `robot_spec`. `base_link` anchors `base` (`"env"` for separately mounted parts). |
| `parts` | `dict[str, PartSpec]` | Per-part `kind`, `joint_names`, `base_link`, `ee_link`, `tcp_link`, `joint_dim` (arm joints even in pose control), and `control_dim` (independent commands, e.g. `1` for coupled fingers). |
| `camera_links` | `dict[str, str]` | Camera name → `mount_link` from `camera_spec`. |
| `control_mapping` | `list[ControlMapping]` | One row per state/action path: `path`, `part`, `field`, `in_state`, `in_action`, `names`, `joints`, `link`, `frame`, `reference_link`, `unit`, and action `mode`. |
| `urdf` | `UrdfInfo` | Optional `file` (basename only), `robot_name`, `root_link`, `links`, and `joints` (type, parent, child, axis, origin, limits, mimic). |

### `get_doc()`

```text
get_doc() -> str
_on_get_doc(task_specs: list[TaskSpec], robot: RobotDescription | None) -> str
```

Returns generated Markdown describing every observation/action field (shape, dtype, unit, frame, source/mode), an example action, robot & control mapping, conventions, and supported calls. During an active session it documents `task_specs`; outside a session it lists `capabilities()["task_ids"]`. Override to append benchmark notes via `render_doc(..., notes=...)`.

---

## Data formats

Observations, actions, and specs follow **Robot Data Format v2.0** (`DATA_FORMAT_VERSION = "v2.0"`). One path names a value everywhere (`state/left_arm/joint_state` → `obs["state"]["left_arm"]["joint_state"]` → `metadata["state_spec"]["left_arm"]["joint_state"]`). Online data omits the time axis; parts the robot lacks are omitted. See the complete [Robot Data Format v2.0](#robot-data-format-v20) section below for every part and field.

### Observation

`get_obs()` returns `observations: list[Observation]`.

| `Observation` field | Type | Meaning |
| --- | --- | --- |
| `data_format_version`, `instruction` | `str` each | Format version (`"v2.0"`) and optional current instruction (may vary per layout). |
| `time` | `TimeInfo` | `timestamp_ns` (required), `action_timestamp_ns`, `sim_step`, and `sim_time_s`. |
| `state` | `dict[str, dict[str, Any]]` | Readings by part and field (e.g. `obs["state"]["left_arm"]["joint_state"]`). |
| `vision` | `dict[str, CameraFrame]` | Camera / visuotactile sensor name → frame (e.g. `obs["vision"]["cam_head"]`). |
| `privileged_info` | `PrivilegedInfo` | Simulation truth: `vision[cam]["gt_depth"]`, `object_ids`, `object_poses` `(N, 7)` in `env`. **Never sent to candidates.** |
| `extensions` | `dict[str, Any]` | Optional Provider-specific data. **Never sent to candidates.** |

| `CameraFrame` field | Type and shape | Meaning |
| --- | --- | --- |
| `timestamp_ns` | `int` | Capture time in nanoseconds. |
| `color` | RGB `uint8 (H, W, 3)` | Decoded RGB array; a JPEG source or `decode_images=False` RPC response carries `bytes`. |
| `depth`, `approximate_depth` | `float32 (H, W)` in m, `uint16 (H, W)` in mm | Collected when `SensorConfig(depth=True)`. |
| `intrinsics`, `extrinsics` | `float64 (3, 3)`, `float64 (4, 4)` | Collected when `SensorConfig(calibration=True)`. `extrinsics` is `T_base_cam` (or relative to `camera_spec[cam].reference_link`) in OpenCV axes (`x` right, `y` down, `z` forward). |
| `displacement_px`, `indentation` | `float32 (H, W, 2)` in px, `float32 (H, W)` in m | Visuotactile pixel displacement and surface indentation. |

> **JPEG decoding:** Install `.[rpc]`. RPC clients default to `decode_images=True`. For local JPEG buffers or `decode_images=False`, call `decode_obs_images(observations)` to decode color `bytes` to RGB `uint8` arrays **in place** (use `clone_data()` first to preserve the encoded bytes).

### Specs

`TaskSpec["metadata"]` describes one slot (and is stored once per recorded episode under `metadata/`).

| `EpisodeMetadata` field | Type | Meaning |
| --- | --- | --- |
| `frequency_hz`, `physics_dt_s`, `decimation` | `float`, `float`, `int` | Control rate, physics step (s), and physics steps per control step. |
| `robot_spec` | `RobotSpec` | `name`, `embodiment`, `is_mobile`, `base_link`, and `parts`. |
| `state_spec` | `dict[str, dict[str, FieldSpec]]` | Required. One entry per `state/{part}/{field}` reported by the slot. |
| `action_spec` | `dict[str, dict[str, ActionFieldSpec]]` | Supported control fields per part in declaration order. Mutually exclusive fields on one part (e.g. `joint_state` vs `ee_pose`) require providing **exactly one**. |
| `camera_spec` | `dict[str, CameraSpec]` | Per camera: `sensor_type` (`"camera"` \| `"visuotactile"`), `shape` `[H, W, C]`, `mount_link`, `reference_link`, `distortion_model`, `distortion_coefficients`, and `reference_color` (visuotactile no-contact image). |

| `FieldSpec` attribute | Type | Meaning |
| --- | --- | --- |
| `shape`, `dtype` | `list[int]`, `str` | Element dimensions (without slot or time axes) and NumPy dtype string. |
| `unit`, `frame` | `str` each | SI unit (`rad`, `m`, `normalized`, ...) and [coordinate frame](#conventions). |
| `reference_link` | `str` | Link a `base`-frame value is measured from when not `robot_spec.base_link`. |
| `source` | `DataSource` | `"measured"`, `"estimated"`, `"commanded"`, or `"ground_truth"`. |
| `names` | `list[str]` | Component labels (e.g. joint names in vector order). |
| `bounds` | `[lo, hi]` or `[[lo...], [hi...]]` | Overall or per-component lower/upper limits. |
| `description`, `privileged` | `str`, `bool` | Human-readable text, and `True` to withhold the field from candidates. |
| `mode` | `ActionMode` | Action fields only: `"absolute"`, `"delta"`, or `"velocity"`. |

### Actions

An action for one slot maps parts to fields: `{"left_arm": {"joint_state": [...]}, "left_ee": {"joint_state": [1.0]}}`.
- Every part in `action_spec` is required; mutually exclusive control fields on one part require providing **exactly one**.
- Flat vectors, flat keys (e.g. `left_arm_joint_state`), unknown parts/fields, conflicting exclusive fields, wrong shapes, and non-finite values raise `INVALID_ACTION`.
- Providers validate with `check_action(action, action_spec)`, which returns `float64` arrays in spec order (bounds are enforced by the Provider).
- An `absolute` action field and the `state` field at the same path share shape, unit, and frame, so readings can be sent back as targets via `hold_action(obs, action_spec)`.

> **Check the frame before replaying poses.** Always verify each slot's `robot_spec["base_link"]` and `field["frame"]` / `field["reference_link"]` (for example, `base` poses may be anchored at a robot's root link or at `env` for separately mounted arms). A matching path and shape alone do not guarantee the same reference origin.

### Candidate access

A candidate joins an active fixed-length episode via [`exam_view` or `link_session`](session-access.md). The [shared access policy](../src/robosandbox_api/access/policy.py) filters the initial snapshot, `get_obs()`, `infos[i]["final_observation"]`, and `TaskSpec`:

- **Providers** declare `robot_spec.is_mobile`, `frame`, and `source` (slots with a `base` part count as mobile even if `is_mobile` is omitted). Mark simulation truth with `source="ground_truth"` or `privileged=True`, and keep simulator-only payloads under `privileged_info` or `extensions`.
- **Examiners** control sensor collection (`create_session(sensors=...)`) and candidate visibility (`issue_token(..., sensors=...)` / `exam_view(..., sensors=...)`) independently.
- **Candidates** receive `state/{part}/{field}` only if `state_spec` declares it with a standard part & field name, `privileged` is not `True`, and `source != "ground_truth"`. On **mobile robots**, only fields in `odom`, `base`, `heading`, `ee`, `tcp`, or `camera` pass (anything measured from `env`, or camera `extrinsics`, is withheld so scene-fixed poses cannot leak base position/motion).
- `privileged_info`, `extensions`, seeds, rewards, scores, success flags, terminal reasons, and URDF host paths stay strictly with the examiner.

---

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

Supply at least one of `tasks` or `task_name`. The hook receives **one dictionary** (`params`); arguments left `None` are omitted unless a default applies.

| Consumer argument | Type | What arrives in `params` |
| --- | --- | --- |
| `tasks` | `str`, `Sequence[str]`, or `Mapping[str, int]` | Single name, list in slot order, or `{task_name: count}` mapping. |
| `task_name` | `str` | Single-task alternative (key stays `"task_name"`). |
| `env_cfg_type`, `num_envs` | `str`, `int` | Requested robot config and slot count (`num_envs` repeats one task name). |
| `sensors` | `SensorConfig` | Dict of booleans, defaulting to `{"calibration": False, "depth": False}`. |
| `reward_mode` | `RewardMode` | One of `supported_reward_modes`; defaults to the first advertised mode (omitted if none advertised). |
| `image_encoding`, `jpeg_quality` | `ImageEncoding`, `int` | `"raw"` or `"jpeg"`, default quality `95`. |
| `max_steps` | `int`, `Sequence[int]`, or `Mapping[str, int]` | One limit, per-slot list, or per-task dict. |
| `auto_reset` | `bool` | Start another attempt automatically when a slot finishes (default `False`). |
| `terminate_on_success` | `bool` | Default `False` continues to step limit; `True` stops early on success. Must be `False` for session links. |
| `output_subdir` | `str` | Optional Provider output subdirectory. |
| `force` | `bool` | `False` raises `SLOT_BUSY` if occupied; `True` replaces the active session (may run without `_on_close_session`). |
| `extra` | `Mapping[str, Any]` | Merged into `params` at top level (colliding keys raise `INVALID_FRAME`). |

**Output · `CreateSessionResult`** (all 7 fields required; lists have length `num_envs` in slot order):

| Field | Type | Meaning |
| --- | --- | --- |
| `session_id` | `str` | Session ID supplied by Provider or generated by `BaseEnv`. |
| `num_envs` | `int` | Actual slot count. |
| `task_specs` | `list[TaskSpec]` | Per-slot task and action declarations. |
| `sensors` | `SensorConfig` | Effective capture flags (`sensors.depth`, `sensors.calibration`). |
| `auto_reset`, `terminate_on_success` | `bool` each | Effective session flags. |
| `max_steps_per_env` | `list[int]` | Effective per-slot step limits (can be overridden per attempt on `reset()`). |

<details>
<summary><strong>Trace a <code>create_session</code> call &amp; Provider resolution rules</strong></summary>

Calling `env.create_session(tasks="reach_target", terminate_on_success=True)` delivers to `_on_create_session(params)`:

```python
{
    "tasks": "reach_target",
    "sensors": {"calibration": False, "depth": False},
    "image_encoding": "raw",
    "jpeg_quality": 95,
    "auto_reset": False,
    "terminate_on_success": True,
    "force": False,
}
```

The hook returns `{"num_envs": 1, "task_specs": [spec], "max_steps_per_env": [step_limit]}`. `BaseEnv` generates `session_id`, fills defaults, validates that `task_specs` and `max_steps_per_env` match `num_envs`, and verifies every declared action field belongs to [Robot Data Format v2.0](#parts-and-fields). If validation fails, the new session is closed immediately.

</details>

### Session properties

Read as attributes (no parentheses). Preserved across `finish()` and `abort()`; cleared by `close_session()` and `close()`.

| Property | During a session | Before creation or after release |
| --- | --- | --- |
| `env.session_id` | `str` | `None` |
| `env.action_spec` | Copy of slot 0's `ActionSpec` (or `None`) | `None` |
| `env.task_specs` | Tuple of copied `TaskSpec` dicts in slot order | `()` |

---

## Run a batch

### `reset()`

```text
reset(*, env_ids=None, seeds=None, layout_ids=None, max_steps=None,
      record_video=False, hard_reset=False, video_tag=None,
      session_id=None, batch_id=None) -> ResetResult

_on_reset(session_id: str, params: dict[str, Any]) -> dict[str, Any]
```

Requires an active session. Start with a full reset before stepping or partial resetting. Pre-hook validation errors (`env_ids` / length mismatches) leave the current episode usable; once `_on_reset` starts, previous session links expire and recovery requires a full reset.

| Consumer argument | Type | Hook input (`params`) |
| --- | --- | --- |
| `session_id` | `str` or `None` | Resolved and passed separately from `params`. |
| `env_ids` | `Sequence[int]` | Selected slot IDs (omit for all slots; partial resets require `supports_independent_reset`). |
| `seeds`, `layout_ids` | `Sequence[int]`, `Sequence[str \| int \| None]` | Lists in selected slot order. |
| `max_steps` | `int`, `Sequence[int]`, or `Mapping[str, int]` | Per-attempt override. |
| `record_video`, `hard_reset` | `bool` each | Always present; default `False`. |
| `video_tag` | `str` | Optional recording label. |
| `batch_id` | `str` or `None` | Forwarded in `params` when supplied. |

**Output · `ResetResult`** (all 4 fields required; lists follow requested `env_ids` order):

| Field | Type | Meaning |
| --- | --- | --- |
| `episode_id` | `str` | Fresh ID for this reset (even when a partial reset reuses `batch_id`). |
| `is_partial` | `bool` | Whether only selected slots were reset. |
| `max_steps_per_env` | `list[int]` | Effective limits for the reset slots. |
| `seeds` | `list[int]` | Actual seeds reported by Provider (or `[]` when unused). |

The hook supplies initial `observations` (and optional `dones`) to `BaseEnv`'s internal snapshot. Read them with `get_obs()`.

### `take_action()`

```text
take_action(actions: Any, env_ids: Sequence[int] | None = None, *,
            session_id: str | None = None, batch_id: str | None = None) -> TakeActionResult

_on_take_action(session_id: str, actions: Any, *, batch_id: str | None = None,
                env_ids: list[int] | None = None) -> dict[str, Any]
```

Requires an active batch. Always pass a list of actions (even for 1 slot).
- Omit `env_ids` to send `N` actions in session order.
- Pass `env_ids` (nonempty distinct Python `int` IDs in `0..N-1`) with `M` actions where `actions[i]` targets `env_ids[i]`. Include every unfinished slot for portability unless `supports_independent_step=True`.
- **RPC compatibility:** Clients verify `supports_take_action_env_ids` in `hello_ack` before sending explicit `env_ids` (older servers raise `UNSUPPORTED_OPERATION`).

**Output · `TakeActionResult`** (lists ALWAYS cover all `N` slots in session order):

| Field | Type | Meaning |
| --- | --- | --- |
| `step_counts` | `list[int]` | Cumulative control steps since each slot's latest reset. |
| `dones` | `list[bool]` | Whether each slot has stopped after this call. |
| `executed` | `list[bool]` | Whether each slot advanced a control step (unselected / already-done slots report `False`). |
| `info` | optional `list[Diagnostic]` | Local non-fatal issues (e.g. `TargetNotApplied`) with `code`, `message`, `details`. Omitted when empty. |

Local examiners can read `BaseEnv.control_status()` for the latest confirmed `step_counts` and `dones` without copying camera frames.

### `take_action_chunk()`

```text
take_action_chunk(action_chunks: Any, env_ids: Sequence[int] | None = None, *,
                  session_id: str | None = None, batch_id: str | None = None) -> TakeActionChunkResult

_on_take_action_chunk(session_id: str, action_chunks: Any, *,
                      batch_id: str | None = None, env_ids: list[int] | None = None) -> dict[str, Any]
```

Requires an active batch and `supports_action_chunk=True` (default hook raises `UNSUPPORTED_OPERATION`). Pass `action_chunks[slot_pos][step_idx]` with `K >= 1` actions per selected slot (e.g. `[[a, b, c]]` for 1 slot). Validate the full chunk before moving; if stopped mid-chunk with known progress, return the actual prefix and diagnostics (never resend a completed prefix).

**Output · `TakeActionChunkResult`** (lists ALWAYS cover all `N` slots in session order):

| Field | Type | Meaning |
| --- | --- | --- |
| `step_counts` | `list[int]` | Cumulative control steps since each slot's latest reset. |
| `dones` | `list[bool]` | Whether each slot has stopped after this call. |
| `executed_steps` | `list[int]` | Actions each slot actually ran during this call (`0` if already done). |
| `cancelled` | `bool` | `True` only if a `cancel_chunk()` request stopped execution (default `False`). |
| `info` | optional `list[Diagnostic]` | All diagnostics across the executed prefix (with actual `env_id` and 1-based cumulative `step`). |

### `get_obs()`

```text
get_obs(*, env_ids: Sequence[int] | None = None, session_id: str | None = None,
        batch_id: str | None = None) -> GetObsResult

_on_get_obs(session_id: str, *, batch_id: str | None = None,
            env_ids: list[int] | None = None) -> dict[str, Any] | None
```

Requires an active batch. Never advances simulation. Default hook returns `None` so `BaseEnv` serves the latest committed snapshot; custom hooks can supply live snapshots and may run concurrently with `take_action()` / `take_action_chunk()` (`BaseEnv` raises `STALE_EPISODE` if the episode changed during the read).

**Output · `GetObsResult`** (all 3 lists follow requested `env_ids` order, or full session order when omitted):

| Field | Type | Meaning |
| --- | --- | --- |
| `observations` | `list[Observation]` | One frame per selected slot. |
| `step_counts` | `list[int]` | Control steps since each slot's last reset. |
| `dones` | `list[bool]` | Whether each slot has stopped as of this snapshot. |

### `cancel_chunk()`

```text
cancel_chunk(*, env_ids: Sequence[int] | None = None,
             session_id: str | None = None, batch_id: str | None = None) -> CancelChunkResult
```

From another thread or task, requests selected slots (or all slots when `env_ids=None`) to stop at the next step boundary. Returns `{"ok": True}`. Check the `take_action_chunk()` return value for actual `executed_steps` and `cancelled`.

### `is_cancel_requested()`

```text
is_cancel_requested(env_id: int | None = None) -> bool
```

**Provider helper.** Poll `self.is_cancel_requested(slot)` between steps inside `_on_take_action_chunk`. `BaseEnv` clears the signal on chunk entry and exit so early calls cannot pre-cancel future chunks.

### Two-slot example

<details>
<summary><strong>Click to view complete runnable two-slot partial reset + chunk + selective stepping example</strong></summary>

Run from the repository root after `python -m pip install -e .`:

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
        assert result == {"step_counts": [3, 3], "dones": [False, False], "executed_steps": [3, 3], "cancelled": False}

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

</details>

---

## Score or end a batch

### `score()`

```text
score(*, env_ids: Sequence[int] | None = None, final_check: bool = False,
      session_id: str | None = None, batch_id: str | None = None) -> ScoreResult

_on_score(session_id: str, *, batch_id: str | None = None,
          final_check: bool = False, env_ids: list[int] | None = None) -> dict[str, Any]
```

Requires an active batch. Keeps the batch open and does not advance simulation. `final_check=True` runs final success checks. All 5 lists follow requested `env_ids` order (or full session order if omitted). Return plain Python types (`float`, `bool`, `int`, `dict`); malformed results raise `INVALID_FRAME` with `fault_owner="sim"`.

| `ScoreResult` field | Type | Meaning |
| --- | --- | --- |
| `scores` | `list[float]` | Finite score per slot. |
| `goal_success` | `list[bool]` | Task-specific success flags. |
| `dones` | `list[bool]` | Whether each slot has stopped. |
| `step_counts` | `list[int]` | Cumulative control step counts. |
| `reward_breakdown` | `list[RewardBreakdown]` | Per-slot breakdown dictionary. |

### Reward details

| `RewardBreakdown` field | Type | Meaning |
| --- | --- | --- |
| `total`, `progress` | `float` each | Reward and progress under task scoring rules. |
| `success`, `goal_success` | `bool` each | Provider verdicts. |
| `task_name`, `mode` | `str` each | Task and reward mode (`"progress_delta"` \| `"progress"` \| `"sparse"`). |
| `terminal_reason` | `TerminalReason \| None` | `"success"`, `"timeout"`, `"unstable"`, `"violation"`, `"failed"`, `"finished"`, `"aborted"`, or `"sim_crash"` (`None` if still running). |

### `finish()`

```text
finish(*, session_id: str | None = None, batch_id: str | None = None) -> FinishResult
_on_finish(session_id: str, *, batch_id: str | None = None) -> dict[str, Any]
```

Requires an active batch. Finalizes recordings, validates all 5 `ScoreResult` fields in session order plus `summary`, and ends the batch (leaving the session open for another `reset()`). A `sim_crash` terminal reason makes the rollout ineligible for scoring.

| Additional `FinishResult` field | Type | Meaning |
| --- | --- | --- |
| `summary.num_envs` | `int` | Total slots in session. |
| `summary.mean_score`, `summary.success_rate` | `float` each | Finite Provider-reported aggregates. |
| `summary.valid_count`, `summary.invalid_env_ids` | `int`, `list[int]` | Optional valid count and excluded slot IDs (e.g. unstable or padded slots). |
| `summary.by_task` | `dict[str, dict[str, Any]]` | Optional per-task aggregates. |
| `artifacts`, `video_paths` | `dict[str, Any]`, `list[str]` | Optional output metadata and video paths. |

### `abort()`

```text
abort(*, reason: str = "", session_id: str | None = None, batch_id: str | None = None) -> AbortResult
_on_abort(session_id: str, *, batch_id: str | None = None, reason: str = "") -> dict[str, Any]
```

Discards the attempt without scoring and ends the batch (session remains reusable via `reset()`). Signals chunk cancellation before acquiring the write lock. Default result: `{"ok": True, "aborted_batch_id": "batch-...", "terminal_reason": "aborted", "reason": reason}`.

---

## Release resources

### `close_session()`

```text
close_session(session_id: str | None = None) -> CloseSessionResult
_on_close_session(session_id: str) -> dict[str, Any]
```

Releases per-session resources, clears the active batch and [session properties](#session-properties), and allows a new `create_session()`. Default result: `{"ok": True, "session_id": sid}`. Returning `ok=False` retains the session for cleanup retry.

### `close()`

```text
close() -> None
_on_close() -> None
```

Idempotent shutdown. On first call, marks the environment closed, closes any active session via `_on_close_session`, and calls `_on_close()` for shared resources.

### Construction and context management

| Interface | Behavior |
| --- | --- |
| `BaseEnv.__init__()` | Initializes lifecycle state. Subclasses overriding `__init__` must call `super().__init__()`. |
| `open_source(EnvClass, *args, **kwargs)` | Instantiates `EnvClass` in-process; exiting `with` calls `close()`. |
| `connect_rpc(...)` / `open_docker(...)` | RPC exit disconnects client (call `close_session()` explicitly); `open_docker` also stops and removes the container. |

---

## Session Access & Isolation API

Exported from `robosandbox_api.access`. Allows an **examiner** to share one active episode with a **candidate** while hiding seeds, rewards, scores, `privileged_info`, and `extensions`. Requires `terminate_on_success=False` and `auto_reset=False`. Full guide: [Session Access & Isolation](session-access.md).

| Function | Signature | Role |
| --- | --- | --- |
| `exam_view` / `exam_view_async` | `(*, env=None, auth=None, sensors=None) -> SessionLink` | Trusted same-process view (or join via `auth`). |
| `link_session` / `link_session_async` | `(*, env=None, auth=None, sensors=None) -> SessionLink` | Candidate entry point (`auth: SessionAuth` for separate-process RPC). |
| `issue_token` / `issue_token_async` | `(env, *, ttl_s=900, sensors=None, endpoint=None) -> SessionAuth` | Examiner mints a scoped credential (`endpoint`, `token`, `grant_id`, `expires_at`). |
| `revoke_token` / `revoke_token_async` | `(env, grant_id: str) -> None` | Examiner revokes an issued grant immediately. |

**`SessionLink` / `AsyncSessionLink` surface:**
- **Methods:** `initial_obs(env_ids=None)` (cached join snapshot, no sim call), `get_obs(env_ids=None)`, `take_action(actions, env_ids=None)`, `take_action_chunk(action_chunks, env_ids=None)`, `recover_action(request_id)`, `cancel_chunk(env_ids=None)`, `get_doc()`, `get_meta_info(env_ids=None)`, `get_robot_description(env_ids=None)`, `close()`.
- **Properties:** `num_envs`, `task_names`, `instructions`, `task_specs`, `action_spec` (slot 0), `step_counts`, `active_env_ids`, `is_done`.

---

## Errors

Catch `SandboxError` and inspect `exc.code` (`ErrorCode`), `exc.message`, `exc.details`, `exc.source` (`"sdk"` \| `"provider"` \| `"server"` \| `"transport"` \| `"access"`), `exc.write_state`, `exc.fault_owner` (`"infra"` \| `"sim"` \| `"policy"` \| `None`), `exc.retryable`, and `exc.has_valid_reward`. Use `RequestRejected(code, message)` in providers when rejecting a call **before** mutating any slot (`write_state="unchanged"`).

### `write_state` & RPC recovery

| `write_state` | Meaning & Next Action |
| --- | --- |
| `"unchanged"` | Rejected before any mutation (including `RequestRejected` and `QUEUE_TIMEOUT`). Fix input or wait, then continue the same episode. |
| `"pending"` | Write may still commit. RPC clients automatically query the original `request_id` once on timeout/disconnect. If still pending and `"request_id" in exc.details`, call **`env.recover_action(exc.details["request_id"])`** (or `view.recover_action(...)`) on the same client — never re-dispatch the action. |
| `"lost"` | Progress cannot be trusted (e.g. `ServerRestartedError`, `SIMULATOR_CRASHED`). Explicitly `abort()` or perform a full `reset()` (isolated slot recovery only when `details["env_ids"]` is present and both independent step & reset are supported). |
| `None` | Effect undeclared. Failed reads keep the episode open; after a failed write, confirm progress before continuing. |

### Complete `ErrorCode` classification table

| `ErrorCode` (Python) | Wire string | `fault_owner` | `retryable` | `has_valid_reward` | Typical cause |
| --- | --- | --- | --- | --- | --- |
| `INVALID_FRAME` | `"invalid_frame"` | `policy` | `False` | `False` | Missing task, duplicate session key, malformed sensors/frame |
| `UNKNOWN_MESSAGE_TYPE` | `"unknown_message_type"` | `policy` | `False` | `False` | Unknown RPC frame type |
| `TASK_NOT_FOUND` | `"TaskNotFound"` | `policy` | `False` | `False` | Unknown task name (check `capabilities()["task_ids"]`) |
| `INVALID_ACTION` | `"InvalidAction"` | `policy` | `False` | `False` | Bad slot IDs, flat vector, missing/unknown field, wrong shape, non-finite value |
| `UNAUTHORIZED` | `"Unauthorized"` | `policy` | `False` | `False` | Missing, invalid, expired, or revoked token |
| `UNSUPPORTED_OPERATION` | `"UnsupportedOperation"` | `policy` | `False` | `False` | Unsupported sensor, reward mode, optional hook, or partial selection |
| `TIMEOUT` | `"timeout"` | `infra` | `True` | `False` | Client RPC request timeout |
| `QUEUE_TIMEOUT` | `"QueueTimeout"` | `infra` | `True` | `False` | Server dispatch queue wait timed out (`unchanged`) |
| `CONNECT_FAILED` | `"ConnectFailed"` | `infra` | `True` | `False` | WebSocket connection could not be established |
| `CONNECTION_LOST` | `"ConnectionLost"` | `infra` | `True` | `False` | Mid-session disconnect or `ServerRestartedError` |
| `SESSION_NOT_FOUND` | `"SessionNotFound"` | `infra` | `True` | `False` | Missing/mismatched `session_id` or environment already closed |
| `SLOT_BUSY` | `"SlotBusy"` | `infra` | `True` | `False` | Another session is active and `force=False` |
| `STALE_EPISODE` | `"StaleEpisode"` | `infra` | `True` | `False` | No active batch, mismatched `batch_id`, or expired link episode |
| `CAPACITY_EXCEEDED` | `"CapacityExceeded"` | `infra` | `False` | `False` | Too many slots requested or message exceeds size limit |
| `RESET_FAILED` | `"reset_failed"` | `sim` | `True` | `False` | Simulator failed to initialize/reset scene |
| `SIMULATOR_CRASHED` | `"SimulatorCrashed"` | `sim` | `True` | `False` | Simulator crashed or reported `terminal_reason="sim_crash"` |
| `ENV_TIMEOUT` | `"EnvTimeout"` | `sim` | `True` | `False` | Server-side simulator call exceeded watchdog timeout |
| `INTERNAL` | `"internal"` | `sim` | `True` | `False` | Unhandled server or adapter internal error |
| `INVALID_PROVIDER_RESULT` | `"InvalidProviderResult"` | `sim` | `False` | `False` | Provider hook returned malformed progress, shape, or diagnostic |
| `TARGET_NOT_APPLIED` | `"TargetNotApplied"` | `sim` | `False` | `True` | Local partial issue returned in `result["info"]` (e.g. single-arm IK fail) |
| `OPERATION_FAILED` | `"OperationFailed"` | `None` | `False` | `False` | Redacted public failure returned across a `SessionLink` |

Helper functions: `classify_error_code(code)`, `classify_exception(exc)`. Deep dive: [Error Handling & Action Feedback](error-handling.md).

---

## Robot Data Format v2.0

The full vocabulary shared by observations, actions, specs, and offline recordings. Providers declare the subset their robot supports in `TaskSpec["metadata"]`; consumers discover it via `task_specs`, `get_doc()`, or `get_robot_description()`. RPC `protocol_version` (`"3.0"`) and `data_format_version` (`"v2.0"`) version independently.

### Data tree

Online observations/actions omit the time axes (`T`, `A`, `V`); recorded episodes include them. Parts a robot does not have are omitted.
- **Marks:** `[req]` required, `[cfg]` configuration/mode dependent, `[opt]` optional, `[low]` low priority.
- **Axes:** `T` state frames, `A` action frames, `V` image frames, `J` joint-state dim, `U` control dim, `F` fingertips, `M` physical hand joints, `R` contact regions, `N` objects, `D` distortion coefficients.

```text
/
├── data_format_version              str                [req] "v2.0"
├── instruction                      str                [opt] task instruction
│
├── metadata/                                           [req] static episode configuration
│   ├── frequency_hz                 float64            [opt] control sampling rate, Hz
│   ├── physics_dt_s                 float64            [cfg] simulation physics step, s
│   ├── decimation                   int32              [cfg] physics steps per control step
│   ├── robot_spec                   JSON               [req] structure, parts, joint names/order, base_link
│   ├── state_spec                   JSON               [req] dimensions, units, frames, sources of state/
│   ├── action_spec                  JSON               [cfg] dimensions, modes, frames of action/
│   └── camera_spec/{cam_name}/
│       ├── sensor_type              str                [cfg] "camera" | "visuotactile"
│       ├── shape                    int32[3]           [req] [H, W, C]
│       ├── mount_link               str                [opt] link the sensor is mounted on
│       ├── reference_link           str                [opt] reference link for extrinsics (if not base_link)
│       ├── reference_color          uint8[H,W,3]       [low] visuotactile no-contact reference image
│       ├── distortion_model         str                [opt] lens distortion model
│       └── distortion_coefficients  float64[D]         [opt] distortion coefficients
│
├── time/
│   ├── timestamp_ns                 int64[T]           [req] state timestamp (ns)
│   ├── action_timestamp_ns          int64[A]           [cfg] applied action timestamp (ns)
│   ├── sim_step                     int64[T]           [cfg] physics step index since reset
│   └── sim_time_s                   float64[T]         [low] simulation time, s
│
├── vision/{cam_name}/                                  [opt] camera and visuotactile data
│   ├── timestamp_ns                 int64[V]           [opt] sensor capture timestamp (ns)
│   ├── color                        uint8[V,H,W,3]     [cfg] RGB image (or JPEG/MP4 in recording; bytes if JPEG online)
│   ├── depth                        float32[V,H,W]     [opt] depth, m (simulated or estimated)
│   ├── approximate_depth            uint16[V,H,W]      [low] quantized depth, mm
│   ├── intrinsics                   float64[V,3,3]     [opt] 3x3 pinhole matrix
│   ├── extrinsics                   float64[V,4,4]     [opt] T_base_cam in OpenCV axes
│   ├── displacement_px              float32[V,H,W,2]   [low] visuotactile pixel displacement, px
│   └── indentation                  float32[V,H,W]     [low] visuotactile surface indentation, m
│
├── state/                                              [req] robot readings
│   ├── {left_,right_,""}arm/
│   │   ├── joint_state              float64[T,J]       [cfg] joint positions, rad / m
│   │   ├── joint_vel                float64[T,J]       [low] joint velocities
│   │   ├── joint_effort             float64[T,J]       [low] joint torques or forces
│   │   ├── ee_pose                  float64[T,7]       [opt] end flange pose
│   │   ├── tcp_pose                 float64[T,7]       [opt] tool center point pose
│   │   └── ee_wrench                float64[T,6]       [low] end-effector force and torque
│   ├── {left_,right_,""}ee/
│   │   ├── joint_state              float64[T,J]       [cfg] gripper: [0, 1]; dexterous hand: rad
│   │   ├── joint_vel                float64[T,J]       [low] joint velocities
│   │   ├── joint_pos                float64[T,M,3]     [low] 3D origin of each physical joint
│   │   ├── fingertip_pose           float64[T,F,7]     [opt] fingertip poses
│   │   ├── contact                  bool[T,R]          [opt] contact state per region
│   │   └── normal_force             float64[T,R]       [low] normal contact force, N
│   ├── base/
│   │   ├── pose                     float64[T,7]       [opt] chassis or pelvis pose in odom
│   │   └── twist                    float64[T,6]       [low] body linear and angular velocity
│   ├── torso/
│   │   ├── joint_state              float64[T,J]       [opt] torso joint positions
│   │   ├── pose                     float64[T,7]       [opt] torso pose
│   │   ├── lift                     float64[T,1]       [opt] lift travel, m
│   │   └── pitch                    float64[T,1]       [opt] forward pitch, rad
│   ├── head/
│   │   ├── joint_state              float64[T,J]       [opt] head joint positions
│   │   └── pose                     float64[T,7]       [opt] head pose
│   ├── {left_,right_}leg/
│   │   └── joint_state              float64[T,J]       [opt] leg joint positions
│   └── {left_,right_}foot/
│       ├── ee_pose                  float64[T,7]       [opt] foot pose
│       └── contact                  bool[T,1]          [opt] foot ground contact
│
├── action/                                             [cfg] policy or teleoperation targets
│   ├── {left_,right_,""}arm/
│   │   ├── joint_state              float64[A,U]       [cfg] joint position targets
│   │   ├── ee_pose                  float64[A,7]       [cfg] end flange pose target
│   │   └── tcp_pose                 float64[A,7]       [cfg] tool center point pose target
│   ├── {left_,right_,""}ee/
│   │   └── joint_state              float64[A,U]       [cfg] gripper: [0, 1]; dexterous hand: rad
│   ├── base/
│   │   ├── pose                     float64[A,7]       [cfg] pose target or increment
│   │   └── twist                    float64[A,K]       [cfg] velocity target, K = 2, 3, or 6
│   ├── torso/
│   │   ├── joint_state              float64[A,U]       [cfg] torso joint targets
│   │   ├── pose                     float64[A,7]       [cfg] torso pose target
│   │   ├── lift                     float64[A,1]       [cfg] lift travel target, m
│   │   └── pitch                    float64[A,1]       [cfg] forward pitch target, rad
│   ├── head/
│   │   ├── joint_state              float64[A,U]       [cfg] head joint targets
│   │   └── pose                     float64[A,7]       [cfg] head pose target
│   ├── {left_,right_}leg/
│   │   └── joint_state              float64[A,U]       [cfg] leg joint targets
│   └── {left_,right_}foot/
│       └── ee_pose                  float64[A,7]       [cfg] foot pose target
│
├── privileged_info/                                    [opt] simulation truth (never sent to candidates)
│   ├── vision/{cam_name}/gt_depth   float32[V,H,W]     [opt] ground-truth depth
│   ├── object_ids                   str[N]             [cfg] object names in order
│   └── object_poses                 float64[T,N,7]     [opt] ground-truth object poses in env
│
└── extensions/                                         [low] provider-specific data (never sent to candidates)
```

**Standard sensor names:**
- Cameras: `cam_head`, `cam_chest`, `cam_top`, `cam_third_view`, `cam_{side}wrist`
- Visuotactile: `cam_{side}tactile_pad_0`, `cam_{side}tactile_pad_1`, `cam_{side}tactile_{thumb,index,middle,ring,little,palm}`
- `{side}` is `""`, `"left_"`, or `"right_"`.

### Parts and fields

| Part kind | Allowed part names | Valid `state/` fields | Valid `action/` fields |
| --- | --- | --- | --- |
| `arm` | `arm`, `left_arm`, `right_arm` | `joint_state`, `joint_vel`, `joint_effort`, `ee_pose`, `tcp_pose`, `ee_wrench` | `joint_state`, `ee_pose`, `tcp_pose` |
| `ee` | `ee`, `left_ee`, `right_ee` | `joint_state`, `joint_vel`, `joint_pos`, `fingertip_pose`, `contact`, `normal_force` | `joint_state` |
| `base` | `base` | `pose`, `twist` | `pose`, `twist` |
| `torso` | `torso` | `joint_state`, `pose`, `lift`, `pitch` | `joint_state`, `pose`, `lift`, `pitch` |
| `head` | `head` | `joint_state`, `pose` | `joint_state`, `pose` |
| `leg` | `left_leg`, `right_leg` | `joint_state` | `joint_state` |
| `foot` | `left_foot`, `right_foot` | `ee_pose`, `contact` | `ee_pose` |

`action_spec` may only declare fields from the `action/` column above (checked by `BaseEnv` at `create_session`). `state_spec` may declare non-standard fields for full clients, which candidates never receive. `joint_state` is ordered by `names` (`rad` for revolute, `m` for prismatic; `[0, 1]` for grippers, `rad` for dexterous hands). `ee/joint_pos` lists the `M` physical joint origins of a hand (which may differ from its `J` controlled joints).

### Conventions

- **Vectors & units:** `pose` = `[x, y, z, qw, qx, qy, qz]` (m + unit quaternion), `twist` = `[vx, vy, vz, wx, wy, wz]`, `wrench` = `[fx, fy, fz, tx, ty, tz]`. SI units unless stated otherwise.
- **Default frames:** Part poses default to `base`; `base/pose` defaults to `odom`; `base/twist` defaults to `base`. A `base` value is measured from `robot_spec.base_link` (or `field.reference_link` when declared).
- **Action modes:** Each action field declares `mode`: `"absolute"`, `"delta"`, or `"velocity"`.
- **Grippers vs hands:** Grippers use `ee/joint_state` in `[0, 1]` (`0` closed, `1` fully open). Dexterous hands use `rad`.
- **Camera calibration:** `intrinsics` is the 3×3 pinhole matrix. `extrinsics` is `T_base_cam` (or relative to `camera_spec[cam].reference_link`) with OpenCV axes (`x` right, `y` down, `z` forward).
- **Timing:** `frequency_hz = 1 / (physics_dt_s * decimation)`. Controller-side logs belong under `extensions/`.

| Frame | Origin and axes |
| --- | --- |
| `env` | Fixed origin of the current task environment |
| `odom` | Fixed horizontal frame anchored at the base position in the first frame |
| `base` | Current origin of `robot_spec.base_link`, moving with the robot |
| `heading` | Current base origin, rotating only with base yaw |
| `ee` | End flange origin of an arm |
| `tcp` | Tool center point, where the tool acts |
| `camera` | Optical center of a camera (OpenCV axes) |

### Choose a robot type

| Robot | Typical state | Typical actions |
| --- | --- | --- |
| **Fixed single arm** | `arm/joint_state`, `arm/ee_pose`, `ee/joint_state` | `arm/joint_state` or `arm/ee_pose`, plus `ee/joint_state` |
| **Dual arms + grippers / hands** | `left_arm/*`, `right_arm/*`, `left_ee/joint_state`, `right_ee/joint_state` | Joint or pose target per arm, plus opening per gripper or angles per hand |
| **Mobile manipulator** | `base/pose` (`odom`), `base/twist`, plus arm / `torso` / `head` | `base/twist` or `base/pose`, plus arm / `torso` / `head` targets |
| **Humanoid** | `joint_state` per part, pelvis `base/pose`, `{left,right}_foot/{ee_pose,contact}` | Full-body `joint_state` targets (including `left_leg`, `right_leg`) |

### Data format helper APIs

Exported from `robosandbox_api` (and `robosandbox_api.data_format`):

| Category | Helper | Purpose |
| --- | --- | --- |
| **Spec builders** | `field_spec(shape, *, dtype="float64", unit=None, frame=None, ...)` | Build any `FieldSpec` or `ActionFieldSpec`. |
| | `joint_spec(names, *, unit="rad", source=None, bounds=None, mode=None)` | Build a 1D joint vector spec from joint names. |
| | `pose_spec(frame, *, reference_link=None, source=None, mode=None)` | Build a 7-value `[x, y, z, qw, qx, qy, qz]` pose spec. |
| | `gripper_spec(*, source=None, mode=None)` | Build a 1-value `[0, 1]` gripper opening spec. |
| **Action helpers** | `check_action(action, action_spec)` / `check_action_spec(spec)` | Validate nested actions (returns `float64` arrays) or validate a spec. |
| | `hold_action(obs, action_spec, *, fill_missing=False)` | Build a hold command (`absolute` copies state; `delta`/`velocity` zeroes with identity quaternion). |
| | `flatten_action(action, spec)` / `unflatten_action(vec, spec)` / `action_dim(spec)` | Convert between nested actions and flat 1D vectors (`action_dim` reports default width). |
| **Inspection** | `iter_fields(spec)` / `get_field(data, path)` / `spec_paths(spec)` | Iterate `(part, field, field_spec)` or read `"state/left_arm/joint_state"`. |
| **Robot & URDF** | `parse_urdf(path)` / `robot_description(spec, *, urdf=None)` / `render_doc(...)` | Parse URDF into `UrdfInfo`, build `RobotDescription`, render Markdown docs. |
| **Images & copy** | `decode_obs_images(obs_or_list)` / `encode_rgb_jpeg(img, quality=95)` / `decode_rgb_jpeg(data)` / `clone_data(val)` | Decode/encode RGB JPEG buffers and deep-copy nested dicts/arrays safely. |

### Single-arm Provider example

<details>
<summary><strong>Click to expand: declaring a 6-DoF arm + parallel gripper + 2 cameras in <code>metadata</code></strong></summary>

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
        "cam_wrist": {"sensor_type": "camera", "shape": [480, 640, 3], "mount_link": "wrist_camera_link"},
    },
}
assert action_dim(metadata["action_spec"]) == 7
```

Include `metadata` inside each slot's `TaskSpec` returned by `_on_create_session`. In `_on_take_action`, validate with `check_action(actions[i], action_spec)` and expand the single gripper opening into two finger actuator commands.

</details>

### Dual-arm replay example

<details>
<summary><strong>Click to expand: mapping a combined dual-arm vector into nested v2.0 actions by joint name</strong></summary>

```python
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import open_source

# One recorded frame: right arm first, then left arm, plus two gripper openings.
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

When a recorded vector already matches `env.action_spec` order, call `unflatten_action(vector, env.action_spec)` directly.

</details>

---

[Back to top](#baseenv-api--data-format-v20-reference) · [Provider Guide](provider-guide.md) · [Consumer Guide](consumer-guide.md) · [Error Handling](error-handling.md) · [Repository Home](../README.md)
