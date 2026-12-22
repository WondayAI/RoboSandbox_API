[RoboSandbox_API](../README.md) › [Docs](README.md) › **Provider Guide**

# Provider Guide: Connect your environment with BaseEnv

As an **Environment Provider**, you write one adapter that translates the [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) into calls to your simulator or robot. Policy, evaluation and training code can all use that adapter.

For example, implement `_on_take_action` once. A local Python client and a remote RPC client can both call `env.take_action(actions)` to run it. `BaseEnv` checks the session and batch before passing the actions to your adapter.

[Run the example](#run-a-one-button-environment) · [Session lifecycle](#session-lifecycle) · [Inputs and outputs](#inputs-and-outputs) · [Optional methods](#optional-methods) · [Full BaseEnv API reference](base-env-api.md)

## Required methods

Subclass [`BaseEnv`](../src/robosandbox_api/base_env/source.py). Implement `capabilities` directly. The other five methods are **hooks** that `BaseEnv` calls for you. If your class defines `__init__`, call `super().__init__()` first.

| The consumer calls | You implement | Your job |
| --- | --- | --- |
| `env.capabilities()` | `capabilities` | List available tasks, supported features and how many environments can run together. |
| `env.create_session(...)` | `_on_create_session` | Check the requested settings, allocate simulator resources and return each slot's `TaskSpec`. |
| `env.reset(...)` | `_on_reset` | Initialize the slots and supply the first frames to the internal snapshot. |
| `env.take_action(actions, env_ids=None)` | `_on_take_action` | Apply one action per selected slot and report status for all slots. |
| `env.score()` | `_on_score` | Report progress and whether the goal was reached. |
| `env.finish()` | `_on_finish` | Finalize the batch and report per-slot scores and a summary. |

## Run a one-button environment

The robot has one move. Pressing the button earns 1 point. Waiting earns 0. This example simulates a single environment (one **slot**) in Python. It runs on a CPU with Python 3.10 or later.

From the repository root, run `python -m pip install -e .`. Save the following code as `button.py` and run `python button.py`.

```python
import time

from robosandbox_api import (
    DATA_FORMAT_VERSION,
    PROTOCOL_VERSION,
    BaseEnv,
    ErrorCode,
    RequestRejected,
    SandboxError,
    check_action,
    field_spec,
    open_source,
)

PRESS_M = 0.01  # A press moves the plunger 1 cm.
PLUNGER = {"unit": "m", "names": ["plunger"], "description": "Plunger travel: 0 waits, 0.01 presses."}


class ButtonEnv(BaseEnv):
    def capabilities(self):
        return {"api_version": PROTOCOL_VERSION, "task_ids": ["button"], "max_slots": 1, "supports_get_obs": True}

    def _build_task_spec(self, task_name):
        if task_name != "button":
            raise SandboxError(ErrorCode.TASK_NOT_FOUND, "Choose the button task")
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "task_name": task_name,
            "instruction": "Press the button in one move.",
            "max_steps": 1,
            "metadata": {
                "robot_spec": {
                    "name": "plunger",
                    "embodiment": "single_arm",
                    "is_mobile": False,
                    "parts": {"arm": {"kind": "arm", "joint_names": ["plunger"]}},
                },
                "state_spec": {"arm": {"joint_state": field_spec(1, source="measured", **PLUNGER)}},
                "action_spec": {
                    "arm": {"joint_state": field_spec(1, mode="absolute", bounds=[0.0, PRESS_M], **PLUNGER)}
                },
            },
        }

    def _on_create_session(self, params):
        task = params.get("tasks", params.get("task_name"))
        spec = self._build_task_spec(task)
        if params.get("num_envs", 1) != 1 or params["auto_reset"]:
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "Use one slot and manual reset")
        if params.get("max_steps", 1) != 1:
            raise RequestRejected(ErrorCode.UNSUPPORTED_OPERATION, "This task takes one step")
        return {"num_envs": 1, "task_specs": [spec], "max_steps_per_env": [1]}

    def _observation(self):
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "time": {"timestamp_ns": time.time_ns()},
            "state": {"arm": {"joint_state": [PRESS_M if self.pressed else 0.0]}},
        }

    def _on_reset(self, session_id, params):
        if params.get("max_steps", 1) != 1:
            raise RequestRejected(ErrorCode.UNSUPPORTED_OPERATION, "This task takes one step")
        self.pressed = False
        self.steps = 0
        return {"observations": [self._observation()]}

    def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
        if self.steps:
            return {"step_counts": [self.steps], "dones": [True], "executed": [False]}
        if not isinstance(actions, list) or len(actions) != 1:
            raise RequestRejected(ErrorCode.INVALID_ACTION, "Send one action for the button")
        # BaseEnv resolved self.action_spec from the first slot in task_specs.
        travel = float(check_action(actions[0], self.action_spec)["arm"]["joint_state"][0])
        if travel not in (0.0, PRESS_M):
            raise RequestRejected(ErrorCode.INVALID_ACTION, "Send a plunger travel of 0 or 0.01 m")
        self.pressed = travel == PRESS_M
        self.steps = 1
        return {
            "observations": [self._observation()],
            "executed": [True],
            "step_counts": [self.steps],
            "dones": [True],
        }

    def _on_score(self, session_id, *, batch_id=None, final_check=False, env_ids=None):
        return {
            "scores": [float(self.pressed)],
            "goal_success": [self.pressed],
            "dones": [self.steps == 1],
            "step_counts": [self.steps],
            "reward_breakdown": [{"total": float(self.pressed)}],
        }

    def _on_finish(self, session_id, *, batch_id=None):
        result = self._on_score(session_id, batch_id=batch_id, final_check=True)
        result["summary"] = {
            "num_envs": 1,
            "mean_score": result["scores"][0],
            "success_rate": float(self.pressed),
        }
        return result


# The consumer uses the public methods on BaseEnv.
if __name__ == "__main__":
    with open_source(ButtonEnv) as env:
        env.create_session(tasks="button", terminate_on_success=True)
        try:
            env.reset()
            print("Before", env.get_obs()["observations"][0]["state"]["arm"]["joint_state"][0])
            result = env.take_action([{"arm": {"joint_state": [PRESS_M]}}])
            print("After", env.get_obs()["observations"][0]["state"]["arm"]["joint_state"][0])
            print("Done", result["dones"][0])
            report = env.finish()
            print("Success", report["goal_success"][0])
            print("Score", report["scores"][0])
        finally:
            env.close_session()
```

You should see the plunger move.

```text
Before 0.0
After 0.01
Done True
Success True
Score 1.0
```

Change the consumer's action to `env.take_action([{"arm": {"joint_state": [0.0]}}])` and run it again. You get `Done True`, `Success False` and `Score 0.0`. **Done** means the attempt ended. **Success** means the robot achieved the goal.

To connect a real simulator, replace the assignments in `_on_reset` and `_on_take_action` with calls to your simulator. Read the resulting state from its sensors and compute the score from that state. The [slider example](../demos/provider/reach_target.py) shows a task that takes several moves.

## Session lifecycle

A **session** reserves one or more copies of the environment. Each copy is a **slot**. One attempt in a slot is an **episode**. The episodes running together form a **batch**.

```text
create_session()
    reset() → take_action() → score() → finish()
    reset() → take_action() → abort()
close_session()
```

1. **Discover tasks.** Consumers can call `capabilities()` (or `get_doc()`) before allocating a simulator.
2. **Create a session.** `BaseEnv` supplies a `session_id` if you omit it. A second request while the session is active raises `SLOT_BUSY` by default.
3. **Reset before acting.** A full reset starts a batch. Read the first observations with `get_obs()`. `BaseEnv` supplies a `batch_id` if you omit it and generates a fresh `episode_id` on each reset. Consumers can omit IDs when acting on the active batch.
4. **Act and measure.** `take_action()` advances the simulation. `score()` reads progress without ending the batch. Even when every slot reports `done`, the consumer can still call `finish()` to get the final report.
5. **End the batch.** `finish()` returns scores. `abort()` discards the attempt. Either leaves the session open. Call `reset()` again to reuse it. Stepping or scoring without an active batch raises `STALE_EPISODE`.
6. **Release resources.** `close_session()` frees the session so the consumer can choose a different task. Leaving `with open_source(...)` calls `close()`, which closes any remaining session and then the environment.

## Inputs and outputs

The required methods return dictionaries. Keep the keyword arguments after `*` in the example even if your simulator ignores them. The sections below cover the button example. Use the [BaseEnv API reference](base-env-api.md) for every parameter, return field and default, including [action and observation shapes](base-env-api.md#data-formats) and [how slots are ordered](base-env-api.md#slot-order).

### Describe the environment

| Method | Input | Return |
| --- | --- | --- |
| `capabilities` | No arguments beyond `self`. | A `Capabilities` dictionary with `task_ids` (list of strings), `max_slots` (integer) and `api_version` (`PROTOCOL_VERSION`). Advertise only features you support. |
| `_on_create_session` (`task_specs`) | Session request `params` dictionary. | Includes `task_specs`: one `TaskSpec` per slot with `data_format_version`, `task_name`, `instruction`, default `max_steps` and `metadata` (`robot_spec`, `state_spec`, `action_spec` and, for cameras, `camera_spec`). |
| `get_meta_info` | Optional `env_ids` selection. | A list of `EpisodeMetadata` dictionaries in the requested slot order. |

The button's `action_spec` declares one field, `arm/joint_state`, with **one value** in meters. The consumer sends `[{"arm": {"joint_state": [0.01]}}]`. The outer list contains one action per slot. The dictionary maps each part to its fields, and the inner list contains the values for that field. `check_action` rejects missing or unknown fields, wrong sizes and non-finite values with `INVALID_ACTION`.

The state reading at the same path uses the same unit, so a consumer can send a reading back as a target. `BaseEnv` provides `get_doc()` and `get_robot_description()` from these declarations. For a new robot, choose part and field names, units and frames from [Robot Data Format v2.0](base-env-api.md#robot-data-format-v20). The [single-arm example](base-env-api.md#single-arm-provider-example) declares six arm joints, a gripper and two cameras.

For policies that choose a model by task and robot, include `bench_name` and the resolved `env_cfg_type` alongside `task_name` in each slot's `TaskSpec`. In `metadata.robot_spec.parts`, declare each arm's `joint_dim` even in pose control and each end effector's `control_dim`. A gripper with two coupled fingers can take a single command. These fields are visible on [session links](session-access.md#what-the-candidate-can-see). Keep private data out of public descriptions and mark simulated ground truth with `source="ground_truth"` or `privileged=True`.

### Create a session

`_on_create_session(self, params)` receives **one dictionary**. Validate the requested combination before allocating resources. Optional keys may be absent.

| Key in `params` | Meaning |
| --- | --- |
| `tasks` or `task_name` | `tasks` can be one name, a list of names in slot order, or a mapping from name to count. `task_name` is the single-task alternative. The button accepts a single name. |
| `num_envs`, `env_cfg_type` | Requested slot count and robot configuration. |
| `max_steps` | An integer, a list of limits in slot order or a mapping from task name to limit. Accept the forms your simulator supports. |
| `terminate_on_success`, `auto_reset` | Whether success ends an episode early and whether to start another episode automatically. Both flags default to `False`. |
| `sensors`, `image_encoding`, `jpeg_quality` | `sensors` contains boolean `depth` and `calibration` settings. Image encoding is `"raw"` or `"jpeg"`. |
| `reward_mode` | One of the advertised `supported_reward_modes`, such as `"sparse"`. If the caller omits it, `BaseEnv` selects the first advertised mode, or leaves the key out if none are listed. |
| `output_subdir` and custom options | An optional output directory name. If the consumer passes `extra`, its keys appear directly in `params`. |

Return `num_envs`, one `TaskSpec` per slot in `task_specs` and each slot's effective limit in `max_steps_per_env`. `BaseEnv` fills in `sensors`, `auto_reset` and `terminate_on_success` from the request unless the hook reports different settings. It builds the [seven-field public result](base-env-api.md#create_session) and discards extra top-level keys.

RPC encodes `sensors` as a dictionary of booleans and the Python client returns a `SensorConfig` instance.

If you allocate resources per session, handle replacement too. With `force=True`, `BaseEnv` can call `_on_create_session` again without calling `_on_close_session` first.

### Reset and take action

**`_on_reset(self, session_id, params)`** sets the initial state. Read `seeds` and `layout_ids` as lists when supplied. Honor a supported `max_steps` override for this attempt. The flags `hard_reset` and `record_video` default to `False`. Clear previous scores, step counts and success flags. Return a hook dictionary with one initial frame in `observations` per reset slot and the actual `seeds` if used. Include `max_steps_per_env` for a per-attempt override. For a partial reset, include `is_partial=True` and `env_ids` in the same order as the frames.

`BaseEnv` saves those frames for `get_obs()` and session links. The public [`ResetResult`](base-env-api.md#reset) contains only `episode_id`, `is_partial`, `max_steps_per_env` and `seeds`.

An observation describes one slot. Set `data_format_version` and `time/timestamp_ns`. Put robot readings under `state/{part}/{field}` as declared in `state_spec` and camera frames under `vision/{cam}`. For example, `obs["vision"]["cam_head"]["color"]` holds a raw RGB array with shape `(height, width, 3)` and dtype `uint8`, or JPEG bytes when requested. Put simulation truth under `privileged_info` and other Provider data under `extensions`. See the [observation format](base-env-api.md#observation) for every field.

**`_on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None)`** advances the selected robots by one control step. With `env_ids=None`, actions follow session order. For an explicit selection, `BaseEnv` validates the IDs and action count before calling the hook. Pair `actions[i]` with slot `env_ids[i]`. Skip finished slots and validate all remaining commands against their own `self.task_specs[slot]["metadata"]["action_spec"]` and bounds before moving any robot.

Both action hooks receive `env_ids` and the original commands in request order. The Provider enforces its simulator's stepping rules.

- **Independent slots** can advance separately. Advertise `supports_independent_step=True` and leave unselected and previously finished slots unchanged. See the [mock robot](../demos/provider/mock_robot.py).
- **Shared clocks** may require every unfinished slot. Reject incomplete selections with `UNSUPPORTED_OPERATION` before advancing. Arrange commands in simulator order inside the adapter if needed.

Return one entry per session slot in the original session order, even for a subset or a reordered request. The public [`TakeActionResult`](base-env-api.md#take_action) contains `step_counts`, `dones`, `executed` and optional `info`. The frames stay in the environment for `get_obs()` and new session links.

For example, when slot 1 has finished, `env_ids=[2, 0]` maps the first action to slot 2. If both remaining slots move, return `executed=[True, False, True]`. An observation read with the same IDs returns two frames, slot 2 first.

| Hook field | One value per slot |
| --- | --- |
| `observations` | Optional frames for the internal snapshot. Omitting them or returning an empty list keeps the last frames. Supply fresh frames here if you rely on the default `get_obs()`. |
| `step_counts` | An integer counting steps since reset. |
| `dones` | Whether the slot has stopped. |
| `executed` | Whether the slot advanced a control step, including the last step before stopping. |

If the hook omits `executed`, the environment checks whether each step count increased. Supply the flags explicitly whenever the counter can reset during the call. A failed target can still advance the control clock.

Raise `RequestRejected` only when the entire call was rejected before changing any slot. This also applies to validation inside `_on_reset`. For a known partial result return the actual progress and `info`, a list of diagnostics with `code`, `message` and `details`. For example, `TargetNotApplied` details include `env_id`, the cumulative one-based `step`, `parts` and `reason`. Preserve every diagnostic across a chunk. Omit `info` when there are none. Never infer IK failure from a stationary arm.

If the operation is still unresolved, raise `SandboxError` with `write_state="pending"`. A stopped action hook without reliable progress retires the episode. For confirmed isolated state loss, supply `write_state="lost"` and `details={"env_ids": affected}`. Isolation requires both independent stepping and independent reset. See [error handling](error-handling.md).

Your adapter decides when to stop. With `terminate_on_success=False`, remember a success even if the robot moves away later and continue to the step limit unless another terminal condition occurs. With `True`, stop the slot on success.

### Report the score

`_on_score(self, session_id, *, batch_id=None, final_check=False, env_ids=None)` reads the current state. Return the [five score fields](base-env-api.md#score) in request order, or session order when `env_ids` is `None`. A progress score of 1.0 can coexist with a failed goal. Report both values explicitly.

`_on_finish(self, session_id, *, batch_id=None)` returns the same fields for every slot and a `summary` containing `num_envs`, `mean_score` and `success_rate`. The Provider decides how excluded slots affect the averages. Include `artifacts` and `video_paths` if available.

## Optional methods

These hooks have defaults. Add a hook when your simulator needs the corresponding behavior. The signatures below omit `self`.

| Hook | Default | When you override it |
| --- | --- | --- |
| `_on_health()` | Reports ready until the environment closes. | Return `ok`, `ready` and `status` to reflect simulator startup or failure. |
| `_on_get_obs(session_id, *, batch_id=None, env_ids=None)` | Returns `None` to use the latest committed snapshot. | Return `observations`, `step_counts` and `dones` as three lists in the requested slot order without stepping. Use session order when `env_ids` is `None`. |
| `_on_take_action_chunk(session_id, action_chunks, *, batch_id=None, env_ids=None)` | Raises `UNSUPPORTED_OPERATION`. | Read `action_chunks[slot][step]`. Return `step_counts`, `dones` and the actual `executed_steps` per slot, plus one `cancelled` flag for the chunk. |
| `_on_abort(session_id, *, batch_id=None, reason="")` | Acknowledges the abort and echoes the reason. | Stop work for this batch and return `ok`, `aborted_batch_id`, `terminal_reason` and `reason`. |
| `_on_close_session(session_id)` | Returns `ok=True` and the session ID. | Release resources owned by this session. Keep the environment available for another session. |
| `_on_close()` | Does nothing. | Shut down resources shared across sessions. Return `None`. |
| `_on_get_robot_description(spec, env_cfg_type)` | Builds the description from `spec["metadata"]`. | Add a parsed URDF with `robot_description(spec, urdf=parse_urdf(path))`. |
| `_on_get_doc(task_specs, robot)` | Renders the formats and calls with `render_doc`. | Append benchmark notes with `render_doc(..., notes=...)`. |

### Advertise optional features in `capabilities()`

- **Partial resets.** Advertise `supports_independent_reset`. If `params["env_ids"]` is `[2, 0]`, reset only those slots. Return `is_partial=True`, `env_ids=[2, 0]` and the two observations in that order. `BaseEnv` preserves the active batch ID if you omit it.
- **Independent steps.** `supports_independent_step` controls whether callers can omit running slots. Enforce [stepping rules](#reset-and-take-action) independently of reset support.
- **Reading during an action.** By default, `get_obs()` reads the cached frames. A custom hook can run concurrently with `_on_take_action`. Return a consistent snapshot of the latest completed step.
- **Action sequences.** Advertise `supports_action_chunk` for `take_action_chunk()`. To support cancellation, check `self.is_cancel_requested(slot)` between steps, skip selected slots while the other slots continue, and report `cancelled=True` with the actual counts. Advertise `supports_cancel_chunk` when this works. `BaseEnv` provides `cancel_chunk(env_ids=None)`.

## Try your own simulator

1. Run one successful attempt and one failed attempt with `open_source(YourEnv)`. Check the first observation, final score and success flag for each.
2. Call `reset()` again in the same session. Check that the previous score and step count are gone. Send an invalid action, such as a flat vector or a missing field, and verify that your adapter raises `RequestRejected` with `ErrorCode.INVALID_ACTION` before changing the simulator state. Read `env.get_doc()` to check what consumers will see.
3. When local calls work, pass an instance of your class to [`serve()`](../demos/provider/serve.py) to [accept RPC clients](../demos/README.md#local-rpc-walkthrough).

### Serve independent sessions over RPC

`serve(YourEnv())` exposes one `BaseEnv` instance. It can host one active session with multiple slots. Use this form when the simulator requires exclusive access to the process or a local examiner also controls the environment.

`serve(YourEnv)` takes a zero-argument factory. Each new session gets an independent `BaseEnv` instance. Use this form only when several instances can coexist in the process. `RpcEnvServer` routes requests by `session_id` and closes each instance when its session is released or the server stops. A forced replacement reuses the targeted instance. Let `BaseEnv` generate session IDs or return IDs unique among live sessions.

Both forms serialize simulator mutations on one thread. Independent sessions share that thread and its timeout watchdog. Use separate processes for parallel simulation or fault isolation.

---

## Next steps

- [Provider Demos](../demos/provider/README.md) — Trace the slider and mock robot implementations
- [BaseEnv API Reference](base-env-api.md) — Exact hook contracts, defaults, and [Robot Data Format v2.0](base-env-api.md#robot-data-format-v20)
- [Simulator Adapters](../adapters/README.md) — Reference integrations for RoboDojo and RoboTwin
- [Session Access & Isolation](session-access.md) — How candidate filtering interacts with your `state_spec` and `robot_spec`
