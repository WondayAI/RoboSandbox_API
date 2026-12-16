# Connect your environment with BaseEnv

As an **Environment Provider**, you write one adapter that translates the [`SandboxEnv` protocol](../src/robosandbox_api/base_env/protocol.py) into calls to your simulator or robot. Policy, evaluation and training code can all use that adapter.

For example, implement `_on_step` once. A local Python client and a remote RPC client can both call `env.step(actions)` to run it. `BaseEnv` checks the session and batch before passing the actions to your adapter.

[Run the example](#run-a-one-button-environment) · [Session lifecycle](#session-lifecycle) · [Inputs and outputs](#inputs-and-outputs) · [Optional methods](#optional-methods) · [Full BaseEnv API reference](base-env-api.md)

## Six required methods

Subclass [`BaseEnv`](../src/robosandbox_api/base_env/source.py). Implement `capabilities` and `describe_task` directly. The other four methods are **hooks** that `BaseEnv` calls for you. If your class defines `__init__`, call `super().__init__()` first.

| The consumer calls | You implement | Your job |
| --- | --- | --- |
| `env.capabilities()` | `capabilities` | List available tasks, supported features and how many environments can run together. |
| `env.describe_task(...)` | `describe_task` | Tell the consumer what to do and which actions the robot accepts. |
| `env.create_session(...)` | `_on_create_session` | Check the requested settings and allocate the simulator resources. |
| `env.reset(...)` | `_on_reset` | Set the starting state and return the first observation. |
| `env.step(actions)` | `_on_step` | Apply one action per environment and return the result. |
| `env.score()` or `env.finish()` | `_on_score` | Report progress and whether the goal was reached. By default, `finish()` calls this hook with `final_check=True`. |

## Run a one-button environment

The robot has one move. Pressing the button earns 1 point. Waiting earns 0. This example simulates a single environment (one **slot**) in Python. It runs on a CPU with Python 3.10 or later.

From the repository root, run `python -m pip install -e .`. Save the following code as `button.py` and run `python button.py`.

```python
from robosandbox_api import (
    PROTOCOL_VERSION,
    BaseEnv,
    ErrorCode,
    SandboxError,
    build_action_schema,
    open_source,
)


class ButtonEnv(BaseEnv):
    def capabilities(self):
        return {"api_version": PROTOCOL_VERSION, "task_ids": ["button"], "max_slots": 1}

    def describe_task(self, task_name, env_cfg_type=None, *, action_type=None):
        if task_name != "button":
            raise SandboxError(ErrorCode.TASK_NOT_FOUND, "Choose the button task")
        if action_type not in (None, "joint"):
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "Use joint control")
        return {
            "task_name": task_name,
            "instruction": "Press the button in one move. Use 1 to press or 0 to wait.",
            "action_schema": build_action_schema("joint", {"press": 1}),
            "max_steps": 1,
        }

    def _on_create_session(self, params):
        task = params.get("tasks", params.get("task_name"))
        spec = self.describe_task(task, action_type=params["action_type"])
        if params.get("num_envs", 1) != 1 or params["auto_reset"]:
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "Use one slot and manual reset")
        if params.get("max_steps", 1) != 1:
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "This task takes one step")
        self.stop_on_success = params["terminate_on_success"]
        return {"task_names": [task], "num_envs": 1, "task_spec": spec}

    def _on_reset(self, session_id, params):
        if params.get("max_steps", 1) != 1:
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "This task takes one step")
        self.pressed = False
        self.steps = 0
        return {"observations": [{"state": {"pressed": False}}]}

    def _on_step(self, session_id, actions, *, batch_id=None):
        if self.steps:
            raise SandboxError(ErrorCode.STALE_EPISODE, "Reset before taking another step")
        if actions not in ([{"press": [0]}], [{"press": [1]}]):
            raise SandboxError(ErrorCode.INVALID_ACTION, "Send one press value of 0 or 1")
        self.pressed = bool(actions[0]["press"][0])
        self.steps = 1
        success_stop = self.pressed and self.stop_on_success
        return {
            "observations": [{"state": {"pressed": self.pressed}}],
            "rewards": [float(self.pressed)],
            "step_counts": [self.steps],
            "terminated": [success_stop],
            "truncated": [not success_stop],
            "dones": [True],
        }

    def _on_score(self, session_id, *, batch_id=None, final_check=False):
        return {
            "scores": [float(self.pressed)],
            "goal_success": [self.pressed],
            "step_counts": [self.steps],
        }


# The consumer uses the public methods on BaseEnv.
if __name__ == "__main__":
    with open_source(ButtonEnv) as env:
        env.create_session(tasks="button", terminate_on_success=True)
        try:
            start = env.reset()
            print("Before", start["observations"][0]["state"]["pressed"])
            result = env.step([{"press": [1]}])
            print("After", result["observations"][0]["state"]["pressed"])
            print("Done", result["dones"][0])
            report = env.finish()
            print("Success", report["goal_success"][0])
            print("Score", report["scores"][0])
        finally:
            env.close_session()
```

You should see the button change state.

```text
Before False
After True
Done True
Success True
Score 1.0
```

Change the consumer's action to `env.step([{"press": [0]}])` and run it again. You get `Done True`, `Success False` and `Score 0.0`. **Done** means the attempt ended. **Success** means the robot achieved the goal.

To connect a real simulator, replace the assignments in `_on_reset` and `_on_step` with calls to your simulator. Read the resulting state from its sensors and compute the score from that state. The [slider example](../demos/provider/reach_target.py) shows a task that takes several moves.

## Session lifecycle

A **session** reserves one or more copies of the environment. Each copy is a **slot**. One attempt in a slot is an **episode**. The episodes running together form a **batch**.

```text
create_session()
    reset() → step() → score() → finish()
    reset() → step() → abort()
close_session()
```

1. **Discover the task.** Consumers can call `capabilities()` and `describe_task()` before allocating a simulator.
2. **Create a session.** `BaseEnv` supplies a `session_id` if you omit it. A second request while the session is active raises `SLOT_BUSY` by default.
3. **Reset before acting.** A full reset starts a batch and returns the first observations. `BaseEnv` supplies a `batch_id` if you omit it and generates a fresh `episode_id` on each reset. Consumers can omit IDs when acting on the active batch.
4. **Act and measure.** `step()` advances the simulation. `score()` reads progress without ending the batch. Even when every slot reports `done`, the consumer can still call `finish()` to get the final report.
5. **End the batch.** `finish()` returns scores. `abort()` discards the attempt. Either leaves the session open. Call `reset()` again to reuse it. Stepping or scoring without an active batch raises `STALE_EPISODE`.
6. **Release resources.** `close_session()` frees the session so the consumer can choose a different task. Leaving `with open_source(...)` calls `close()`, which closes any remaining session and then the environment.

## Inputs and outputs

The six required methods return dictionaries. Keep the keyword arguments after `*` in the example even if your simulator ignores them. The sections below cover the button example. Use the [BaseEnv API reference](base-env-api.md) for every parameter, return field and default, including [action and observation shapes](base-env-api.md#data-formats) and [how slots are ordered](base-env-api.md#slot-order).

### Describe the environment

| Method | Input | Return |
| --- | --- | --- |
| `capabilities` | No arguments beyond `self`. | A `Capabilities` dictionary with `task_ids` (list of strings), `max_slots` (integer) and `api_version` (`PROTOCOL_VERSION`). Advertise only features you support. |
| `describe_task` | A task name, optional `env_cfg_type` (robot configuration) and optional `action_type` (`"joint"` or `"ee"` for end-effector control). | A `TaskSpec` with `task_name`, `instruction`, `action_schema` and a default `max_steps`. Include `cameras` and `observation_schema` when useful. |

`build_action_schema("joint", {"press": 1})` says that `press` takes **one value**. The consumer sends `[{"press": [1]}]`. The outer list contains one action per slot. The inner list contains the values for that action field.

For a new robot, use the [recommended schemas for future integrations](base-env-api.md#robot-schemas-for-future-integrations) to choose field names, units and coordinate frames. The [single-arm example](base-env-api.md#single-arm-provider-example) shows how to describe eight measured joints and seven policy outputs.

### Create a session

`_on_create_session(self, params)` receives **one dictionary**. Validate the requested combination before allocating resources. Optional keys may be absent.

| Key in `params` | Meaning |
| --- | --- |
| `tasks` or `task_name` | `tasks` can be one name, a list of names in slot order, or a mapping from name to count. `task_name` is the single-task alternative. The button accepts a single name. |
| `num_envs`, `env_cfg_type`, `action_type` | Requested slot count, robot configuration and control mode. The default control mode is `"joint"`. |
| `max_steps` | An integer, a list of limits in slot order or a mapping from task name to limit. Accept the forms your simulator supports. |
| `terminate_on_success`, `auto_reset` | Whether success ends an episode early and whether to start another episode automatically. Both flags default to `False`. |
| `sensors`, `image_encoding`, `jpeg_quality` | `sensors` contains boolean `depth` and `calibration` settings. Image encoding is `"raw"` or `"jpeg"`. |
| `reward_mode` | One of the advertised `supported_reward_modes`, such as `"sparse"`. If the caller omits it, `BaseEnv` selects the first advertised mode, or leaves the key out if none are listed. |
| `output_subdir` and custom options | An optional output directory name. If the consumer passes `extra`, its keys appear directly in `params`. |

Return a `CreateSessionResult` with `num_envs` and one entry in `task_names` per slot. Use `task_spec` when all slots share a task, or `task_specs` for a list in slot order. If you supply only the names, `BaseEnv` can look up the specs through `describe_task()`.

If you allocate resources per session, handle replacement too. With `force=True`, `BaseEnv` can call `_on_create_session` again without calling `_on_close_session` first.

### Reset and step

**`_on_reset(self, session_id, params)`** sets the initial state. Read `seeds` and `layout_ids` as lists when supplied. Honor a supported `max_steps` override for this attempt. The flags `hard_reset` and `record_video` default to `False`. Clear previous scores, step counts and success flags. Return a `ResetResult` with one entry in `observations` per reset slot.

An observation describes one slot. Put robot values under `state` and camera frames under `vision`. For example, `obs["vision"]["front"]["color"]` can hold a raw RGB array with shape `(height, width, 3)` and dtype `uint8`, or JPEG bytes when requested. See [actions and observations](environments.md#inspect-actions-and-observations) for field metadata.

**`_on_step(self, session_id, actions, *, batch_id=None)`** advances the simulation by one control step. Keep the same slot order in `actions` and every list in the returned `StepResult`. For example, `actions[0]`, `observations[0]` and `rewards[0]` all refer to the first robot.

| Field | One value per slot |
| --- | --- |
| `observations` | A dictionary with the state after the action. |
| `rewards` | A float for this step. The episode score is reported separately. |
| `step_counts` | An integer counting steps since reset. |
| `terminated` | A boolean indicating that a task condition ended the episode. |
| `truncated` | A boolean indicating that a limit, such as the step budget, ended the episode. |
| `dones` | A boolean indicating that the slot has stopped. For the button, this is `terminated[i] or truncated[i]`. |

Your adapter decides when to stop. With `terminate_on_success=False`, remember a success even if the robot moves away later and continue to the step limit unless another terminal condition occurs. With `True`, stop the slot on success.

### Report the score

`_on_score(self, session_id, *, batch_id=None, final_check=False)` reads the current state without advancing it. Return a `ScoreResult` with `scores` (floats), `goal_success` (booleans) and `step_counts` (integers), all in slot order.

Return `goal_success` explicitly if success has its own rule. Otherwise `BaseEnv` infers success from `score >= 1.0`. It fills missing step counts with zeros. The default `finish()` requests a final check and adds a `summary` with `num_envs`, `mean_score` and `success_rate`.

## Optional methods

All seven hooks have defaults. Add a hook when your simulator needs the corresponding behavior. The signatures below omit `self`.

| Hook | Default | When you override it |
| --- | --- | --- |
| `_on_health()` | Reports ready until the environment closes. | Return `ok`, `ready` and `status` to reflect simulator startup or failure. |
| `_on_observe(session_id, *, batch_id=None, env_ids=None)` | Raises `UNSUPPORTED_OPERATION`. | Return the latest `observations` for the requested slots without stepping. Include `env_ids`, `step_counts` and `dones`. |
| `_on_step_chunk(session_id, action_chunks, *, batch_id=None, return_intermediate_obs=False)` | Raises `UNSUPPORTED_OPERATION`. | Read `action_chunks[slot][step]`. Return the final step fields plus `executed_steps` and `chunk_rewards` per slot. Include `intermediate_observations[step][slot]` when requested. |
| `_on_finish(session_id, *, batch_id=None)` | Calls `_on_score` with `final_check=True`. | Return the final score fields and any extra `artifacts` or `video_paths`. |
| `_on_abort(session_id, *, batch_id=None, reason="")` | Acknowledges the abort and echoes the reason. | Stop work for this batch and return `ok`, `aborted_batch_id`, `terminal_reason` and `reason`. |
| `_on_close_session(session_id)` | Returns `ok=True` and the session ID. | Release resources owned by this session. Keep the environment available for another session. |
| `_on_close()` | Does nothing. | Shut down resources shared across sessions. Return `None`. |

### Advertise optional features in `capabilities()`

- **Partial resets.** Advertise `supports_independent_reset`. If `params["env_ids"]` is `[2, 0]`, reset only those slots. Return `is_partial=True`, `env_ids=[2, 0]` and the two observations in that order. `BaseEnv` preserves the active batch ID if you omit it.
- **Reading during a step.** Advertise `supports_observe` when `_on_observe` works. It can run concurrently with `_on_step`. Return a consistent snapshot of the latest completed step.
- **Action sequences.** Advertise `supports_action_chunk` for `step_chunk()`. To support cancellation, check `self.is_cancel_requested()` between steps, stop at the next boundary and report `cancelled=True` with the actual counts. Advertise `supports_cancel_chunk` when this works. `BaseEnv` provides `cancel_chunk()`.

## Try your own simulator

1. Run one successful attempt and one failed attempt with `open_source(YourEnv)`. Check the first observation, final score and success flag for each.
2. Call `reset()` again in the same session. Check that the previous score and step count are gone. Send an invalid action and verify that your adapter raises `SandboxError` with `ErrorCode.INVALID_ACTION` before changing the simulator state.
3. When local calls work, pass an instance of your class to [`serve()`](../demos/provider/serve.py) to [accept RPC clients](../demos/README.md#local-rpc-walkthrough).

See [the mock robot](../demos/provider/mock_robot.py) for cameras and parallel slots, [RoboDojo](../adapters/robodojo/env.py) for a batched simulator and [RoboTwin](../adapters/robotwin/env.py) for a single environment.
