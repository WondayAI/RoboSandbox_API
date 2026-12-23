[RoboSandbox_API](../README.md) › [Docs](README.md) › **Provider Guide**

# Provider Guide: Connect Your Simulator with `BaseEnv`

As an **Environment Provider**, you subclass [`BaseEnv`](../src/robosandbox_api/base_env/source.py) once to translate [`SandboxEnv`](../src/robosandbox_api/base_env/protocol.py) into calls to your simulator or robot. `BaseEnv` handles session/batch state validation, snapshot caching, `get_doc()`, `get_robot_description()`, RPC serving (`serve`), and candidate access filtering for you.

**Jump to:** [Required methods](#required-methods) · [Minimal example](#run-a-one-button-environment) · [Session lifecycle](#session-lifecycle) · [Inputs & outputs](#inputs-and-outputs) · [Optional methods](#optional-methods) · [Testing & RPC serving](#try-your-own-simulator) · [Complete API Reference](base-env-api.md)

---

## Required methods

Subclass `BaseEnv` (if you define `__init__`, call `super().__init__()` first) and implement **6 methods** (`capabilities` directly + 5 lifecycle hooks):

| Consumer call | You implement | Your job |
| --- | --- | --- |
| `env.capabilities()` | `capabilities` | Advertise `task_ids`, `max_slots`, `api_version`, and supported feature flags. |
| `env.create_session(...)` | `_on_create_session` | Validate `params`, allocate simulator slots, return `num_envs`, `task_specs`, `max_steps_per_env`. |
| `env.reset(...)` | `_on_reset` | Reset slots, clear episode state, return initial `observations` (and `seeds` / `max_steps_per_env`). |
| `env.take_action(actions, env_ids=None)` | `_on_take_action` | Validate actions (`check_action`), step selected slots, return full-session `step_counts`, `dones`, `executed`, and optional `observations` / `info`. |
| `env.score(...)` | `_on_score` | Report `scores`, `goal_success`, `dones`, `step_counts`, and `reward_breakdown`. |
| `env.finish()` | `_on_finish` | Finalize batch and return the 5 score fields plus `summary` (`num_envs`, `mean_score`, `success_rate`). |

---

## Run a one-button environment

Pressing the plunger (`0.01 m`) earns `1.0`; waiting (`0.0 m`) earns `0.0`. Save and run on CPU after `python -m pip install -e .`:

<details open>
<summary><strong>Complete runnable <code>button.py</code> (Provider + Consumer in one file)</strong></summary>

```python
import time
from robosandbox_api import (
    DATA_FORMAT_VERSION, PROTOCOL_VERSION, BaseEnv, ErrorCode,
    RequestRejected, SandboxError, check_action, field_spec, open_source,
)

PRESS_M = 0.01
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
                    "name": "plunger", "embodiment": "single_arm", "is_mobile": False,
                    "parts": {"arm": {"kind": "arm", "joint_names": ["plunger"]}},
                },
                "state_spec": {"arm": {"joint_state": field_spec(1, source="measured", **PLUNGER)}},
                "action_spec": {
                    "arm": {"joint_state": field_spec(1, mode="absolute", bounds=[0.0, PRESS_M], **PLUNGER)}
                },
            },
        }

    def _on_create_session(self, params):
        spec = self._build_task_spec(params.get("tasks", params.get("task_name")))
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
        self.pressed, self.steps = False, 0
        return {"observations": [self._observation()]}

    def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
        if self.steps:
            return {"step_counts": [self.steps], "dones": [True], "executed": [False]}
        if not isinstance(actions, list) or len(actions) != 1:
            raise RequestRejected(ErrorCode.INVALID_ACTION, "Send one action for the button")
        travel = float(check_action(actions[0], self.action_spec)["arm"]["joint_state"][0])
        if travel not in (0.0, PRESS_M):
            raise RequestRejected(ErrorCode.INVALID_ACTION, "Send a plunger travel of 0 or 0.01 m")
        self.pressed, self.steps = (travel == PRESS_M), 1
        return {
            "observations": [self._observation()],
            "executed": [True], "step_counts": [self.steps], "dones": [True],
        }

    def _on_score(self, session_id, *, batch_id=None, final_check=False, env_ids=None):
        return {
            "scores": [float(self.pressed)], "goal_success": [self.pressed],
            "dones": [self.steps == 1], "step_counts": [self.steps],
            "reward_breakdown": [{"total": float(self.pressed)}],
        }

    def _on_finish(self, session_id, *, batch_id=None):
        result = self._on_score(session_id, batch_id=batch_id, final_check=True)
        result["summary"] = {"num_envs": 1, "mean_score": result["scores"][0], "success_rate": float(self.pressed)}
        return result


if __name__ == "__main__":
    with open_source(ButtonEnv) as env:
        env.create_session(tasks="button", terminate_on_success=True)
        try:
            env.reset()
            result = env.take_action([{"arm": {"joint_state": [PRESS_M]}}])
            report = env.finish()
            print(f"Done={result['dones'][0]} Success={report['goal_success'][0]} Score={report['scores'][0]}")
        finally:
            env.close_session()
```

</details>

Expected output: `Done=True Success=True Score=1.0` (change `PRESS_M` to `0.0` to see `Done=True Success=False Score=0.0`). For a multi-step example, read [`demos/provider/reach_target.py`](../demos/provider/reach_target.py); for cameras, chunks, and multiple slots, read [`demos/provider/mock_robot.py`](../demos/provider/mock_robot.py).

---

## Session lifecycle

```text
capabilities() / get_doc()                       # inspect before allocating
  └─► create_session()                           # reserves N slots (SLOT_BUSY if occupied & force=False)
        ├─► reset() -> get_obs()                 # starts batch; fresh episode_id invalidates old links
        │     ├─ take_action() / score()         # step & inspect (scoring works even when done)
        │     └─ finish() | abort()              # ends batch; session stays open for next reset()
        └─► close_session() -> close()           # releases per-session & shared simulator resources
```

---

## Inputs and outputs

Keep keyword-only arguments after `*` in every hook signature. For full field tables and defaults, see the [Complete API & Data Format Reference](base-env-api.md).

### Describe the environment

- Declare `robot_spec`, `state_spec`, `action_spec`, and optional `camera_spec` inside each slot's `TaskSpec["metadata"]` using `field_spec`, `joint_spec`, `pose_spec`, and `gripper_spec` (see the [single-arm provider example](base-env-api.md#single-arm-provider-example)).
- Include `bench_name` and resolved `env_cfg_type` in `TaskSpec`, plus `joint_dim` on arms and `control_dim` on grippers/hands in `robot_spec.parts` — all of these are exposed on [session links](session-access.md#what-the-candidate-can-see).
- Mark simulation truth with `source="ground_truth"` or `privileged=True`, and keep simulator-only payloads under `privileged_info` or `extensions`.

### Create a session

`_on_create_session(self, params)` receives one dict containing normalized request fields (`tasks`/`task_name`, `num_envs`, `env_cfg_type`, `max_steps`, `sensors`, `image_encoding`, `jpeg_quality`, `reward_mode`, `auto_reset`, `terminate_on_success`, `output_subdir`, `force`, plus any `extra` keys).
- Validate requested combinations before allocating simulator state.
- Handle `force=True` replacement cleanly (it may run without a prior `_on_close_session`).
- Return `{"num_envs": N, "task_specs": [...], "max_steps_per_env": [...]}` (plus any overridden `sensors`, `auto_reset`, `terminate_on_success`).

### Reset and take action

- **`_on_reset(session_id, params)`**: Honor `seeds`, `layout_ids`, `max_steps`, `hard_reset`, `record_video`. Clear scores/counts/success flags. Return initial `observations` (1 per reset slot) and actual `seeds` / `max_steps_per_env`. For partial resets, include `is_partial=True` and `env_ids` matching observation order.
- **`_on_take_action(session_id, actions, *, batch_id=None, env_ids=None)`**:
  - When `env_ids` is passed, `actions[i]` targets slot `env_ids[i]`.
  - Validate **all** selected active slots with `check_action(action, self.task_specs[slot]["metadata"]["action_spec"])` and bounds **before** mutating any robot.
  - **Independent slots** (`supports_independent_step=True`): leave unselected and finished slots unchanged. **Shared clocks**: reject incomplete active selections with `RequestRejected(ErrorCode.UNSUPPORTED_OPERATION, ...)`.
  - **Always return full-session lists** (`step_counts`, `dones`, `executed`, optional `observations`) in `0..N-1` session order!
  - **Errors & partial feedback**:
    - Raise `RequestRejected(...)` (`write_state="unchanged"`) **only** when rejected before mutating any slot.
    - For non-fatal per-part issues (e.g. IK failure where the step still advanced with known progress), return normally and attach `info=[{"code": "TargetNotApplied", "message": ..., "details": {"env_id": ..., "step": ..., "parts": [...], "reason": ...}}]`.
    - For unresolved state, raise `SandboxError(..., write_state="pending")`; for confirmed lost state, `write_state="lost"` (with `details={"env_ids": affected}` if isolated). See [Error Handling](error-handling.md).
  - **Termination**: With `terminate_on_success=False`, latch success and continue to `max_steps`; with `True`, mark the slot done on success.

### Report the score

- **`_on_score(session_id, *, batch_id=None, final_check=False, env_ids=None)`**: Return plain Python lists for `scores`, `goal_success`, `dones`, `step_counts`, and `reward_breakdown` in requested `env_ids` order (or full session order). Convert NumPy scalars/arrays first.
- **`_on_finish(session_id, *, batch_id=None)`**: Return all 5 score fields in session order plus `summary` (`num_envs`, `mean_score`, `success_rate`, optional `valid_count`, `invalid_env_ids`, `by_task`) and optional `artifacts` / `video_paths`.

---

## Optional methods

<details>
<summary><strong>Click to expand optional hooks &amp; capability flags</strong></summary>

| Hook | Default | When to override |
| --- | --- | --- |
| `_on_health()` | Reports ready until `close()`. | Report simulator startup progress or backend faults. |
| `_on_get_obs(session_id, *, batch_id=None, env_ids=None)` | Returns `None` (uses cached snapshot). | Capture live observations on demand (can run concurrently with actions). |
| `_on_take_action_chunk(session_id, action_chunks, *, batch_id=None, env_ids=None)` | Raises `UNSUPPORTED_OPERATION`. | Execute `K`-step chunks; poll `self.is_cancel_requested(slot)` between steps and set `cancelled=True` when stopped. |
| `_on_abort(session_id, *, batch_id=None, reason="")` | Echoes abort result. | Stop in-flight simulator work or discard recordings. |
| `_on_close_session(session_id)` | Returns `ok=True`. | Free per-session scenes while keeping the process reusable. |
| `_on_close()` | No-op. | Shut down simulator engine / GPU context shared across sessions. |
| `_on_get_robot_description(spec, env_cfg_type)` | Built from `spec["metadata"]`. | Attach parsed URDF: `robot_description(spec, urdf=parse_urdf(path))`. |
| `_on_get_doc(task_specs, robot)` | Built with `render_doc`. | Append benchmark-specific notes via `render_doc(..., notes=...)`. |

Advertise optional features in `capabilities()` only when implemented: `supports_independent_reset`, `supports_independent_step`, `supports_action_chunk`, `supports_cancel_chunk`, `supports_depth`, `supports_camera_meta`, `supports_video_recording`, `supports_seed_layout`.

</details>

---

## Try your own simulator

### Integration checklist

1. Run one successful and one failed episode via `open_source(YourEnv)`. Verify `get_obs()`, `goal_success`, and `scores`.
2. Call `reset()` twice in the same session and verify prior step counts and scores clear cleanly.
3. Send a malformed action (flat vector or missing field) and confirm `RequestRejected(ErrorCode.INVALID_ACTION)` is raised without advancing simulator state.
4. Print `env.get_doc()` and `env.get_robot_description()` to confirm consumers see accurate shapes, units, and frames.
5. Expose over RPC using `serve()` and verify with `connect_rpc()`.

### Serve independent sessions over RPC

```python
from robosandbox_api import serve

# Single shared instance (one active session at a time; best for exclusive GPU simulators)
serve(YourEnv(), host="127.0.0.1", port=19100, auth_token_file="/path/to/token")

# Or a zero-argument factory (one independent BaseEnv per session, routed by session_id)
serve(YourEnv, host="127.0.0.1", port=19100, auth_token_file="/path/to/token")
```

Both modes serialize simulator mutations onto a single thread (`MainThreadDispatcher`) with timeout watchdog protection. Use separate OS processes or containers for parallel physics or hard fault isolation.

---

## Next steps

- [Provider Demos](../demos/provider/README.md) — Walk through `ReachTargetEnv`, `DemoSourceRobotEnv`, and `serve.py`
- [Complete API & Data Format Reference](base-env-api.md) — Exact hook contracts, Result `TypedDict`s, and Robot Data Format v2.0
- [Simulator Adapters](../adapters/README.md) — Production integrations for RoboDojo and RoboTwin
- [Session Access & Isolation](session-access.md) — How candidate filtering interacts with your `state_spec` and `robot_spec`
