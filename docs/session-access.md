[RoboSandbox_API](../README.md) › [Docs](README.md) › **Session Access & Isolation**

# Session Access & Isolation

The **examiner** owns the full environment (`create_session`, `reset`, `score`, `finish`, `abort`, `close_session`). The **candidate** joins an already-reset, fixed-length episode through `exam_view` (same process) or `link_session` (separate process / remote) with read/act access only — never seeing seeds, scores, success flags, `privileged_info`, or `extensions`.

**Jump to:** [Same-process view](#run-a-trusted-policy-in-the-same-process) · [Separate-process candidate](#run-the-candidate-in-a-separate-process) · [Link reference](#session-link-reference) · [Public visibility](#what-the-candidate-can-see) · [Revocation](#when-access-ends)

```text
Examiner (control token)                     Candidate (scoped SessionAuth)
  create_session(terminate_on_success=False)
  reset(seeds=[...])
  issue_token(env, ttl_s=900) ─────────────► link_session(auth=auth)
                                               loop: get_obs() -> take_action()
  revoke_token(env, auth.grant_id) ◄────────── (stops or reaches max_steps)
  finish() -> official scores & verdict
```

| Where the policy runs | Entry point | How access is enforced |
| --- | --- | --- |
| Trusted code in examiner process | `exam_view(env=env)` | Exposes only public read/act methods to prevent accidental leakage. |
| Separate / untrusted process | `link_session(auth=auth)` | RPC server enforces credential, episode binding, and public-field policy on every call. |

> **Required session flags:** Create the session with a fixed `max_steps`, `terminate_on_success=False`, and `auto_reset=False`. Both `exam_view` and `link_session` accept `(*, env=None, auth=None, sensors=None)` (pass exactly one of `env` or `auth`; `sensors` applies only to the `env` form because `auth` already fixes visible sensors).

---

## Run a trusted policy in the same process

```python
from robosandbox_api import hold_action, open_source
from robosandbox_api.access import exam_view
from demos.provider.mock_robot import DemoSourceRobotEnv

with open_source(DemoSourceRobotEnv) as env:
    env.create_session(tasks="align_blocks", num_envs=1, max_steps=3)
    env.reset()
    with exam_view(env=env) as view:
        while not view.is_done:
            view.take_action([hold_action(view.get_obs()["observations"][0], view.action_spec)])
    print(env.finish()["scores"])
```

Use same-process views only for trusted code (Python code in the same process can inspect process memory).

---

## Run the candidate in a separate process

Host the environment on an authenticated RPC server (via `connect_rpc`, `open_docker`, or `RpcEnvServer`). Run `python demos/consumer/evaluation/examiner.py` (with `.[rpc]`) to see a complete runnable two-process example.

### Examiner

```python
from robosandbox_api import connect_rpc
from robosandbox_api.access import issue_token, revoke_token

with connect_rpc(url, auth_token=control_secret) as env:
    env.create_session(tasks="align_blocks", num_envs=1, max_steps=200)
    try:
        env.reset(seeds=[42])
        auth = issue_token(env, ttl_s=900)
        try:
            launch_and_wait(auth)  # pass SessionAuth via stdin/IPC, never CLI args or logs
        finally:
            revoke_token(env, auth.grant_id)
        print(env.finish()["scores"])
    finally:
        env.close_session()
```

`issue_token(env, *, ttl_s=900, sensors=None, endpoint=None)` returns a `SessionAuth` (`endpoint`, `token`, `grant_id`, `expires_at`). Serialize with `dataclasses.asdict(auth)` over a secure channel (e.g. stdin/IPC) and reconstruct with `SessionAuth(**data)`.

### Candidate

```python
from robosandbox_api.access import link_session

def candidate(auth, policy):
    with link_session(auth=auth) as view:
        while not view.is_done:
            ids = view.active_env_ids
            observations = view.get_obs(env_ids=ids)["observations"]
            result = view.take_action(policy(observations), env_ids=ids)
            print("Steps per slot", result["step_counts"])
```

---

## Session link reference

| Call / Property on `view` | Behavior |
| --- | --- |
| `initial_obs(env_ids=None)` | Cached join-time snapshot in requested order (no simulator call). |
| `get_obs(env_ids=None)` | Fresh `observations`, `step_counts`, and `dones` in requested order. |
| `take_action(actions, env_ids=None)` | One action per requested ID; returns `step_counts`, `dones`, `executed` (and filtered `info`) in **full session order**. |
| `take_action_chunk(action_chunks, env_ids=None)` | Executes chunk per selected slot if supported; returns full-session progress + `cancelled`. |
| `recover_action(request_id)` | Queries a `pending` RPC action issued on this same link without re-dispatching. |
| `cancel_chunk(env_ids=None)` | Requests cooperative cancellation at the next step boundary. |
| `get_doc()`, `get_meta_info(env_ids=None)`, `get_robot_description(env_ids=None)` | Public-spec documentation, metadata, and robot layout (URDF host paths stripped). |
| `close()` | Disconnects the link while leaving the examiner's session open. |
| **Properties** | `num_envs`, `task_names`, `instructions`, `task_specs`, `action_spec` (slot 0), `step_counts`, `active_env_ids`, `is_done`. |

<details>
<summary><strong>Async equivalents &amp; filtered diagnostics</strong></summary>

- **Async API:** Use `async with await link_session_async(auth=auth) as view` or `exam_view_async(...)`, and `issue_token_async` / `revoke_token_async` on the examiner side. `get_obs`, `take_action`, `take_action_chunk`, `recover_action`, `cancel_chunk`, and `close` are `async`; properties and `initial_obs` / `get_doc` / `get_meta_info` / `get_robot_description` stay synchronous.
- **Error & diagnostic filtering:** Links expose only approved public diagnostics (`TargetNotApplied` with slot, step, declared parts, and public reason; `InvalidAction` with public field path and dimensions). Private/internal failures raise `OperationFailed` with fixed messaging and `write_state`, hiding provider stack traces, scores, fault attribution, and retry advice. See [Error Handling](error-handling.md#4-sessionlink-visibility-policy).

</details>

---

## What the candidate can see

- **Visible by default:** RGB camera images, declared public robot `state`, `instruction`, `time`, `action_spec`, `bench_name`, `task_name`, `env_cfg_type`, and robot part dimensions (`joint_dim` / `control_dim`).
- **Always withheld:** `privileged_info`, `extensions`, seeds, rewards, scores, `goal_success`, `terminal_reason`, undeclared state fields, and provider URDF file paths.
- **Independent sensor permissions:** Collect depth & calibration on the session (`create_session(sensors=SensorConfig(depth=True, calibration=True))`) and selectively grant only what the candidate should see (`issue_token(env, sensors=SensorConfig(calibration=True))` or `exam_view(env=env, sensors=...)`).

<details>
<summary><strong>Full public-field &amp; mobile-robot filtering rules</strong></summary>

A `state/{part}/{field}` reading passes to the candidate only when:
1. `state_spec` declares it with a standard [Robot Data Format v2.0 part and field name](base-env-api.md#parts-and-fields).
2. `privileged` is not `True` and `source != "ground_truth"`.
3. On **mobile robots** (`robot_spec.is_mobile=True` or any `base` part present): only frames in `odom`, `base`, `heading`, `ee`, `tcp`, or `camera` pass; fields measured from `env` (or `base` when `robot_spec.base_link == "env"`) and camera `extrinsics` are withheld so scene-fixed poses cannot reveal chassis location/motion.

See [Candidate access](base-env-api.md#candidate-access) in the API reference.

</details>

---

## When access ends

- Expired or revoked credentials immediately block further reads and actions even on open WebSockets.
- Any full or partial `reset()`, `finish()`, `abort()`, `close_session()`, session replacement, or server restart invalidates all existing episode credentials.
- Disconnecting a candidate link never closes the examiner's session.
- For remote candidates against Docker containers (which bind `127.0.0.1` by default), expose a reachable TLS endpoint and pass `endpoint="wss://..."` to `issue_token(...)`.

---

## Next steps

- [Consumer Guide](consumer-guide.md#drive-a-batch-policy) — Drive a multi-slot batch policy over a session link
- [Error Handling](error-handling.md#4-sessionlink-visibility-policy) — Exact redaction rules for errors and `info`
- [Evaluation Demos](../demos/consumer/README.md#evaluate-a-candidate) — Runnable `local_exam.py` and `examiner.py`
