[RoboSandbox_API](../README.md) › [Docs](README.md) › **Error Handling & Action Feedback**

# Error Handling & Action Feedback

This document defines the fault, partial-feedback, and recovery contract shared across `BaseEnv`, RPC (`RpcEnv` / `AsyncRpcEnv` / `RpcEnvServer`), `SessionLink`, and `AsyncPodPool`. For the full 21-code `ErrorCode` table, see [API Reference — Errors](base-env-api.md#errors).

## Three Core Principles

1. **Preserve the episode by default.** A failed call means *that request* failed. Keep going if state is confirmed consistent; pause conflicting writes if mutation outcome is unconfirmed; retire affected episodes only when state is confirmed unrecoverable.
2. **Define every error once.** Failed calls raise `SandboxError`; valid results with local non-fatal issues return optional `info: list[Diagnostic]`. Both share `code`, `message`, and `details` from [`errors.py`](../src/robosandbox_api/base_env/errors.py).
3. **`SessionLink` only enforces visibility.** It exposes, hides, or redacts fields by `ErrorCode` — never re-attributing faults, changing retry decisions, or altering episode state.

```mermaid
flowchart TD
    A["SDK / Provider / RPC detects issue"] --> B{"Trusted call result available?"}
    B -->|Yes| C["Normal result + optional info"]
    B -->|No| D["Raise SandboxError"]
    C --> E["Log original event once"]
    D --> E
    E --> F["Control client gets full diagnostics"]
    E --> G["Access policy filters by ErrorCode"] --> H["SessionLink"]
    C --> I["Commit confirmed progress"]
    D --> J{"Write effect & episode state"}
    J -->|"unchanged / consistent"| K["Keep episode alive"]
    J -->|"pending (unconfirmed)"| L["Pause writes & recover_action()"]
    L -->|"Confirmed progress"| I
    L -->|"Confirmed not applied"| K
    L -->|"Confirmed unrecoverable"| M["Retire affected episode only"]
    J -->|"lost"| M
```

---

## 1. Result Semantics & Partial Diagnostics (`info`)

When a provider allows unaffected parts to keep moving (see [Section 6](#6-native-adapter-boundaries) for WonderSim specifics) and can confirm exact progress, return a normal result with `info: list[Diagnostic]` (omitted when empty). Example: slot `0` was at step 10, runs a 3-step chunk (steps 11–13), and left-arm IK fails on step 12 while the right arm completes all 3 steps:

```json
{
  "step_counts": [13],
  "dones": [false],
  "executed_steps": [3],
  "cancelled": false,
  "info": [{
    "code": "TargetNotApplied",
    "message": "Inverse kinematics failed",
    "details": {"env_id": 0, "step": 12, "parts": ["left_arm"], "reason": "ik_failed"}
  }]
}
```

- `executed` / `executed_steps` report whether/how many control steps advanced; `info` reports per-part issues with actual `env_id` and cumulative 1-based `step`.
- Chunks preserve every diagnostic across the executed prefix. Only set `cancelled=True` when stopped by `cancel_chunk()`. If progress cannot be trusted, raise `SandboxError` instead of fabricating a success result.
- Only the layer with ground truth emits diagnostics: the SDK never runs extra IK checks or infers failures from stationary joints.

---

## 2. Error Classification & Fault Attribution

All layers share `ErrorCode`, `SandboxError`, and `ErrorClassification` in [`errors.py`](../src/robosandbox_api/base_env/errors.py).

| Attribute | Purpose | Examples |
| --- | --- | --- |
| `code` | Machine-readable error code (wire string in RPC & `Diagnostic.code`) | `ErrorCode.INVALID_ACTION` (`"InvalidAction"`), `"TargetNotApplied"` |
| `source` | Layer that detected the error | `"sdk"`, `"provider"`, `"server"`, `"transport"`, `"access"` |
| `fault_owner` | Attribution for RL/eval accounting | `"policy"` (bad input), `"sim"` (crash/bad result), `"infra"` (network/busy), `None` |
| `write_state` | Confirmed effect on episode state | `"unchanged"`, `"pending"`, `"lost"`, or `None` |
| `retryable` / `has_valid_reward` | Scheduler hints for episode-level retry & RL sample filtering | `True`/`False` (never triggers automatic `abort()`) |

| Category | `ErrorCode`s | Default Handling |
| --- | --- | --- |
| **Request & capability** | `INVALID_ACTION`, `INVALID_FRAME`, `UNKNOWN_MESSAGE_TYPE`, `TASK_NOT_FOUND`, `UNSUPPORTED_OPERATION` | When rejected pre-mutation (`unchanged`), fix request and continue. |
| **Auth & references** | `UNAUTHORIZED`, `STALE_EPISODE`, `SESSION_NOT_FOUND` | Stop using invalid token/stale ref; never terminates another active episode. |
| **Capacity & queueing** | `SLOT_BUSY`, `CAPACITY_EXCEEDED`, `QUEUE_TIMEOUT` | Wait, pick another slot/Pod, or reduce batch when undispatched. |
| **RPC transport** | `CONNECT_FAILED`, `CONNECTION_LOST`, `TIMEOUT` | Recover based on whether write was dispatched (see Section 3). |
| **Sim & provider** | `INVALID_PROVIDER_RESULT`, `INTERNAL`, `ENV_TIMEOUT`, `RESET_FAILED`, `SIMULATOR_CRASHED` | Reads keep episode; writes check progress; rebuild only on confirmed state loss. |
| **Partial execution** | `TARGET_NOT_APPLIED` | Attached in `info` when progress is trusted (`has_valid_reward=True`). |
| **Redacted link error** | `OPERATION_FAILED` | Public error returned by `SessionLink` when hiding internal failures. |

---

## 3. Provider Reporting & RPC Action Recovery

### How Providers Report Execution Facts

Validate the entire request **before** mutating any slot, then raise `RequestRejected` (which automatically sets `write_state="unchanged"`):

```python
from robosandbox_api import ErrorCode, RequestRejected

if len(actions) != num_envs:
    raise RequestRejected(ErrorCode.INVALID_ACTION, f"expected {num_envs} actions, got {len(actions)}")
```

| `write_state` | Meaning & Required Handling |
| --- | --- |
| `"unchanged"` | Confirmed zero state mutation (`RequestRejected`, `QUEUE_TIMEOUT`). Fix input and continue. |
| `"pending"` | Mutation outcome unconfirmed. Pause further actions/finish; reads, `cancel_chunk`, and `recover_action` remain available. |
| `"lost"` | Episode state cannot be trusted. Isolate specific slots only when `details["env_ids"]` is set and both independent step & reset are supported; otherwise clean up the full batch. |
| `None` | Undeclared effect. If an action hook raises `INVALID_ACTION`/`INVALID_FRAME`/`UNSUPPORTED_OPERATION` without `write_state`, `BaseEnv` cross-checks `_on_score(final_check=False)` against the committed snapshot to decide whether the episode remains consistent or becomes `"lost"`. |

### Recovering a Pending RPC Action (`recover_action`)

On timeout, disconnect, or server-reported `pending`, the RPC client automatically queries the original `request_id` once with `replay_only=True` (never dispatching a second action). If still pending, callers can explicitly recover on the same client or `SessionLink`:

```python
from robosandbox_api import SandboxError

try:
    result = env.take_action_chunk(chunks)
except SandboxError as exc:
    if exc.write_state != "pending" or "request_id" not in exc.details:
        raise
    result = env.recover_action(exc.details["request_id"])  # `await` on AsyncRpcEnv / AsyncSessionLink
```

<details>
<summary><strong>Server-side idempotency, cache eviction, and lifecycle boundaries</strong></summary>

- `RpcEnvServer` validates instance ID, authorization, session, episode, and payload digest before replaying a cached reply.
- If a simulator step times out, the server returns a provisional `pending` response while the running task retains the sim lock and caches its final reply upon completion. Competing writers time out with `QUEUE_TIMEOUT` (`unchanged`). Late replies can never overwrite a newer episode even if `batch_id` is reused.
- Reply caches are bounded: if an already-applied request's reply was evicted, conflicting writes are paused until the control client calls `abort()` or full `reset()`. Server restarts never replay across instances.
- Read-only calls (`get_obs`) can simply be retried after reconnect. Lifecycle calls (`create_session`, `reset`, `finish`, `abort`) have no `recover_action` endpoint — recover ambiguous resets with a full `reset()`.

</details>

---

## 4. `SessionLink` Visibility Policy

[`SessionGateway`](../src/robosandbox_api/access/gateway.py) and [`access/policy.py`](../src/robosandbox_api/access/policy.py) enforce one shared error/diagnostic visibility table across local and remote links:

| Visibility | Scope | Candidate Sees |
| --- | --- | --- |
| **Public** | Safe request/capability/link errors (e.g. `UNSUPPORTED_OPERATION`, `STALE_EPISODE`) | Public error code and vetted fixed message. |
| **Hidden (default)** | Undeclared codes, backend/sim faults, scoring details, other sessions, scheduler internals | `OperationFailed` with fixed message + `write_state` only; private `info` entries are omitted. |
| **Redacted (exceptions)** | `INVALID_ACTION` | Only public `action_spec` field path, expected shape/dim, and actual dim. |
| **Redacted (exceptions)** | `TARGET_NOT_APPLIED` | Only authorized `env_id`, `step`, public part names, and approved `reason`. |

Filtering happens before sending or caching public responses — never leaking raw tracebacks, tokens, rewards, or solver internals while still preserving `write_state` so links never mistake a hidden failure for a retryable no-op.

---

## 5. Logging, Pool Stats & Verification

<details>
<summary><strong>Structured logging, <code>AsyncPodPool</code> accounting, and test coverage</strong></summary>

- **Logging (`robosandbox_api` logger):** Emits structured `extra` keys (`operation`, `request_id`, `session_id`, `episode_id`, `elapsed_s`, plus `code`, `source`, `write_state` on failures) without logging tokens, camera frames, full actions, or raw solver output.
- **`AsyncPodPool`:** Retains usable episodes after rejected actions, surfaces `info`, `source`, `write_state`, and `request_id` on `RolloutOutcome`, counts `succeeded`, `pending`, `retained_episodes`, invalid rewards, retries, and `diagnostics` in `PoolStats`, and treats terminal `sim_crash` as an infrastructure/sim fault rather than a zero-reward policy sample.
- **Test suites:** [`test_feedback.py`](../tests/base_env/test_feedback.py) (lost-reply RPC recovery), [`test_session_access.py`](../tests/access/test_session_access.py) (local/RPC sync/async redaction), and [`test_rollout_faults.py`](../tests/base_env/test_rollout_faults.py) (`sim_crash` vs zero score).

</details>

---

## 6. Native Adapter Boundaries

### WonderSim Images

- **Existing / older images** continue working over RPC `3.0` (`open_docker` / `connect_rpc` with `WonderSimRpcEnv`). Only servers advertising `replay_only` support `recover_action()`, and cache eviction on older servers may return `STALE_EPISODE`. When execution outcome is unknown on older images, stop writing and let the control client clean up.
- **Current SDK-bundled images** validate IK across the batch before advancing a control step; an IK failure raises `INVALID_ACTION`:
  - On a single step or step 1 of a chunk, no step advances — fix the action and continue the same episode.
  - On step 3 of a chunk, `SandboxError.details["executed_steps"]` reports `[2]` (single-slot), so control clients know steps 1–2 committed and continue from step 3.
  - On a `SessionLink` (which hides raw error details), call `link.get_obs()` to inspect confirmed `step_counts` and `dones`.

<details>
<summary><strong>Other optional adapters (RoboTwin &amp; RoboDojo)</strong></summary>

- **RoboTwin** ([`adapters/robotwin/env.py`](../adapters/robotwin/env.py)): Mid-episode native crashes stop execution and raise `SIMULATOR_CRASHED` with `details["completed_steps"]` (never padding remaining steps to fabricate a score).
- **RoboDojo** ([`adapters/robodojo/env.py`](../adapters/robodojo/env.py)): Upstream `EvalEnv` only dispatches IK-successful arm commands and does not currently expose per-arm IK failure signals to the adapter.

</details>
