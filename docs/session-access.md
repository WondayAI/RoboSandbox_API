[RoboSandbox_API](../README.md) › [Docs](README.md) › **Session Access & Isolation**

# Session Access & Isolation

The **examiner** creates a session with full access to the environment and calls `reset()`. The **candidate** joins the current episode with `link_session` or its evaluation helper, `exam_view`. Joining reads the latest snapshot without resetting the task or taking an action.

[Same-process view](#run-a-trusted-policy-in-the-same-process) · [Separate-process candidate](#run-the-candidate-in-a-separate-process) · [Link reference](#session-link-reference) · [Public visibility](#what-the-candidate-can-see) · [Revocation](#when-access-ends)

Both entry points accept `(*, env=None, auth=None, sensors=None)`. Pass exactly one of `env` or `auth`. An `env` can come from Source, RPC or Docker. To use `auth`, host the environment on an [RPC server with authentication enabled](../demos/README.md#local-rpc-walkthrough). Only the `env` form accepts a sensor selection. The credential already fixes the visible sensors.

| Where the policy runs | How it joins | How access is limited |
| --- | --- | --- |
| Trusted code in the examiner's process | `exam_view(env=env)` | The view exposes a limited set of methods to prevent accidental misuse. |
| A separate candidate process | `link_session(auth=auth)` | The server checks the credential, episode and permitted operation on every request. |

Use a fixed step limit and leave `terminate_on_success=False` and `auto_reset=False` when creating the session. A link requires both flags to be false. The candidate can stop its policy early. Only the examiner can reset, score, finish or abort the batch and release the session.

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

Python code in the same process can read process memory. Use this approach only with trusted code, even when the simulator runs remotely or in Docker.

## Run the candidate in a separate process

The examiner opens the full environment with `connect_rpc` or `open_docker`. The server needs a control credential to issue a `SessionAuth`. For a local Source environment, first host the same instance with `RpcEnvServer`, as shown in the [examiner demo](../demos/consumer/evaluation/examiner.py).

### Examiner

Your evaluation platform provides `launch_and_wait`. It starts an isolated candidate process, delivers the credential and waits for the policy to exit.

```python
from robosandbox_api import connect_rpc
from robosandbox_api.access import issue_token, revoke_token

with connect_rpc(url, auth_token=control_secret) as env:
    env.create_session(tasks="align_blocks", num_envs=1, max_steps=200)
    try:
        env.reset(seeds=[42])
        auth = issue_token(env, ttl_s=900)
        try:
            launch_and_wait(auth)
        finally:
            revoke_token(env, auth.grant_id)
        print(env.finish()["scores"])
    finally:
        env.close_session()
```

`issue_token(env, *, ttl_s=900, sensors=None, endpoint=None)` returns a `SessionAuth` with `endpoint`, `token`, `grant_id` and `expires_at`. Send only this credential to the candidate. For example, send `dataclasses.asdict(auth)` over a secure interprocess channel and reconstruct it with `SessionAuth(**data)`. Keep credentials out of logs, URLs and command-line arguments. Isolate the candidate from the examiner's memory, container management interfaces, service credentials and simulator files.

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

The policy returns one action per observation in the requested order. For `ids = [2, 0]` its first action goes to slot 2. Read that slot's status at `result["dones"][2]` in the [action result](base-env-api.md#take_action). To send one action for every slot, omit `env_ids`.

Run [`python demos/consumer/evaluation/demo_policy.py --stagger`](../demos/consumer/evaluation/demo_policy.py) to see one slot finish before the others and drop out of the next action request.

## Session link reference

| Call on `view` | Result |
| --- | --- |
| `initial_obs(env_ids=None)` | A list of frames copied from the moment the candidate joined, in requested order. No simulator call. |
| `get_obs(env_ids=None)` | Fresh `observations`, `step_counts` and `dones` in requested order. |
| `take_action(actions, env_ids=None)` | One action per requested ID. Returns `step_counts`, `dones` and `executed` for **all slots in session order**. |
| `take_action_chunk(action_chunks, env_ids=None)` | If supported, runs one sequence per selected slot in request order. Returns `step_counts`, `dones`, `executed_steps` and one `cancelled` flag. |
| `recover_action(request_id)` | Query a pending RPC action issued through this link. |
| `cancel_chunk(env_ids=None)` | Requests cancellation at the next step boundary if supported. Check the chunk result for actual progress. |
| `get_doc()`, `get_meta_info(env_ids=None)`, `get_robot_description(env_ids=None)` | Local documentation and metadata or robot descriptions built from the public specs. |
| `close()` | Disconnects this link and leaves the session open. A context manager does this on exit. |

`view.num_envs`, `view.task_names`, `view.instructions` and `view.task_specs` describe the session at join time. `view.step_counts`, `view.active_env_ids` and `view.is_done` start from that snapshot and update after this link's action calls. `is_done` means every slot has stopped. If another client moves the robots, read the counts and flags returned by `get_obs()` directly.

Both action methods can include `info`. The link exposes only approved diagnostics, including public action dimensions and the affected slot, step and declared parts for `TargetNotApplied`. Private diagnostic entries are omitted. Hidden failures raise `OperationFailed` with a fixed message and the write state. Provider text, scores, fault attribution and retry advice stay private.

If an action is `pending` and the error includes `details["request_id"]`, call `view.recover_action(request_id)` on that same link. A query checks the original authorization and returns the same filtered result without sending another action. See [error handling](error-handling.md).

For portability, use every ID in `view.active_env_ids` and stop when the list is empty. Only providers with `supports_independent_step` allow omitting an unfinished slot. The link has no `capabilities()` method. RoboTwin has only slot 0. Use distinct integer IDs for actions. Over RPC, explicit IDs require a [compatible server](base-env-api.md#take_action).

For an asynchronous client, use `async with await link_session_async(auth=auth) as view` or `exam_view_async`. Await `get_obs`, `take_action`, `take_action_chunk`, `recover_action`, `cancel_chunk` and an explicit `close`. Properties, `initial_obs`, `get_doc`, `get_meta_info` and `get_robot_description` remain synchronous. Asynchronous RPC and Docker examiners can use `issue_token_async` and `revoke_token_async`.

## What the candidate can see

By default, the candidate can read available RGB images, declared public robot state, task instructions and action specs. The link withholds seeds, rewards, scores, success flags, termination reasons, `privileged_info`, `extensions`, provider URDF files and undeclared state.

For slot `i`, read the task from `view.task_specs[i]`. The [simulator adapters](../adapters/README.md#read-the-policy-configuration) also expose `bench_name` and the resolved `env_cfg_type`. Use `view.task_specs[i]["metadata"]["action_spec"]` for that slot's command fields. `view.action_spec` describes only slot 0. Under `view.get_robot_description(env_ids=[i])[0]["parts"]`, `joint_dim` counts arm joints and `control_dim` counts independent end-effector commands when known.

A state field reaches the candidate only when the slot's `state_spec` declares it with a standard [part and field name](base-env-api.md#parts-and-fields), it is not marked `privileged` and its `source` is not `ground_truth`. On a mobile robot, a reading measured from the scene-fixed `env` frame reveals where the robot is, so it is withheld. So is camera `extrinsics`, because a scene camera's pose relative to the moving base reveals the base's motion. Readings in `odom`, `base`, `heading`, `ee`, `tcp` or `camera` pass unless they are measured from `env`. See [candidate access](base-env-api.md#candidate-access) for the full rules.

The examiner controls sensor collection and visibility separately. For example, create the session with `SensorConfig(depth=True, calibration=True)` to collect both types of data. Use `issue_token(env, sensors=SensorConfig(calibration=True))` to share only calibration data from those two sensors. For a local view, set the same permissions with `exam_view(env=env, sensors=...)`.

## When access ends

- Expired or revoked credentials prevent further server reads and actions, including on an open connection. The candidate retains any data already delivered.
- A full or partial reset, `finish()`, `abort()`, session closure, instance reclamation or a server restart invalidates the episode's credentials. Disconnecting the candidate leaves the examiner's environment open.
- The server checks the session binding and permissions on each request. After an interruption, the SDK reconnects with the same credential. If the server cannot issue or verify it, the operation fails without granting full access.
- Docker runs the RPC server inside the container. A loopback address works only on the same host. For remote candidates, provide a reachable, encrypted endpoint and pass `endpoint="wss://..."` when issuing the credential.

Run `python demos/consumer/evaluation/examiner.py` to see how the [examiner](../demos/consumer/evaluation/examiner.py) starts a [separate candidate](../demos/consumer/evaluation/candidate.py), delivers the credential and revokes it.

---

## Next steps

- [Consumer Guide](consumer-guide.md#drive-a-batch-policy) — Drive a multi-slot batch policy over a session link
- [BaseEnv API Reference](base-env-api.md#candidate-access) — Full public-field filtering rules
- [Evaluation Demos](../demos/consumer/README.md#evaluate-a-candidate) — Runnable local and isolated examples
