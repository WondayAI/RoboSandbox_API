# Give a candidate access to an episode

The **examiner** creates a session with full access to the environment and calls `reset()`. The **candidate** joins the current episode with `link_session` or its evaluation helper, `exam_view`. Joining reads the latest snapshot without resetting the task or taking an action.

Pass exactly one of `env` or `auth` to either entry point. An `env` can come from Source, RPC or Docker. To use `auth`, host the environment on an [RPC server with authentication enabled](../demos/README.md#local-rpc-walkthrough).

| Where the policy runs | How it joins | How access is limited |
| --- | --- | --- |
| Trusted code in the examiner's process | `exam_view(env=env)` | The view exposes a limited set of methods to prevent accidental misuse. |
| A separate candidate process | `link_session(auth=auth)` | The server checks the credential, episode and permitted operation on every request. |

Use a fixed step limit and leave `terminate_on_success=False` and `auto_reset=False` when creating the session. The candidate can stop its policy early. The examiner decides when to score and finish the episode.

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

Send only `SessionAuth` to the candidate. For example, send `dataclasses.asdict(auth)` over a secure interprocess channel and reconstruct it with `SessionAuth(**data)`. Keep credentials out of logs, URLs and command-line arguments. Isolate the candidate from the examiner's memory, container management interfaces, service credentials and simulator files.

### Candidate

```python
from robosandbox_api.access import link_session

def candidate(auth, policy):
    with link_session(auth=auth) as view:
        while not view.is_done:
            view.take_action(policy(view.get_obs()["observations"]))
```

For an asynchronous client, use `async with await link_session_async(auth=auth) as view` or `exam_view_async`. `get_obs()` reads the current visible frames. After `take_action()` or `take_action_chunk()`, call `get_obs()` again for fresh frames. Use `await` for `get_obs`, `take_action`, `take_action_chunk` and `cancel_chunk(env_ids=None)`. Asynchronous RPC and Docker examiners can use `issue_token_async` and `revoke_token_async`.

## What the candidate can see

By default, the candidate can read RGB images, declared robot state, task instructions and the action spec. For each slot, `view.task_specs` describes only the fields the candidate can see, and `view.get_doc()` and `view.get_robot_description(slot)` are built from those specs. The server withholds rewards, scores, success flags, termination reasons, `privileged_info`, `extensions` and any state that the task does not declare.

A state field reaches the candidate only when the slot's `state_spec` declares it with a standard [part and field name](base-env-api.md#parts-and-fields), it is not marked `privileged` and its `source` is not `ground_truth`. On a mobile robot, a reading measured from the scene-fixed `env` frame reveals where the robot is, so it is withheld. So is camera `extrinsics`, because a scene camera's pose relative to the moving base reveals the base's motion. Readings in `odom`, `base`, `heading`, `ee`, `tcp` or `camera` pass unless they are measured from `env`. See [candidate access](base-env-api.md#candidate-access) for the full rules.

The examiner controls sensor collection and visibility separately. For example, create the session with `SensorConfig(depth=True, calibration=True)` to collect both types of data. Use `issue_token(env, sensors=SensorConfig(calibration=True))` to share only calibration data from those two sensors. For a local view, set the same permissions with `exam_view(env=env, sensors=...)`.

## When access ends

- Expired or revoked credentials prevent further reads and actions, including on an open connection.
- A full or partial reset, `finish()`, `abort()`, session closure, instance reclamation or a server restart invalidates the episode's credentials. Disconnecting the candidate leaves the examiner's environment open.
- The server checks the session binding and permissions on each request. After an interruption, the SDK reconnects with the same credential. If the server cannot issue or verify it, the operation fails without granting full access.
- Docker runs the RPC server inside the container. A loopback address works only on the same host. For remote candidates, provide a reachable, encrypted endpoint and pass `endpoint="wss://..."` when issuing the credential.

Run `python demos/consumer/evaluation/examiner.py` to see how the [examiner](../demos/consumer/evaluation/examiner.py) starts a [separate candidate](../demos/consumer/evaluation/candidate.py), delivers the credential and revokes it.
