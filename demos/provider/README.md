[RoboSandbox_API](../../README.md) › [Demos](../README.md) › **Provider Demos**

# Provider Demos

Building your own adapter? The [`BaseEnv` provider guide](../../docs/provider-guide.md) explains the required methods, optional hooks, data formats and session lifecycle.

A provider defines the task, applies each action and computes the score. Start with [ReachTargetEnv](reach_target.py). It implements one sliding joint in Python, so you can read every state change without installing a simulator.

## Follow one move

Run `python demos/consumer/first_episode.py` from the repository root after `python -m pip install -e .`. Keep [the consumer](../consumer/first_episode.py) and [the provider](reach_target.py) open side by side.

| Consumer call | Method to implement on `BaseEnv` | What the slider does |
| --- | --- | --- |
| `env.capabilities()` | `capabilities` | Advertises one task, `reach_target`, and one slot. |
| `env.create_session(...)` | `_on_create_session` | Selects the task, step limit and whether to stop on success, and returns each slot's `TaskSpec` (including `arm/joint_state` in meters). |
| `env.reset()` | `_on_reset` | Starts at 0 cm with a target of 3 cm. |
| `env.take_action([{"arm": {"joint_state": [0.01]}}])` | `_on_take_action` | Moves one centimeter. Read the new position with `env.get_obs()`. |
| `env.score()` | `_on_score` | Awards 1 if the slider reached the target, otherwise 0. |
| `env.finish()` | `_on_finish` | Returns the final score and a one-slot summary. |

Try changing `target_cm` in the provider from `3` to `-2`. Run the consumer again. The same policy now moves left twice because it reads the target from the task's `extensions`.

## Connect a simulator

1. Subclass [BaseEnv](../../src/robosandbox_api/base_env/source.py) and implement the methods above. Describe the units, dimensions and names your robot uses.
2. In the consumer, pass your environment class to `open_source`. Create a session for a task and adapt the policy to the `action_spec` returned in `session["task_specs"]` (or `env.action_spec`).
3. To accept remote clients, pass an instance to `serve()` in the simulator process. See [serve.py](serve.py) and the [two-terminal walkthrough](../README.md#local-rpc-walkthrough).

| Reference | Use it to learn about |
| --- | --- |
| [Mock robot](mock_robot.py) | Joint and end-effector control, camera frames, multiple slots and action chunks. It scores the fraction of steps executed. |
| [RoboDojo](../../adapters/robodojo/env.py) · [server](../../adapters/robodojo/serve.py) | Running several copies of one task in Isaac Sim and resetting them together. |
| [RoboTwin](../../adapters/robotwin/env.py) · [server](../../adapters/robotwin/serve.py) | Running a single task per SAPIEN instance. |

See [adapter setup](../../adapters/README.md) for the upstream repositories, simulator dependencies and assets.
