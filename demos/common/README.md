[RoboSandbox_API](../../README.md) › [Demos](../README.md) › **Shared Harness**

# Shared Code for Model and Deployment Demos

To **run a demo**, start with the [consumer guide](../consumer/README.md). Read this page when you want to change how a model interacts with a robot.

Follow [tool_calling.py](../consumer/inference/tool_calling.py) first. A scripted model asks which actions are available, reads the latest observation, acts twice and stops.

```text
describe_robot -> get_obs -> act -> act -> finish
```

The code that runs this loop lives in `robot_harness/`. The [inference](../consumer/inference/run_inference.py) and [Slime training](../consumer/rl/train_slime.py) examples share it. The [deployment examples](../consumer/README.md#connect-to-an-environment) use [episode_loops.py](episode_loops.py) for short rollouts and evaluations.

| File | What to look for |
| --- | --- |
| [env_factory.py](env_factory.py) | Select Source, RPC, Docker, RoboTwin or RoboDojo with `--provider`. |
| [adapter.py](robot_harness/adapter.py) | Build a `TurnContext` from the task, initial observation and action spec for one slot. |
| [tools.py](robot_harness/tools.py) | Inspect the four tools, their arguments and the log of calls. |
| [actions.py](robot_harness/actions.py) | Convert absolute targets or relative changes into a complete action for one slot. |
| [harness.py](robot_harness/harness.py) | Follow the model and tool calls inside `Harness.run_turn(ctx)`. |
| [models.py](robot_harness/models.py) and [codec.py](robot_harness/codec.py) | Plug in a model, encode messages and images, and parse tool calls. |

## Use the same tools for evaluation and training

The **examiner** creates the session, calls `reset()` and controls scoring. A trusted policy in the same process can use `exam_view(env=env)`. A candidate in a separate process receives a credential and passes the view from `link_session(auth=auth)` to the same `build_context` function. See the [examiner demo](../consumer/evaluation/examiner.py).

The **trainer** can use the full environment to read episode scores. In the following example, `model` is the model you want to run.

```python
from demos.common.robot_harness import Harness, build_context
from robosandbox_api.access import exam_view

harness = Harness(model, max_turns=6)

async def evaluate(env):
    # The examiner has already created the session and called reset().
    with exam_view(env=env) as view:
        ctx = build_context(view)
        trajectory = await harness.run_turn(ctx)
    return trajectory, env.finish()

async def rollout(env):
    # The trainer has created the session. The harness reads the first frame with get_obs().
    env.reset()
    ctx = build_context(env)
    trajectory = await harness.run_turn(ctx)
    return trajectory, env.finish()
```

| Model tool | What happens when the model calls it |
| --- | --- |
| `describe_robot` | Reads `task_specs[slot_idx]` and the visible observation to describe the actions, observation fields and cameras. |
| `get_obs` | Calls `get_obs(env_ids=[slot_idx])` for images and robot state. Falls back to the latest snapshot if live observations are unavailable. |
| `act` | Fills in missing action fields and calls `take_action` or `take_action_chunk`. Other slots advance while holding their current pose. The tool reports an error if it lacks the state needed to hold a pose. |
| `finish` | Records the policy's final response and stops the model loop. The caller scores and finishes the episode. |

`Harness` stores the model, system prompt, sampling settings and turn limit. `build_context` reads the task name and instruction for the selected slot and binds the tools. `harness.run_turn(ctx)` keeps a separate conversation for each task and sends tool results, including images, back to the model. Inspect `turns`, `tool_trace` and `stop_reason` in the returned trajectory.

To write your own loop, keep `build_context`. Read `ctx.instruction`, list the available tools with `ctx.tools.declarations()` and call them with `ctx.tools.execute(name, arguments)`.
