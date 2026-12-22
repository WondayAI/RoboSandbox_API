[RoboSandbox_API](../../README.md) › [Demos](../README.md) › **Shared Harness**

# Run a model with three robot tools

Run [tool_calling.py](../consumer/inference/tool_calling.py) for a CPU example. The scripted [MockModel](robot_harness/models.py) reads the current joint positions, sends them back as complete hold actions twice and stops.

```text
get_obs -> take_action -> get_obs -> take_action -> finish
```

The examiner owns the session. After `create_session()` with `auto_reset=False` and `terminate_on_success=False`, run one episode inside an async function.

```python
from demos.common.robot_harness import Agent, MockModel
from robosandbox_api.access import exam_view

agent = Agent(MockModel(), max_turns=6)

async def evaluate(env):
    episode = env.reset()
    with exam_view(env=env) as view:
        result = await agent.run(view, episode_id=episode["episode_id"])
    print(result.tool_trace, result.stop_reason)
    return env.finish()
```

[Agent.run](robot_harness/agent.py) starts a fresh conversation with the active slots' instructions and the shared `action_spec`. Each model call selects one of the [tools](robot_harness/tools.py).

| Tool | What the agent sees |
| --- | --- |
| `get_obs()` | A list of slot IDs, states and camera names mapped to image indices, plus RGB images. |
| `take_action(actions)` | One complete action per active slot in observation order. The result contains `executed`, `step_counts` and `dones` in full session order. Read the next frame explicitly with `get_obs()`. |
| `finish()` | Stops the agent. The examiner still owns scoring and `env.finish()`. |

A finished slot leaves the next action batch. The loop stops on `finish`, when every slot is done, or at `max_turns`. Observations and actions each use one turn. An invalid tool call or action raises immediately.

[run_inference.py](../consumer/inference/run_inference.py) selects an environment and model. The [SGLang backend](robot_harness/sglang.py) sends JPEG images inline and parses one Qwen XML tool call per response. It reuses the sampled token IDs in the next prompt. The [Slime hooks](../consumer/rl/slime_hooks.py) run one slot with early termination on success. They mask tool results and image patches so only assistant tokens contribute to the loss. Run [slime_rollout.py](../consumer/rl/slime_rollout.py) to inspect the rewards and token counts on CPU.
