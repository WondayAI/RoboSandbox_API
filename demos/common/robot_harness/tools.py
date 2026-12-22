"""Model tools use the SDK's batch order and complete native actions."""

import numpy as np

from robosandbox_api import check_action, encode_rgb_jpeg


def function(name, description, **properties):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


TOOLS = [
    function("get_obs", "Read active slot IDs, states and RGB images in camera index order."),
    function(
        "take_action",
        "Send one complete action per active slot in get_obs order.",
        actions={
            "type": "array",
            "items": {"type": "object"},
            "description": "Map every part to its target field and numeric array per action_spec.",
        },
    ),
    function("finish", "Stop the agent when you have completed the task."),
]


def get_obs(env, ids):
    frame = env.get_obs(env_ids=ids)
    slots, images = [], []
    for i, obs in zip(ids, frame["observations"], strict=True):
        cameras = {}
        for name, camera in obs["vision"].items():
            if "color" in camera:
                rgb = camera["color"]
                cameras[name] = len(images)
                images.append(encode_rgb_jpeg(rgb) if isinstance(rgb, np.ndarray) else rgb)
        slots.append({"env_id": i, "state": obs["state"], "cameras": cameras})
    return slots, images


def take_action(env, ids, actions):
    spec = env.action_spec
    for action in actions:
        check_action(action, spec)
    result = env.take_action(actions, env_ids=ids)
    skipped = [i for i in ids if not result["executed"][i]]
    if skipped:
        raise RuntimeError(f"Environment skipped actions for active slots {skipped}")
    return result
