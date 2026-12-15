"""State metadata shared by the RoboTwin and RoboDojo adapters."""

from robosandbox_api import ActionSchema, ObservationSchema


def robot_observation_schema(
    joint: ActionSchema,
    ee: ActionSchema,
    *,
    joint_states: bool = True,
    ee_poses: bool = True,
) -> ObservationSchema:
    # These two adapters report joint positions and poses independently of
    # the selected control mode. Both normalize observed arrays to float32.
    fields = dict(joint["fields"]) if joint_states else {}
    if ee_poses:
        fields.update(
            (key, field)
            for key, field in ee["fields"].items()
            if field.get("semantic") == "ee_pose"
        )
    return {
        "state": {
            key: {
                **{k: v for k, v in field.items() if k not in ("dim", "dtype")},
                "shape": [field["dim"]],
                "dtype": "float32",
            }
            for key, field in fields.items()
        }
    }
