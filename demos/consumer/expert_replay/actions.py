"""Complete partial recorded commands for the replay and WonderSim demos."""

import numpy as np

from robosandbox_api import check_action, hold_action, part_kind
from robosandbox_api.data_format import POSE_FIELDS
from robosandbox_api.data_format.actions import _EXCLUSIVE_ACTION_FIELDS


def make_action(obs, action_spec, *, action):
    """Hold unrecorded parts, using the recorded arm's control mode on both arms."""
    modes = {
        part_kind(part): name
        for part, values in action.items()
        for name in values
        if name in _EXCLUSIVE_ACTION_FIELDS
    }
    missing = {}
    for part, fields in action_spec.items():
        given = action.get(part, {})
        if _EXCLUSIVE_ACTION_FIELDS.intersection(given):
            continue
        mode = modes.get(part_kind(part))
        if not given and mode in fields:
            missing[part] = {mode: fields[mode]}
        elif given:
            missing[part] = {
                name: field
                for name, field in fields.items()
                if name not in given and name not in _EXCLUSIVE_ACTION_FIELDS
            }
        else:
            missing[part] = fields

    complete = hold_action(obs, missing)
    for part, fields in action.items():
        complete.setdefault(part, {}).update(fields)
    checked = check_action(complete, action_spec)
    for part, fields in checked.items():
        for name in POSE_FIELDS.intersection(fields):
            if action_spec[part][name]["mode"] == "absolute":
                pose = fields[name].copy()
                norm = np.linalg.norm(pose[3:])
                if norm < 1e-6:
                    raise ValueError(f"Invalid quaternion in {part}/{name}")
                pose[3:] /= norm
                fields[name] = pose
    return checked
