"""Started by 02_examiner.py. Return early when the policy decides to stop."""

import json
import sys

from robosandbox_api import hold_action
from robosandbox_api.access import SessionAuth, link_session

if __name__ == "__main__":
    auth = SessionAuth(**json.load(sys.stdin))
    with link_session(auth=auth) as view:
        print("Task", view.instructions[0])
        # The candidate can stop before the step budget is exhausted.
        for _ in range(2):
            if view.is_done:
                break
            view.take_action([hold_action(view.get_obs()["observations"][0], view.action_spec)])
        print("Candidate steps", view.step_counts)
