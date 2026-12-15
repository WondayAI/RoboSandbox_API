"""Move a slider to a target. Run with python demos/consumer/first_episode.py."""

import argparse
import sys
from pathlib import Path

from robosandbox_api import open_source

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from demos.provider.reach_target import ReachTargetEnv


def policy(state):
    """Move at most one centimeter toward the target."""
    distance = state["target_cm"] - state["position_cm"]
    return max(-1, min(1, distance))


def main(*, hold=False):
    with open_source(ReachTargetEnv) as env:
        env.create_session(tasks="reach_target", terminate_on_success=True)
        try:
            state = env.reset()["observations"][0]["state"]
            print(f"Start {state['position_cm']} cm, target {state['target_cm']} cm")

            while True:
                move = 0 if hold else policy(state)
                # The outer list contains one action per robot. Here we have one.
                result = env.step([{"delta_cm": [move]}])
                state = result["observations"][0]["state"]
                print(f"Move {move:+d} cm -> position {state['position_cm']} cm")
                if result["dones"][0]:
                    break

            report = env.finish()
            print("Target reached", report["goal_success"][0])
            print("Score", report["scores"][0])
        finally:
            env.close_session()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hold", action="store_true", help="Stay still and see what happens at the step limit")
    main(hold=parser.parse_args().hold)
