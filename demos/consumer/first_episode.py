"""Move a slider to a target. Run with python demos/consumer/first_episode.py."""

import argparse
import sys
from pathlib import Path

from robosandbox_api import open_source

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from demos.provider.reach_target import ReachTargetEnv


def policy(position_m, target_m):
    """Move at most one centimeter toward the target."""
    distance_cm = round((target_m - position_m) * 100)
    return max(-1, min(1, distance_cm))


def main(*, hold=False):
    with open_source(ReachTargetEnv) as env:
        env.create_session(tasks="reach_target", terminate_on_success=True)
        try:
            target_m = env.task_specs[0]["extensions"]["target_m"]
            env.reset()
            position_m = env.get_obs()["observations"][0]["state"]["arm"]["joint_state"][0]
            print(f"Start {position_m * 100:.0f} cm, target {target_m * 100:.0f} cm")

            while True:
                move = 0 if hold else policy(position_m, target_m)
                # The outer list holds one action per robot. Each action maps parts to fields.
                result = env.take_action([{"arm": {"joint_state": [move / 100]}}])
                position_m = env.get_obs()["observations"][0]["state"]["arm"]["joint_state"][0]
                print(f"Move {move:+d} cm -> position {position_m * 100:.0f} cm")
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
