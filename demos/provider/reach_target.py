"""One sliding joint, one target and six BaseEnv methods. No simulator required."""

import time

from robosandbox_api import (
    DATA_FORMAT_VERSION,
    PROTOCOL_VERSION,
    BaseEnv,
    ErrorCode,
    RequestRejected,
    SandboxError,
    check_action,
    field_spec,
)

STEP_M = 0.01  # Each move shifts the slider by one centimeter.


class ReachTargetEnv(BaseEnv):
    target_cm = 3

    def capabilities(self):
        return {"api_version": PROTOCOL_VERSION, "task_ids": ["reach_target"], "max_slots": 1, "supports_get_obs": True}

    def _build_task_spec(self, task_name, env_cfg_type=None):
        if task_name != "reach_target":
            raise SandboxError(ErrorCode.TASK_NOT_FOUND, f"Unknown task: {task_name}")
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "task_name": task_name,
            "instruction": f"Move the slider to {self.target_cm / 100} m.",
            "max_steps": 5,
            "metadata": {
                "robot_spec": {
                    "name": "slider",
                    "embodiment": "single_arm",
                    "is_mobile": False,
                    "parts": {"arm": {"kind": "arm", "joint_names": ["slider"]}},
                },
                "state_spec": {
                    "arm": {"joint_state": field_spec(1, unit="m", names=["slider"], source="measured")}
                },
                "action_spec": {
                    "arm": {
                        "joint_state": field_spec(
                            1, unit="m", names=["slider"], mode="delta", bounds=[-STEP_M, STEP_M],
                            description="Move by -0.01, 0 or 0.01 m.",
                        )
                    }
                },
            },
            "extensions": {"target_m": self.target_cm / 100},
        }

    def _on_create_session(self, params):
        task = params.get("tasks", params.get("task_name"))
        if not isinstance(task, str) or params.get("num_envs", 1) != 1 or params["auto_reset"]:
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "Use one task, one slot and manual reset")
        spec = self._build_task_spec(task)
        self.slider_action_spec = spec["metadata"]["action_spec"]
        self.stop_on_success = params["terminate_on_success"]
        self.step_limit = params.get("max_steps", spec["max_steps"])
        return {"num_envs": 1, "task_specs": [spec], "max_steps_per_env": [self.step_limit]}

    def _observation(self):
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "time": {"timestamp_ns": time.time_ns()},
            "state": {"arm": {"joint_state": [self.position_cm / 100]}},
        }

    def _on_reset(self, session_id, params):
        max_steps = params.get("max_steps", self.step_limit)
        if not isinstance(max_steps, int) or max_steps < 1:
            raise RequestRejected(ErrorCode.INVALID_FRAME, "Use a positive integer for max_steps")
        self.max_steps = max_steps
        self.position_cm = 0
        self.steps = 0
        self.reached = False
        self.done = False
        return {"observations": [self._observation()], "max_steps_per_env": [self.max_steps]}

    def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
        if self.done:
            if env_ids is not None:
                return {"step_counts": [self.steps], "executed": [False], "dones": [True]}
            raise RequestRejected(ErrorCode.STALE_EPISODE, "Reset before taking another step")
        if not isinstance(actions, list) or len(actions) != 1:
            raise RequestRejected(ErrorCode.INVALID_ACTION, "Send one action for the slider")
        delta_m = float(check_action(actions[0], self.slider_action_spec)["arm"]["joint_state"][0])
        move = round(delta_m / STEP_M)
        if move not in (-1, 0, 1) or abs(delta_m - move * STEP_M) > 1e-9:
            raise RequestRejected(ErrorCode.INVALID_ACTION, "Move by -0.01, 0 or 0.01 m")

        self.position_cm += move
        self.steps += 1
        self.reached = self.reached or self.position_cm == self.target_cm
        self.done = (self.reached and self.stop_on_success) or self.steps >= self.max_steps
        return {
            "observations": [self._observation()],
            "step_counts": [self.steps],
            "executed": [True],
            "dones": [self.done],
        }

    def _on_score(self, session_id, *, batch_id=None, final_check=False, env_ids=None):
        if env_ids is not None and list(env_ids) != [0]:
            raise RequestRejected(ErrorCode.INVALID_ACTION, f"invalid env_ids {env_ids!r}")
        score = float(self.reached)
        return {
            "scores": [score],
            "goal_success": [self.reached],
            "dones": [self.done],
            "step_counts": [self.steps],
            "reward_breakdown": [
                {
                    "total": score,
                    "progress": score,
                    "success": self.reached,
                    "goal_success": self.reached,
                }
            ],
        }

    def _on_finish(self, session_id, *, batch_id=None):
        result = self._on_score(session_id, batch_id=batch_id, final_check=True)
        result["summary"] = {
            "num_envs": 1,
            "mean_score": result["scores"][0],
            "success_rate": float(self.reached),
        }
        return result
