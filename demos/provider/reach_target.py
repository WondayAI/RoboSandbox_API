"""One sliding joint, one target and six BaseEnv methods. No simulator required."""

from robosandbox_api import (
    PROTOCOL_VERSION,
    BaseEnv,
    ErrorCode,
    SandboxError,
    build_action_schema,
)


class ReachTargetEnv(BaseEnv):
    target_cm = 3

    def capabilities(self):
        return {"api_version": PROTOCOL_VERSION, "task_ids": ["reach_target"], "max_slots": 1}

    def describe_task(self, task_name, env_cfg_type=None, *, action_type=None):
        if task_name != "reach_target":
            raise SandboxError(ErrorCode.TASK_NOT_FOUND, f"Unknown task: {task_name}")
        if action_type not in (None, "joint"):
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "Use joint control")
        return {
            "task_name": task_name,
            "instruction": f"Move the slider to {self.target_cm} cm.",
            "action_schema": build_action_schema("joint", {"delta_cm": 1}),
            "max_steps": 5,
        }

    def _on_create_session(self, params):
        task = params.get("tasks", params.get("task_name"))
        if not isinstance(task, str) or params.get("num_envs", 1) != 1 or params["auto_reset"]:
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "Use one task, one slot and manual reset")
        spec = self.describe_task(task, action_type=params["action_type"])
        self.stop_on_success = params["terminate_on_success"]
        self.step_limit = params.get("max_steps", spec["max_steps"])
        return {"task_names": [task], "num_envs": 1, "task_spec": spec}

    def _observation(self):
        return {
            "step": self.steps,
            "state": {"position_cm": self.position_cm, "target_cm": self.target_cm},
        }

    def _on_reset(self, session_id, params):
        max_steps = params.get("max_steps", self.step_limit)
        if not isinstance(max_steps, int) or max_steps < 1:
            raise SandboxError(ErrorCode.INVALID_FRAME, "Use a positive integer for max_steps")
        self.max_steps = max_steps
        self.position_cm = 0
        self.steps = 0
        self.reached = False
        self.done = False
        return {"observations": [self._observation()]}

    def _on_step(self, session_id, actions, *, batch_id=None):
        if self.done:
            raise SandboxError(ErrorCode.STALE_EPISODE, "Reset before taking another step")
        if not isinstance(actions, list) or len(actions) != 1 or not isinstance(actions[0], dict):
            raise SandboxError(ErrorCode.INVALID_ACTION, "Send one action for the slider")
        delta = actions[0].get("delta_cm")
        if delta not in ([-1], [0], [1]):
            raise SandboxError(ErrorCode.INVALID_ACTION, "Send one delta_cm value of -1, 0 or 1")

        self.position_cm += delta[0]
        self.steps += 1
        first_hit = self.position_cm == self.target_cm and not self.reached
        self.reached = self.reached or first_hit
        success_stop = self.reached and self.stop_on_success
        self.done = success_stop or self.steps >= self.max_steps
        return {
            "observations": [self._observation()],
            "step_counts": [self.steps],
            "rewards": [float(first_hit)],
            "terminated": [success_stop],
            "truncated": [self.done and not success_stop],
            "dones": [self.done],
        }

    def _on_score(self, session_id, *, batch_id=None, final_check=False):
        return {"scores": [float(self.reached)], "goal_success": [self.reached], "step_counts": [self.steps]}
