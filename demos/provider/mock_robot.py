"""Mock a two-arm robot and camera for advanced demos. Scores depend only on step count."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from robosandbox_api import (
    DATA_FORMAT_VERSION,
    PROTOCOL_VERSION,
    ActionType,
    BaseEnv,
    ErrorCode,
    SandboxError,
    check_action,
    encode_rgb_jpeg,
    gripper_spec,
    joint_spec,
    pose_spec,
)

JOINTS = {side: [f"{side}_joint{i}" for i in range(1, 7)] for side in ("left", "right")}
JOINT_LIMITS = [-3.14, 3.14]


class DemoSourceRobotEnv(BaseEnv):
    """Demonstrate the BaseEnv hooks with in-memory observations and step-based scores."""

    def __init__(self) -> None:
        super().__init__()
        # Example provider data outside the public observation.
        self._secret_reward_weights = {"goal_bonus": 100.0}
        self._sim_engine = object()

        self._lock = threading.Lock()
        self._task_names: list[str] = []
        self._action_specs: list[dict[str, Any]] = []
        self._step_counts: list[int] = []
        self._dones: list[bool] = []
        self._max_steps: int = 4
        self._image_encoding: str = "raw"
        self._latest_obs: list[dict[str, Any]] = []

    def capabilities(self) -> dict[str, Any]:
        return {
            "api_version": PROTOCOL_VERSION,
            "task_ids": ["align_blocks", "cover_blocks"],
            "max_slots": 8,
            "supports_heterogeneous_tasks": True,
            "supports_independent_reset": True,
            "supports_action_chunk": True,
            "supports_cancel_chunk": True,
            "supports_get_obs": True,
            "supported_reward_modes": ["progress_delta", "progress", "sparse"],
            "supported_image_encodings": ["raw", "jpeg"],
        }

    def describe_task(
        self,
        task_name: str,
        env_cfg_type: str | None = None,
        *,
        action_type: ActionType | None = None,
    ) -> dict[str, Any]:
        if task_name not in {"align_blocks", "cover_blocks"}:
            raise SandboxError(ErrorCode.TASK_NOT_FOUND, f"unknown task: {task_name}")
        resolved_type: ActionType = action_type if action_type in ("joint", "ee") else "joint"
        arm_field = "ee_pose" if resolved_type == "ee" else "joint_state"
        action_spec = {}
        for side in ("left", "right"):
            arm = pose_spec("base", mode="absolute") if arm_field == "ee_pose" else joint_spec(
                JOINTS[side], mode="absolute", bounds=JOINT_LIMITS
            )
            action_spec[f"{side}_arm"] = {arm_field: arm}
            action_spec[f"{side}_ee"] = {"joint_state": gripper_spec(mode="absolute")}
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "task_name": task_name,
            "instruction": f"Execute {task_name}",
            "max_steps": 4,
            "action_type": resolved_type,
            "action_types": ["joint", "ee"],
            "metadata": {
                "frequency_hz": 10.0,
                "robot_spec": {
                    "name": env_cfg_type or "arx_x5",
                    "embodiment": "dual_arm",
                    "is_mobile": False,
                    "base_link": "base_link",
                    "parts": {
                        **{
                            f"{side}_arm": {
                                "kind": "arm",
                                "joint_names": JOINTS[side],
                                "base_link": f"{side}_base_link",
                                "ee_link": f"{side}_link6",
                            }
                            for side in ("left", "right")
                        },
                        **{
                            f"{side}_ee": {"kind": "gripper", "joint_names": [f"{side}_finger"]}
                            for side in ("left", "right")
                        },
                    },
                },
                "state_spec": {
                    **{
                        f"{side}_arm": {
                            "joint_state": joint_spec(JOINTS[side], source="measured"),
                            "ee_pose": pose_spec("base", source="estimated"),
                        }
                        for side in ("left", "right")
                    },
                    **{
                        f"{side}_ee": {"joint_state": gripper_spec(source="measured")}
                        for side in ("left", "right")
                    },
                },
                "action_spec": action_spec,
                "camera_spec": {
                    "cam_head": {"sensor_type": "camera", "shape": [24, 24, 3], "mount_link": "head_camera"}
                },
            },
        }

    def _make_obs(self, idx: int) -> dict[str, Any]:
        img = np.zeros((24, 24, 3), dtype=np.uint8)
        img[:, :8, 0] = min(255, 180 + self._step_counts[idx] * 15)
        img[:, 8:16, 1] = 120
        img[:, 16:, 2] = 60
        color: Any = encode_rgb_jpeg(img, quality=90) if self._image_encoding == "jpeg" else img
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "instruction": f"Execute {self._task_names[idx]}",
            "time": {"timestamp_ns": time.time_ns(), "sim_step": self._step_counts[idx]},
            "vision": {"cam_head": {"color": color}},
            "state": {
                "left_arm": {
                    "joint_state": np.zeros(6),
                    "ee_pose": np.array([0.35, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
                },
                "left_ee": {"joint_state": np.ones(1)},
                "right_arm": {
                    "joint_state": np.zeros(6),
                    "ee_pose": np.array([0.35, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
                },
                "right_ee": {"joint_state": np.ones(1)},
            },
        }

    def _on_create_session(self, params: dict[str, Any]) -> dict[str, Any]:
        tasks = params.get("tasks")
        if isinstance(tasks, dict):
            expanded = [name for name, cnt in tasks.items() for _ in range(int(cnt))]
        elif isinstance(tasks, list):
            expanded = [str(t) for t in tasks]
        else:
            name = str(tasks or params["task_name"])
            expanded = [name] * int(params.get("num_envs") or 1)
        self._task_names = expanded
        self._action_specs = [
            self.describe_task(name, params.get("env_cfg_type"), action_type=params["action_type"])[
                "metadata"
            ]["action_spec"]
            for name in expanded
        ]
        n = len(expanded)
        self._step_counts = [0] * n
        self._dones = [False] * n
        raw_max = params.get("max_steps")
        self._max_steps = int(raw_max) if isinstance(raw_max, int) else 4
        self._image_encoding = str(params.get("image_encoding", "raw"))
        return {
            "task_specs": [
                self.describe_task(name, params.get("env_cfg_type"), action_type=params["action_type"])
                for name in self._task_names
            ],
            "max_steps_per_env": [self._max_steps] * n,
            "num_envs": n,
        }

    def _on_reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
        n = len(self._task_names)
        raw_ids = params.get("env_ids")
        is_partial = raw_ids is not None
        env_ids = [int(i) for i in raw_ids] if is_partial else list(range(n))
        for i in env_ids:
            self._step_counts[i] = 0
            self._dones[i] = False
        with self._lock:
            self._latest_obs = [self._make_obs(i) for i in range(n)]
            subset = [self._latest_obs[i] for i in env_ids]
        return {
            "is_partial": is_partial,
            "env_ids": env_ids,
            "seeds": params.get("seeds", env_ids),
            "observations": subset,
        }

    def _on_take_action(
        self, session_id: str, actions: Any, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        n = len(self._task_names)
        if not isinstance(actions, list) or len(actions) != n:
            raise SandboxError(ErrorCode.INVALID_ACTION, f"expected {n} actions")
        for i, act in enumerate(actions):
            if self.is_cancel_requested(i):
                continue
            if not self._dones[i]:
                check_action(act, self._action_specs[i])
                self._step_counts[i] += 1
                self._dones[i] = self._step_counts[i] >= self._max_steps
        with self._lock:
            self._latest_obs = [self._make_obs(i) for i in range(n)]
            obs = list(self._latest_obs)
        return {
            "step_counts": list(self._step_counts),
            "observations": obs,
            "dones": list(self._dones),
        }

    def _on_take_action_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        n = len(self._task_names)
        if not isinstance(action_chunks, (list, tuple)) or len(action_chunks) != n:
            raise SandboxError(ErrorCode.INVALID_ACTION, "invalid action_chunks")
        if not all(
            isinstance(seq, (list, tuple)) and seq and len(seq) == len(action_chunks[0])
            for seq in action_chunks
        ):
            raise SandboxError(ErrorCode.INVALID_ACTION, "action chunks must be nonempty and equally long")
        before = list(self._step_counts)
        last_res: dict[str, Any] = {"step_counts": before, "dones": list(self._dones)}
        cancelled = False
        for actions in zip(*action_chunks):
            self._capture_cancel_boundary(n)
            try:
                if any(
                    not self._dones[i] and self.is_cancel_requested(i)
                    for i in range(n)
                ):
                    cancelled = True
                if all(
                    self._dones[i] or self.is_cancel_requested(i)
                    for i in range(n)
                ):
                    break
                last_res = self._on_take_action(session_id, list(actions), batch_id=batch_id)
            finally:
                self._clear_cancel_boundary()
        last_res["executed_steps"] = [now - prev for now, prev in zip(self._step_counts, before)]
        last_res["cancelled"] = cancelled
        return last_res

    def _on_get_obs(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            ids = list(range(len(self._latest_obs))) if env_ids is None else list(env_ids)
            return {
                "step_counts": [self._step_counts[i] for i in ids],
                "dones": [self._dones[i] for i in ids],
                "observations": [self._latest_obs[i] for i in ids],
            }

    def _on_score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
    ) -> dict[str, Any]:
        scores = [float(c) / float(self._max_steps) for c in self._step_counts]
        return {
            "scores": scores,
            "goal_success": [c >= self._max_steps for c in self._step_counts],
            "dones": list(self._dones),
            "step_counts": list(self._step_counts),
            "reward_breakdown": [
                {
                    "total": score,
                    "progress": float(count) / float(self._max_steps),
                    "success": score >= 1.0,
                    "goal_success": score >= 1.0,
                }
                for score, count in zip(scores, self._step_counts)
            ],
        }

    def _on_finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        sc = self._on_score(session_id, batch_id=batch_id, final_check=True)
        scores = sc["scores"]
        return {
            **sc,
            "summary": {"num_envs": len(scores), "mean_score": sum(scores) / len(scores)},
        }
