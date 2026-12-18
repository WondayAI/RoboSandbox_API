"""Realistic in-memory environment fixtures for testing all three peer providers."""

from __future__ import annotations

from collections.abc import Iterable
import threading
import time
from typing import Any

import numpy as np

from robosandbox_api.base_env.protocol import PROTOCOL_VERSION, ErrorCode, SandboxError
from robosandbox_api.base_env.source import BaseEnv
from robosandbox_api.base_env.data_format import joint_spec, pose_spec
from robosandbox_api.base_env.types import DATA_FORMAT_VERSION, ActionType, encode_rgb_jpeg


def _make_rgb_image(seed: int, step: int) -> np.ndarray:
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    # Distinct R/G/B bands so channel swaps fail immediately.
    img[:, :5, 0] = (200 + step) % 255
    img[:, 5:10, 1] = (100 + seed) % 255
    img[:, 10:, 2] = 40
    return img


class FakeRobotEnv(BaseEnv):
    """In-memory Source Adapter with privileged internals to test isolation."""

    def __init__(
        self,
        *,
        step_delay_s: float = 0.0,
        supported_reward_modes: Iterable[str] = ("progress_delta", "progress", "sparse"),
    ) -> None:
        super().__init__()
        self._supported_reward_modes = tuple(supported_reward_modes)
        self._secret_scoring_key = "SUPER_SECRET_SCORING_KEY_DO_NOT_LEAK"
        self._internal_sim_state: dict[str, Any] = {"physics_handle": object()}
        self._step_delay_s = step_delay_s
        self._state_lock = threading.Lock()

        self._task_names: list[str] = []
        self._seeds: list[int] = []
        self._step_counts: list[int] = []
        self._dones: list[bool] = []
        self._max_steps: int = 5
        self._image_encoding: str = "raw"
        self._latest_obs: list[dict[str, Any]] = []
        self.step_call_count = 0
        self.step_thread_ids: list[int] = []
        self.crashed = False

    def _on_health(self) -> dict[str, Any]:
        if self.crashed:
            return {"ok": False, "ready": False, "status": "crashed"}
        return super()._on_health()

    def capabilities(self) -> dict[str, Any]:
        return {
            "api_version": PROTOCOL_VERSION,
            "task_ids": ["align_blocks", "cover_blocks"],
            "max_slots": 8,
            "supports_heterogeneous_tasks": True,
            "supports_independent_reset": True,
            "supports_auto_reset": False,
            "supports_action_chunk": True,
            "supports_observe": True,
            "supports_cancel_chunk": True,
            "supports_depth": True,
            "supports_camera_meta": True,
            "supported_reward_modes": list(self._supported_reward_modes),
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
        joints = [f"joint{i}" for i in range(1, 7)]
        resolved_type: ActionType = action_type if action_type in ("joint", "ee") else "joint"
        if resolved_type == "ee":
            action_spec = {
                side: {"ee_pose": pose_spec("base", mode="absolute")}
                for side in ("left_arm", "right_arm")
            }
        else:
            action_spec = {
                side: {"joint_state": joint_spec(joints, mode="absolute")}
                for side in ("left_arm", "right_arm")
            }
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "task_name": task_name,
            "instruction": f"Complete {task_name}",
            "max_steps": 5,
            "action_type": resolved_type,
            "action_types": ["joint", "ee"],
            "metadata": {
                "frequency_hz": 10.0,
                "robot_spec": {
                    "name": env_cfg_type or "arx_x5",
                    "embodiment": "dual_arm",
                    "is_mobile": False,
                    "parts": {
                        "left_arm": {"kind": "arm", "joint_names": joints, "ee_link": "left_link6"},
                        "right_arm": {"kind": "arm", "joint_names": joints, "ee_link": "right_link6"},
                    },
                },
                "state_spec": {
                    "left_arm": {"joint_state": joint_spec(joints, source="measured")},
                },
                "action_spec": action_spec,
                "camera_spec": {"cam_head": {"sensor_type": "camera", "shape": [16, 16, 3]}},
            },
        }

    def _expand_tasks(self, params: dict[str, Any]) -> list[str]:
        tasks = params.get("tasks")
        if isinstance(tasks, dict):
            expanded: list[str] = []
            for name, count in tasks.items():
                expanded.extend([name] * int(count))
            return expanded
        if isinstance(tasks, list):
            return list(tasks)
        task_name = tasks or params.get("task_name")
        num_envs = int(params.get("num_envs") or 1)
        return [str(task_name)] * num_envs

    def _on_create_session(self, params: dict[str, Any]) -> dict[str, Any]:
        expanded = self._expand_tasks(params)
        for name in expanded:
            if name not in {"align_blocks", "cover_blocks"}:
                raise SandboxError(ErrorCode.TASK_NOT_FOUND, f"unknown task: {name}")
        self._task_names = expanded
        n = len(expanded)
        self._seeds = [0] * n
        self._step_counts = [0] * n
        self._dones = [False] * n
        raw_max = params.get("max_steps")
        self._max_steps = int(raw_max) if isinstance(raw_max, int) else 5
        self._image_encoding = str(params.get("image_encoding", "raw"))
        return {
            "task_names": list(self._task_names),
            "is_heterogeneous": len(set(self._task_names)) > 1,
            "num_envs": n,
            "max_steps_per_env": [self._max_steps] * n,
        }

    def _build_obs(self, idx: int) -> dict[str, Any]:
        img = _make_rgb_image(self._seeds[idx], self._step_counts[idx])
        color: Any = encode_rgb_jpeg(img, quality=95) if self._image_encoding == "jpeg" else img
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "instruction": f"Complete {self._task_names[idx]}",
            "time": {"timestamp_ns": time.time_ns(), "sim_step": self._step_counts[idx]},
            "vision": {
                "cam_head": {
                    "color": color,
                    "depth": np.full((16, 16), 1.5, dtype=np.float32),
                    "approximate_depth": np.full((16, 16), 1500, dtype=np.uint16),
                    "pointcloud": np.zeros((4, 3), dtype=np.float32),
                    "segmentation": np.zeros((16, 16), dtype=np.int32),
                    "intrinsics": np.eye(3, dtype=np.float32),
                    "extrinsics": np.eye(4, dtype=np.float32),
                }
            },
            "state": {
                "left_arm": {
                    "joint_state": np.full(6, float(self._step_counts[idx]), dtype=np.float32),
                },
            },
            "privileged_info": {
                "object_ids": ["block"],
                "object_poses": np.zeros((1, 7), dtype=np.float64),
            },
            "extensions": {"scoring_key": self._secret_scoring_key},
        }

    def _on_reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
        n = len(self._task_names)
        raw_ids = params.get("env_ids")
        is_partial = raw_ids is not None
        env_ids = [int(i) for i in raw_ids] if is_partial else list(range(n))
        seeds = params.get("seeds") or [i for i in env_ids]
        for pos, idx in enumerate(env_ids):
            self._seeds[idx] = int(seeds[pos])
            self._step_counts[idx] = 0
            self._dones[idx] = False
        with self._state_lock:
            self._latest_obs = [self._build_obs(i) for i in range(n)]
        obs_subset = [self._latest_obs[i] for i in env_ids]
        return {
            "is_partial": is_partial,
            "env_ids": env_ids,
            "task_names": [self._task_names[i] for i in env_ids],
            "seeds": [self._seeds[i] for i in env_ids],
            "instructions": [f"Complete {self._task_names[i]}" for i in env_ids],
            "observations": obs_subset,
        }

    def _on_step(
        self, session_id: str, actions: Any, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        self.step_call_count += 1
        self.step_thread_ids.append(threading.get_ident())
        n = len(self._task_names)
        if not isinstance(actions, list) or len(actions) != n:
            raise SandboxError(
                ErrorCode.INVALID_ACTION, f"expected list of {n} actions, got {actions!r}"
            )
        if self._step_delay_s > 0:
            time.sleep(self._step_delay_s)

        rewards: list[float] = []
        breakdowns: list[dict[str, Any]] = []
        infos: list[dict[str, Any]] = []
        for i, act in enumerate(actions):
            if not self._dones[i]:
                if act is None:
                    raise SandboxError(ErrorCode.INVALID_ACTION, f"active slot {i} got None action")
                self._step_counts[i] += 1
                if self._step_counts[i] >= self._max_steps:
                    self._dones[i] = True
                rewards.append(1.0 / self._max_steps)
            else:
                rewards.append(0.0)
            breakdowns.append({"progress": self._step_counts[i] / self._max_steps})
            infos.append({"slot": i, "reward_breakdown": {"secret": 1.0}})

        with self._state_lock:
            self._latest_obs = [self._build_obs(i) for i in range(n)]
            obs = list(self._latest_obs)

        return {
            "task_names": list(self._task_names),
            "step_counts": list(self._step_counts),
            "observations": obs,
            "rewards": rewards,
            "terminated": list(self._dones),
            "truncated": [False] * n,
            "dones": list(self._dones),
            "reward_breakdown": breakdowns,
            "infos": infos,
        }

    def _on_step_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]:
        n = len(self._task_names)
        if not isinstance(action_chunks, list) or len(action_chunks) != n:
            raise SandboxError(ErrorCode.INVALID_ACTION, "invalid action_chunks")
        chunk_len = len(action_chunks[0])
        inter_obs: list[list[dict[str, Any]]] = []
        total_rewards = [0.0] * n
        executed = 0
        cancelled = False
        last_res: dict[str, Any] = {}
        for k in range(chunk_len):
            if self.is_cancel_requested():
                cancelled = True
                break
            step_actions = [action_chunks[i][k] for i in range(n)]
            last_res = self._on_step(session_id, step_actions, batch_id=batch_id)
            for i, r in enumerate(last_res["rewards"]):
                total_rewards[i] += r
            executed += 1
            if return_intermediate_obs:
                inter_obs.append(last_res["observations"])
        if not last_res:
            with self._state_lock:
                obs = list(self._latest_obs)
            last_res = {
                "task_names": list(self._task_names),
                "step_counts": list(self._step_counts),
                "observations": obs,
                "rewards": [0.0] * n,
                "terminated": list(self._dones),
                "truncated": [False] * n,
                "dones": list(self._dones),
                "reward_breakdown": [{"progress": self._step_counts[i] / self._max_steps} for i in range(n)],
                "infos": [{"slot": i} for i in range(n)],
            }
        last_res["executed_steps"] = [executed] * n
        last_res["chunk_rewards"] = total_rewards
        if cancelled:
            last_res["cancelled"] = True
        if return_intermediate_obs:
            last_res["intermediate_observations"] = inter_obs
        return last_res

    def _on_observe(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            n = len(self._latest_obs)
            ids = list(range(n)) if env_ids is None else list(env_ids)
            obs = [self._latest_obs[i] for i in ids]
            counts = [self._step_counts[i] for i in ids]
            dones = [self._dones[i] for i in ids]
        return {
            "session_id": session_id,
            "batch_id": batch_id,
            "env_ids": ids,
            "step_counts": counts,
            "dones": dones,
            "observations": obs,
            "rewards": [0.5] * len(ids),  # Deliberately injected to verify eval stripping!
        }

    def _on_score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
    ) -> dict[str, Any]:
        scores = [float(c >= self._max_steps) for c in self._step_counts]
        return {
            "scores": scores,
            "goal_success": [s >= 1.0 for s in scores],
            "dones": list(self._dones),
            "step_counts": list(self._step_counts),
        }

    def _on_finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        sc = self._on_score(session_id, batch_id=batch_id, final_check=True)
        return {
            **sc,
            "summary": {
                "num_envs": len(self._task_names),
                "mean_score": sum(sc["scores"]) / len(sc["scores"]),
            },
        }
