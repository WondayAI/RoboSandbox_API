"""Thin RoboSandbox_API adapter for RoboTwin (``third_party/RoboTwin``).

Design rules:
- Zero dependency on XPolicyLab; imports RoboTwin lazily at session creation so
  metadata queries (``capabilities`` / ``describe_task``) work on CPU without SAPIEN.
- Holds the native SAPIEN task instance strictly inside ``_native_env`` so policy
  consumers using an exam link can never
  touch privileged methods such as ``play_once()``, ``check_success()``, or actors.
- Declares capabilities honestly: single-env per process (``max_slots=1``),
  no heterogeneous multi-tasking, no partial slot reset.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from adapters._observations import robot_observation_schema
from robosandbox_api import (
    ActionFieldSpec,
    ActionSchema,
    ActionType,
    BaseEnv,
    PROTOCOL_VERSION,
    ErrorCode,
    SandboxError,
    build_action_schema,
    encode_rgb_jpeg,
)

DEFAULT_ROBOTWIN_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "RoboTwin"
_MISSING = object()

CAMERA_NAME_MAP: dict[str, str] = {
    "head_camera": "cam_head",
    "left_camera": "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"RoboTwin config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"RoboTwin JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


@contextmanager
def _push_cwd(directory: Path):
    prev = os.getcwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(prev)


def _assert_all_finite(arr: np.ndarray, label: str) -> None:
    if not np.isfinite(arr).all():
        raise SandboxError(
            ErrorCode.INVALID_ACTION, f"{label} contains non-finite values (NaN/Inf)"
        )


def _normalize_robotwin_action_type(action_type: str) -> str:
    norm = str(action_type).strip().lower()
    if norm in {"joint", "qpos"}:
        return "qpos"
    if norm in {"ee", "endpose"}:
        return "ee"
    raise SandboxError(
        ErrorCode.INVALID_ACTION,
        f"unsupported RoboTwin action_type {action_type!r}; expected 'joint' or 'ee'",
    )


def _build_robotwin_action_schema(
    action_type: ActionType, robot_dims: Mapping[str, Any]
) -> ActionSchema:
    arm_dims = [int(d) for d in robot_dims.get("arm_dim", [6, 6])]
    ee_dims = [int(d) for d in robot_dims.get("ee_dim", [1, 1])]
    left_arm_dim = arm_dims[0] if len(arm_dims) > 0 else 6
    right_arm_dim = arm_dims[1] if len(arm_dims) > 1 else left_arm_dim
    left_ee_dim = ee_dims[0] if len(ee_dims) > 0 else 1
    right_ee_dim = ee_dims[1] if len(ee_dims) > 1 else left_ee_dim

    if action_type == "ee":
        keys = {
            "left_ee_pose": 7,
            "left_ee_joint_state": left_ee_dim,
            "right_ee_pose": 7,
            "right_ee_joint_state": right_ee_dim,
        }
        fields: dict[str, ActionFieldSpec] = {
            "left_ee_pose": {
                "dim": 7,
                "dtype": "float32",
                "semantic": "ee_pose",
                "representation": "xyz_wxyz",
                "unit": "m+quat_wxyz",
                "frame": "world",
            },
            "left_ee_joint_state": {
                "dim": left_ee_dim,
                "dtype": "float32",
                "semantic": "gripper",
                "representation": "scalar",
                "unit": "normalized",
                "bounds": [0.0, 1.0],
            },
            "right_ee_pose": {
                "dim": 7,
                "dtype": "float32",
                "semantic": "ee_pose",
                "representation": "xyz_wxyz",
                "unit": "m+quat_wxyz",
                "frame": "world",
            },
            "right_ee_joint_state": {
                "dim": right_ee_dim,
                "dtype": "float32",
                "semantic": "gripper",
                "representation": "scalar",
                "unit": "normalized",
                "bounds": [0.0, 1.0],
            },
        }
    else:
        keys = {
            "left_arm_joint_state": left_arm_dim,
            "left_ee_joint_state": left_ee_dim,
            "right_arm_joint_state": right_arm_dim,
            "right_ee_joint_state": right_ee_dim,
        }
        fields = {
            "left_arm_joint_state": {
                "dim": left_arm_dim,
                "dtype": "float32",
                "semantic": "joint_position",
                "representation": "joint_angles",
                "unit": "rad",
            },
            "left_ee_joint_state": {
                "dim": left_ee_dim,
                "dtype": "float32",
                "semantic": "gripper",
                "representation": "scalar",
                "unit": "normalized",
                "bounds": [0.0, 1.0],
            },
            "right_arm_joint_state": {
                "dim": right_arm_dim,
                "dtype": "float32",
                "semantic": "joint_position",
                "representation": "joint_angles",
                "unit": "rad",
            },
            "right_ee_joint_state": {
                "dim": right_ee_dim,
                "dtype": "float32",
                "semantic": "gripper",
                "representation": "scalar",
                "unit": "normalized",
                "bounds": [0.0, 1.0],
            },
        }
    return build_action_schema(
        action_type, keys, fields=fields, accepts_flat_vector=True
    )


def action_to_robotwin_flat(
    action: Any,
    *,
    action_type: str = "joint",
) -> tuple[np.ndarray, str]:
    """Translate a RoboSandbox_API action (dict or flat 1D vector) into RoboTwin's 1D vector.

    Dict actions must supply explicit canonical dual-arm keys:
    - ``joint``: ``left_arm_joint_state``, ``left_ee_joint_state``,
      ``right_arm_joint_state``, ``right_ee_joint_state``
    - ``ee``: ``left_ee_pose`` (7D), ``left_ee_joint_state`` (1D),
      ``right_ee_pose`` (7D), ``right_ee_joint_state`` (1D)
    """
    if action is None:
        raise SandboxError(ErrorCode.INVALID_ACTION, "active slot received None action")

    rt_type = _normalize_robotwin_action_type(action_type)
    if not isinstance(action, Mapping):
        flat = np.asarray(action, dtype=np.float32).reshape(-1)
        if flat.size == 0:
            raise SandboxError(ErrorCode.INVALID_ACTION, "action vector must not be empty")
        _assert_all_finite(flat, "action")
        return flat, rt_type

    if "action_type" in action:
        rt_type = _normalize_robotwin_action_type(str(action["action_type"]))

    if rt_type == "qpos":
        required = (
            "left_arm_joint_state",
            "left_ee_joint_state",
            "right_arm_joint_state",
            "right_ee_joint_state",
        )
    else:
        required = (
            "left_ee_pose",
            "left_ee_joint_state",
            "right_ee_pose",
            "right_ee_joint_state",
        )

    missing = [k for k in required if k not in action]
    if missing:
        raise SandboxError(
            ErrorCode.INVALID_ACTION,
            f"RoboTwin {rt_type!r} action dict missing required keys: {missing}",
        )

    parts: list[np.ndarray] = []
    for key in required:
        arr = np.asarray(action[key], dtype=np.float32).reshape(-1)
        _assert_all_finite(arr, key)
        if key.endswith("_ee_joint_state") and arr.shape[0] != 1:
            raise SandboxError(
                ErrorCode.INVALID_ACTION,
                f"{key} must have 1 scalar gripper value for RoboTwin, got shape {arr.shape}",
            )
        if key.endswith("_ee_pose") and arr.shape[0] != 7:
            raise SandboxError(
                ErrorCode.INVALID_ACTION,
                f"{key} must have 7 pose values [x,y,z,qw,qx,qy,qz], got shape {arr.shape}",
            )
        parts.append(arr)

    return np.concatenate(parts, axis=0), rt_type


def _pick_first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def robotwin_obs_to_v1(
    raw_obs: Mapping[str, Any],
    *,
    task_name: str,
    step: int,
    instruction: str,
    image_encoding: str = "raw",
    jpeg_quality: int = 95,
    include_depth: bool = False,
    include_calibration: bool = False,
) -> dict[str, Any]:
    """Translate native RoboTwin ``task_env.get_obs()`` into RoboSandbox_API Observation v1.0."""
    ts_ns = time.time_ns()
    source_cams = raw_obs.get("observation") or {}
    vision: dict[str, dict[str, Any]] = {}
    for rt_cam, v1_cam in CAMERA_NAME_MAP.items():
        cam = source_cams.get(rt_cam)
        if not isinstance(cam, Mapping) or "rgb" not in cam:
            continue
        rgb = np.ascontiguousarray(np.asarray(cam["rgb"], dtype=np.uint8))
        color: Any = encode_rgb_jpeg(rgb, quality=jpeg_quality) if image_encoding == "jpeg" else rgb
        cam_entry: dict[str, Any] = {"color": color, "depth": None}
        if include_depth:
            if "depth" in cam and cam["depth"] is not None:
                cam_entry["depth"] = np.asarray(cam["depth"])
        if include_calibration:
            intr = _pick_first_present(cam, ("intrinsic_cv", "intrinsic_matrix", "intrinsics"))
            if intr is not None:
                cam_entry["intrinsics"] = np.asarray(intr, dtype=np.float32)
            extr = _pick_first_present(
                cam, ("extrinsic_cv", "extrinsic_matrix", "extrinsics_matrix", "extrinsics")
            )
            if extr is not None:
                cam_entry["extrinsics"] = np.asarray(extr, dtype=np.float32)
            if cam.get("distortion") is not None:
                cam_entry["distortion"] = np.asarray(cam["distortion"], dtype=np.float32)
            cam_entry["timestamp_ns"] = ts_ns
        vision[v1_cam] = cam_entry

    if "third_view_rgb" in raw_obs and raw_obs["third_view_rgb"] is not None:
        rgb = np.ascontiguousarray(np.asarray(raw_obs["third_view_rgb"], dtype=np.uint8))
        color = encode_rgb_jpeg(rgb, quality=jpeg_quality) if image_encoding == "jpeg" else rgb
        third_entry: dict[str, Any] = {"color": color, "depth": None}
        if include_calibration:
            third_entry["timestamp_ns"] = ts_ns
        vision["cam_third_view"] = third_entry

    joint_action = raw_obs.get("joint_action") or {}
    endpose = raw_obs.get("endpose") or {}
    state: dict[str, Any] = {}
    if "left_arm" in joint_action:
        state["left_arm_joint_state"] = np.asarray(joint_action["left_arm"], dtype=np.float32)
    if "left_gripper" in joint_action:
        state["left_ee_joint_state"] = np.asarray([joint_action["left_gripper"]], dtype=np.float32)
    elif "left_gripper" in endpose:
        state["left_ee_joint_state"] = np.asarray([endpose["left_gripper"]], dtype=np.float32)
    if "right_arm" in joint_action:
        state["right_arm_joint_state"] = np.asarray(joint_action["right_arm"], dtype=np.float32)
    if "right_gripper" in joint_action:
        state["right_ee_joint_state"] = np.asarray([joint_action["right_gripper"]], dtype=np.float32)
    elif "right_gripper" in endpose:
        state["right_ee_joint_state"] = np.asarray([endpose["right_gripper"]], dtype=np.float32)
    if "left_endpose" in endpose:
        state["left_ee_pose"] = np.asarray(endpose["left_endpose"], dtype=np.float32)
    if "right_endpose" in endpose:
        state["right_ee_pose"] = np.asarray(endpose["right_endpose"], dtype=np.float32)

    return {
        "data_format_version": "v1.0",
        "env_idx": 0,
        "task_name": task_name,
        "step": int(step),
        "timestamp_ns": ts_ns,
        "instruction": instruction,
        "vision": vision,
        "state": state,
    }


class RoboTwinEnv(BaseEnv):
    """RoboSandbox_API adapter wrapping the ``third_party/RoboTwin`` submodule."""

    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        assets_root: str | Path | None = None,
        task_config: str = "demo_clean",
        native_factory: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__()
        self._repo_root = Path(repo_root) if repo_root is not None else DEFAULT_ROBOTWIN_ROOT
        if not self._repo_root.is_dir():
            raise FileNotFoundError(
                f"RoboTwin submodule directory not found: {self._repo_root}. "
                "Run: git submodule update --init third_party/RoboTwin"
            )
        raw_assets = assets_root if assets_root is not None else os.environ.get("ROBOTWIN_ASSETS_PATH")
        self._assets_root: Path | None = Path(raw_assets) if raw_assets else None
        if self._assets_root is not None and not self._assets_root.is_dir():
            raise FileNotFoundError(f"RoboTwin assets directory not found: {self._assets_root}")

        self._task_config_name = str(task_config)
        self._native_factory = native_factory

        self._step_limits = self._load_step_limits()
        self._robot_info = _load_json(self._repo_root / "env_cfg" / "robot" / "_robot_info.json")

        # Privileged native SAPIEN task instance & episode state (never exposed publicly).
        self._native_env: Any = None
        self._scene_initialized: bool = False
        self._reset_count: int = 0
        self._clear_cache_freq: int = 5
        self._task_name: str = ""
        self._task_args: dict[str, Any] = {}
        self._action_type: str = "joint"
        self._image_encoding: str = "raw"
        self._jpeg_quality: int = 95
        self._sensors: dict[str, bool] = {}
        self._terminate_on_success: bool = False
        self._max_steps: int = 400
        self._episode_counter: int = 0
        self._actual_seed: int | None = None
        self._step_count: int = 0
        self._done: bool = False
        self._success: bool = False
        self._instruction: str = ""
        self._obs_lock = threading.Lock()
        self._obs_snapshot: tuple[dict[str, Any], int, bool] | None = None

    def _load_step_limits(self) -> dict[str, int]:
        path = self._repo_root / "env_cfg" / "task_config" / "_eval_step_limit.yml"
        raw = _load_yaml(path)
        return {str(k): int(v) for k, v in raw.items()}

    def _ensure_sys_path(self) -> None:
        for path in (
            self._repo_root,
            self._repo_root / "scripts",
            self._repo_root / "description" / "utils",
        ):
            p = str(path)
            if p not in sys.path:
                sys.path.insert(0, p)

    def _build_native_task_args(self, task_name: str, env_cfg_type: str | None) -> dict[str, Any]:
        cfg_root = self._repo_root / "env_cfg" / "task_config"
        args = _load_yaml(cfg_root / f"{self._task_config_name}.yml")
        args["task_name"] = task_name
        args["task_config"] = self._task_config_name
        args.setdefault("data_type", {})
        args["data_type"]["rgb"] = True
        args["data_type"]["depth"] = self._sensors["depth"]
        args["data_type"]["qpos"] = True
        args["data_type"]["endpose"] = True

        embodiment_types = _load_yaml(cfg_root / "_embodiment_config.yml")
        camera_cfg = _load_yaml(cfg_root / "_camera_config.yml")

        if env_cfg_type is not None:
            cand = env_cfg_type.replace("_", "-")
            if cand in embodiment_types:
                args["embodiment"] = [cand]
            elif env_cfg_type in embodiment_types:
                args["embodiment"] = [env_cfg_type]

        head_cam = args["camera"]["head_camera_type"]
        args["head_camera_h"] = camera_cfg[head_cam]["h"]
        args["head_camera_w"] = camera_cfg[head_cam]["w"]

        embodiment_list = args["embodiment"]
        if len(embodiment_list) == 1:
            robot_file = embodiment_types[embodiment_list[0]]["file_path"]
            args["left_robot_file"] = robot_file
            args["right_robot_file"] = robot_file
            args["dual_arm_embodied"] = True
        elif len(embodiment_list) == 3:
            args["left_robot_file"] = embodiment_types[embodiment_list[0]]["file_path"]
            args["right_robot_file"] = embodiment_types[embodiment_list[1]]["file_path"]
            args["embodiment_dis"] = embodiment_list[2]
            args["dual_arm_embodied"] = False
        else:
            raise ValueError(f"RoboTwin embodiment must have 1 or 3 entries, got {embodiment_list!r}")

        left_cfg_path = self._repo_root / args["left_robot_file"] / "config.yml"
        right_cfg_path = self._repo_root / args["right_robot_file"] / "config.yml"
        if left_cfg_path.is_file():
            args["left_embodiment_config"] = _load_yaml(left_cfg_path)
        if right_cfg_path.is_file():
            args["right_embodiment_config"] = _load_yaml(right_cfg_path)
        return args

    def _instantiate_native(self, task_name: str) -> Any:
        if self._native_factory is not None:
            return self._native_factory(task_name)
        if self._assets_root is not None:
            os.environ["ROBOTWIN_ASSETS_PATH"] = str(self._assets_root)
        self._ensure_sys_path()
        with _push_cwd(self._repo_root):
            mod = importlib.import_module(f"envs.{task_name}")
            task_cls = getattr(mod, task_name)
            return task_cls()

    def _close_native(self) -> None:
        native = self._native_env
        self._native_env = None
        self._scene_initialized = False
        self._actual_seed = None
        if native is None:
            return
        close_fn = getattr(native, "close_env", None)
        if callable(close_fn):
            close_fn(clear_cache=True)

    # ------------------------------------------------------------------
    # BaseEnv hooks
    # ------------------------------------------------------------------

    def capabilities(self) -> dict[str, Any]:
        return {
            "api_version": PROTOCOL_VERSION,
            "backend": "robotwin",
            "task_ids": sorted(self._step_limits.keys()),
            "max_slots": 1,
            "supports_heterogeneous_tasks": False,
            "supports_independent_reset": False,
            "supports_auto_reset": False,
            "supports_partial_score": False,
            "supports_action_chunk": True,
            "supports_observe": True,
            "supports_cancel_chunk": True,
            "supports_depth": True,
            "supports_camera_meta": True,
            "supports_video_recording": False,
            "supports_seed_layout": True,
            "supported_reward_modes": ["sparse"],
            "supported_image_encodings": ["raw", "jpeg"],
        }

    def describe_task(
        self,
        task_name: str,
        env_cfg_type: str | None = None,
        *,
        action_type: ActionType | None = None,
    ) -> dict[str, Any]:
        if task_name not in self._step_limits:
            raise SandboxError(
                ErrorCode.TASK_NOT_FOUND, f"unknown RoboTwin task: {task_name!r}"
            )
        robot_key = env_cfg_type or "aloha_agilex"
        robot_dims = self._robot_info.get(robot_key, {"arm_dim": [6, 6], "ee_dim": [1, 1]})
        resolved_type: ActionType = action_type if action_type in ("joint", "ee") else "joint"
        schemas = {
            "joint": _build_robotwin_action_schema("joint", robot_dims),
            "ee": _build_robotwin_action_schema("ee", robot_dims),
        }
        active_schema = schemas[resolved_type]
        return {
            "task_id": task_name,
            "task_name": task_name,
            "instruction": task_name.replace("_", " "),
            "max_steps": self._step_limits[task_name],
            "robot": robot_key,
            "is_mobile": False,
            "cameras": list(CAMERA_NAME_MAP.values()),
            "action_keys": dict(active_schema["keys"]),
            "action_schema": active_schema,
            "action_schemas": schemas,
            "observation_schema": robot_observation_schema(schemas["joint"], schemas["ee"]),
            "action_space": {
                "arm_dim": list(robot_dims["arm_dim"]),
                "ee_dim": list(robot_dims["ee_dim"]),
            },
            "metadata": {"task_config": self._task_config_name},
        }

    def _resolve_single_task(self, params: Mapping[str, Any]) -> str:
        tasks = params.get("tasks")
        if isinstance(tasks, Mapping):
            if len(tasks) != 1 or sum(int(v) for v in tasks.values()) != 1:
                raise SandboxError(
                    ErrorCode.UNSUPPORTED_OPERATION,
                    "RoboTwin runs 1 single-task slot per process; heterogeneous/multi-slot sessions are unsupported",
                )
            return next(iter(tasks.keys()))
        if isinstance(tasks, list):
            if len(tasks) != 1:
                raise SandboxError(
                    ErrorCode.CAPACITY_EXCEEDED,
                    f"RoboTwin supports max_slots=1, got {len(tasks)} slots",
                )
            return str(tasks[0])
        num_envs = int(params.get("num_envs") or 1)
        if num_envs != 1:
            raise SandboxError(
                ErrorCode.CAPACITY_EXCEEDED,
                f"RoboTwin supports max_slots=1, got num_envs={num_envs}",
            )
        return str(tasks or params["task_name"])

    def _on_create_session(self, params: dict[str, Any]) -> dict[str, Any]:
        if params.get("auto_reset"):
            raise SandboxError(
                ErrorCode.UNSUPPORTED_OPERATION, "RoboTwin does not support auto_reset=True"
            )
        task_name = self._resolve_single_task(params)
        if task_name not in self._step_limits:
            raise SandboxError(
                ErrorCode.TASK_NOT_FOUND, f"unknown RoboTwin task: {task_name!r}"
            )

        self._close_native()
        env_cfg_type = params.get("env_cfg_type")
        self._task_name = task_name
        self._action_type = str(params.get("action_type", "joint"))
        self._image_encoding = str(params.get("image_encoding", "raw"))
        self._jpeg_quality = int(params.get("jpeg_quality", 95))
        self._sensors = params["sensors"]
        self._terminate_on_success = bool(params["terminate_on_success"])
        raw_max = params.get("max_steps")
        self._max_steps = (
            int(raw_max)
            if isinstance(raw_max, int)
            else self._step_limits[task_name]
        )
        self._task_args = self._build_native_task_args(task_name, env_cfg_type)
        clear_freq = int(self._task_args.get("clear_cache_freq", 5))
        if clear_freq < 1:
            raise ValueError(f"RoboTwin clear_cache_freq must be >= 1, got {clear_freq}")
        self._clear_cache_freq = clear_freq
        self._reset_count = 0
        self._scene_initialized = False
        self._actual_seed = None
        self._native_env = self._instantiate_native(task_name)
        self._step_count = 0
        self._done = False
        self._success = False
        with self._obs_lock:
            self._obs_snapshot = None

        active_action_type: ActionType = "ee" if self._action_type == "ee" else "joint"
        spec = self.describe_task(task_name, env_cfg_type, action_type=active_action_type)
        return {
            "task_names": [task_name],
            "is_heterogeneous": False,
            "num_envs": 1,
            "is_mobile": False,
            "action_type": active_action_type,
            "action_schema": spec["action_schema"],
            "max_steps_per_env": [self._max_steps],
            "auto_reset": False,
            "supports_independent_reset": False,
            "task_spec": spec,
        }

    def _on_close_session(self, session_id: str) -> dict[str, Any]:
        self._close_native()
        with self._obs_lock:
            self._obs_snapshot = None
        return {"ok": True, "session_id": session_id}

    def _on_reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._native_env is None:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "native RoboTwin env is not initialized")
        env_ids = params.get("env_ids")
        if env_ids is not None and list(env_ids) != [0]:
            raise SandboxError(
                ErrorCode.UNSUPPORTED_OPERATION,
                f"RoboTwin only supports full reset of slot [0], got env_ids={env_ids!r}",
            )

        seeds = params.get("seeds")
        seed = int(seeds[0]) if seeds else self._episode_counter
        self._episode_counter += 1
        self._step_count = 0
        self._done = False
        self._success = False

        close_fn = getattr(self._native_env, "close_env", None)
        if self._scene_initialized:
            self._reset_count += 1
            if callable(close_fn):
                close_fn(clear_cache=(self._reset_count % self._clear_cache_freq == 0))
            self._scene_initialized = False

        with _push_cwd(self._repo_root):
            try:
                self._native_env.setup_demo(
                    now_ep_num=seed,
                    seed=seed,
                    is_test=True,
                    **self._task_args,
                )
            except Exception as exc:
                if callable(close_fn):
                    close_fn(clear_cache=True)
                self._scene_initialized = False
                if type(exc).__name__ == "UnStableError":
                    raise SandboxError(
                        ErrorCode.RESET_FAILED,
                        f"RoboTwin scene unstable during reset for seed={seed}: {exc}",
                        details={"seed": seed, "task_name": self._task_name},
                    ) from exc
                raise

            self._scene_initialized = True
            actual_ep_num = getattr(self._native_env, "ep_num", None)
            if actual_ep_num is not None and int(actual_ep_num) != seed:
                if callable(close_fn):
                    close_fn(clear_cache=True)
                self._scene_initialized = False
                raise SandboxError(
                    ErrorCode.RESET_FAILED,
                    f"RoboTwin seed mismatch: requested seed={seed}, got ep_num={actual_ep_num}",
                    details={"requested_seed": seed, "actual_seed": int(actual_ep_num)},
                )
            self._actual_seed = int(actual_ep_num) if actual_ep_num is not None else seed

            self._native_env.step_lim = self._max_steps
            if hasattr(self._native_env, "eval_video_path"):
                self._native_env.eval_video_path = None
            raw_obs = self._native_env.get_obs()

        get_instr = getattr(self._native_env, "get_instruction", None)
        self._instruction = (
            str(get_instr())
            if callable(get_instr) and get_instr()
            else self._task_name.replace("_", " ")
        )
        obs = robotwin_obs_to_v1(
            raw_obs,
            task_name=self._task_name,
            step=0,
            instruction=self._instruction,
            image_encoding=self._image_encoding,
            jpeg_quality=self._jpeg_quality,
            include_depth=self._sensors["depth"],
            include_calibration=self._sensors["calibration"],
        )
        with self._obs_lock:
            self._obs_snapshot = (obs, 0, False)

        return {
            "is_partial": False,
            "env_ids": [0],
            "task_names": [self._task_name],
            "max_steps_per_env": [self._max_steps],
            "seeds": [self._actual_seed],
            "instructions": [self._instruction],
            "observations": [obs],
            "infos": [{"actual_seed": self._actual_seed, "step_lim": self._max_steps}],
        }

    def _on_step(
        self, session_id: str, actions: Any, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        if self._native_env is None:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "native RoboTwin env is not initialized")
        if not isinstance(actions, list) or len(actions) != 1:
            raise SandboxError(
                ErrorCode.INVALID_ACTION,
                f"RoboTwin expects a 1-element action list, got {type(actions).__name__}",
            )
        action = actions[0]
        if self._done:
            with self._obs_lock:
                obs = self._obs_snapshot[0] if self._obs_snapshot is not None else None
            return {
                "task_names": [self._task_name],
                "step_counts": [self._step_count],
                "observations": [obs],
                "rewards": [0.0],
                "terminated": [self._success],
                "truncated": [not self._success],
                "dones": [True],
                "terminal_reasons": ["success" if self._success else "timeout"],
                "reward_breakdown": [{"total": float(self._success), "success": self._success}],
                "infos": [{}],
            }

        flat_action, rt_action_type = action_to_robotwin_flat(
            action, action_type=self._action_type
        )
        with _push_cwd(self._repo_root):
            succeeded = self._take_native_action(flat_action, rt_action_type)
            raw_obs = self._native_env.get_obs()
            check_fn = getattr(self._native_env, "check_success", None)
            self._success = bool(
                self._success or succeeded or (callable(check_fn) and check_fn())
            )

        self._step_count += 1
        at_limit = self._step_count >= self._max_steps
        truncated = (not self._success) and at_limit
        self._done = (self._success and self._terminate_on_success) or at_limit
        reward = 1.0 if self._success else 0.0
        reason = ("success" if self._success else "timeout") if self._done else None

        obs = robotwin_obs_to_v1(
            raw_obs,
            task_name=self._task_name,
            step=self._step_count,
            instruction=self._instruction,
            image_encoding=self._image_encoding,
            jpeg_quality=self._jpeg_quality,
            include_depth=self._sensors["depth"],
            include_calibration=self._sensors["calibration"],
        )
        with self._obs_lock:
            self._obs_snapshot = (obs, self._step_count, self._done)

        return {
            "task_names": [self._task_name],
            "step_counts": [self._step_count],
            "observations": [obs],
            "rewards": [reward],
            "terminated": [self._success and self._done],
            "truncated": [truncated],
            "dones": [self._done],
            "terminal_reasons": [reason],
            "reward_breakdown": [
                {
                    "total": reward,
                    "success": self._success,
                    "goal_success": self._success,
                    "progress": reward,
                    "task_name": self._task_name,
                    "terminal_reason": reason,
                }
            ],
            "infos": [{}],
        }

    def _take_native_action(self, flat_action: np.ndarray, action_type: str) -> bool:
        """Run one native ``take_action``; return whether the task succeeded during it.

        Native ``take_action`` checks success after every sub-step, cuts the
        action short at the first success and refuses later actions. When the
        session keeps running after success (eval default), success checks are
        recorded without letting them end the action, so the robot's motion does
        not reveal the verdict.
        """
        native = self._native_env
        check_fn = getattr(native, "check_success", None)
        if self._terminate_on_success or not callable(check_fn):
            native.take_action(flat_action, action_type=action_type)
            return bool(getattr(native, "eval_success", False))

        succeeded = False

        def _record_success() -> bool:
            nonlocal succeeded
            succeeded = succeeded or bool(check_fn())
            return False

        own = native.__dict__.get("check_success", _MISSING)
        native.check_success = _record_success
        try:
            native.take_action(flat_action, action_type=action_type)
        finally:
            if own is _MISSING:
                del native.check_success
            else:
                native.check_success = own
        return succeeded

    def _on_step_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(action_chunks, list) or len(action_chunks) != 1:
            raise SandboxError(
                ErrorCode.INVALID_ACTION, "RoboTwin expects a 1-element action_chunks list"
            )
        seq = action_chunks[0]
        if isinstance(seq, np.ndarray):
            if seq.ndim != 2 or seq.shape[0] < 1:
                raise SandboxError(
                    ErrorCode.INVALID_ACTION,
                    f"ndarray action chunk must be 2D (chunk_len>=1, dim), got {seq.shape}",
                )
            steps = [seq[k] for k in range(seq.shape[0])]
        elif isinstance(seq, (list, tuple)) and len(seq) > 0:
            steps = list(seq)
        else:
            raise SandboxError(ErrorCode.INVALID_ACTION, "action chunk must be non-empty")

        total_reward = 0.0
        executed = 0
        cancelled = False
        inter_obs: list[list[dict[str, Any]]] = []
        last_res: dict[str, Any] = {}
        for act in steps:
            if self._done:
                break
            if self.is_cancel_requested():
                cancelled = True
                break
            last_res = self._on_step(session_id, [act], batch_id=batch_id)
            total_reward += float(last_res["rewards"][0])
            executed += 1
            if return_intermediate_obs:
                inter_obs.append(last_res["observations"])

        if executed == 0:
            if cancelled:
                with self._obs_lock:
                    obs = self._obs_snapshot[0] if self._obs_snapshot is not None else None
                last_res = {
                    "task_names": [self._task_name],
                    "step_counts": [self._step_count],
                    "observations": [obs],
                    "rewards": [0.0],
                    "terminated": [self._success],
                    "truncated": [False],
                    "dones": [self._done],
                    "terminal_reasons": [None],
                    "reward_breakdown": [{"total": 0.0, "success": self._success}],
                    "infos": [{}],
                }
            else:
                last_res = self._on_step(session_id, [None], batch_id=batch_id)
        last_res["executed_steps"] = [executed]
        last_res["chunk_rewards"] = [total_reward]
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
        if env_ids is not None and list(env_ids) != [0]:
            raise SandboxError(
                ErrorCode.INVALID_FRAME, f"invalid env_ids {env_ids!r} for single-slot RoboTwin"
            )
        with self._obs_lock:
            if self._obs_snapshot is None:
                raise SandboxError(ErrorCode.STALE_EPISODE, "reset() must be called before observe()")
            obs, step_count, done = self._obs_snapshot
        return {
            "session_id": session_id,
            "batch_id": batch_id,
            "env_ids": [0],
            "task_names": [self._task_name],
            "step_counts": [step_count],
            "dones": [done],
            "observations": [obs],
            "timestamp_ns": time.time_ns(),
        }

    def _on_score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
    ) -> dict[str, Any]:
        if final_check and self._native_env is not None:
            check_fn = getattr(self._native_env, "check_success", None)
            if callable(check_fn):
                self._success = bool(self._success or check_fn())
        score = 1.0 if self._success else 0.0
        reason = "success" if self._success else ("timeout" if self._done else None)
        take_action_cnt = int(getattr(self._native_env, "take_action_cnt", self._step_count))
        return {
            "scores": [score],
            "goal_success": [self._success],
            "dones": [self._done],
            "terminal_reasons": [reason],
            "step_counts": [self._step_count],
            "actual_seed": self._actual_seed,
            "step_lim": self._max_steps,
            "take_action_cnt": take_action_cnt,
        }

    def _on_finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        sc = self._on_score(session_id, batch_id=batch_id, final_check=True)
        return {
            **sc,
            "summary": {
                "num_envs": 1,
                "mean_score": sc["scores"][0],
                "success_rate": float(sc["goal_success"][0]),
                "by_task": {
                    self._task_name: {
                        "count": 1,
                        "mean_score": sc["scores"][0],
                        "success_rate": float(sc["goal_success"][0]),
                    }
                },
            },
        }

    def _on_abort(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        self._done = True
        with self._obs_lock:
            self._obs_snapshot = None
        return super()._on_abort(session_id, batch_id=batch_id, reason=reason)

    def _on_close(self) -> None:
        self._close_native()
