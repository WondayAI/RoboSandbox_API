"""Thin RoboSandbox_API adapter for RoboTwin (``third_party/RoboTwin``).

Design rules:
- Zero dependency on XPolicyLab; imports RoboTwin lazily at session creation so
  ``capabilities()`` works on CPU without SAPIEN.
- Holds the native SAPIEN task instance strictly inside ``_native_env`` so policy
  consumers using an exam link can never
  touch privileged methods such as ``play_once()``, ``check_success()``, or actors.
- Declares capabilities honestly: single-env per process (``max_slots=1``),
  no heterogeneous multi-tasking, no partial slot reset.
- Speaks Robot Data Format v2.0: :func:`robotwin_obs_to_v2` converts native
  ``get_obs()`` frames and :func:`action_to_robotwin_flat` turns a nested action
  into the vector of native ``take_action``.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import random
import re
import runpy
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from adapters._arm_specs import Arm, action_spec, arm_parts, robot_spec, state_spec
from adapters._poses import compose_poses, invert_pose, pose_matrix
from robosandbox_api import (
    DATA_FORMAT_VERSION,
    ActionSpec,
    BaseEnv,
    PROTOCOL_VERSION,
    ErrorCode,
    RobotDescription,
    SandboxError,
    TaskSpec,
    check_action,
    encode_rgb_jpeg,
    parse_urdf,
    render_doc,
)

DEFAULT_ROBOTWIN_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "RoboTwin"
_MISSING = object()

CAMERA_NAME_MAP: dict[str, str] = {
    "head_camera": "cam_head",
    "left_camera": "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}
_NATIVE_MODES: dict[str, str] = {"joint_state": "qpos", "ee_pose": "ee"}
_DOC_NOTES = """- One slot per process. Every reset restarts it.
- Both arms in a step must use the same field, either `joint_state` or `ee_pose`.
- Each step runs a whole native `take_action`: joint targets are time-parameterized
  and pose targets are reached by motion planning. When planning fails, that arm
  stays in place and its gripper still moves.
- `state/{arm}/joint_state` and `state/{ee}/joint_state` report the commanded
  joint targets. `state/{arm}/ee_pose` is the current end-effector pose,
  declared `estimated` like forward kinematics on a real robot.
- Poses and camera extrinsics use the `base` frame. A robot built as one body
  measures it from its root link. Two separately mounted arms measure it from
  the simulator's world origin, and `robot_spec.base_link` is `env`. Extrinsics
  follow the OpenCV camera axes of `intrinsics`."""


def _config_name(robot_name: str) -> str:
    """Use RoboTwin's collection directory spelling, including mixed arms."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", robot_name).lower()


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


def action_to_robotwin_flat(
    action: Any,
    action_spec: ActionSpec,
    base_pose: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Check a v2.0 action, infer the native control mode, and order it for native ``take_action``.

    The vector is the left arm target, the left gripper opening, the right arm
    target and the right gripper opening. Both arms must use the same control
    field (``joint_state`` -> ``"qpos"`` or ``ee_pose`` -> ``"ee"``). Pose
    targets move from the ``base`` frame to the world frame of native targets
    through ``base_pose``, the robot root's world pose, when it is given.
    """
    checked = check_action(action, action_spec)
    left_field = next(iter(checked["left_arm"]))
    right_field = next(iter(checked["right_arm"]))
    if left_field != right_field or left_field not in _NATIVE_MODES:
        raise SandboxError(
            ErrorCode.INVALID_ACTION,
            "RoboTwin requires both arms to use the same control field (joint_state or ee_pose)",
        )
    native_type = _NATIVE_MODES[left_field]
    targets = {side: checked[f"{side}_arm"][left_field].reshape(-1) for side in ("left", "right")}
    if left_field == "ee_pose" and base_pose is not None:
        targets = {side: compose_poses(base_pose, pose) for side, pose in targets.items()}
    flat = np.concatenate(
        [
            targets["left"],
            checked["left_ee"]["joint_state"].reshape(-1),
            targets["right"],
            checked["right_ee"]["joint_state"].reshape(-1),
        ]
    )
    if np.any(np.abs(flat) > np.finfo(np.float32).max) or not np.isfinite(flat).all():
        raise SandboxError(ErrorCode.INVALID_ACTION, "RoboTwin targets must fit finite float32 values")
    return flat.astype(np.float32), native_type


def _camera_pose(extrinsic_cv: Any) -> np.ndarray:
    """Invert RoboTwin's 3x4 world-to-camera OpenCV extrinsics into the camera's world pose."""
    world_to_cam = np.asarray(extrinsic_cv, dtype=np.float64).reshape(3, 4)
    rotation, translation = world_to_cam[:, :3], world_to_cam[:, 3]
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.T
    matrix[:3, 3] = -rotation.T @ translation
    return matrix


def _color(rgb: Any, image_encoding: str, jpeg_quality: int) -> np.ndarray | bytes:
    rgb = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    return encode_rgb_jpeg(rgb, quality=jpeg_quality) if image_encoding == "jpeg" else rgb


def robotwin_obs_to_v2(
    raw_obs: Mapping[str, Any],
    *,
    instruction: str,
    image_encoding: str = "raw",
    jpeg_quality: int = 95,
    include_depth: bool = False,
    include_calibration: bool = False,
    action_timestamp_ns: int | None = None,
    base_pose: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convert native RoboTwin ``task_env.get_obs()`` into Robot Data Format v2.0.

    Depth is converted from millimeters to meters. End-effector poses and camera
    extrinsics are measured from ``base_pose``, the robot root's world pose, or
    from the world origin when it is ``None``.
    """
    base_from_world = np.eye(4) if base_pose is None else pose_matrix(invert_pose(base_pose))
    now = time.time_ns()
    source_cams = raw_obs.get("observation") or {}
    vision: dict[str, dict[str, Any]] = {}
    for native_name, name in CAMERA_NAME_MAP.items():
        cam = source_cams.get(native_name)
        if not isinstance(cam, Mapping) or cam.get("rgb") is None:
            continue
        frame: dict[str, Any] = {
            "timestamp_ns": now,
            "color": _color(cam["rgb"], image_encoding, jpeg_quality),
        }
        if include_depth and cam.get("depth") is not None:
            frame["depth"] = (np.asarray(cam["depth"], dtype=np.float64) / 1000.0).astype(np.float32)
        if include_calibration:
            if cam.get("intrinsic_cv") is not None:
                frame["intrinsics"] = np.asarray(cam["intrinsic_cv"], dtype=np.float64)
            if cam.get("extrinsic_cv") is not None:
                frame["extrinsics"] = base_from_world @ _camera_pose(cam["extrinsic_cv"])
        vision[name] = frame
    if raw_obs.get("third_view_rgb") is not None:
        vision["cam_third_view"] = {
            "timestamp_ns": now,
            "color": _color(raw_obs["third_view_rgb"], image_encoding, jpeg_quality),
        }

    joints = raw_obs.get("joint_action") or {}
    endpose = raw_obs.get("endpose") or {}
    state: dict[str, dict[str, Any]] = {}
    for side in ("left", "right"):
        arm: dict[str, Any] = {}
        if joints.get(f"{side}_arm") is not None:
            arm["joint_state"] = np.asarray(joints[f"{side}_arm"], dtype=np.float64).reshape(-1)
        if endpose.get(f"{side}_endpose") is not None:
            pose = np.asarray(endpose[f"{side}_endpose"], dtype=np.float64).reshape(-1)
            if base_pose is not None:
                pose = compose_poses(invert_pose(base_pose), pose)
            arm["ee_pose"] = pose
        if arm:
            state[f"{side}_arm"] = arm
        gripper = joints.get(f"{side}_gripper", endpose.get(f"{side}_gripper"))
        if gripper is not None:
            state[f"{side}_ee"] = {"joint_state": np.asarray(gripper, dtype=np.float64).reshape(1)}

    time_info: dict[str, Any] = {"timestamp_ns": now}
    if action_timestamp_ns is not None:
        time_info["action_timestamp_ns"] = int(action_timestamp_ns)
    return {
        "data_format_version": DATA_FORMAT_VERSION,
        "instruction": instruction,
        "time": time_info,
        "vision": vision,
        "state": state,
    }


class RoboTwinEnv(BaseEnv):
    """RoboSandbox_API adapter wrapping the ``third_party/RoboTwin`` submodule.

    Native evaluation treats each reset seed as the first candidate, searches
    for an expert-solvable scene and reports the accepted seed. Set
    ``native_num_episodes`` to the run length for RoboTwin's instruction sampler
    and total seed budget. In this mode the task YAML selects the physical
    robot and ``env_cfg_type`` selects a compatible action profile. Direct SDK
    replay uses the requested seed and embodiment exactly.
    """

    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        assets_root: str | Path | None = None,
        task_config: str = "demo_clean",
        native_factory: Callable[[str], Any] | None = None,
        native_evaluation: bool = False,
        native_num_episodes: int = 1,
        check_stop: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._repo_root = Path(repo_root).resolve() if repo_root is not None else DEFAULT_ROBOTWIN_ROOT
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
        if type(native_num_episodes) is not int or native_num_episodes < 1:
            raise ValueError("native_num_episodes must be a positive integer")
        self._native_evaluation = native_evaluation
        self._native_num_episodes = native_num_episodes
        self._check_stop = check_stop or (lambda: None)
        self._retry_seed: int | None = None
        self._pre_action_errors = 0
        self._rollout_failed = False
        self._seed_attempts = 0
        self._next_seed = 0

        self._step_limits = self._load_step_limits()
        self._robot_info = _load_json(self._repo_root / "env_cfg" / "robot" / "_robot_info.json")

        # Privileged native SAPIEN task instance & episode state (never exposed publicly).
        self._native_env: Any = None
        self._scene_initialized: bool = False
        self._reset_count: int = 0
        self._clear_cache_freq: int = 5
        self._task_name: str = ""
        self._task_args: dict[str, Any] = {}
        self._action_spec: dict[str, Any] = {}
        # The world pose of a single-body robot's root, read from each native scene.
        self._base_pose: np.ndarray | None = None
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

    def _task_config(self, env_cfg_type: str | None) -> dict[str, Any]:
        """Resolve the physical robot independently from the evaluation profile."""
        cfg_root = self._repo_root / "env_cfg" / "task_config"
        args = _load_yaml(cfg_root / f"{self._task_config_name}.yml")
        embodiment_types = _load_yaml(cfg_root / "_embodiment_config.yml")
        camera_cfg = _load_yaml(cfg_root / "_camera_config.yml")

        if env_cfg_type is not None and not self._native_evaluation:
            requested = env_cfg_type.lower().replace("-", "_")
            configured = "+".join(map(str, args["embodiment"][:2]))
            # Preserve a configured mixed pair and its separation distance.
            if requested != _config_name(configured):
                matches = [name for name in embodiment_types if _config_name(name) == requested]
                if len(matches) != 1:
                    raise SandboxError(
                        ErrorCode.INVALID_FRAME,
                        f"unknown or ambiguous RoboTwin env_cfg_type: {env_cfg_type!r}",
                    )
                args["embodiment"] = matches

        head_cam = args["camera"]["head_camera_type"]
        args["head_camera_h"] = camera_cfg[head_cam]["h"]
        args["head_camera_w"] = camera_cfg[head_cam]["w"]
        wrist_cam = args["camera"].get("wrist_camera_type", "D435")
        # RoboTwin sizes every camera from _camera_config.yml; keep the sizes for camera_spec.
        args["_camera_shapes"] = {
            "cam_head": [camera_cfg[head_cam]["h"], camera_cfg[head_cam]["w"], 3],
            "cam_left_wrist": [camera_cfg[wrist_cam]["h"], camera_cfg[wrist_cam]["w"], 3],
            "cam_right_wrist": [camera_cfg[wrist_cam]["h"], camera_cfg[wrist_cam]["w"], 3],
        }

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
        if self._native_evaluation and env_cfg_type is not None:
            self._validate_profile(env_cfg_type, args)
        return args

    def _validate_profile(self, requested: str, args: Mapping[str, Any]) -> None:
        """The native launcher accepts action profiles compatible with the selected task."""
        key = requested.lower().replace("-", "_")
        if key == _config_name("+".join(map(str, args["embodiment"][:2]))):
            return
        if re.fullmatch(r"[a-z0-9_]+", key):
            profile = self._repo_root / "env_cfg" / f"{key}.yml"
            robot = _load_yaml(profile)["config"]["robot"] if profile.is_file() else key
            dims = self._robot_info.get(robot)
            if dims is not None:
                arms = self._arms(args)
                if (
                    dims["arm_dim"] == [arm.dof for arm in arms]
                    and dims["ee_dim"] == [arm.ee_dof for arm in arms]
                ):
                    return
        raise SandboxError(
            ErrorCode.INVALID_FRAME,
            f"Unknown or incompatible RoboTwin action profile {requested!r} for {args['embodiment']}",
        )

    def _build_native_task_args(self, task_name: str, env_cfg_type: str | None) -> dict[str, Any]:
        args = self._task_config(env_cfg_type)
        args.pop("_camera_shapes")
        args["task_name"] = task_name
        args["task_config"] = self._task_config_name
        args.setdefault("data_type", {})
        args["data_type"]["rgb"] = True
        args["data_type"]["depth"] = self._sensors["depth"]
        args["data_type"]["qpos"] = True
        args["data_type"]["endpose"] = True
        if self._native_evaluation:
            args["eval_mode"] = True
            split = str(args.get("eval_instruction", "")).strip().lower()
            if split not in {"seen", "unseen"}:
                raise ValueError("RoboTwin eval_instruction must be 'seen' or 'unseen'")
            args["eval_instruction"] = split
        return args

    def _arms(self, args: Mapping[str, Any]) -> list[Arm]:
        """Two arms with one gripper value each, named from the embodiment configs when present."""
        arms = []
        for index, (arm, ee) in enumerate(arm_parts(2)):
            side = arm.split("_")[0]
            cfg = args.get(f"{side}_embodiment_config") or {}
            names = cfg.get("arm_joints_name") or []
            joint_names = names[index] if len(names) > index else []
            if joint_names and all(isinstance(n, str) for n in joint_names):
                arms.append(Arm(arm=arm, ee=ee, dof=len(joint_names), joint_names=tuple(joint_names)))
                continue
            embodiment = args["embodiment"][0 if len(args["embodiment"]) == 1 else index]
            key = _config_name(embodiment)
            dims = self._robot_info.get(key)
            if dims is None:
                # E.g. ARX-X5 uses the dual_x5 profile declared in env_cfg/arx_x5.yml.
                profile = self._repo_root / "env_cfg" / f"{key}.yml"
                if profile.is_file():
                    dims = self._robot_info.get(_load_yaml(profile)["config"]["robot"])
            if dims is None:
                raise SandboxError(
                    ErrorCode.INVALID_FRAME,
                    f"cannot size the {side} arm of RoboTwin embodiment {embodiment!r} "
                    "without its embodiment config; install the RoboTwin assets",
                )
            arm_dims = [int(d) for d in dims["arm_dim"]]
            arms.append(Arm(arm=arm, ee=ee, dof=arm_dims[index] if len(arm_dims) > index else arm_dims[0]))
        return arms

    @staticmethod
    def _camera_spec(args: Mapping[str, Any]) -> dict[str, Any]:
        shapes = args["_camera_shapes"]
        names = []
        if args["camera"].get("collect_head_camera", True):
            names.append("cam_head")
        if args["camera"].get("collect_wrist_camera", True):
            names += ["cam_left_wrist", "cam_right_wrist"]
        spec: dict[str, Any] = {
            name: {"sensor_type": "camera", "shape": list(shapes[name])} for name in names
        }
        if (args.get("data_type") or {}).get("third_view"):
            spec["cam_third_view"] = {"sensor_type": "camera"}
        return spec

    def _base_link(self, args: Mapping[str, Any]) -> str | None:
        """``env`` for two separately mounted arms, else the root link of the robot's URDF."""
        if not args["dual_arm_embodied"]:
            return "env"
        urdf = self._urdf_path(args)
        return parse_urdf(urdf).get("root_link") if urdf is not None else None

    def _native_base_pose(self) -> np.ndarray | None:
        """The world pose of a single-body robot's root, where native targets are planned from."""
        if not self._task_args["dual_arm_embodied"]:
            return None
        origin = self._native_env.robot.left_entity_origion_pose
        position = np.asarray(origin.p, dtype=np.float64).reshape(3)
        return np.concatenate([position, np.asarray(origin.q, dtype=np.float64).reshape(4)])

    def _urdf_path(self, args: Mapping[str, Any]) -> Path | None:
        """The URDF of both arms when they share one embodiment and its assets are installed."""
        cfg = args.get("left_embodiment_config")
        if args["left_robot_file"] != args["right_robot_file"] or not cfg or not cfg.get("urdf_path"):
            return None
        path = self._repo_root / args["left_robot_file"] / str(cfg["urdf_path"])
        return path if path.is_file() else None

    def _instantiate_native(self, task_name: str) -> Any:
        if self._native_factory is not None:
            return self._native_factory(task_name)
        # The pinned simulator resolves its assets relative to the checkout.
        # Dimensions from env_cfg alone are enough only for schema inspection.
        for side in ("left", "right"):
            if f"{side}_embodiment_config" not in self._task_args:
                path = self._repo_root / self._task_args[f"{side}_robot_file"] / "config.yml"
                raise FileNotFoundError(
                    f"RoboTwin embodiment config missing: {path}. "
                    "Install or link the simulator assets under <RoboTwin>/assets."
                )
        if self._assets_root is not None:
            os.environ["ROBOTWIN_ASSETS_PATH"] = str(self._assets_root)
        self._ensure_sys_path()
        with _push_cwd(self._repo_root):
            mod = importlib.import_module(f"envs.{task_name}")
            task_cls = getattr(mod, task_name)
            return task_cls()

    def _close_scene(self, *, clear_cache: bool = False) -> None:
        if not self._scene_initialized:
            return
        self._scene_initialized = False
        close_fn = getattr(self._native_env, "close_env", None)
        if callable(close_fn):
            close_fn(clear_cache=clear_cache)

    def _close_native(self) -> None:
        self._close_scene(clear_cache=True)
        self._native_env = None
        self._actual_seed = None
        self._base_pose = None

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
            "supports_independent_step": False,
            "supports_auto_reset": False,
            "supports_partial_score": False,
            "supports_action_chunk": True,
            "supports_get_obs": True,
            "supports_cancel_chunk": True,
            "supports_depth": True,
            "supports_camera_meta": True,
            "supports_video_recording": False,
            "supports_seed_layout": True,
            "supported_reward_modes": ["sparse"],
            "supported_image_encodings": ["raw", "jpeg"],
        }

    def _build_task_spec(
        self,
        task_name: str,
        env_cfg_type: str | None = None,
    ) -> dict[str, Any]:
        if task_name not in self._step_limits:
            raise SandboxError(
                ErrorCode.TASK_NOT_FOUND, f"unknown RoboTwin task: {task_name!r}"
            )
        args = self._task_config(env_cfg_type)
        arms = self._arms(args)
        robot_name = "+".join(map(str, args["embodiment"][:2]))
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "bench_name": "RoboTwin",
            "env_cfg_type": _config_name(robot_name),
            "task_id": task_name,
            "task_name": task_name,
            "instruction": task_name.replace("_", " "),
            "max_steps": self._step_limits[task_name],
            "metadata": {
                **(
                    {"requested_profile": _config_name(env_cfg_type)}
                    if self._native_evaluation and env_cfg_type is not None else {}
                ),
                # A step runs a planned trajectory of varying length, so there is
                # no fixed control frequency.
                "physics_dt_s": float(args.get("timestep", 1 / 250)),
                "robot_spec": robot_spec(
                    robot_name,
                    "dual_arm",
                    arms,
                    base_link=self._base_link(args),
                ),
                # Native joint readings are drive targets and the commanded gripper opening.
                "state_spec": state_spec(arms, joint_source="commanded", ee_source="commanded"),
                "action_spec": action_spec(arms),
                "camera_spec": self._camera_spec(args),
            },
            "extensions": {
                "task_config": self._task_config_name,
                "eval_instruction": args.get("eval_instruction"),
            },
        }

    def _on_get_robot_description(self, spec: TaskSpec, env_cfg_type: str | None) -> dict[str, Any]:
        description = super()._on_get_robot_description(spec, env_cfg_type)
        urdf = self._urdf_path(self._task_config(env_cfg_type))
        if urdf is not None:
            description["urdf"] = parse_urdf(urdf)
        return description

    def _on_get_doc(self, task_specs: list[TaskSpec], robot: RobotDescription | None) -> str:
        return render_doc(
            capabilities=self.capabilities(), task_specs=task_specs, robot=robot, notes=_DOC_NOTES
        )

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
        self._episode_counter = 0
        self._seed_attempts = 0
        self._next_seed = 0
        self._retry_seed = None
        self._pre_action_errors = 0
        self._rollout_failed = False
        self._scene_initialized = False
        self._actual_seed = None
        self._native_env = self._instantiate_native(task_name)
        self._step_count = 0
        self._done = False
        self._success = False
        with self._obs_lock:
            self._obs_snapshot = None

        spec = self._build_task_spec(task_name, env_cfg_type)
        spec["max_steps"] = self._max_steps
        self._action_spec = spec["metadata"]["action_spec"]
        return {
            "num_envs": 1,
            "max_steps_per_env": [self._max_steps],
            "auto_reset": False,
            "task_specs": [spec],
        }

    def _on_close_session(self, session_id: str) -> dict[str, Any]:
        self._close_native()
        with self._obs_lock:
            self._obs_snapshot = None
        return {"ok": True, "session_id": session_id}

    def _setup_scene(self, seed: int, *, expert: bool = False) -> None:
        # The native evaluator uses a dense episode index independent of
        # skipped seeds. Preserve the original SDK replay convention.
        episode = self._episode_counter if self._native_evaluation else seed
        args = dict(self._task_args)
        if expert:
            args["render_freq"] = 0
        # A failed setup can still own a partially constructed SAPIEN scene.
        self._scene_initialized = True
        self._native_env.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **args)
        actual = getattr(self._native_env, "ep_num", None)
        if actual is not None and int(actual) != episode:
            raise SandboxError(
                ErrorCode.RESET_FAILED,
                f"RoboTwin episode mismatch: expected {episode}, got ep_num={actual}",
                details={"requested_seed": seed, "expected_ep_num": episode, "actual_ep_num": int(actual)},
            )

    def _scene_instruction(self, episode_info: Mapping[str, Any], seed: int) -> str:
        # Load the selected checkout's generator without importing its policy
        # launcher (which also imports the simulator and transport clients).
        path = self._repo_root / "description" / "utils" / "generate_episode_instructions.py"
        split = self._task_args["eval_instruction"]
        try:
            generate = runpy.run_path(str(path))["generate_episode_descriptions"]
            descriptions = generate(
                self._task_name, [episode_info.get("info", {})], self._native_num_episodes, seed=seed,
            )
            # Same dedicated RNG stream as RoboTwin's build_instruction.
            text = random.Random(f"{seed}:select").choice(descriptions[0][split])
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty instruction")
            return text
        except (InterruptedError, MemoryError):
            raise
        except (Exception, SystemExit) as exc:
            # The pinned generator calls exit() on missing object descriptions.
            logging.getLogger(__name__).warning(
                "Using RoboTwin task name for missing %s instruction, seed=%s: %s", split, seed, exc
            )
            return self._task_name

    def _initial_observation(self) -> dict[str, Any]:
        self._base_pose = self._native_base_pose()
        self._native_env.step_lim = self._max_steps
        if hasattr(self._native_env, "eval_video_path"):
            self._native_env.eval_video_path = None
        return self._observation(self._native_env.get_obs())

    def _prepare_evaluation(self, first_seed: int) -> tuple[int, dict[str, Any]]:
        """Run the expert privately and rebuild the accepted scene for the policy."""
        native = self._native_env
        limit = max(self._native_num_episodes * 50, 20)
        self._next_seed = first_seed
        while self._seed_attempts < limit:
            self._check_stop()
            seed = self._next_seed
            if not 0 <= seed < 2**32:
                raise SandboxError(ErrorCode.INVALID_FRAME, f"Invalid RoboTwin seed {seed}")
            self._seed_attempts += 1
            self._next_seed += 1
            try:
                self._setup_scene(seed, expert=True)
                self._check_stop()
                episode_info = native.play_once()
                self._check_stop()
                solvable = native.plan_success and native.check_success()
                self._close_scene()
                if not solvable:
                    continue
                self._check_stop()
                self._setup_scene(seed)
            except (InterruptedError, SandboxError, FileNotFoundError, ImportError, MemoryError):
                raise
            except Exception as exc:
                self._close_failed_scene()
                logging.getLogger(__name__).warning("Skipping RoboTwin seed %s during setup: %s", seed, exc)
                continue
            self._check_stop()
            self._instruction = self._scene_instruction(episode_info, seed)
            native.set_instruction(self._instruction)
            # A broken renderer before the first policy action consumes a
            # seed, never an episode. The native serial run caps these retries.
            try:
                return seed, self._initial_observation()
            except (InterruptedError, SandboxError, FileNotFoundError, ImportError, MemoryError):
                raise
            except Exception as exc:
                self._failed_before_action(seed, exc)
        raise SandboxError(
            ErrorCode.RESET_FAILED,
            f"RoboTwin exhausted {limit} seed attempts after {self._episode_counter} episodes",
            details={"task_name": self._task_name, "last_seed": self._next_seed - 1},
        )

    def _failed_before_action(self, seed: int, error: Exception) -> None:
        """RoboTwin retries initial render and first motion faults on the same budget."""
        self._close_failed_scene()
        self._pre_action_errors += 1
        if self._pre_action_errors >= 5:
            raise SandboxError(
                ErrorCode.RESET_FAILED, f"5 consecutive RoboTwin errors before first action: {error}",
                details={"last_seed": seed}, retryable=False,
            ) from error
        logging.getLogger(__name__).warning("Skipping RoboTwin seed %s before first action: %s", seed, error)

    def _close_failed_scene(self) -> None:
        # Native safe_close_env lets the next seed start even when a broken
        # renderer also raises during teardown.
        try:
            self._close_scene(clear_cache=True)
        except (InterruptedError, MemoryError):
            raise
        except Exception as exc:
            logging.getLogger(__name__).warning("Closing failed RoboTwin scene raised: %s", exc)

    def consume_retry_seed(self) -> int | None:
        """Report an unscorable first action once to the local environment owner."""
        with self._write_lock:
            seed, self._retry_seed = self._retry_seed, None
            return seed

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
        seed = int(seeds[0]) if seeds else self._next_seed
        self._step_count = 0
        self._done = False
        self._success = False
        self._actual_seed = None
        self._retry_seed = None
        self._rollout_failed = False
        self._base_pose = None
        with self._obs_lock:
            self._obs_snapshot = None

        with _push_cwd(self._repo_root):
            if self._scene_initialized:
                self._reset_count += 1
                # RoboTwin's serial evaluator checks (accepted + 1) % clear_cache_freq.
                batch = self._episode_counter + 1 if self._native_evaluation else self._reset_count
                self._close_scene(clear_cache=(batch % self._clear_cache_freq == 0))
            try:
                if self._native_evaluation:
                    seed, obs = self._prepare_evaluation(seed)
                else:
                    self._setup_scene(seed)
                    self._next_seed = self._episode_counter + 1
                    get_instr = getattr(self._native_env, "get_instruction", None)
                    instruction = get_instr() if callable(get_instr) else None
                    self._instruction = str(instruction or self._task_name.replace("_", " "))
                    obs = self._initial_observation()
            except Exception as exc:
                self._close_failed_scene()
                if type(exc).__name__ == "UnStableError":
                    raise SandboxError(
                        ErrorCode.RESET_FAILED,
                        f"RoboTwin scene unstable during reset for seed={seed}: {exc}",
                        details={"seed": seed, "task_name": self._task_name},
                    ) from exc
                raise

        self._episode_counter += 1
        self._actual_seed = seed
        with self._obs_lock:
            self._obs_snapshot = (obs, 0, False)

        return {
            "seeds": [self._actual_seed],
            "max_steps_per_env": [self._max_steps],
            "observations": [obs],
        }

    def _on_take_action(
        self,
        session_id: str,
        actions: Any,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        if self._native_env is None:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "native RoboTwin env is not initialized")
        if env_ids is not None and list(env_ids) != [0]:
            raise SandboxError(
                ErrorCode.INVALID_ACTION, f"invalid env_ids {env_ids!r} for single-slot RoboTwin"
            )
        if not isinstance(actions, (list, tuple)) or len(actions) != 1:
            raise SandboxError(
                ErrorCode.INVALID_ACTION,
                f"RoboTwin expects a 1-element action list, got {type(actions).__name__}",
            )
        action = actions[0]
        if self._done:
            with self._obs_lock:
                obs = self._obs_snapshot[0] if self._obs_snapshot is not None else None
            return {
                "step_counts": [self._step_count],
                "observations": [obs],
                "dones": [True],
            }

        flat_action, native_mode = action_to_robotwin_flat(
            action, self._action_spec, self._base_pose
        )
        return self._execute_action(flat_action, native_mode)

    def _execute_action(self, flat_action: np.ndarray, native_mode: str) -> dict[str, Any]:
        if not self._scene_initialized and not self._rollout_failed:
            raise SandboxError(ErrorCode.STALE_EPISODE, "RoboTwin must reset before acting")
        self._check_stop()
        action_ns = time.time_ns()
        with _push_cwd(self._repo_root):
            if self._native_evaluation:
                obs = self._advance_evaluation(flat_action, native_mode, action_ns)
            else:
                succeeded = self._take_native_action(flat_action, native_mode)
                raw_obs = self._native_env.get_obs()
                check_fn = getattr(self._native_env, "check_success", None)
                self._success = bool(self._success or succeeded or (callable(check_fn) and check_fn()))
                obs = self._observation(raw_obs, action_ns)

        self._check_stop()
        if obs is None:
            # A terminal step needs no renderer read. If the simulator is
            # unavailable, finish the public grant using the last valid frame.
            with self._obs_lock:
                if self._obs_snapshot is None:
                    raise SandboxError(ErrorCode.STALE_EPISODE, "RoboTwin has no observation")
                obs = self._obs_snapshot[0]
        self._step_count += 1
        at_limit = self._step_count >= self._max_steps
        self._done = ((self._success or self._rollout_failed) and self._terminate_on_success) or at_limit

        with self._obs_lock:
            self._obs_snapshot = (obs, self._step_count, self._done)

        return {
            "step_counts": [self._step_count],
            "observations": [obs],
            "dones": [self._done],
        }

    def _advance_evaluation(
        self, flat_action: np.ndarray, native_mode: str, action_ns: int
    ) -> dict[str, Any] | None:
        """Treat native rollout faults according to the number of completed motions."""
        if self._rollout_failed:
            return None
        acted = False
        try:
            succeeded = self._take_native_action(flat_action, native_mode)
            acted = True
            self._pre_action_errors = 0
            self._success |= succeeded
            self._check_stop()
            if self._step_count + 1 >= self._max_steps or (self._success and self._terminate_on_success):
                return None
            return self._observation(self._native_env.get_obs(), action_ns)
        except (InterruptedError, SandboxError, FileNotFoundError, ImportError, MemoryError):
            raise
        except Exception as exc:
            self._check_stop()
            if not acted and self._step_count == 0 and not self._success:
                # Reset already reported the seed to the model. A retry must
                # receive a fresh grant and reset its observation history.
                assert self._actual_seed is not None
                self._episode_counter -= 1
                self._failed_before_action(self._actual_seed, exc)
                self._retry_seed = self._actual_seed
                raise SandboxError(
                    ErrorCode.SIMULATOR_CRASHED, "RoboTwin failed before completing the first action",
                    details={"retry_seed": True},
                ) from exc
            self._rollout_failed = True
            self._pre_action_errors = 0
            self._close_failed_scene()
            logging.getLogger(__name__).warning(
                "Stopping native RoboTwin rollout for seed %s after %s actions: %s",
                self._actual_seed, self._step_count + int(acted), exc,
            )
            return None

    def _observation(self, raw_obs: Mapping[str, Any], action_ns: int | None = None) -> dict[str, Any]:
        return robotwin_obs_to_v2(
            raw_obs,
            instruction=self._instruction,
            image_encoding=self._image_encoding,
            jpeg_quality=self._jpeg_quality,
            include_depth=self._sensors["depth"],
            include_calibration=self._sensors["calibration"],
            action_timestamp_ns=action_ns,
            base_pose=self._base_pose,
        )

    def _take_native_action(self, flat_action: np.ndarray, native_mode: str) -> bool:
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
            native.take_action(flat_action, native_mode)
            return bool(getattr(native, "eval_success", False))

        succeeded = False

        def _record_success() -> bool:
            nonlocal succeeded
            self._check_stop()
            succeeded = succeeded or (self._native_evaluation and self._success) or bool(check_fn())
            if self._native_evaluation and succeeded:
                # The native evaluator ends here. A fault during the rest of
                # this hidden fixed-length motion cannot undo the verdict.
                self._success = True
            return False

        own = native.__dict__.get("check_success", _MISSING)
        native.check_success = _record_success
        try:
            native.take_action(flat_action, native_mode)
        finally:
            if own is _MISSING:
                del native.check_success
            else:
                native.check_success = own
        return succeeded

    def _on_take_action_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        if env_ids is not None and list(env_ids) != [0]:
            raise SandboxError(
                ErrorCode.INVALID_ACTION, f"invalid env_ids {env_ids!r} for single-slot RoboTwin"
            )
        if not isinstance(action_chunks, (list, tuple)) or len(action_chunks) != 1:
            raise SandboxError(
                ErrorCode.INVALID_ACTION, "RoboTwin expects a 1-element action_chunks list"
            )
        seq = action_chunks[0]
        if not isinstance(seq, (list, tuple)) or not seq:
            raise SandboxError(ErrorCode.INVALID_ACTION, "action chunk must be a non-empty list of actions")
        # The shared spec permits different control fields for each arm.
        # RoboTwin requires matching pairs, including later steps in a chunk.
        prepared = [] if self._done else [
            action_to_robotwin_flat(action, self._action_spec, self._base_pose) for action in seq
        ]
        executed = 0
        cancelled = False
        last_res: dict[str, Any] = {"step_counts": [self._step_count], "dones": [self._done]}
        for flat_action, native_mode in prepared:
            if self._done:
                break
            if self.is_cancel_requested(0):
                cancelled = True
                break
            last_res = self._execute_action(flat_action, native_mode)
            executed += 1
        last_res["executed_steps"] = [executed]
        last_res["cancelled"] = cancelled
        return last_res

    def _on_get_obs(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        ids = [0] if env_ids is None else list(env_ids)
        if any(i != 0 for i in ids):
            raise SandboxError(
                ErrorCode.INVALID_FRAME, f"invalid env_ids {env_ids!r} for single-slot RoboTwin"
            )
        with self._obs_lock:
            if self._obs_snapshot is None:
                raise SandboxError(ErrorCode.STALE_EPISODE, "reset() must be called before get_obs()")
            obs, step_count, done = self._obs_snapshot
        return {
            "step_counts": [step_count for _ in ids],
            "dones": [done for _ in ids],
            "observations": [obs for _ in ids],
        }

    def _on_score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        if env_ids is not None and list(env_ids) != [0]:
            raise SandboxError(
                ErrorCode.INVALID_ACTION, f"invalid env_ids {env_ids!r} for single-slot RoboTwin"
            )
        if final_check and self._native_env is not None and not self._native_evaluation:
            check_fn = getattr(self._native_env, "check_success", None)
            if callable(check_fn):
                self._success = bool(self._success or check_fn())
        score = 1.0 if self._success else 0.0
        return {
            "scores": [score],
            "goal_success": [self._success],
            "dones": [self._done],
            "step_counts": [self._step_count],
            "reward_breakdown": [
                {
                    "total": score,
                    "progress": score,
                    "success": self._success,
                    "goal_success": self._success,
                }
            ],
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
