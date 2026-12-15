"""Thin RoboSandbox_API adapter for official RoboDojo (``third_party/RoboDojo``).

Design rules:
- Zero dependency on XPolicyLab: composes RoboDojo's native ``TaskEnv`` subclass,
  ``ObsManager``, ``RobotManager``, and ``RewardManager`` directly without
  importing ``src/eval_client/eval_env.py`` (which couples to ``WsModelClient``).
- Lazy Isaac Sim / Kit imports: ``capabilities()`` and ``describe_task()`` run on
  pure CPU from ``third_party/RoboDojo/{env_cfg,task}`` without Isaac Sim.
- Holds the native Isaac/PhysX runtime strictly inside ``_native_env`` so policy
  consumers using an exam link cannot reach
  internal PhysX prims, ``reward_manager``, or scoring code.
- Declares capabilities honestly: single-task homogeneous batches (up to
  ``max_slots``), full-batch reset (no partial single-slot reset or heterogeneous
  multi-task Stage).
"""

from __future__ import annotations

import copy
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

DEFAULT_ROBODOJO_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "RoboDojo"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"RoboDojo config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"RoboDojo JSON file not found: {path}")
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


def _expected_action_schema(
    action_type: str, robot_dims: Mapping[str, Any]
) -> dict[str, int]:
    arm_dims = [int(d) for d in robot_dims["arm_dim"]]
    ee_dims = [int(d) for d in robot_dims["ee_dim"]]
    if len(arm_dims) != len(ee_dims) or len(arm_dims) not in (1, 2):
        raise ValueError(f"Unsupported robot_dims: {robot_dims!r}")
    eff_arm_dims = [7] * len(arm_dims) if action_type == "ee" else arm_dims

    if len(arm_dims) == 1:
        arm_keys = ["arm_joint_state"] if action_type == "joint" else ["ee_pose"]
        ee_keys = ["ee_joint_state"]
    else:
        arm_keys = (
            ["left_arm_joint_state", "right_arm_joint_state"]
            if action_type == "joint"
            else ["left_ee_pose", "right_ee_pose"]
        )
        ee_keys = ["left_ee_joint_state", "right_ee_joint_state"]

    schema: dict[str, int] = {}
    for ak, ek, ad, ed in zip(arm_keys, ee_keys, eff_arm_dims, ee_dims):
        schema[ak] = ad
        schema[ek] = ed
    return schema


def _build_robodojo_action_schema(
    action_type: ActionType, robot_dims: Mapping[str, Any]
) -> ActionSchema:
    keys = _expected_action_schema(action_type, robot_dims)
    fields: dict[str, ActionFieldSpec] = {}
    for key, dim in keys.items():
        if key.endswith("ee_pose"):
            fields[key] = {
                "dim": dim,
                "dtype": "float64",
                "semantic": "ee_pose",
                "representation": "xyz_wxyz",
                "unit": "m+quat_wxyz",
                # World axes, with each parallel environment's origin subtracted.
                "frame": "env_origin",
            }
        elif key.endswith("ee_joint_state"):
            fields[key] = {
                "dim": dim,
                "dtype": "float64",
                "semantic": "gripper",
                "representation": "scalar" if dim == 1 else "joint_angles",
                "unit": "normalized",
                "bounds": [0.0, 1.0],
            }
        else:
            fields[key] = {
                "dim": dim,
                "dtype": "float64",
                "semantic": "joint_position",
                "representation": "joint_angles",
                "unit": "rad",
            }
    return build_action_schema(
        action_type, keys, fields=fields, accepts_flat_vector=True
    )


def normalize_robodojo_action(
    action: Any,
    *,
    action_type: str,
    robot_dims: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Validate and normalize a dict or flat 1D vector into a RoboDojo action dict."""
    if action is None:
        raise SandboxError(ErrorCode.INVALID_ACTION, "active slot received None action")

    schema = _expected_action_schema(action_type, robot_dims)
    if isinstance(action, Mapping):
        missing = [k for k in schema if k not in action]
        extra = [k for k in action if k not in schema]
        if missing:
            raise SandboxError(
                ErrorCode.INVALID_ACTION,
                f"RoboDojo {action_type!r} action dict missing keys: {missing}",
            )
        if extra:
            raise SandboxError(
                ErrorCode.INVALID_ACTION,
                f"RoboDojo {action_type!r} action dict has unexpected keys: {extra}",
            )
        normalized: dict[str, np.ndarray] = {}
        for key, dim in schema.items():
            raw = action[key]
            arr = np.asarray(raw, dtype=np.float64).reshape(-1)
            if arr.shape != (dim,):
                raise SandboxError(
                    ErrorCode.INVALID_ACTION,
                    f"action[{key!r}] expected dim {dim}, got shape {arr.shape}",
                )
            if not np.isfinite(arr).all():
                raise SandboxError(
                    ErrorCode.INVALID_ACTION, f"action[{key!r}] contains NaN/Inf"
                )
            normalized[key] = arr
        return normalized

    flat = np.asarray(action, dtype=np.float64).reshape(-1)
    total_dim = sum(schema.values())
    if flat.shape != (total_dim,):
        raise SandboxError(
            ErrorCode.INVALID_ACTION,
            f"flat {action_type!r} action expected dim {total_dim}, got shape {flat.shape}",
        )
    if not np.isfinite(flat).all():
        raise SandboxError(ErrorCode.INVALID_ACTION, "flat action contains NaN/Inf")

    unpacked: dict[str, np.ndarray] = {}
    offset = 0
    for key, dim in schema.items():
        unpacked[key] = flat[offset : offset + dim].copy()
        offset += dim
    return unpacked


def _pick_first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def robodojo_obs_to_v1(
    raw_obs: Mapping[str, Any],
    *,
    env_idx: int,
    task_name: str,
    step: int,
    image_encoding: str = "raw",
    jpeg_quality: int = 95,
    include_depth: bool = False,
    include_calibration: bool = False,
) -> dict[str, Any]:
    """Normalize a native RoboDojo ``ObsManager`` frame into Observation v1.0."""
    ts_ns = time.time_ns()
    raw_vision = raw_obs.get("vision") or {}
    vision: dict[str, dict[str, Any]] = {}
    for cam_name, cam_data in raw_vision.items():
        if not isinstance(cam_data, Mapping) or "color" not in cam_data:
            continue
        color_val = cam_data["color"]
        if isinstance(color_val, (bytes, bytearray, memoryview)):
            color: Any = bytes(color_val)
        else:
            rgb = np.ascontiguousarray(np.asarray(color_val, dtype=np.uint8))
            color = encode_rgb_jpeg(rgb, quality=jpeg_quality) if image_encoding == "jpeg" else rgb
        cam_entry: dict[str, Any] = {
            "color": color,
            "depth": (
                np.asarray(cam_data["depth"])
                if include_depth and cam_data.get("depth") is not None
                else None
            ),
        }
        if include_calibration:
            intr = _pick_first_present(cam_data, ("intrinsics", "intrinsic_matrix", "intrinsic_cv"))
            if intr is not None:
                cam_entry["intrinsics"] = np.asarray(intr, dtype=np.float32)
            extr = _pick_first_present(
                cam_data,
                ("extrinsics", "extrinsic_matrix", "extrinsics_matrix", "extrinsic_cv"),
            )
            if extr is not None:
                cam_entry["extrinsics"] = np.asarray(extr, dtype=np.float32)
            if cam_data.get("distortion") is not None:
                cam_entry["distortion"] = np.asarray(cam_data["distortion"], dtype=np.float32)
            cam_entry["timestamp_ns"] = ts_ns
        vision[str(cam_name)] = cam_entry

    raw_state = raw_obs.get("state") or {}
    state = {
        str(k): np.asarray(v, dtype=np.float32)
        if isinstance(v, (np.ndarray, list, tuple))
        else v
        for k, v in raw_state.items()
    }

    obs: dict[str, Any] = {
        "data_format_version": "v1.0",
        "env_idx": int(env_idx),
        "task_name": task_name,
        "step": int(step),
        "timestamp_ns": ts_ns,
        "instruction": str(raw_obs.get("instruction") or task_name.replace("_", " ")),
        "vision": vision,
        "state": state,
    }
    if isinstance(raw_obs.get("extra_info"), Mapping):
        obs["extra_info"] = dict(raw_obs["extra_info"])
    return obs


def _native_env_cfg(bundle: dict[str, Any], task_name: str) -> Any:
    """Apply the config preprocessing of RoboDojo's eval client (``src/eval_client/main.py``).

    Per-task scene, camera and robot overrides, randomization switches and the
    camera capture frequency are resolved by RoboDojo itself, so the runtime
    sees the same configuration as a native evaluation.
    """
    from omegaconf import OmegaConf
    from utils.pipeline_utils import process_config, process_randomization

    env_cfg = process_randomization(OmegaConf.create(bundle))
    env_cfg, _ = process_config(env_cfg, task_name=task_name)
    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        env_cfg.eval_cfg.observation.get("collect_freq", 0),
        force_add=True,
    )
    return env_cfg


def _build_native_robodojo_runtime(
    repo_root: Path,
    task_name: str,
    env_cfg: Any,
    app: Any,
) -> Any:
    """Instantiate RoboDojo's native ``TaskEnv`` + ``ObsManager`` without XPolicyLab."""
    from env.observation_manager.obs_manager import ObsManager
    from env.seed_manager.seed_manager import SeedManager
    from task.RoboDojo.task_registry import load_task_class

    resolved_name, task_cls = load_task_class(task_name)

    class _NativeRoboDojoRuntime(task_cls):  # type: ignore[misc,valid-type]
        def __init__(self, config: Any, sim_app: Any) -> None:
            super().__init__(config, sim_app)
            self.task_name = resolved_name
            self._config_name = str(config.eval_cfg.get("config_name", "arx_x5"))
            self._seed_managers: dict[int, Any] = {}
            obs_cfg = copy.deepcopy(dict(config.eval_cfg.get("observation", {})))
            self.obs_manager = ObsManager(
                obs_config=obs_cfg,
                num_envs=self.num_envs,
                dt=self.dt,
                task_name=resolved_name,
                description_cfg=dict(config.eval_cfg.get("description", {})),
                seeds_per_env=self.env_seed_list,
            )

        def _post_setup_scene(self, sim: Any) -> None:
            super()._post_setup_scene(sim)
            self.obs_manager.initialize(self)

        def _resolve_layout_data(self, seed_group: int, layout_id: str | int) -> dict[str, Any]:
            if isinstance(layout_id, str) and layout_id.endswith(".json"):
                path = Path(layout_id)
                if not path.is_file():
                    raise SandboxError(
                        ErrorCode.RESET_FAILED,
                        f"RoboDojo layout file not found: {path}",
                        details={"layout_id": layout_id, "seed": seed_group},
                    )
                return _load_json(path)
            try:
                layout_idx = int(layout_id)
            except (TypeError, ValueError) as exc:
                raise SandboxError(
                    ErrorCode.INVALID_FRAME,
                    f"invalid RoboDojo layout_id {layout_id!r}; expected int index or .json path",
                ) from exc
            sm = self._seed_managers.get(seed_group)
            if sm is None:
                sm = SeedManager(
                    {
                        "num_envs": self.num_envs,
                        "task_name": self.task_name,
                        "config_name": self._config_name,
                        "seed": seed_group,
                    }
                )
                try:
                    sm.init_eval()
                except Exception as exc:
                    raise SandboxError(
                        ErrorCode.RESET_FAILED,
                        f"failed to initialize RoboDojo SeedManager for task={self.task_name!r}, "
                        f"config={self._config_name!r}, seed={seed_group}: {exc}",
                        details={
                            "task_name": self.task_name,
                            "config_name": self._config_name,
                            "seed": seed_group,
                        },
                    ) from exc
                self._seed_managers[seed_group] = sm
            try:
                return sm.get_seed_scene_info(layout_idx)
            except Exception as exc:
                raise SandboxError(
                    ErrorCode.RESET_FAILED,
                    f"failed to load RoboDojo layout_id={layout_idx} for seed={seed_group}: {exc}",
                    details={"seed": seed_group, "layout_id": layout_idx},
                ) from exc

        def reset_batch(
            self,
            seeds: list[int],
            layout_ids: list[str | int] | None = None,
        ) -> list[dict[str, Any]]:
            self.env_seeds = list(seeds)
            # Per-env validity flags of RoboDojo's EvalEnv; RewardManager.init_state
            # records initial poses only for envs still marked valid.
            self.success = [True] * self.num_envs
            layout_mgr = getattr(self.scene_manager, "layout_manager", None)
            use_replay = layout_ids is not None
            if use_replay:
                if layout_mgr is None:
                    raise SandboxError(
                        ErrorCode.UNSUPPORTED_OPERATION,
                        "native RoboDojo scene_manager has no layout_manager for layout_ids replay",
                    )
                layout_mgr.replay = True
                for idx in range(self.num_envs):
                    layout_data = self._resolve_layout_data(self.env_seeds[idx], layout_ids[idx])
                    layout_mgr.set_saved_layout(idx, layout_data)
            elif layout_mgr is not None:
                layout_mgr.replay = False

            super().reset(seed=self.env_seeds)
            self.obs_manager.reset()
            if use_replay:
                self.scene_manager.apply_saved_poses(env_idx_list=list(range(self.num_envs)))
                if hasattr(self, "_align_layout_success"):
                    self._align_layout_success()
                ok, unstable_envs = layout_mgr.check_layout_stability(self)
                unstable_list = sorted({int(i) for i in unstable_envs if int(i) < self.num_envs})
                if not ok or unstable_list:
                    raise SandboxError(
                        ErrorCode.RESET_FAILED,
                        f"RoboDojo replayed layout unstable for envs={unstable_list}",
                        details={
                            "unstable_envs": unstable_list,
                            "seeds": list(self.env_seeds),
                            "layout_ids": list(layout_ids),
                        },
                    )

            self.robot_manager.set_origin_endpose()
            self.robot_manager.set_robot_init_state()
            self.reward_manager.init_state()
            if hasattr(self, "run_reward"):
                self.run_reward()
            if hasattr(self, "get_score"):
                self.get_score()
            if getattr(self, "contact_monitor", None) is not None:
                self.contact_monitor.clear_buffers()
            for _ in range(10):
                self.render()
            self.obs_manager.render_for_capture()
            raw = self.obs_manager.get_obs(env_idx_list=list(range(self.num_envs)))
            return [copy.deepcopy(raw[i]) for i in range(self.num_envs)]

        def _build_control_seq(self, control_info: dict[str, Any], env_idx: int) -> list[dict[str, Any]]:
            steps = int(self.obs_manager.collect_interval)
            if steps <= 0:
                return [copy.deepcopy(control_info)]
            seq = [copy.deepcopy(control_info) for _ in range(steps)]
            interp_count = int(np.floor(steps * 0.8))
            for robot in self.robot_manager.robot_list:
                if robot.type != "target":
                    continue
                arm_key = self.robot_manager.process_name(robot.arm_name)
                if arm_key in control_info:
                    cur = self.robot_manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                    if cur is not None:
                        c_arr = np.asarray(cur, dtype=np.float64)
                        t_arr = np.asarray(control_info[arm_key]["position"], dtype=np.float64)
                        for i in range(interp_count):
                            alpha = (i + 1) / (interp_count + 1)
                            seq[i][arm_key]["position"] = ((1 - alpha) * c_arr + alpha * t_arr).tolist()
                        for i in range(interp_count, steps):
                            seq[i][arm_key]["position"] = t_arr.tolist()
            return seq

        def step_batch(
            self, action_dicts: list[dict[str, np.ndarray]], active_ids: list[int], action_type: str
        ) -> tuple[list[dict[str, Any]], list[float], list[float] | None]:
            control_seqs = []
            for act, env_idx in zip(action_dicts, active_ids):
                ctrl: dict[str, Any] = {}
                for robot in self.robot_manager.robot_list:
                    if robot.type != "target":
                        continue
                    arm_key = self.robot_manager.process_name(robot.arm_name)
                    ee_key = self.robot_manager.process_name(robot.gripper_name)
                    if action_type == "joint":
                        ctrl[arm_key] = {"position": act[arm_key]}
                    else:
                        pose_key = f"{robot.arm_name.split('_')[0]}_ee_pose"
                        ik = self.robot_manager.solve_ik(
                            target_pose=act[pose_key], env_idx=env_idx, robot=robot
                        )
                        if ik["status"] == "Success":
                            ctrl[arm_key] = {"position": ik["joint_value"]}
                    if robot.ee_type == "gripper":
                        val = float(np.clip(act[ee_key][0], 0.0, 1.0))
                        lo, hi = robot.gripper_scale[0], robot.gripper_scale[1]
                        scaled = val * (hi - lo) + lo if robot.gripper_move["sign"] == 1 else (1.0 - val) * (hi - lo) + lo
                        mimic = scaled * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2]
                        ctrl[ee_key] = {"position": [scaled, mimic]}
                    elif robot.ee_type == "hand":
                        ctrl[ee_key] = {"position": act[ee_key]}
                control_seqs.append(self._build_control_seq(ctrl, env_idx))

            with self.reward_action_context(active_ids):
                if control_seqs:
                    self.robot_manager.control_manager.push(active_ids, control_seqs)
                    decimation = int(getattr(self.sim_config, "decimation", 1))
                    while len(self.robot_manager.control_manager.get_empty(env_idx_list=active_ids)) == 0:
                        meta_control_list = self.robot_manager.control_manager.pop(active_ids)
                        for _ in range(decimation):
                            super().step(meta_control_list=meta_control_list)
                            self.sim_step(render=False)
                if active_ids:
                    self.reward_manager.step(env_idx_list=active_ids)

            rewards = self.reward_manager.get_reward(final_check=False, env_idx_list=active_ids)
            scores = (
                self.reward_manager.get_score(reward_lst=rewards)
                if hasattr(self.reward_manager, "get_score")
                else None
            )
            self.obs_manager.render_for_capture()
            raw = self.obs_manager.get_obs(env_idx_list=list(range(self.num_envs)))
            obs_list = [copy.deepcopy(raw[i]) for i in range(self.num_envs)]
            return obs_list, [float(r) for r in rewards], ([float(s) / 100.0 for s in scores] if scores is not None else None)

        def evaluate_final(self, env_ids: list[int]) -> tuple[list[float], list[float] | None]:
            rewards = self.reward_manager.get_reward(final_check=True, env_idx_list=env_ids)
            scores = (
                self.reward_manager.get_score(reward_lst=rewards)
                if hasattr(self.reward_manager, "get_score")
                else None
            )
            return [float(r) for r in rewards], ([float(s) / 100.0 for s in scores] if scores is not None else None)

    with _push_cwd(repo_root):
        return _NativeRoboDojoRuntime(env_cfg, app)


class RoboDojoEnv(BaseEnv):
    """RoboSandbox_API adapter wrapping the official ``third_party/RoboDojo`` submodule."""

    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        assets_root: str | Path | None = None,
        default_env_cfg_type: str = "arx_x5",
        headless: bool = True,
        device_id: int = 0,
        app: Any = None,
        native_factory: Callable[[str, Any, dict[str, Any]], Any] | None = None,
    ) -> None:
        super().__init__()
        self._repo_root = Path(repo_root) if repo_root is not None else DEFAULT_ROBODOJO_ROOT
        if not self._repo_root.is_dir():
            raise FileNotFoundError(
                f"RoboDojo submodule directory not found: {self._repo_root}. "
                "Run: git submodule update --init third_party/RoboDojo"
            )
        env_assets = os.environ.get("ROBODOJO_ASSETS_ROOT")
        self._assets_root = (
            Path(assets_root)
            if assets_root is not None
            else (Path(env_assets) if env_assets else self._repo_root / "Assets")
        )
        self._default_env_cfg_type = str(default_env_cfg_type)
        self._headless = bool(headless)
        self._device_id = int(device_id)
        self._external_app = app
        self._owned_app: Any = None
        self._native_factory = native_factory

        self._tasks = self._discover_tasks()
        self._robot_info = _load_json(self._repo_root / "env_cfg" / "robot" / "_robot_info.json")
        sim_cfg = _load_yaml(self._repo_root / "env_cfg" / "sim" / "sim_config.yml")
        self._max_slots = int(sim_cfg.get("scene", {}).get("num_envs", 10))
        self._sim_dt = float(sim_cfg.get("dt", 0.004))

        # Privileged native Isaac/PhysX runtime & episode state (never exposed publicly).
        self._native_env: Any = None
        self._task_name: str = ""
        self._env_cfg_type: str = self._default_env_cfg_type
        self._robot_dims: dict[str, Any] = {}
        self._num_envs: int = 1
        self._action_type: str = "joint"
        self._reward_mode: str = "progress_delta"
        self._image_encoding: str = "raw"
        self._jpeg_quality: int = 95
        self._sensors: dict[str, bool] = {}
        self._terminate_on_success: bool = False
        self._max_steps: int = 700
        self._step_counts: list[int] = []
        self._dones: list[bool] = []
        self._successes: list[bool] = []
        self._prev_progress: list[float] = []
        self._obs_lock = threading.Lock()
        self._obs_snapshot: tuple[list[dict[str, Any]], list[int], list[bool]] | None = None

    def _discover_tasks(self) -> list[str]:
        tasks_dir = self._repo_root / "task" / "RoboDojo" / "tasks"
        if not tasks_dir.is_dir():
            raise FileNotFoundError(f"RoboDojo tasks directory not found: {tasks_dir}")
        return sorted(
            p.stem for p in tasks_dir.glob("*.py") if not p.stem.startswith("_")
        )

    def _load_env_bundle(
        self, task_name: str, env_cfg_type: str, num_envs: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg_root = self._repo_root / "env_cfg"
        cfg_path = cfg_root / f"{env_cfg_type}.yml"
        # env_cfg_type comes from callers (exam callers via describe_task): only a
        # top-level config name may select a file.
        if Path(env_cfg_type).name != env_cfg_type or not cfg_path.is_file():
            raise SandboxError(
                ErrorCode.INVALID_FRAME, f"unknown RoboDojo env_cfg_type: {env_cfg_type!r}"
            )
        eval_cfg = _load_yaml(cfg_path)
        robot_name = eval_cfg["config"]["robot"]
        if robot_name not in self._robot_info:
            raise KeyError(
                f"robot {robot_name!r} from {env_cfg_type}.yml not found in _robot_info.json"
            )
        robot_dims = self._robot_info[robot_name]
        sim_cfg = _load_yaml(cfg_root / "sim" / f"{eval_cfg['config']['sim']}.yml")
        sim_cfg.setdefault("scene", {})["num_envs"] = int(num_envs)
        sim_cfg["seed"] = [0] * int(num_envs)

        task_cfg_path = self._repo_root / "task" / "RoboDojo" / "config" / f"{task_name}.yml"
        task_cfg = _load_yaml(task_cfg_path) if task_cfg_path.is_file() else {}
        bundle = {
            "sim": sim_cfg,
            "scene": _load_yaml(cfg_root / "scene" / f"{eval_cfg['config']['scene']}.yml"),
            "camera": _load_yaml(cfg_root / "camera" / f"{eval_cfg['config']['camera']}.yml"),
            "robot": _load_yaml(cfg_root / "robot" / f"{robot_name}.yml"),
            "task_env": task_cfg,
            "eval_cfg": {
                **eval_cfg,
                "task_name": task_name,
                "config_name": env_cfg_type,
                "num_envs": int(num_envs),
            },
        }
        return bundle, robot_dims

    def _ensure_sys_path(self) -> None:
        p = str(self._repo_root)
        if p not in sys.path:
            sys.path.insert(0, p)

    def _ensure_isaac_app(self) -> Any:
        if self._external_app is not None:
            return self._external_app
        if self._owned_app is not None:
            return self._owned_app
        from isaaclab.app import AppLauncher

        launcher = AppLauncher(
            headless=self._headless,
            enable_cameras=True,
            device=f"cuda:{self._device_id}",
        )
        self._owned_app = launcher.app
        return self._owned_app

    def _close_native(self) -> None:
        native = self._native_env
        self._native_env = None
        if native is not None and callable(getattr(native, "close", None)):
            native.close()

    # ------------------------------------------------------------------
    # BaseEnv hooks
    # ------------------------------------------------------------------

    def capabilities(self) -> dict[str, Any]:
        return {
            "api_version": PROTOCOL_VERSION,
            "backend": "robodojo",
            "task_ids": list(self._tasks),
            "max_slots": self._max_slots,
            "supports_heterogeneous_tasks": False,
            "supports_independent_reset": False,
            "supports_auto_reset": False,
            "supports_partial_score": True,
            "supports_action_chunk": True,
            "supports_observe": True,
            "supports_cancel_chunk": True,
            "supports_depth": True,
            "supports_camera_meta": True,
            "supports_video_recording": False,
            "supports_seed_layout": True,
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
        if task_name not in self._tasks:
            raise SandboxError(
                ErrorCode.TASK_NOT_FOUND, f"unknown RoboDojo task: {task_name!r}"
            )
        cfg_type = env_cfg_type or self._default_env_cfg_type
        bundle, robot_dims = self._load_env_bundle(task_name, cfg_type, num_envs=1)
        observation = bundle["eval_cfg"].get("observation", {})
        collect_freq = float(observation.get("collect_freq", 25))
        robot_obs = observation.get("robot", {})
        resolved_type: ActionType = action_type if action_type in ("joint", "ee") else "joint"
        schemas = {
            "joint": _build_robodojo_action_schema("joint", robot_dims),
            "ee": _build_robodojo_action_schema("ee", robot_dims),
        }
        active_schema = schemas[resolved_type]
        return {
            "task_id": task_name,
            "task_name": task_name,
            "instruction": task_name.replace("_", " "),
            "max_steps": 700,
            "robot": bundle["eval_cfg"]["config"]["robot"],
            "is_mobile": False,
            "control_hz": collect_freq,
            "cameras": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
            "action_keys": dict(active_schema["keys"]),
            "action_schema": active_schema,
            "action_schemas": schemas,
            "observation_schema": robot_observation_schema(
                schemas["joint"], schemas["ee"],
                joint_states=robot_obs.get("joint_states", False),
                ee_poses=robot_obs.get("world_ee_state", False),
            ),
            "action_space": {
                "arm_dim": list(robot_dims["arm_dim"]),
                "ee_dim": list(robot_dims["ee_dim"]),
            },
            "has_articulation": bool(bundle["task_env"].get("Articulation")),
            "metadata": {"env_cfg_type": cfg_type, "sim_dt": self._sim_dt},
        }

    def _resolve_homogeneous_tasks(self, params: Mapping[str, Any]) -> tuple[str, int]:
        tasks = params.get("tasks")
        if isinstance(tasks, Mapping):
            if len(tasks) != 1:
                raise SandboxError(
                    ErrorCode.UNSUPPORTED_OPERATION,
                    "official RoboDojo TaskEnv does not support heterogeneous multi-task sessions",
                )
            name, count = next(iter(tasks.items()))
            return str(name), int(count)
        if isinstance(tasks, list):
            if not tasks or len(set(tasks)) != 1:
                raise SandboxError(
                    ErrorCode.UNSUPPORTED_OPERATION,
                    "official RoboDojo TaskEnv requires all slots to run the same task",
                )
            return str(tasks[0]), len(tasks)
        name = str(tasks or params["task_name"])
        num_envs = int(params.get("num_envs") or 1)
        return name, num_envs

    def _on_create_session(self, params: dict[str, Any]) -> dict[str, Any]:
        if params.get("auto_reset"):
            raise SandboxError(
                ErrorCode.UNSUPPORTED_OPERATION, "RoboDojo does not support auto_reset=True"
            )
        task_name, num_envs = self._resolve_homogeneous_tasks(params)
        if task_name not in self._tasks:
            raise SandboxError(
                ErrorCode.TASK_NOT_FOUND, f"unknown RoboDojo task: {task_name!r}"
            )
        if num_envs < 1 or num_envs > self._max_slots:
            raise SandboxError(
                ErrorCode.CAPACITY_EXCEEDED,
                f"num_envs={num_envs} outside allowed range [1, {self._max_slots}]",
            )

        self._close_native()
        cfg_type = str(params.get("env_cfg_type") or self._default_env_cfg_type)
        bundle, robot_dims = self._load_env_bundle(task_name, cfg_type, num_envs=num_envs)

        self._task_name = task_name
        self._env_cfg_type = cfg_type
        self._robot_dims = robot_dims
        self._num_envs = num_envs
        self._action_type = str(params.get("action_type", "joint"))
        self._reward_mode = str(params.get("reward_mode", "progress_delta"))
        self._image_encoding = str(params.get("image_encoding", "raw"))
        self._jpeg_quality = int(params.get("jpeg_quality", 95))
        self._sensors = params["sensors"]
        self._terminate_on_success = bool(params["terminate_on_success"])
        vision_cfg = bundle["eval_cfg"].setdefault("observation", {}).setdefault("vision", {})
        vision_cfg["depth"] = self._sensors["depth"]
        vision_cfg["approximate_depth"] = False
        vision_cfg["intrinsic_matrix"] = self._sensors["calibration"]
        vision_cfg["extrinsic_matrix"] = self._sensors["calibration"]
        self._step_counts = [0] * num_envs
        self._dones = [False] * num_envs
        self._successes = [False] * num_envs
        self._prev_progress = [0.0] * num_envs
        with self._obs_lock:
            self._obs_snapshot = None

        if self._native_factory is not None:
            self._native_env = self._native_factory(task_name, bundle, params)
        else:
            if not self._assets_root.is_dir():
                raise FileNotFoundError(
                    f"RoboDojo assets directory not found: {self._assets_root}. "
                    "Pass assets_root=... or set ROBODOJO_ASSETS_ROOT."
                )
            os.environ["ROBODOJO_ASSETS_ROOT"] = str(self._assets_root)
            self._ensure_sys_path()
            app = self._ensure_isaac_app()
            self._native_env = _build_native_robodojo_runtime(
                self._repo_root, task_name, _native_env_cfg(bundle, task_name), app
            )

        raw_max = params.get("max_steps")
        native_step_lim = getattr(self._native_env, "step_lim", None)
        if isinstance(raw_max, int):
            self._max_steps = raw_max
        elif isinstance(native_step_lim, int) and native_step_lim > 0:
            self._max_steps = native_step_lim
        else:
            self._max_steps = 700

        active_action_type: ActionType = "ee" if self._action_type == "ee" else "joint"
        spec = self.describe_task(task_name, cfg_type, action_type=active_action_type)
        return {
            "task_names": [task_name] * num_envs,
            "is_heterogeneous": False,
            "num_envs": num_envs,
            "is_mobile": False,
            "action_type": active_action_type,
            "action_schema": spec["action_schema"],
            "max_steps_per_env": [self._max_steps] * num_envs,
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
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "native RoboDojo env is not initialized")
        env_ids = params.get("env_ids")
        full_ids = list(range(self._num_envs))
        if env_ids is not None and list(env_ids) != full_ids:
            raise SandboxError(
                ErrorCode.UNSUPPORTED_OPERATION,
                f"official RoboDojo TaskEnv does not support partial slot reset (got env_ids={env_ids!r})",
            )

        raw_seeds = params.get("seeds")
        seeds = [int(s) for s in raw_seeds] if raw_seeds is not None else full_ids
        if len(seeds) != self._num_envs:
            raise SandboxError(
                ErrorCode.INVALID_FRAME,
                f"expected {self._num_envs} seeds, got {len(seeds)}",
            )

        raw_layouts = params.get("layout_ids")
        layout_ids: list[str | int] | None = list(raw_layouts) if raw_layouts is not None else None
        if layout_ids is not None and len(layout_ids) != self._num_envs:
            raise SandboxError(
                ErrorCode.INVALID_FRAME,
                f"expected {self._num_envs} layout_ids, got {len(layout_ids)}",
            )

        self._step_counts = [0] * self._num_envs
        self._dones = [False] * self._num_envs
        self._successes = [False] * self._num_envs
        self._prev_progress = [0.0] * self._num_envs

        raw_obs_list = self._native_env.reset_batch(seeds, layout_ids=layout_ids)
        obs_list = [
            robodojo_obs_to_v1(
                raw_obs_list[i],
                env_idx=i,
                task_name=self._task_name,
                step=0,
                image_encoding=self._image_encoding,
                jpeg_quality=self._jpeg_quality,
                include_depth=self._sensors["depth"],
                include_calibration=self._sensors["calibration"],
            )
            for i in range(self._num_envs)
        ]
        with self._obs_lock:
            self._obs_snapshot = (obs_list, list(self._step_counts), list(self._dones))

        result: dict[str, Any] = {
            "is_partial": False,
            "env_ids": full_ids,
            "task_names": [self._task_name] * self._num_envs,
            "max_steps_per_env": [self._max_steps] * self._num_envs,
            "seeds": seeds,
            "instructions": [o["instruction"] for o in obs_list],
            "observations": obs_list,
            "infos": [
                ({"layout_id": layout_ids[i]} if layout_ids is not None else {})
                for i in range(self._num_envs)
            ],
        }
        if layout_ids is not None:
            result["layout_ids"] = layout_ids
        return result

    def _compute_step_reward(self, idx: int, goal_success: bool, progress: float) -> float:
        if self._reward_mode == "sparse":
            return 1.0 if goal_success else 0.0
        if self._reward_mode == "progress":
            return progress
        delta = progress - self._prev_progress[idx]
        self._prev_progress[idx] = progress
        return delta

    def _on_step(
        self, session_id: str, actions: Any, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        if self._native_env is None:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "native RoboDojo env is not initialized")

        if isinstance(actions, np.ndarray) and actions.ndim == 2:
            action_list: list[Any] = [actions[i] for i in range(actions.shape[0])]
        elif isinstance(actions, list):
            action_list = actions
        else:
            raise SandboxError(
                ErrorCode.INVALID_ACTION,
                f"expected list or 2D ndarray of {self._num_envs} actions, got {type(actions).__name__}",
            )
        if len(action_list) != self._num_envs:
            raise SandboxError(
                ErrorCode.INVALID_ACTION,
                f"expected {self._num_envs} actions, got {len(action_list)}",
            )

        active_ids: list[int] = []
        active_actions: list[dict[str, np.ndarray]] = []
        for idx, raw_act in enumerate(action_list):
            if self._dones[idx]:
                continue
            active_actions.append(
                normalize_robodojo_action(
                    raw_act, action_type=self._action_type, robot_dims=self._robot_dims
                )
            )
            active_ids.append(idx)

        if active_ids:
            raw_obs_list, raw_rewards, raw_progress = self._native_env.step_batch(
                active_actions, active_ids, self._action_type
            )
        else:
            with self._obs_lock:
                raw_obs_list = list(self._obs_snapshot[0]) if self._obs_snapshot is not None else []
            raw_rewards = [1.0 if s else 0.0 for s in self._successes]
            raw_progress = list(self._prev_progress)

        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        reasons: list[str | None] = []
        breakdowns: list[dict[str, Any]] = []

        for idx in range(self._num_envs):
            was_done = self._dones[idx]
            if not was_done:
                self._step_counts[idx] += 1
                goal_ok = bool(raw_rewards[idx] > 1.0 - 1e-3)
                prog = float(raw_progress[idx]) if raw_progress is not None else float(goal_ok)
                if goal_ok:
                    self._successes[idx] = True
                at_limit = self._step_counts[idx] >= self._max_steps
                trunc = (not self._successes[idx]) and at_limit
                # Success is latched; an eval slot keeps running until its step limit.
                self._dones[idx] = (self._successes[idx] and self._terminate_on_success) or at_limit
                r = self._compute_step_reward(idx, goal_ok, prog)
            else:
                goal_ok = self._successes[idx]
                prog = self._prev_progress[idx]
                trunc = not goal_ok
                r = 0.0

            reason = (
                ("success" if self._successes[idx] else "timeout") if self._dones[idx] else None
            )
            rewards.append(r)
            terminated.append(self._successes[idx] and self._dones[idx])
            truncated.append(trunc)
            reasons.append(reason)
            breakdowns.append(
                {
                    "total": 1.0 if self._successes[idx] else 0.0,
                    "success": self._successes[idx],
                    "goal_success": self._successes[idx],
                    "progress": prog,
                    "task_name": self._task_name,
                    "mode": self._reward_mode,
                    "terminal_reason": reason,
                }
            )

        obs_list = [
            robodojo_obs_to_v1(
                raw_obs_list[i],
                env_idx=i,
                task_name=self._task_name,
                step=self._step_counts[i],
                image_encoding=self._image_encoding,
                jpeg_quality=self._jpeg_quality,
                include_depth=self._sensors["depth"],
                include_calibration=self._sensors["calibration"],
            )
            for i in range(self._num_envs)
        ]
        with self._obs_lock:
            self._obs_snapshot = (obs_list, list(self._step_counts), list(self._dones))

        return {
            "task_names": [self._task_name] * self._num_envs,
            "step_counts": list(self._step_counts),
            "observations": obs_list,
            "rewards": rewards,
            "terminated": terminated,
            "truncated": truncated,
            "dones": list(self._dones),
            "terminal_reasons": reasons,
            "reward_breakdown": breakdowns,
            "infos": [{} for _ in range(self._num_envs)],
        }

    def _on_step_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]:
        if isinstance(action_chunks, np.ndarray) and action_chunks.ndim == 3:
            if action_chunks.shape[0] != self._num_envs or action_chunks.shape[1] < 1:
                raise SandboxError(
                    ErrorCode.INVALID_ACTION,
                    f"3D action_chunks expected ({self._num_envs}, chunk_len>=1, D), got {action_chunks.shape}",
                )
            chunk_len = action_chunks.shape[1]
            per_step = [[action_chunks[i, k] for i in range(self._num_envs)] for k in range(chunk_len)]
        elif isinstance(action_chunks, list) and len(action_chunks) == self._num_envs:
            chunk_len = len(action_chunks[0])
            if chunk_len < 1 or any(len(c) != chunk_len for c in action_chunks):
                raise SandboxError(ErrorCode.INVALID_ACTION, "all per-env chunks must share chunk_len >= 1")
            per_step = [[action_chunks[i][k] for i in range(self._num_envs)] for k in range(chunk_len)]
        else:
            raise SandboxError(ErrorCode.INVALID_ACTION, "invalid action_chunks format")

        chunk_rewards = [0.0] * self._num_envs
        executed = [0] * self._num_envs
        cancelled = False
        inter_obs: list[list[dict[str, Any]]] = []
        last_res: dict[str, Any] = {}
        for step_actions in per_step:
            if all(self._dones):
                break
            if self.is_cancel_requested():
                cancelled = True
                break
            pre_dones = list(self._dones)
            last_res = self._on_step(session_id, step_actions, batch_id=batch_id)
            for i in range(self._num_envs):
                if not pre_dones[i]:
                    executed[i] += 1
                    chunk_rewards[i] += float(last_res["rewards"][i])
            if return_intermediate_obs:
                inter_obs.append(last_res["observations"])

        if not last_res:
            if cancelled:
                with self._obs_lock:
                    obs = (
                        list(self._obs_snapshot[0])
                        if self._obs_snapshot is not None
                        else [None] * self._num_envs
                    )
                last_res = {
                    "task_names": [self._task_name] * self._num_envs,
                    "step_counts": list(self._step_counts),
                    "observations": obs,
                    "rewards": [0.0] * self._num_envs,
                    "terminated": list(self._successes),
                    "truncated": [False] * self._num_envs,
                    "dones": list(self._dones),
                    "terminal_reasons": [None] * self._num_envs,
                    "reward_breakdown": [
                        {"total": 0.0, "success": self._successes[i]}
                        for i in range(self._num_envs)
                    ],
                    "infos": [{} for _ in range(self._num_envs)],
                }
            else:
                last_res = self._on_step(session_id, [None] * self._num_envs, batch_id=batch_id)
        last_res["executed_steps"] = executed
        last_res["chunk_rewards"] = chunk_rewards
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
        with self._obs_lock:
            if self._obs_snapshot is None:
                raise SandboxError(ErrorCode.STALE_EPISODE, "reset() must be called before observe()")
            snap_obs, snap_counts, snap_dones = self._obs_snapshot
            ids = list(range(len(snap_obs))) if env_ids is None else [int(i) for i in env_ids]
            obs = [snap_obs[i] for i in ids]
            counts = [snap_counts[i] for i in ids]
            dones = [snap_dones[i] for i in ids]
        return {
            "session_id": session_id,
            "batch_id": batch_id,
            "env_ids": ids,
            "task_names": [self._task_name] * len(ids),
            "step_counts": counts,
            "dones": dones,
            "observations": obs,
            "timestamp_ns": time.time_ns(),
        }

    def _on_score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
    ) -> dict[str, Any]:
        scores = [1.0 if s else float(p) for s, p in zip(self._successes, self._prev_progress)]
        if final_check and self._native_env is not None and callable(getattr(self._native_env, "evaluate_final", None)):
            raw_rewards, raw_scores = self._native_env.evaluate_final(list(range(self._num_envs)))
            for i in range(self._num_envs):
                if raw_rewards[i] > 1.0 - 1e-3:
                    self._successes[i] = True
                scores[i] = 1.0 if self._successes[i] else (
                    float(raw_scores[i]) if raw_scores is not None else 0.0
                )
        reasons = [
            "success" if self._successes[i] else ("timeout" if self._dones[i] else None)
            for i in range(self._num_envs)
        ]
        return {
            "scores": scores,
            "goal_success": list(self._successes),
            "dones": list(self._dones),
            "terminal_reasons": reasons,
            "step_counts": list(self._step_counts),
        }

    def _on_finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        sc = self._on_score(session_id, batch_id=batch_id, final_check=True)
        n = len(sc["scores"])
        mean_score = sum(sc["scores"]) / n if n else 0.0
        succ_rate = sum(1 for g in sc["goal_success"] if g) / n if n else 0.0
        return {
            **sc,
            "summary": {
                "num_envs": n,
                "mean_score": mean_score,
                "success_rate": succ_rate,
                "by_task": {
                    self._task_name: {
                        "count": n,
                        "mean_score": mean_score,
                        "success_rate": succ_rate,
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
        self._dones = [True] * self._num_envs
        with self._obs_lock:
            self._obs_snapshot = None
        return super()._on_abort(session_id, batch_id=batch_id, reason=reason)

    def _on_close(self) -> None:
        self._close_native()
        if self._owned_app is not None:
            app = self._owned_app
            self._owned_app = None
            if callable(getattr(app, "close", None)):
                app.close()
