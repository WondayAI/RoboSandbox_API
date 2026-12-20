"""Thin RoboSandbox_API adapter for official RoboDojo (``third_party/RoboDojo``).

Design rules:
- Zero dependency on XPolicyLab: composes RoboDojo's native ``TaskEnv`` subclass,
  ``ObsManager``, ``RobotManager``, and ``RewardManager`` directly without
  importing ``src/eval_client/eval_env.py`` (which couples to ``WsModelClient``).
- Lazy Isaac Sim / Kit imports: ``capabilities()`` runs on
  pure CPU from ``third_party/RoboDojo/{env_cfg,task}`` without Isaac Sim.
- Holds the native Isaac/PhysX runtime strictly inside ``_native_env`` so policy
  consumers using an exam link cannot reach
  internal PhysX prims, ``reward_manager``, or scoring code.
- Declares capabilities honestly: single-task homogeneous batches (up to
  ``max_slots``), full-batch reset (no partial single-slot reset or heterogeneous
  multi-task Stage).
- Speaks Robot Data Format v2.0: native ``ObsManager`` frames are converted by
  :func:`robodojo_obs_to_v2`, and actions are nested ``{part: {field: value}}``
  mappings checked against the session's ``action_spec``.
"""

from __future__ import annotations

import ast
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

from adapters._arm_specs import Arm, action_spec, arm_parts, robot_spec, state_spec
from adapters._poses import pose_matrix
from robosandbox_api import (
    DATA_FORMAT_VERSION,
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

DEFAULT_ROBODOJO_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "RoboDojo"
# Parts of the native ``{part}_joint_state`` keys of the one or two target arms.
_NATIVE_JOINT_PARTS = frozenset({"arm", "ee", "left_arm", "left_ee", "right_arm", "right_ee"})
_NATIVE_POSE_PARTS = {"ee_pose": "arm", "left_ee_pose": "left_arm", "right_ee_pose": "right_arm"}
_DOC_NOTES = """\
- Every reset restarts all slots together.
- A padded or unstable slot is done and excluded from the evaluation summary.
- Random tasks use the simulator's cluttered-scene capacity limit.
- Each `ee_pose` target uses inverse kinematics. An unsolved target rejects the
  entire step before any arm or gripper moves.
- `state/{ee}/joint_state` reports the last commanded end-effector target.
- The `base` frame is the origin of the slot's scene with world axes, and
  `robot_spec.base_link` is `env`. Poses and camera extrinsics use it, and
  extrinsics follow the OpenCV camera axes of `intrinsics`."""
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _has_non_real_numeric(value: Any) -> bool:
    """Match RoboDojo's native rejection of booleans, strings and object arrays."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (int, float, np.integer, np.floating)):
        return False
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_has_non_real_numeric(item) for item in value.flat)
        return not (np.issubdtype(value.dtype, np.integer) or np.issubdtype(value.dtype, np.floating))
    if isinstance(value, (list, tuple)):
        return any(_has_non_real_numeric(item) for item in value)
    return True


def _check_robodojo_action(
    action: Any, action_spec: Mapping[str, Any]
) -> dict[str, dict[str, np.ndarray]]:
    """Apply the native RoboDojo action rules before any simulator mutation.

    The shared Robot Data Format validator checks shapes and finite values. Native
    RoboDojo additionally requires one control representation for every target arm,
    rejects zero-norm pose quaternions, and converts command values through float32.
    Keeping those checks here makes malformed action chunks fail before the first
    physics step and prevents one arm from silently using a different mode.
    """
    if not isinstance(action, Mapping):
        raise SandboxError(ErrorCode.INVALID_ACTION, "an action maps parts to fields")

    for part, fields in action.items():
        if not isinstance(fields, Mapping):
            raise SandboxError(ErrorCode.INVALID_ACTION, f"action/{part} must map fields to values")
        for value in fields.values():
            if _has_non_real_numeric(value):
                raise SandboxError(
                    ErrorCode.INVALID_ACTION,
                    f"action/{part} contains a non-real numeric value",
                )

    arm_modes: set[str] = set()
    for part, fields in action.items():
        part_name = str(part)
        if part_name == "arm" or part_name.endswith("_arm"):
            if "joint_state" in fields:
                arm_modes.add("joint_state")
            if "ee_pose" in fields:
                arm_modes.add("ee_pose")
    if len(arm_modes) > 1:
        raise SandboxError(
            ErrorCode.INVALID_ACTION,
            "RoboDojo actions cannot mix joint-state and end-effector pose controls across arms",
        )

    checked = check_action(action, action_spec)
    for part, fields in checked.items():
        for name, value in fields.items():
            array = np.asarray(value, dtype=np.float64).reshape(-1)
            if np.any(np.abs(array) > _FLOAT32_MAX):
                raise SandboxError(
                    ErrorCode.INVALID_ACTION,
                    f"action/{part}/{name} exceeds the simulator float32 range",
                )
            if name == "ee_pose":
                quat_norm = float(np.linalg.norm(array[3:7]))
                if quat_norm <= 1e-6:
                    raise SandboxError(
                        ErrorCode.INVALID_ACTION,
                        f"action/{part}/{name} quaternion must have non-zero norm",
                    )
    return checked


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


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _native_state_path(key: str) -> tuple[str, str] | None:
    """Map a native ``ObsManager`` state key to ``(part, field)``; ``None`` for other robots."""
    if key in _NATIVE_POSE_PARTS:
        return _NATIVE_POSE_PARTS[key], "ee_pose"
    part = key.removesuffix("_joint_state")
    if part != key and part in _NATIVE_JOINT_PARTS:
        return part, "joint_state"
    return None


def _names(value: Any) -> tuple[str, ...]:
    """A flat list of names from a robot config, or ``()`` for any other layout."""
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return tuple(value)
    return ()


def _color(value: Any, image_encoding: str, jpeg_quality: int) -> np.ndarray | bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    rgb = np.ascontiguousarray(np.asarray(value, dtype=np.uint8))
    return encode_rgb_jpeg(rgb, quality=jpeg_quality) if image_encoding == "jpeg" else rgb


def robodojo_obs_to_v2(
    raw_obs: Mapping[str, Any],
    *,
    task_name: str,
    image_encoding: str = "raw",
    jpeg_quality: int = 95,
    include_depth: bool = False,
    include_calibration: bool = False,
    physics_dt_s: float | None = None,
    action_timestamp_ns: int | None = None,
) -> dict[str, Any]:
    """Convert one native ``ObsManager`` frame into Robot Data Format v2.0.

    Native ``{arm}_joint_state``, ``{side}_ee_pose`` and ``{ee}_joint_state`` become
    ``state/{arm}/joint_state``, ``state/{arm}/ee_pose`` and ``state/{ee}/joint_state``.
    Camera ``intrinsic_matrix`` and ``extrinsic_matrix`` become ``intrinsics`` and
    ``extrinsics``. The native runtime has already expressed extrinsics from the
    slot's scene origin, which the adapter declares as the ``base`` frame.
    ``sim_step`` counts physics steps since the last reset.
    """
    now = time.time_ns()
    vision: dict[str, dict[str, Any]] = {}
    for name, cam in (raw_obs.get("vision") or {}).items():
        if not isinstance(cam, Mapping) or cam.get("color") is None:
            continue
        frame: dict[str, Any] = {
            "timestamp_ns": now,
            "color": _color(cam["color"], image_encoding, jpeg_quality),
        }
        if include_depth:
            for key in ("depth", "approximate_depth"):
                if cam.get(key) is not None:
                    frame[key] = np.asarray(cam[key])
        if include_calibration:
            for native, key in (("intrinsic_matrix", "intrinsics"), ("extrinsic_matrix", "extrinsics")):
                if cam.get(native) is not None:
                    frame[key] = np.asarray(cam[native], dtype=np.float64)
        vision[str(name)] = frame

    state: dict[str, dict[str, Any]] = {}
    for key, value in (raw_obs.get("state") or {}).items():
        path = _native_state_path(str(key))
        if path is not None and value is not None:
            state.setdefault(path[0], {})[path[1]] = np.asarray(value, dtype=np.float64).reshape(-1)

    time_info: dict[str, Any] = {"timestamp_ns": now}
    if action_timestamp_ns is not None:
        time_info["action_timestamp_ns"] = int(action_timestamp_ns)
    if raw_obs.get("sim_step") is not None:
        time_info["sim_step"] = int(raw_obs["sim_step"])
        if physics_dt_s:
            time_info["sim_time_s"] = time_info["sim_step"] * float(physics_dt_s)

    obs: dict[str, Any] = {
        "data_format_version": DATA_FORMAT_VERSION,
        "instruction": str(raw_obs.get("instruction") or task_name.replace("_", " ")),
        "time": time_info,
        "vision": vision,
        "state": state,
    }
    if isinstance(raw_obs.get("extra_info"), Mapping) and raw_obs["extra_info"]:
        obs["extensions"] = dict(raw_obs["extra_info"])
    return obs


def _camera_resolutions(template: Path) -> dict[str, list[int]]:
    """Read ``[H, W, 3]`` per camera template from RoboDojo's camera template file.

    The file holds dict literals such as ``GEMINI_345LG = {"resolution": (640, 480)}``.
    RoboDojo names each template after its camera type in upper case.
    """
    shapes: dict[str, list[int]] = {}
    if not template.is_file():
        return shapes
    for node in ast.parse(template.read_text(encoding="utf-8")).body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target = node.targets[0]
        try:
            value = ast.literal_eval(node.value)
        except ValueError:
            continue
        if isinstance(target, ast.Name) and isinstance(value, dict) and "resolution" in value:
            width, height = (int(v) for v in value["resolution"])
            shapes[target.id] = [height, width, 3]
    return shapes


def _native_env_cfg(bundle: dict[str, Any], task_name: str) -> Any:
    """Apply the config preprocessing of RoboDojo's eval client (``src/eval_client/main.py``).

    Per-task scene, camera and robot overrides, randomization switches and the
    camera capture frequency are resolved by RoboDojo itself, so the runtime
    sees the same configuration as a native evaluation. The bundled camera
    configs capture color only, so a depth request also attaches the
    ``distance_to_image_plane`` annotator that ``ObsManager`` reads depth from.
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
    if env_cfg.eval_cfg.observation.vision.get("depth", False):
        for camera in env_cfg.camera.get("annotator") or {}:
            OmegaConf.update(
                env_cfg,
                f"camera.annotator.{camera}.distance_to_image_plane_capture",
                {"type": "distance_to_image_plane", "device": "cpu"},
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
            # Physics steps since the last reset. Every slot shares the scene clock.
            self._sandbox_physics_steps = 0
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

        def _resolve_layout_data(self, seed_group: int, layout_id: str | int) -> tuple[int, dict[str, Any]]:
            """Return the task RNG seed and saved scene for one slot."""
            if isinstance(layout_id, str) and layout_id.endswith(".json"):
                path = Path(layout_id)
                if not path.is_file():
                    raise SandboxError(
                        ErrorCode.RESET_FAILED,
                        f"RoboDojo layout file not found: {path}",
                        details={"layout_id": layout_id, "seed": seed_group},
                    )
                # A standalone scene file has no SeedManager index.
                return seed_group, _load_json(path)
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
                return layout_idx, sm.get_seed_scene_info(layout_idx)
            except Exception as exc:
                raise SandboxError(
                    ErrorCode.RESET_FAILED,
                    f"failed to load RoboDojo layout_id={layout_idx} for seed={seed_group}: {exc}",
                    details={"seed": seed_group, "layout_id": layout_idx},
                ) from exc

        def reset_batch(
            self,
            seeds: list[int],
            layout_ids: list[str | int | None] | None = None,
        ) -> list[dict[str, Any]]:
            # RoboDojo's scene manager only spawns objects from saved layouts.
            # A seed-only reset selects layout indices in the default group.
            # Explicit IDs select indices within the supplied seed directories.
            if layout_ids is None:
                layout_ids, seeds = seeds, [0] * self.num_envs
            # EvalEnv pads a short final batch with the first real scene. The
            # corresponding slots never receive actions or count towards scores.
            active = [i for i, layout_id in enumerate(layout_ids) if layout_id is not None]
            if not active:
                raise SandboxError(ErrorCode.INVALID_FRAME, "RoboDojo reset requires at least one layout")
            if getattr(self, "interact", False) and len({seeds[i] for i in active}) != 1:
                raise SandboxError(
                    ErrorCode.INVALID_FRAME,
                    "Interactive RoboDojo tasks require one shared evaluation seed group",
                )
            layout_mgr = getattr(self.scene_manager, "layout_manager", None)
            if layout_mgr is None:
                raise SandboxError(
                    ErrorCode.UNSUPPORTED_OPERATION,
                    "native RoboDojo scene_manager has no layout_manager for layout replay",
                )
            layouts = {}
            for idx, layout_id in enumerate(layout_ids):
                if layout_id is None:
                    continue
                task_seed, data = self._resolve_layout_data(seeds[idx], layout_id)
                if not isinstance(data, Mapping) or not data:
                    raise SandboxError(
                        ErrorCode.RESET_FAILED,
                        f"RoboDojo layout missing or empty for slot {idx}",
                        details={"seed": seeds[idx], "layout_id": layout_ids[idx]},
                    )
                layouts[idx] = (task_seed, data)

            # imitate_sorting_sequence loads Traj/<task>/<eval_seed>/<get_env_seed(i)>.pkl.
            self.eval_seed = seeds[active[0]]
            self.env_seeds = []
            self.success = [True] * self.num_envs
            self.end_flag = [False] * self.num_envs
            self.unstable_envs: set[int] = set()
            layout_mgr.replay = True
            for idx in range(self.num_envs):
                if idx not in layouts:
                    self.mark_env_unstable(idx)
                seed, data = layouts.get(idx, layouts[active[0]])
                self.env_seeds.append(seed)
                layout_mgr.set_saved_layout(idx, data)
            super().reset(seed=self.env_seeds)
            self.obs_manager.reset()
            self.scene_manager.apply_saved_poses(env_idx_list=list(range(self.num_envs)))
            for idx, valid in enumerate(layout_mgr.layout_valid):
                if not valid:
                    self.mark_env_unstable(idx)
            ok, unstable_envs = layout_mgr.check_layout_stability(self)
            for idx in unstable_envs if ok else range(self.num_envs):
                if 0 <= int(idx) < self.num_envs:
                    self.mark_env_unstable(int(idx))
            if len(self.unstable_envs) == self.num_envs:
                unstable_list = sorted(self.unstable_envs)
                raise SandboxError(
                    ErrorCode.RESET_FAILED,
                    f"RoboDojo replayed layout unstable for envs={unstable_list}",
                    details={"unstable_envs": unstable_list, "seeds": seeds, "layout_ids": layout_ids},
                )

            # Native EvalEnv.setup_scene settles the scene before taking the
            # reference poses for the robot, contacts and reward manager.
            for _ in range(10):
                self.render()
            for step in range(200):
                self.sim_step()
                if step % 5 == 0:
                    self.obs_manager.render_for_capture()
                    self.obs_manager.get_obs()
            if getattr(self, "contact_monitor", None) is not None:
                self.contact_monitor.clear_buffers()

            self.robot_manager.set_origin_endpose()
            self.robot_manager.set_robot_init_state()
            self.reward_manager.init_state()
            if hasattr(self, "run_reward"):
                self.run_reward()
            if hasattr(self, "get_score"):
                self.get_score()
            if getattr(self, "interact", False):
                for idx in active:
                    if idx not in self.unstable_envs:
                        self.query_support_arm_traj(env_idx=idx)
            self._sandbox_physics_steps = 0
            return self._frames()

        def mark_env_unstable(self, env_idx: int) -> None:
            """Retire a slot whose layout or support motion cannot be scored."""
            self.unstable_envs.add(env_idx)
            self.success[env_idx] = False
            self.end_flag[env_idx] = True

        def _frames(self) -> list[dict[str, Any]]:
            """Capture every slot with scene-origin camera poses and the physics step count."""
            self.obs_manager.render_for_capture()
            raw = self.obs_manager.get_obs(env_idx_list=list(range(self.num_envs)))
            frames = []
            for env_idx in range(self.num_envs):
                frame = copy.deepcopy(raw[env_idx])
                frame["sim_step"] = self._sandbox_physics_steps
                if self.obs_manager.collect_extrinsic_matrix:
                    self._env_frame_extrinsics(env_idx, frame.get("vision") or {})
                frames.append(frame)
            return frames

        def _env_frame_extrinsics(self, env_idx: int, vision: dict[str, Any]) -> None:
            # ObsManager reports each camera's parent xform in world coordinates.
            # Report the camera itself from the slot's scene origin, the declared base
            # frame, with the OpenCV axes that the intrinsics assume (Isaac Sim calls
            # them "ros" axes).
            origin = _to_numpy(self.scene_manager.env_origins[env_idx]).reshape(-1)[:3]
            cameras = self.camera_manager.cameras[env_idx]
            for cam_id, name in enumerate(self.camera_manager.camera_names[env_idx]):
                frame = vision.get(name)
                if isinstance(frame, dict) and "extrinsic_matrix" in frame:
                    position, quat = cameras[cam_id].get_world_pose(camera_axes="ros")
                    frame["extrinsic_matrix"] = pose_matrix(
                        np.concatenate(
                            [_to_numpy(position).reshape(3) - origin, _to_numpy(quat).reshape(4)]
                        )
                    )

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
            self, actions: list[dict[str, dict[str, np.ndarray]]], active_ids: list[int]
        ) -> tuple[list[dict[str, Any]], list[float], list[float] | None]:
            """Apply checked v2.0 actions. Target arms are named like their v2.0 parts."""
            control_seqs = []
            for act, env_idx in zip(actions, active_ids, strict=True):
                ctrl: dict[str, Any] = {}
                for robot in self.robot_manager.robot_list:
                    if robot.type != "target":
                        continue
                    arm_key = self.robot_manager.process_name(robot.arm_name)
                    ee_key = self.robot_manager.process_name(robot.gripper_name)
                    arm, ee = act[robot.arm_name], act[robot.gripper_name]
                    if "joint_state" in arm:
                        ctrl[arm_key] = {"position": arm["joint_state"]}
                    elif "ee_pose" in arm:
                        ik = self.robot_manager.solve_ik(
                            target_pose=arm["ee_pose"], env_idx=env_idx, robot=robot
                        )
                        target = ik.get("joint_value") if ik and ik.get("status") == "Success" else None
                        if target is None or not np.size(target) or not np.isfinite(target).all():
                            raise SandboxError(
                                ErrorCode.INVALID_ACTION,
                                f"Inverse kinematics failed for slot {env_idx}, arm {robot.arm_name}",
                                details={"env_idx": env_idx, "arm": robot.arm_name},
                            )
                        ctrl[arm_key] = {"position": target}
                    else:
                        raise SandboxError(
                            ErrorCode.INVALID_ACTION,
                            f"unsupported arm action fields for {robot.arm_name}: {list(arm)}",
                        )
                    if robot.ee_type == "gripper":
                        val = float(np.clip(ee["joint_state"][0], 0.0, 1.0))
                        lo, hi = robot.gripper_scale[0], robot.gripper_scale[1]
                        scaled = val * (hi - lo) + lo if robot.gripper_move["sign"] == 1 else (1.0 - val) * (hi - lo) + lo
                        mimic = scaled * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2]
                        ctrl[ee_key] = {"position": [scaled, mimic]}
                    elif robot.ee_type == "hand":
                        ctrl[ee_key] = {"position": ee["joint_state"]}
                control_seqs.append(self._build_control_seq(ctrl, env_idx))

            # Consume support commands only after all target IK solves succeed.
            if getattr(self, "interact", False):
                for idx, seq in zip(active_ids, control_seqs, strict=True):
                    pending = self.support_arm_action[idx]
                    for frame, support in zip(seq, pending):
                        frame.update(support)
                    del pending[:len(seq)]

            with self.reward_action_context(active_ids):
                if control_seqs:
                    self.robot_manager.control_manager.push(active_ids, control_seqs)
                    decimation = int(getattr(self.sim_config, "decimation", 1))
                    while len(self.robot_manager.control_manager.get_empty(env_idx_list=active_ids)) == 0:
                        meta_control_list = self.robot_manager.control_manager.pop(active_ids)
                        for _ in range(decimation):
                            super().step(meta_control_list=meta_control_list)
                            self.sim_step(render=False)
                            self._sandbox_physics_steps += 1
                if active_ids:
                    self.reward_manager.step(env_idx_list=active_ids)

            if getattr(self, "interact", False):
                for idx in active_ids:
                    self.query_support_arm_traj(env_idx=idx)
                for idx in active_ids:
                    self.check_support_arm_stable(env_idx=idx)
            rewards, scores = self._evaluate(active_ids, final_check=False)
            return self._frames(), rewards, scores

        def evaluate_final(self, env_ids: list[int]) -> tuple[list[float], list[float] | None]:
            return self._evaluate(env_ids, final_check=True)

        def _evaluate(self, env_ids: list[int], *, final_check: bool) -> tuple[list[float], list[float] | None]:
            # Native get_reward returns full-session vectors even for a subset.
            valid = [i for i in env_ids if i not in self.unstable_envs]
            if not valid:
                return [0.0] * self.num_envs, None
            rewards = self.reward_manager.get_reward(final_check=final_check, env_idx_list=valid)
            rewards = [0.0 if i in self.unstable_envs else float(r) for i, r in enumerate(rewards)]
            scores = None
            if hasattr(self.reward_manager, "get_score"):
                raw = self.reward_manager.get_score(reward_lst=rewards)
                scores = [0.0 if i in self.unstable_envs else float(s) / 100.0 for i, s in enumerate(raw)]
            return rewards, scores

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
        self._camera_shapes = _camera_resolutions(self._repo_root / "env_cfg" / "camera" / "template.py")
        self._embodiments: dict[str, dict[str, Any] | None] = {}

        # Privileged native Isaac/PhysX runtime & episode state (never exposed publicly).
        self._native_env: Any = None
        self._task_name: str = ""
        self._env_cfg_type: str = self._default_env_cfg_type
        self._num_envs: int = 1
        self._action_spec: dict[str, Any] = {}
        self._physics_dt: float | None = None
        self._reward_mode: str = "progress_delta"
        self._image_encoding: str = "raw"
        self._jpeg_quality: int = 95
        self._sensors: dict[str, bool] = {}
        self._terminate_on_success: bool = False
        self._max_steps: int = 700
        self._step_counts: list[int] = []
        self._dones: list[bool] = []
        self._invalid_env_ids: set[int] = set()
        # Native RoboDojo's ``end_flag`` retires a successful slot from control
        # immediately.  Keep it separate from the public ``dones`` flags because
        # fixed-length exam sessions may intentionally hide early termination.
        self._terminal_ids: set[int] = set()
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

    def _load_config(self, env_cfg_type: str) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg_root = self._repo_root / "env_cfg"
        cfg_path = cfg_root / f"{env_cfg_type}.yml"
        # env_cfg_type comes from callers: only a top-level config name may select a file.
        if Path(env_cfg_type).name != env_cfg_type or not cfg_path.is_file():
            raise SandboxError(
                ErrorCode.INVALID_FRAME, f"unknown RoboDojo env_cfg_type: {env_cfg_type!r}"
            )
        eval_cfg = _load_yaml(cfg_path)
        sim_cfg = _load_yaml(cfg_root / "sim" / f"{eval_cfg['config']['sim']}.yml")
        return eval_cfg, sim_cfg

    def num_envs_limit(self, task_name: str, env_cfg_type: str | None = None) -> int:
        """Mirror RoboDojo's resolve_random_task_num_envs before launching Isaac."""
        if not task_name.endswith("_random"):
            return self._max_slots
        _, sim_cfg = self._load_config(env_cfg_type or self._default_env_cfg_type)
        return min(self._max_slots, int(sim_cfg.get("scene", {}).get("clutter_env_limit", 5)))

    def _load_env_bundle(
        self, task_name: str, env_cfg_type: str, num_envs: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg_root = self._repo_root / "env_cfg"
        eval_cfg, sim_cfg = self._load_config(env_cfg_type)
        robot_name = eval_cfg["config"]["robot"]
        if robot_name not in self._robot_info:
            raise KeyError(
                f"robot {robot_name!r} from {env_cfg_type}.yml not found in _robot_info.json"
            )
        robot_dims = self._robot_info[robot_name]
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

    def _embodiment(self, robot_name: str) -> dict[str, Any] | None:
        """The robot's ``robot_config.yml`` from the assets, or ``None`` when absent."""
        if robot_name not in self._embodiments:
            path = self._assets_root / "Robots" / robot_name / "robot_config.yml"
            self._embodiments[robot_name] = _load_yaml(path) if path.is_file() else None
        return self._embodiments[robot_name]

    def _targets(self, robots_cfg: Mapping[str, Any]) -> list[tuple[str, dict[str, Any] | None]]:
        """``(robot_name, embodiment config)`` of each controlled arm in RoboDojo's order.

        A coupled entry drives two arms from one config, so its arms stay unnamed.
        """
        targets: list[tuple[str, dict[str, Any] | None]] = []
        for cfg in robots_cfg.get("robots") or []:
            if cfg.get("type", "target") != "target":
                continue
            name = str(cfg["robot_name"])
            if cfg.get("coupled", False):
                targets += [(name, None), (name, None)]
            else:
                targets.append((name, self._embodiment(name)))
        return targets

    @staticmethod
    def _arms(targets: list[tuple[str, dict[str, Any] | None]], robot_dims: Mapping[str, Any]) -> list[Arm]:
        arm_dims = [int(d) for d in robot_dims["arm_dim"]]
        ee_dims = [int(d) for d in robot_dims["ee_dim"]]
        if len(arm_dims) != len(ee_dims) or len(targets) != len(arm_dims):
            raise SandboxError(
                ErrorCode.UNSUPPORTED_OPERATION,
                f"robot dims {robot_dims!r} do not match {len(targets)} target arms",
            )
        if len(arm_dims) not in (1, 2):
            raise SandboxError(
                ErrorCode.UNSUPPORTED_OPERATION,
                f"Robot Data Format v2.0 names one or two arms; this robot has {len(arm_dims)}",
            )
        arms = []
        for (arm, ee), (_, embodiment), dof, ee_dof in zip(
            arm_parts(len(arm_dims)), targets, arm_dims, ee_dims
        ):
            cfg = embodiment or {}
            arms.append(
                Arm(
                    arm=arm,
                    ee=ee,
                    dof=dof,
                    ee_dof=ee_dof,
                    joint_names=_names(cfg.get("arm_joints_name")),
                    ee_joint_names=_names(cfg.get("gripper_joints_name")),
                    # RoboDojo's robot classes default the base link to ``base_link``.
                    base_link=str(cfg.get("base_link", "base_link")) if cfg else "",
                    ee_link=str(cfg.get("ee_link") or ""),
                )
            )
        return arms

    @staticmethod
    def _timing(bundle: Mapping[str, Any]) -> dict[str, Any]:
        """Control rate and physics steps per action, as ``step_batch`` runs them."""
        dt = float(bundle["sim"].get("dt", 0.004))
        collect_freq = float(bundle["eval_cfg"].get("observation", {}).get("collect_freq", 0) or 0)
        controls = max(1, round(1.0 / (dt * collect_freq))) if collect_freq > 0 else 1
        decimation = controls * int(bundle["sim"].get("decimation", 1))
        return {"frequency_hz": 1.0 / (dt * decimation), "physics_dt_s": dt, "decimation": decimation}

    def _camera_spec(
        self, bundle: Mapping[str, Any], targets: list[tuple[str, dict[str, Any] | None]]
    ) -> dict[str, Any]:
        """Scene cameras from the camera config and wrist cameras from the robot assets."""
        cameras = bundle["camera"]
        static = {k: v for k, v in cameras.items() if k != "annotator" and isinstance(v, Mapping)}
        mounted: dict[str, Mapping[str, Any]] = {}
        prefixes = ["cam_left_", "cam_right_"] if len(targets) == 2 else ["cam_"]
        for (_, embodiment), prefix in zip(targets, prefixes):
            for camera in (embodiment or {}).get("camera") or []:
                name = str(camera.get("name", ""))
                if name.endswith("_wrist"):
                    mounted[name.replace("cam_", prefix, 1)] = camera
        names = [*static, *mounted, *(cameras.get("annotator") or {})]
        spec: dict[str, Any] = {}
        for name in dict.fromkeys(names):
            if name == "common":
                continue
            camera = (static.get(name) or {}).get("camera") or mounted.get(name) or {}
            entry: dict[str, Any] = {"sensor_type": "camera"}
            shape = self._camera_shapes.get(str(camera.get("type", "")).upper())
            if shape:
                entry["shape"] = list(shape)
            if name in mounted and mounted[name].get("link"):
                entry["mount_link"] = str(mounted[name]["link"])
            spec[name] = entry
        return spec

    def _urdf_file(self, robot: str) -> Path | None:
        """The URDF shared by every target arm, when the robot assets are installed."""
        targets = self._targets(_load_yaml(self._repo_root / "env_cfg" / "robot" / f"{robot}.yml"))
        if len({name for name, _ in targets}) != 1 or not targets[0][1]:
            return None
        name, embodiment = targets[0]
        if not embodiment.get("urdf_path"):
            return None
        path = self._assets_root / "Robots" / name / str(embodiment["urdf_path"])
        return path if path.is_file() else None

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
        from env.camera_manager.capture.render_sync import zero_delay_kit_args

        kit_args = "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
        kit_args = f"{kit_args} {zero_delay_kit_args()}"
        launcher = AppLauncher(
            headless=self._headless,
            enable_cameras=True,
            device=f"cuda:{self._device_id}",
            kit_args=kit_args,
        )
        self._owned_app = launcher.app
        return self._owned_app

    def _close_native(self) -> None:
        native = self._native_env
        self._native_env = None
        if native is not None and callable(getattr(native, "close", None)):
            try:
                native.close()
            except SandboxError:
                raise
            except Exception as exc:
                raise SandboxError(
                    ErrorCode.SIMULATOR_CRASHED,
                    f"RoboDojo native environment close failed: {exc}",
                    details={"operation": "close", "exception": type(exc).__name__},
                ) from exc

    def _native_call(self, operation: str, method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Convert unexpected native runtime failures into retryable simulator errors."""
        try:
            return method(*args, **kwargs)
        except SandboxError:
            raise
        except Exception as exc:
            raise SandboxError(
                ErrorCode.SIMULATOR_CRASHED,
                f"RoboDojo native {operation} failed: {exc}",
                details={"operation": operation, "exception": type(exc).__name__},
            ) from exc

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
            "supports_independent_step": True,
            "supports_auto_reset": False,
            "supports_partial_score": True,
            "supports_action_chunk": True,
            "supports_get_obs": True,
            "supports_cancel_chunk": True,
            "supports_depth": True,
            "supports_camera_meta": True,
            "supports_video_recording": False,
            "supports_seed_layout": True,
            "supported_reward_modes": ["progress_delta", "progress", "sparse"],
            "supported_image_encodings": ["raw", "jpeg"],
        }

    def _build_task_spec(
        self,
        task_name: str,
        env_cfg_type: str | None = None,
    ) -> dict[str, Any]:
        if task_name not in self._tasks:
            raise SandboxError(
                ErrorCode.TASK_NOT_FOUND, f"unknown RoboDojo task: {task_name!r}"
            )
        cfg_type = env_cfg_type or self._default_env_cfg_type
        bundle, robot_dims = self._load_env_bundle(task_name, cfg_type, num_envs=1)
        robot_obs = bundle["eval_cfg"].get("observation", {}).get("robot", {})
        targets = self._targets(bundle["robot"])
        arms = self._arms(targets, robot_dims)
        return {
            "data_format_version": DATA_FORMAT_VERSION,
            "bench_name": "RoboDojo",
            "env_cfg_type": cfg_type,
            "task_id": task_name,
            "task_name": task_name,
            "instruction": task_name.replace("_", " "),
            "max_steps": 700,
            "metadata": {
                **self._timing(bundle),
                # RoboDojo measures poses from the slot's scene origin.
                "robot_spec": robot_spec(
                    bundle["eval_cfg"]["config"]["robot"],
                    "dual_arm" if len(arms) == 2 else "single_arm",
                    arms,
                    base_link="env",
                ),
                # End-effector joint readings repeat the last command (ObsManager.prev_control).
                "state_spec": state_spec(
                    arms,
                    joints=bool(robot_obs.get("joint_states", False)),
                    poses=bool(robot_obs.get("world_ee_state", False)),
                    ee_source="commanded",
                ),
                "action_spec": action_spec(arms),
                "camera_spec": self._camera_spec(bundle, targets),
            },
            "extensions": {
                "env_cfg_type": cfg_type,
                "has_articulation": bool(bundle["task_env"].get("Articulation")),
            },
        }

    def _on_get_robot_description(self, spec: TaskSpec, env_cfg_type: str | None) -> dict[str, Any]:
        description = super()._on_get_robot_description(spec, env_cfg_type)
        robot = ((spec.get("metadata") or {}).get("robot_spec") or {}).get("name")
        urdf = self._urdf_file(str(robot)) if robot else None
        if urdf is not None:
            description["urdf"] = parse_urdf(urdf)
        return description

    def _on_get_doc(self, task_specs: list[TaskSpec], robot: RobotDescription | None) -> str:
        return render_doc(
            capabilities=self.capabilities(), task_specs=task_specs, robot=robot, notes=_DOC_NOTES
        )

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
        # Native ``eval_policy.sh`` reads scene.num_envs when the caller does not
        # override it.  Preserve that concurrency instead of silently collapsing
        # a RoboDojo batch to one slot.
        num_envs = int(params["num_envs"]) if params.get("num_envs") is not None else self._max_slots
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
        cfg_type = str(params.get("env_cfg_type") or self._default_env_cfg_type)
        if task_name.endswith("_random"):
            num_envs = min(num_envs, self.num_envs_limit(task_name, cfg_type))
        if num_envs < 1 or num_envs > self._max_slots:
            raise SandboxError(
                ErrorCode.CAPACITY_EXCEEDED,
                f"num_envs={num_envs} outside allowed range [1, {self._max_slots}]",
            )

        self._close_native()
        bundle, _ = self._load_env_bundle(task_name, cfg_type, num_envs=num_envs)

        self._task_name = task_name
        self._env_cfg_type = cfg_type
        self._num_envs = num_envs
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
        self._invalid_env_ids.clear()
        self._terminal_ids.clear()
        self._successes = [False] * num_envs
        self._prev_progress = [0.0] * num_envs
        with self._obs_lock:
            self._obs_snapshot = None

        if self._native_factory is not None:
            self._native_env = self._native_factory(task_name, bundle, {**params, "num_envs": num_envs})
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

        spec = self._build_task_spec(task_name, cfg_type)
        spec["max_steps"] = self._max_steps
        self._action_spec = spec["metadata"]["action_spec"]
        self._physics_dt = spec["metadata"]["physics_dt_s"]
        return {
            "num_envs": num_envs,
            "max_steps_per_env": [self._max_steps] * num_envs,
            "auto_reset": False,
            "task_specs": [dict(spec) for _ in range(num_envs)],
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
        if raw_seeds is None and params.get("layout_ids") is not None:
            raw_seeds = [0] * self._num_envs
        seeds = [int(s) for s in raw_seeds] if raw_seeds is not None else full_ids
        if len(seeds) != self._num_envs:
            raise SandboxError(
                ErrorCode.INVALID_FRAME,
                f"expected {self._num_envs} seeds, got {len(seeds)}",
            )

        raw_layouts = params.get("layout_ids")
        layout_ids: list[str | int | None] | None = list(raw_layouts) if raw_layouts is not None else None
        if layout_ids is not None and len(layout_ids) != self._num_envs:
            raise SandboxError(
                ErrorCode.INVALID_FRAME,
                f"expected {self._num_envs} layout_ids, got {len(layout_ids)}",
            )

        raw_obs_list = self._native_call(
            "reset_batch", self._native_env.reset_batch, seeds, layout_ids=layout_ids
        )
        self._invalid_env_ids = {i for i, layout_id in enumerate(layout_ids or ()) if layout_id is None}
        self._invalid_env_ids.update(getattr(self._native_env, "unstable_envs", ()))
        self._terminal_ids = set(self._invalid_env_ids)
        self._step_counts = [0] * self._num_envs
        self._dones = [idx in self._invalid_env_ids for idx in full_ids]
        self._successes = [False] * self._num_envs
        self._prev_progress = [0.0] * self._num_envs

        obs_list = [self._observation(raw) for raw in raw_obs_list]
        with self._obs_lock:
            self._obs_snapshot = (obs_list, list(self._step_counts), list(self._dones))

        return {
            "seeds": seeds,
            "dones": list(self._dones),
            "max_steps_per_env": [self._max_steps] * self._num_envs,
            "observations": obs_list,
        }

    def _observation(self, raw: Mapping[str, Any], action_ns: int | None = None) -> dict[str, Any]:
        return robodojo_obs_to_v2(
            raw,
            task_name=self._task_name,
            image_encoding=self._image_encoding,
            jpeg_quality=self._jpeg_quality,
            include_depth=self._sensors["depth"],
            include_calibration=self._sensors["calibration"],
            physics_dt_s=self._physics_dt,
            action_timestamp_ns=action_ns,
        )

    def _compute_step_reward(self, idx: int, goal_success: bool, progress: float) -> float:
        delta = progress - self._prev_progress[idx]
        self._prev_progress[idx] = progress
        if self._reward_mode == "sparse":
            return 1.0 if goal_success else 0.0
        if self._reward_mode == "progress":
            return progress
        return delta

    def _on_take_action(
        self,
        session_id: str,
        actions: Any,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        if self._native_env is None:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "native RoboDojo env is not initialized")

        ids = list(range(self._num_envs)) if env_ids is None else list(env_ids)
        if not isinstance(actions, (list, tuple)) or len(actions) != len(ids):
            raise SandboxError(
                ErrorCode.INVALID_ACTION,
                f"expected a list of {len(ids)} actions, got {type(actions).__name__}",
            )

        active_ids: list[int] = []
        active_actions: list[dict[str, dict[str, np.ndarray]]] = []
        retired_ids: list[int] = []
        for idx, raw_act in zip(ids, actions):
            # Match native ``end_flag`` handling.  A successful slot is retired
            # even when the public fixed-length grant keeps ``dones`` false.
            # Skipping validation here also prevents a later malformed policy
            # action for a finished slot from aborting the whole batch.
            if self._dones[idx] or self.is_cancel_requested(idx):
                continue
            if idx in self._terminal_ids:
                retired_ids.append(idx)
                continue
            active_actions.append(_check_robodojo_action(raw_act, self._action_spec))
            active_ids.append(idx)

        if active_ids:
            action_ns = time.time_ns()
            raw_obs_list, raw_rewards, raw_progress = self._native_call(
                "step_batch", self._native_env.step_batch, active_actions, active_ids
            )
            self._invalid_env_ids.update(getattr(self._native_env, "unstable_envs", ()))
            self._terminal_ids.update(self._invalid_env_ids)
            obs_list = [
                self._observation(raw, action_ns if i in active_ids else None)
                for i, raw in enumerate(raw_obs_list)
            ]
        else:
            # Every selected slot is done or cancelled: nothing moves.
            with self._obs_lock:
                obs_list = list(self._obs_snapshot[0]) if self._obs_snapshot is not None else []
            raw_rewards = [1.0 if s else 0.0 for s in self._successes]
            raw_progress = list(self._prev_progress)

        # Fixed-length exam grants still advance their public clock after native
        # ``end_flag`` retirement.  No simulator command is sent, but the slot
        # reaches its declared limit and becomes done at the same time as an
        # ordinary slot would.  This keeps public scheduling deterministic while
        # ensuring the retired state cannot be changed by later actions.
        for idx in retired_ids:
            self._step_counts[idx] += 1
            if self._step_counts[idx] >= self._max_steps:
                self._dones[idx] = True

        compact_r = len(raw_rewards) == len(active_ids) and len(raw_rewards) != self._num_envs
        compact_p = (
            raw_progress is not None
            and len(raw_progress) == len(active_ids)
            and len(raw_progress) != self._num_envs
        )
        for pos, idx in enumerate(active_ids):
            self._step_counts[idx] += 1
            # The step ran, but its support-arm outcome invalidated this trial.
            if idx in self._invalid_env_ids:
                self._dones[idx] = True
                self._terminal_ids.add(idx)
                self._successes[idx] = False
                self._prev_progress[idx] = 0.0
                continue
            reward_val = raw_rewards[pos] if compact_r else raw_rewards[idx]
            goal_ok = bool(reward_val > 1.0 - 1e-3)
            prog = (
                float(raw_progress[pos] if compact_p else raw_progress[idx])
                if raw_progress is not None
                else float(goal_ok)
            )
            if goal_ok:
                self._successes[idx] = True
                # Freeze native scoring at the first successful frame and stop
                # sending commands to this slot on subsequent calls.
                self._terminal_ids.add(idx)
            at_limit = self._step_counts[idx] >= self._max_steps
            # Success is latched. An eval slot keeps running until its step limit.
            self._dones[idx] = (self._successes[idx] and self._terminate_on_success) or at_limit
            self._compute_step_reward(idx, goal_ok, prog)

        with self._obs_lock:
            self._obs_snapshot = (obs_list, list(self._step_counts), list(self._dones))

        return {
            "step_counts": list(self._step_counts),
            "observations": obs_list,
            "dones": list(self._dones),
        }

    def _on_take_action_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        ids = list(range(self._num_envs)) if env_ids is None else list(env_ids)
        if (
            not isinstance(action_chunks, (list, tuple))
            or len(action_chunks) != len(ids)
            or not all(isinstance(c, (list, tuple)) for c in action_chunks)
        ):
            raise SandboxError(
                ErrorCode.INVALID_ACTION, f"expected {len(ids)} lists of actions, one per slot"
            )
        chunk_len = len(action_chunks[0])
        if chunk_len < 1 or any(len(c) != chunk_len for c in action_chunks):
            raise SandboxError(ErrorCode.INVALID_ACTION, "all per-env chunks must share chunk_len >= 1")
        # Validate the complete block before the first physics step.  This
        # mirrors RoboDojo's native action conversion and prevents a malformed
        # second frame from leaving a partially executed chunk behind.  Slots
        # already retired by ``end_flag`` are intentionally skipped.
        for idx, chunk in zip(ids, action_chunks, strict=True):
            if self._dones[idx] or idx in self._terminal_ids:
                continue
            for raw_act in chunk:
                _check_robodojo_action(raw_act, self._action_spec)
        before = list(self._step_counts)
        last_res: dict[str, Any] = {"step_counts": before, "dones": list(self._dones)}
        cancelled = False
        for actions in zip(*action_chunks):
            self._capture_cancel_boundary(self._num_envs)
            try:
                if any(
                    not self._dones[i] and self.is_cancel_requested(i)
                    for i in ids
                ):
                    cancelled = True
                if all(
                    self._dones[i] or i in self._terminal_ids or self.is_cancel_requested(i)
                    for i in ids
                ):
                    break
                last_res = self._on_take_action(session_id, list(actions), batch_id=batch_id, env_ids=ids)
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
        with self._obs_lock:
            if self._obs_snapshot is None:
                raise SandboxError(ErrorCode.STALE_EPISODE, "reset() must be called before get_obs()")
            snap_obs, snap_counts, snap_dones = self._obs_snapshot
            ids = list(range(len(snap_obs))) if env_ids is None else [int(i) for i in env_ids]
            obs = [snap_obs[i] for i in ids]
            counts = [snap_counts[i] for i in ids]
            dones = [snap_dones[i] for i in ids]
        return {
            "step_counts": counts,
            "dones": dones,
            "observations": obs,
        }

    def _on_score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        ids = list(range(self._num_envs)) if env_ids is None else list(env_ids)
        eval_ids = sorted(i for i in ids if i not in self._invalid_env_ids)
        if final_check and eval_ids and callable(getattr(self._native_env, "evaluate_final", None)):
            raw_rewards, raw_scores = self._native_call(
                "evaluate_final", self._native_env.evaluate_final, eval_ids
            )
            compact_r = len(raw_rewards) == len(eval_ids) and len(raw_rewards) != self._num_envs
            compact_s = (
                raw_scores is not None
                and len(raw_scores) == len(eval_ids)
                and len(raw_scores) != self._num_envs
            )
            for pos, i in enumerate(eval_ids):
                reward_val = raw_rewards[pos] if compact_r else raw_rewards[i]
                # A retired slot has a latched native end_flag.  Keep its score
                # unchanged even if a later final-check frame reports something
                # different, while still allowing native finalization to run.
                if i not in self._terminal_ids and reward_val > 1.0 - 1e-3:
                    self._successes[i] = True
                if raw_scores is not None and i not in self._terminal_ids:
                    self._prev_progress[i] = float(raw_scores[pos] if compact_s else raw_scores[i])
        scores = [1.0 if self._successes[i] else float(self._prev_progress[i]) for i in ids]
        return {
            "scores": scores,
            "goal_success": [self._successes[i] for i in ids],
            "dones": [self._dones[i] for i in ids],
            "step_counts": [self._step_counts[i] for i in ids],
            "reward_breakdown": [
                {
                    "total": score,
                    "progress": self._prev_progress[i],
                    "success": self._successes[i],
                    "goal_success": self._successes[i],
                }
                for i, score in zip(ids, scores)
            ],
        }

    def _on_finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        sc = self._on_score(session_id, batch_id=batch_id, final_check=True)
        valid = [i for i in range(self._num_envs) if i not in self._invalid_env_ids]
        n = len(valid)
        mean_score = sum(sc["scores"][i] for i in valid) / n if n else 0.0
        succ_rate = sum(sc["goal_success"][i] for i in valid) / n if n else 0.0
        return {
            **sc,
            "summary": {
                "num_envs": self._num_envs,
                "invalid_env_ids": sorted(self._invalid_env_ids),
                "valid_count": n,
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
