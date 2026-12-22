"""RoboDojo EvalEnv with Sandbox-owned policy calls, episodes and scoring."""

from __future__ import annotations

import builtins
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Mapping
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from adapters._arm_specs import Arm, action_spec, robot_spec, state_spec
from adapters._poses import pose_matrix
from robosandbox_api import (
    DATA_FORMAT_VERSION,
    PROTOCOL_VERSION,
    BaseEnv,
    ErrorCode,
    RequestRejected,
    SandboxError,
    check_action,
    encode_rgb_jpeg,
    parse_urdf,
    render_doc,
)

DEFAULT_ROBODOJO_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "RoboDojo"
_STATE_PATHS = {
    **{f"{part}_joint_state": (part, "joint_state")
       for part in ("arm", "ee", "left_arm", "left_ee", "right_arm", "right_ee")},
    "ee_pose": ("arm", "ee_pose"),
    "left_ee_pose": ("left_arm", "ee_pose"),
    "right_ee_pose": ("right_arm", "ee_pose"),
}


def _action(action: Mapping, spec: Mapping) -> dict[str, np.ndarray]:
    native = {}
    for part, fields in check_action(action, spec).items():
        for field, value in fields.items():
            if spec[part][field]["unit"] == "normalized" and not 0 <= value[0] <= 1:
                raise RequestRejected(ErrorCode.INVALID_ACTION, f"{part}/{field} must be in [0, 1], got {value[0]}")
            key = f"{part.split('_')[0]}_ee_pose" if field == "ee_pose" else f"{part}_joint_state"
            native[key] = value
    return native


class _Layouts:
    """Resolve Sandbox's per-slot layout groups before EvalEnv.reset mutates the scene."""

    def __init__(self, config):
        self.config = config

    def init_eval(self, **resume):
        # Sandbox supplies explicit batches instead of a resumable evaluation queue.
        self.groups = {}

    def _read(self, group, layout):
        from env.seed_manager.seed_manager import SeedManager

        if isinstance(layout, str) and layout.endswith(".json"):
            return group, json.loads(Path(layout).read_text())
        if group not in self.groups:
            manager = SeedManager({**self.config, "seed": group})
            manager.init_eval()
            self.groups[group] = manager
        index = int(layout)
        return index, self.groups[group].get_seed_scene_info(index)

    def prepare(self, seeds, layouts, interactive):
        count = self.config.num_envs
        if layouts is None:
            seeds, layouts = [0] * count, seeds
        if len(seeds) != count or len(layouts) != count:
            raise RequestRejected(ErrorCode.INVALID_FRAME, f"expected {count} slots, got {seeds=}, {layouts=}")
        active = [i for i, layout in enumerate(layouts) if layout is not None]
        if not active:
            raise RequestRejected(ErrorCode.INVALID_FRAME, "RoboDojo requires at least one active layout")
        first = active[0]
        if interactive and any(seeds[i] != seeds[first] for i in active):
            raise RequestRejected(ErrorCode.INVALID_FRAME, f"interactive task requires one seed group, got {seeds}")
        scenes = {}
        indices = [None] * count
        for i in active:
            group, layout = seeds[i], layouts[i]
            try:
                indices[i], scenes[i] = self._read(group, layout)
                if not scenes[i]:
                    raise ValueError("empty scene")
            except (OSError, ValueError) as exc:
                raise RequestRejected(ErrorCode.RESET_FAILED, f"slot {i}, {group=}, {layout=}: {exc}") from exc
        # Native reset requests scenes in slot order, including padded slots.
        # The same seed index can refer to different groups in one batch.
        self.pending = (scenes.get(i, scenes[first]) for i in range(count))
        return seeds[first], indices

    def get_seed_scene_info(self, seed):
        return next(self.pending)


def _external_policy(**kwargs):
    """The caller owns the policy lifecycle. EvalEnv only sends a reset notification."""
    def call(func_name):
        if func_name != "reset":
            raise RuntimeError(f"unexpected RoboDojo policy call {func_name!r}")

    return SimpleNamespace(call=call)


def _create_eval_env(root: Path, config, app):
    # EvalEnv is local to the factory and imports its websocket client eagerly.
    # Keep dependency injection private to this module, including its websocket patch.
    def import_dependency(name, *args):
        if name == "client_server.ws.model_client":
            return SimpleNamespace(WsModelClient=_external_policy)
        return builtins.__import__(name, *args)

    spec = spec_from_file_location("_sandbox_eval_env", root / "src/eval_client/eval_env.py")
    module = module_from_spec(spec)
    module.__builtins__ = dict(vars(builtins), __import__=import_dependency)
    spec.loader.exec_module(module)
    module._patch_websockets_proxy_compat = lambda: None
    module.SeedManager = _Layouts
    env = module.create_eval_env(config, app)
    # is_episode_end requests a final frame solely for the video writer.
    capture = env.get_obs_batch

    def get_obs_batch(env_idx_list=None, last_frame=False):
        if not last_frame:
            return capture(env_idx_list=env_idx_list)

    env.get_obs_batch = get_obs_batch
    env._stream_vision = lambda env_idx, frame: None
    env.persist_resume_manifest = lambda: None
    return env


def _task_count(params: Mapping) -> tuple[str, int]:
    tasks = params.get("tasks", params.get("task_name"))
    if isinstance(tasks, str):
        return tasks, params.get("num_envs", 1)
    if len(set(tasks)) != 1:
        raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, f"RoboDojo requires one task, got {tasks!r}")
    name = next(iter(tasks))
    return name, tasks[name] if isinstance(tasks, Mapping) else len(tasks)


def _step_limit(value: int | list[int] | dict[str, int], task: str, count: int) -> int:
    if isinstance(value, dict):
        value = value[task]
    if isinstance(value, list):
        if len(value) != count or len(set(value)) != 1:
            raise RequestRejected(ErrorCode.UNSUPPORTED_OPERATION, f"RoboDojo requires one shared step limit, got {value}")
        value = value[0]
    if value <= 0:
        raise RequestRejected(ErrorCode.INVALID_FRAME, f"max_steps must be positive, got {value}")
    return value


class RoboDojoEnv(BaseEnv):
    def __init__(self, *, repo_root: str | Path | None = None, assets_root: str | Path | None = None,
                 default_env_cfg_type: str | None = None, headless: bool = True, device_id: int = 0, app: Any = None) -> None:
        super().__init__()
        self.root = Path(repo_root or DEFAULT_ROBODOJO_ROOT).resolve()
        self.assets = Path(assets_root or os.environ.get("ROBODOJO_ASSETS_ROOT", self.root / "Assets")).resolve()
        self.cfg = self.root / "env_cfg"
        self.default_config = default_env_cfg_type or "arx_x5"
        self.device_id = device_id
        self.headless = headless
        self.app = app
        self.owns_app = app is None
        self.env = None
        self.tasks = sorted(p.stem for p in (self.root / "task/RoboDojo/tasks").iterdir()
                            if p.suffix == ".py" and not p.name.startswith("_"))
        self.max_slots = OmegaConf.load(self.cfg / "sim/sim_config.yml").scene.num_envs

    def capabilities(self) -> dict[str, Any]:
        return {
            "api_version": PROTOCOL_VERSION, "backend": "robodojo", "task_ids": list(self.tasks),
            "default_env_cfg_type": self.default_config, "max_slots": self.max_slots,
            "supports_heterogeneous_tasks": False,
            "supports_independent_reset": False, "supports_independent_step": True,
            "supports_auto_reset": False, "supports_partial_score": True,
            "supports_action_chunk": True, "supports_cancel_chunk": True, "supports_get_obs": True,
            "supports_depth": True, "supports_camera_meta": True, "supports_video_recording": False,
            "supports_seed_layout": True, "supported_reward_modes": [], "supported_image_encodings": ["raw", "jpeg"],
        }

    def _bundle(self, task, name, count, sensors):
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        from utils.pipeline_utils import (
            process_config,
            process_randomization,
            resolve_random_task_num_envs,
        )

        path = self.cfg / f"{name}.yml"
        if Path(name).name != name or not path.is_file():
            raise SandboxError(ErrorCode.INVALID_FRAME, f"unknown RoboDojo env_cfg_type {name!r}")
        cfg = OmegaConf.load(path)
        bundle = OmegaConf.create({key: OmegaConf.load(self.cfg / key / f"{value}.yml")
                                   for key, value in cfg.config.items()})
        count = resolve_random_task_num_envs(task, count, bundle.sim)
        if not 1 <= count <= self.max_slots:
            raise SandboxError(ErrorCode.CAPACITY_EXCEEDED, f"requested {count} slots, expected 1..{self.max_slots}")
        cfg.update(task_name=task, config_name=name, num_envs=count, policy_name="sandbox",
                   device_id=self.device_id, eval_batch=True)
        cfg.observation.vision.update(depth=sensors["depth"], approximate_depth=False,
                                      intrinsic_matrix=sensors["calibration"], extrinsic_matrix=False)
        bundle.task_env = OmegaConf.load(self.root / "task/RoboDojo/config" / f"{task}.yml")
        bundle.eval_cfg = cfg
        bundle.deploy_cfg = {"port": 0}
        bundle.sim.scene.num_envs = count
        bundle.sim.seed = [0] * count
        bundle, _ = process_config(process_randomization(bundle), task)
        bundle.camera.default_frequency = cfg.observation.collect_freq
        if sensors["depth"]:
            for camera in bundle.camera.annotator.values():
                camera.distance_to_image_plane_capture = {"type": "distance_to_image_plane", "device": "cpu"}
        return bundle

    @staticmethod
    def _cameras(config):
        from env.camera_manager.camera_manager import REAL_MAP

        result = {}
        for name, item in config.items():
            if not isinstance(item, Mapping) or "camera" not in item:
                continue
            camera = item.camera
            width, height = REAL_MAP[camera.type]["resolution"]
            entry = {"sensor_type": "camera", "shape": [height, width, 3]}
            if camera.get("mount_link"):
                entry["mount_link"] = camera.mount_link.split("/", 1)[-1]
            result[name] = entry
        return result

    def _task_spec(self, bundle):
        cfg = bundle.eval_cfg
        targets = [r for r in self.env.robot_manager.robot_list if r.type == "target"]
        dims = self.env.robot_action_dim_info
        arms = [
            Arm(r.arm_name, r.gripper_name, dof, ee_dof, tuple(r.arm_joints_name),
                tuple(r.gripper_joints_name), r.base_link, r.ee_link_name)
            for r, dof, ee_dof in zip(targets, dims["arm_dim"], dims["ee_dim"], strict=True)
        ]
        urdfs = {Path(r.urdf_path) for r in targets}
        self._urdf = urdfs.pop() if len(urdfs) == 1 else None
        obs = cfg.observation.robot
        dt = self.env.dt
        decimation = max(1, int(self.env.obs_manager.collect_interval)) * bundle.sim.decimation
        head = bundle.camera.cam_head.camera
        mounts = "\n".join(f"- `{r.arm_name}` base at {r.default_root_pos} m." for r in targets)
        self._control_notes = (
            "## RoboDojo control\n\nIn `env`, +x points to the robot's right, +y forward and +z up. "
            "Nominal mounts in `env` coordinates follow.\n\n"
            f"{mounts}\n- `cam_head` at {head.pos} m with XYZ Euler angles {head.ori} degrees "
            "in the USD mount convention. Use calibrated `extrinsics` for the OpenCV optical frame.\n\n"
            "Use the same control mode for both arms. RoboDojo uses inverse kinematics for pose targets. "
            "If a solve fails, that arm gets no new joint target. Other commands still run and the step counts. "
            "Gripper targets outside [0, 1] raise `INVALID_ACTION` before the step runs."
        )
        return {
            "data_format_version": DATA_FORMAT_VERSION, "bench_name": "RoboDojo",
            "env_cfg_type": cfg.config_name, "task_id": cfg.task_name, "task_name": cfg.task_name,
            "max_steps": self._limit,
            "metadata": {
                "frequency_hz": 1 / (dt * decimation), "physics_dt_s": dt, "decimation": decimation,
                "robot_spec": robot_spec(cfg.config.robot, "dual_arm" if len(arms) == 2 else "single_arm",
                                         arms, base_link="env"),
                "state_spec": state_spec(arms, joints=obs.joint_states, poses=obs.world_ee_state, ee_source="commanded"),
                "action_spec": action_spec(arms), "camera_spec": self._cameras(bundle.camera),
            },
            "extensions": {"env_cfg_type": cfg.config_name, "has_articulation": bool(bundle.task_env.get("Articulation"))},
        }

    def _on_get_robot_description(self, spec, env_cfg_type):
        description = super()._on_get_robot_description(spec, env_cfg_type)
        if self._urdf and self._urdf.is_file():
            description["urdf"] = parse_urdf(self._urdf)
        return description

    def _launch(self):
        # The pinned RoboDojo reads <repo>/Assets directly, including task trajectories.
        if not self.assets.is_dir() or self.assets != (self.root / "Assets").resolve():
            raise FileNotFoundError(f"RoboDojo requires {self.root / 'Assets'} to point to {self.assets}")
        if self.app is None:
            from env.camera_manager.capture.render_sync import zero_delay_kit_args
            from isaaclab.app import AppLauncher
            # Keep the owner's shutdown order when IsaacLab replaces SIGTERM.
            previous = signal.getsignal(signal.SIGTERM) if threading.current_thread() is threading.main_thread() else None
            try:
                self.app = AppLauncher(headless=self.headless, enable_cameras=True, device=f"cuda:{self.device_id}",
                                       kit_args=zero_delay_kit_args()).app
            finally:
                if previous is not None:
                    signal.signal(signal.SIGTERM, previous)
        return self.app

    def _on_create_session(self, params):
        task, count = _task_count(params)
        if task not in self.tasks:
            raise SandboxError(ErrorCode.TASK_NOT_FOUND, f"unknown RoboDojo task {task!r}")
        if params["auto_reset"]:
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "RoboDojo does not support auto_reset")
        name = params.get("env_cfg_type", self.default_config)
        bundle = self._bundle(task, name, count, params["sensors"])
        self._close_env()
        self.env = _create_eval_env(self.root, bundle, self._launch())
        count = self.env.num_envs
        try:
            self._limit = _step_limit(params.get("max_steps", self.env.step_lim), task, count)
            spec = self._task_spec(bundle)
        except Exception:
            self._close_env()
            raise
        self._early_stop = params["terminate_on_success"]
        self._quality = params["jpeg_quality"] if params["image_encoding"] == "jpeg" else None
        return {"num_envs": count, "max_steps_per_env": [self._limit] * count, "task_specs": [spec] * count}

    def _on_reset(self, session_id, params):
        from utils.cluttered_generator import UnStableError

        ids = list(range(self.env.num_envs))
        if params["record_video"]:
            raise RequestRejected(ErrorCode.UNSUPPORTED_OPERATION, "RoboDojo Sandbox recording is disabled")
        if params.get("env_ids", ids) != ids:
            raise RequestRejected(ErrorCode.UNSUPPORTED_OPERATION, "RoboDojo requires a full reset")
        layouts = params.get("layout_ids")
        seeds = params.get("seeds", ids if layouts is None else [0] * self.env.num_envs)
        interactive = getattr(self.env, "interact", False)
        limit = _step_limit(params.get("max_steps", self._limit), self.env.task_name, self.env.num_envs)
        self.env.eval_seed, indices = self.env.seed_manager.prepare(seeds, layouts, interactive)
        self.env.step_lim = limit
        try:
            self.env.reset(seed=indices)
        except UnStableError as exc:
            raise SandboxError(ErrorCode.RESET_FAILED, f"all layouts unstable for {self.env.task_name}: {indices}",
                               details={"unstable_envs": ids}) from exc
        self._start_step = self.env.sim.unwrapped._sim_step_counter
        self._instructions = [
            "\n\n".join(filter(None, pair))
            for pair in zip(self.env.obs_manager.instruction, self.env.obs_manager.detailed_instruction, strict=True)
        ]
        self._action_ns = [None] * self.env.num_envs
        self._won = [False] * self.env.num_envs
        self._terminal_scores = {}
        self.env.unstable_envs.update(i for i in ids if indices[i] is None)
        # These are the setup calls at the start of run_eval(), before policy execution.
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        if interactive:
            for i in self.env.get_running_env_idx_list():
                self.env.query_support_arm_traj(env_idx=i)
        return {
            "seeds": seeds, "max_steps_per_env": [self.env.step_lim] * self.env.num_envs,
            "dones": self.env.end_flag,
        }

    def _doc_notes(self):
        if self._session.current is None:
            return self._control_notes
        limits = self._session.current.snapshot["max_steps_per_env"]
        sections = [f"Episode step limits in slot order (`max_steps_per_env`) = {limits}."]
        if len(set(self._instructions)) == 1:
            sections.append(f"## Instruction\n\n{self._instructions[0]}")
        else:
            sections.extend(f"## Instruction (slot {i})\n\n{text}" for i, text in enumerate(self._instructions))
        return "\n\n".join([*sections, self._control_notes])

    def _on_get_doc(self, task_specs, robot):
        return render_doc(capabilities=self.capabilities(), task_specs=task_specs, robot=robot,
                          notes=self._doc_notes() if task_specs else "")

    def _session_snapshot(self, generation):
        with self._write_lock:
            episode = self._session.require(generation)
            return episode.snapshot | self._on_get_obs(episode.session_id) | {"doc_notes": self._doc_notes()}

    def _on_get_obs(self, session_id, *, batch_id=None, env_ids=None):
        generation = self._session.require().generation
        with self._write_lock:
            self._session.require(generation)
            ids = list(range(self.env.num_envs)) if env_ids is None else env_ids
            step = self.env.sim.unwrapped._sim_step_counter - self._start_step
            frames = self.env.get_obs_batch(env_idx_list=ids)
            return {
                "observations": [self._observation(raw, step) for raw in frames],
                "step_counts": [self.env.take_action_cnt[i] for i in ids],
                "dones": [self.env.end_flag[i] for i in ids],
            }

    def _observation(self, raw, sim_step):
        """Project one native frame onto the v2 fields. ObsManager selects the sensors."""
        now = time.time_ns()
        timing = {"timestamp_ns": now, "sim_step": sim_step, "sim_time_s": sim_step * self.env.dt}
        if (action_ns := self._action_ns[raw["env_idx"]]) is not None:
            timing["action_timestamp_ns"] = action_ns
        state = {}
        for key, (part, field) in _STATE_PATHS.items():
            if key in raw["state"]:
                state.setdefault(part, {})[field] = np.asarray(raw["state"][key], dtype=float)
        vision = {}
        for name, camera in raw["vision"].items():
            color = camera["color"]
            if self._quality is not None:
                color = encode_rgb_jpeg(color, quality=self._quality)
            frame = {"timestamp_ns": now, "color": color}
            if "depth" in camera:
                frame["depth"] = camera["depth"]
            if "intrinsic_matrix" in camera:
                frame["intrinsics"] = camera["intrinsic_matrix"]
                frame["extrinsics"] = self._camera_pose(raw["env_idx"], name)
            vision[name] = frame
        return {"data_format_version": DATA_FORMAT_VERSION, "instruction": self._instructions[raw["env_idx"]],
                "time": timing, "vision": vision, "state": state}

    def _camera_pose(self, slot, name):
        from env.scene_manager.contact_monitor import to_numpy

        # ObsManager asks for the parent transform in world space. Sandbox declares
        # the actual optical frame relative to the individual scene origin.
        cam_id = self.env.camera_manager.camera_names[slot].index(name)
        camera = self.env.camera_manager.cameras[slot][cam_id]
        position, quat = camera.get_world_pose(camera_axes="ros")
        origin = self.env.scene_manager.env_origins[slot]
        return pose_matrix(np.r_[to_numpy(position) - to_numpy(origin), to_numpy(quat)])

    def _prepare_action(self, action, spec):
        native = _action(action, spec)
        try:
            return self.env.validate_action_dict(native)
        except (ValueError, TypeError) as exc:
            raise RequestRejected(ErrorCode.INVALID_ACTION, f"RoboDojo rejected action: {exc}") from exc

    def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
        if not isinstance(actions, (list, tuple)):
            raise RequestRejected(ErrorCode.INVALID_ACTION, f"expected a list of actions, got {type(actions).__name__}")
        ids = range(self.env.num_envs) if env_ids is None else env_ids
        spec = self.action_spec
        active = {i: self._prepare_action(a, spec) for i, a in zip(ids, actions) if not self.env.end_flag[i]}
        return self._step(list(active.values()), list(active))

    def _on_take_action_chunk(self, session_id, action_chunks, *, batch_id=None, env_ids=None):
        ids = list(range(self.env.num_envs)) if env_ids is None else env_ids
        spec = self.action_spec
        prepared = [
            [self._prepare_action(a, spec) for a in commands]
            if not self.env.end_flag[i] else commands
            for i, commands in zip(ids, action_chunks)
        ]
        before = list(self.env.take_action_cnt)
        cancelled = False
        for row in zip(*prepared):
            running = {i: a for i, a in zip(ids, row) if not self.env.end_flag[i]}
            active = [i for i in running if not self.is_cancel_requested(i)]
            cancelled |= len(active) != len(running)
            if not active:
                break
            self._step([running[i] for i in active], active)
        return {
            "step_counts": self.env.take_action_cnt, "dones": self.env.end_flag, "cancelled": cancelled,
            "executed_steps": [n - start for n, start in zip(self.env.take_action_cnt, before)],
        }

    def _step(self, actions, active):
        if not active:
            return {"step_counts": self.env.take_action_cnt, "dones": self.env.end_flag}
        now = time.time_ns()
        # Dojo checks termination for every running slot, even outside env_idx_list.
        skipped = set(self.env.get_running_env_idx_list()).difference(active)
        for i in skipped:
            self.env.end_flag[i] = True
        try:
            self.env.take_action_batch(actions, env_idx_list=active)
        finally:
            for i in skipped:
                self.env.end_flag[i] = False

        for i in active:
            self._action_ns[i] = now
            if i in self._terminal_scores:
                # Fixed-length exams continue accepting controls after the verdict.
                self.env.unstable_envs.discard(i)
                self.env.end_flag[i] = self.env.take_action_cnt[i] >= self.env.step_lim
            elif i in self.env.unstable_envs:
                self._won[i] = False
            elif self.env.end_flag[i]:
                self._won[i] |= bool(self.env.success[i])
                if not self._early_stop and self.env.take_action_cnt[i] < self.env.step_lim:
                    self._terminal_scores[i] = 1.0 if self._won[i] else float(
                        self.env.reward_manager.get_score(reward_lst=self._won)[i]
                    ) / 100
                    self.env.end_flag[i] = False
        return {"step_counts": self.env.take_action_cnt, "dones": self.env.end_flag}

    def _on_score(self, session_id, *, batch_id=None, final_check=False, env_ids=None):
        ids = range(self.env.num_envs) if env_ids is None else env_ids
        if final_check and (running := [i for i in ids if not self.env.end_flag[i] and i not in self._terminal_scores]):
            rewards = self.env.reward_manager.get_reward(final_check=True, env_idx_list=running)
            for i in running:
                self._won[i] |= bool(rewards[i] > 1 - 1e-3)
        progress = self.env.reward_manager.get_score(reward_lst=self._won)
        scores = [
            0.0 if i in self.env.unstable_envs else 1.0 if self._won[i]
            else self._terminal_scores.get(i, float(progress[i]) / 100) for i in ids
        ]
        return {
            "scores": scores,
            "goal_success": [self._won[i] for i in ids],
            "dones": [self.env.end_flag[i] for i in ids],
            "step_counts": [self.env.take_action_cnt[i] for i in ids],
            "reward_breakdown": [
                {"total": score, "progress": score, "success": self._won[i], "goal_success": self._won[i]}
                for i, score in zip(ids, scores)
            ],
        }

    def _on_finish(self, session_id, *, batch_id=None):
        result = self._on_score(session_id, final_check=True)
        count = self.env.num_envs - len(self.env.unstable_envs)
        stats = {"mean_score": sum(result["scores"]) / count if count else 0.0,
                 "success_rate": sum(result["goal_success"]) / count if count else 0.0}
        result["summary"] = {
            "num_envs": self.env.num_envs, **stats,
            "invalid_env_ids": sorted(self.env.unstable_envs), "valid_count": count,
            "by_task": {self.env.task_name: {"count": count, **stats}},
        }
        return result

    def _close_env(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def _on_close_session(self, session_id):
        self._close_env()
        return super()._on_close_session(session_id)

    def _on_close(self):
        if self.owns_app and self.app is not None:
            self.app.close()
