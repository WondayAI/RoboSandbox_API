"""Bind an initialized RoboSandbox_API environment or exam link to the four tools."""

from __future__ import annotations

import io
import time
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image

from robosandbox_api import ErrorCode, SandboxEnv, SandboxError, clone_data
from robosandbox_api.access import SessionLink

from .actions import make_action
from .harness import TurnContext
from .tools import RobotHarnessTools, ToolOutput


def build_context(
    env: SandboxEnv | SessionLink,
    *,
    reset_result: Mapping[str, Any] | None = None,
    slot_idx: int = 0,
    episode_id: str | None = None,
    record_train_rewards: bool = False,
) -> TurnContext:
    """Bind one task without creating, resetting, scoring or closing the environment."""
    tools = RoboSandboxAdapter(
        env,
        slot_idx=slot_idx,
        reset_result=reset_result,
        record_train_rewards=record_train_rewards,
    )
    return TurnContext(
        task_name=tools.task_name,
        instruction=tools.instruction,
        tools=tools,
        episode_id=episode_id or uuid4().hex,
    )


class RoboSandboxAdapter(RobotHarnessTools):
    """Translate describe_robot, observe and act. Inherited finish stops only the agent."""

    def __init__(
        self,
        env: SandboxEnv | SessionLink,
        *,
        slot_idx: int = 0,
        reset_result: Mapping[str, Any] | None = None,
        default_cameras: Sequence[str] | None = ("cam_head", "cam_third_view"),
        image_max_side: int | None = 384,
        record_train_rewards: bool = False,
    ) -> None:
        super().__init__()
        self._env = env
        self.slot_idx = slot_idx
        self._default_cameras = default_cameras
        self._image_max_side = image_max_side
        self._record_train_rewards = record_train_rewards and not isinstance(env, SessionLink)
        self.action_type = env.action_type
        self._specs = env.task_specs

        # A link supplies its own filtered input. Never import the examiner's reset data.
        if isinstance(env, SessionLink):
            observations = env.get_obs()
            task_names, instructions = env.task_names, env.instructions
            counts = env.step_counts
            self.env_done = slot_idx not in env.active_env_ids
        else:
            snapshot = reset_result if reset_result is not None else env.observe()
            if snapshot.get("is_partial"):
                raise ValueError("The harness requires a full reset result")
            observations = snapshot["observations"]
            task_names = snapshot.get("task_names", ())
            instructions = snapshot.get("instructions", ())
            counts = snapshot.get("step_counts", ())
            if 0 <= slot_idx < len(snapshot.get("dones", ())):
                self.env_done = bool(snapshot["dones"][slot_idx])
        if not 0 <= slot_idx < len(observations) or (
            self._specs and len(self._specs) != len(observations)
        ):
            raise ValueError("Expected a full episode snapshot and a valid slot_idx")
        self._observations = list(observations)
        self._spec = self._specs[slot_idx] if self._specs else {}
        obs = observations[slot_idx]
        self.step_count = int(counts[slot_idx] if counts else obs.get("step", 0))
        self.task_name = str(
            (task_names[slot_idx] if task_names else None)
            or obs.get("task_name")
            or self._spec.get("task_name")
            or self._spec.get("task_id")
            or ""
        )
        self.instruction = str(
            (instructions[slot_idx] if instructions else None)
            or obs.get("instruction")
            or self._spec.get("instruction")
            or f"Complete {self.task_name}"
        )

    def _read_observation(self) -> dict[str, Any]:
        try:
            result = self._env.observe(env_ids=[self.slot_idx])
        except SandboxError as exc:
            if exc.code != ErrorCode.UNSUPPORTED_OPERATION:
                raise
            if isinstance(self._env, SessionLink):
                self._observations[self.slot_idx] = self._env.get_obs([self.slot_idx])[0]
        else:
            self._observations[self.slot_idx] = result["observations"][0]
            if result.get("step_counts"):
                self.step_count = result["step_counts"][0]
            if result.get("dones"):
                self.env_done = result["dones"][0]
        return self._observations[self.slot_idx]

    def _schema(self, slot: int) -> dict[str, Any]:
        spec = self._specs[slot] if self._specs else {}
        schema = spec.get("action_schema") or spec.get("action_schemas", {}).get(self.action_type)
        if schema and schema.get("keys"):
            return schema
        if spec.get("action_keys"):
            return {"keys": spec["action_keys"]}
        return self._env.action_schema or {}

    def _step(self, target: dict[str, np.ndarray], steps: int) -> dict[str, Any]:
        # BaseEnv advances all slots together. Hold the others at their measured positions.
        actions = [
            target if idx == self.slot_idx else make_action(obs, self._schema(idx))
            for idx, obs in enumerate(self._observations)
        ]
        if steps == 1:
            return self._env.step(actions)
        try:
            return self._env.step_chunk([[action] * steps for action in actions])
        except SandboxError as exc:
            if exc.code != ErrorCode.UNSUPPORTED_OPERATION:
                raise
        for count in range(1, steps + 1):
            result = self._env.step(actions)
            if result["dones"][self.slot_idx]:
                break
        return {**result, "executed_steps": [count] * len(actions)}

    def describe_robot(self) -> ToolOutput:
        t0 = time.perf_counter()
        obs = self._observations[self.slot_idx]
        spec = self._spec
        action_schema = self._schema(self.slot_idx)
        action_keys = action_schema.get("keys", {})

        vision = obs.get("vision") or {}
        cameras = list(spec.get("cameras") or list(vision.keys()))
        state = obs.get("state") or {}
        data: dict[str, Any] = {
            "robot": spec.get("robot") or spec.get("embodiment") or "robot",
            "task_name": self.task_name or obs.get("task_name", ""),
            "instruction": self.instruction,
            "action_type": self.action_type,
            "action_keys": {str(k): int(v) for k, v in action_keys.items()},
            "cameras": cameras,
            "max_steps": spec.get("max_steps"),
            "control_hz": spec.get("control_hz"),
            "current_step": self.step_count,
            "current_state": _round_state(state),
        }
        if action_schema:
            data["action_schema"] = clone_data(action_schema)
        action_fields = action_schema.get("fields", {})
        args = [
            _field_signature(name, {**action_fields.get(name, {}), "shape": [dim]})
            for name, dim in action_keys.items()
        ]
        data["action_signature"] = "act(action={" + ", ".join(args) + "})"
        observation_schema = spec.get("observation_schema") or {}
        if observation_schema:
            data["observation_schema"] = clone_data(observation_schema)
        data["observation_signature"] = _observation_signature(obs, observation_schema)
        return ToolOutput(
            tool_name="describe_robot",
            ok=True,
            data=data,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def observe(self, *, cameras: Sequence[str] | None = None) -> ToolOutput:
        t0 = time.perf_counter()
        obs = self._read_observation()
        vision = obs.get("vision") or {}
        selected = _select_cameras(list(vision.keys()), cameras, self._default_cameras)

        images: list[bytes] = []
        cam_entries: list[dict[str, Any]] = []
        for cam in selected:
            payload = vision.get(cam)
            color = payload.get("color") if isinstance(payload, Mapping) else payload
            if color is None:
                continue
            if isinstance(color, (bytes, bytearray, memoryview)):
                with Image.open(io.BytesIO(bytes(color))) as pil_img:
                    color_arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
            else:
                color_arr = np.asarray(color, dtype=np.uint8)
            images.append(_rgb_to_lossless_bmp(color_arr, max_side=self._image_max_side))
            cam_entries.append(
                {
                    "camera": cam,
                    "image_index": len(images) - 1,
                    "shape": list(color_arr.shape),
                }
            )

        data = {
            "task_name": obs.get("task_name", self.task_name or ""),
            "instruction": self.instruction,
            "step_count": self.step_count,
            "done": self.env_done,
            "cameras": cam_entries,
            "state": _round_state(obs.get("state") or {}),
        }
        return ToolOutput(
            tool_name="observe",
            ok=True,
            data=data,
            images=images,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def act(
        self,
        *,
        action: Mapping[str, Sequence[float]] | None = None,
        delta: Mapping[str, Sequence[float]] | None = None,
        steps: int = 1,
    ) -> ToolOutput:
        t0 = time.perf_counter()
        if self.env_done:
            return ToolOutput(
                tool_name="act",
                ok=False,
                data={"error": "Episode has already reached done=True; call finish()."},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            n_steps = max(1, min(8, int(steps)))
            target = make_action(
                self._observations[self.slot_idx],
                self._schema(self.slot_idx),
                action=action,
                delta=delta,
            )
            res = self._step(target, n_steps)
        except (TypeError, ValueError) as err:
            return ToolOutput(
                tool_name="act",
                ok=False,
                data={"error": str(err)},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except SandboxError as err:
            if err.fault_owner in ("infra", "sim"):
                raise
            return ToolOutput(
                tool_name="act",
                ok=False,
                data={"error": f"Env step failed ({err.code.value}): {err.message}"},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        obs_list = res.get("observations") or []
        if len(obs_list) > self.slot_idx:
            self._observations = list(obs_list)
        counts = res.get("step_counts") or []
        if len(counts) > self.slot_idx:
            self.step_count = int(counts[self.slot_idx])
        dones = res.get("dones") or []
        if len(dones) > self.slot_idx:
            self.env_done = bool(dones[self.slot_idx])

        # Optionally record step rewards for outer RL telemetry (NEVER returned to the LLM!).
        if self._record_train_rewards:
            chunk_rews = res.get("chunk_rewards")
            step_rews = res.get("rewards")
            if isinstance(chunk_rews, list) and len(chunk_rews) > self.slot_idx:
                self.step_rewards.append(float(chunk_rews[self.slot_idx]))
            elif isinstance(step_rews, list) and len(step_rews) > self.slot_idx:
                self.step_rewards.append(float(step_rews[self.slot_idx]))

        is_noop_hold = action is None and delta is None
        executed = res.get("executed_steps")
        exec_n = (
            int(executed[self.slot_idx])
            if isinstance(executed, list) and len(executed) > self.slot_idx
            else n_steps
        )
        out_data: dict[str, Any] = {
            "executed_steps": exec_n,
            "step_count": self.step_count,
            "done": self.env_done,
            "state": _round_state(self._observations[self.slot_idx].get("state") or {}),
        }
        if is_noop_hold:
            out_data["noop_hold"] = True
            out_data["note"] = "No action or delta was provided; robot held its current pose."
        return ToolOutput(
            tool_name="act",
            ok=True,
            data=out_data,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


def _rgb_to_lossless_bmp(rgb: np.ndarray, *, max_side: int | None = None) -> bytes:
    """Convert an HWC uint8 RGB ndarray to lossless BMP bytes (optional downscale)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if max_side is not None and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    return buf.getvalue()


def _round_state(state: Mapping[str, Any], *, digits: int = 4) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in state.items():
        if isinstance(v, np.ndarray):
            out[str(k)] = [round(float(x), digits) for x in v.reshape(-1).tolist()]
        elif isinstance(v, (list, tuple)):
            out[str(k)] = [round(float(x), digits) if isinstance(x, (int, float)) else x for x in v]
        elif isinstance(v, (int, float)):
            out[str(k)] = round(float(v), digits)
        else:
            out[str(k)] = v
    return out


def _field_signature(name: str, spec: Mapping[str, Any], sample: Any = None) -> str:
    """Only infer array layout. Units and reference frames come from the provider."""
    dtype = spec.get("dtype")
    shape = spec.get("shape")
    if isinstance(sample, np.ndarray):
        dtype = dtype or str(sample.dtype)
        if shape is None:
            shape = sample.shape
    if shape is None and isinstance(sample, (tuple, list)):
        shape = [len(sample)]
    dims = "[" + ", ".join(map(str, shape)) + "]" if shape is not None else ""
    notes = [str(spec[k]) for k in ("unit", "frame", "representation") if spec.get(k)]
    if spec.get("bounds") is not None:
        notes.append(str(spec["bounds"]))
    suffix = f" ({', '.join(notes)})" if notes else ""
    return f"{name}: {dtype or 'array'}{dims}{suffix}"


def _observation_signature(obs: Mapping[str, Any], schema: Mapping[str, Any]) -> str:
    state = schema.get("state", {})
    fields = [
        _field_signature(f"state.{name}", state.get(name, {}), value)
        for name, value in (obs.get("state") or {}).items()
        if value is not None
    ]
    for camera, values in (obs.get("vision") or {}).items():
        camera_schema = schema.get("vision", {}).get(camera, {})
        if isinstance(values, Mapping):
            fields.extend(
                _field_signature(f"vision.{camera}.{name}", camera_schema.get(name, {}), value)
                for name, value in values.items()
                if value is not None and name != "timestamp_ns"
            )
    return "observe() -> {" + ", ".join(fields) + "}"


def _select_cameras(
    available: Sequence[str],
    requested: Sequence[str] | None,
    default_cameras: Sequence[str] | None,
) -> list[str]:
    avail_list = list(available)
    if requested:
        chosen = [c for c in requested if c in avail_list]
        if chosen:
            return chosen
    if default_cameras:
        chosen = [c for c in default_cameras if c in avail_list]
        if chosen:
            return chosen
    return avail_list[:2] if len(avail_list) > 2 else avail_list
