"""Peer Provider 1: Source Adapter base class for open-source environments.

Environments that provide source code (e.g. RoboTwin, RoboDojo, MuJoCo, or custom
Python simulators) inherit :class:`BaseEnv` and implement the protected lifecycle
hooks. Consumers import and call them directly with zero RPC or Docker overhead.
Any :class:`BaseEnv` can also be exposed over WebSocket via ``robosandbox_api.base_env.rpc.serve``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import suppress
import math
from numbers import Integral, Real
import threading
from typing import Any
from uuid import uuid4

import numpy as np

from .session import (
    Episode,
    SessionState,
    accepts_env_ids,
    action_env_ids,
    build_session_result,
    cancel_before_exec,
    invalid_provider_result,
    select_env_ids,
    session_action_spec,
    session_task_specs,
    slot_ids,
    step_status,
    validate_reset,
)
from robosandbox_api.base_env.protocol import (
    PROTOCOL_VERSION,
    ErrorCode,
    SandboxError,
)
from robosandbox_api.base_env.doc import distinct_specs, render_doc
from robosandbox_api.base_env.observations import SensorConfig, sensor_options
from robosandbox_api.base_env.types import (
    AbortResult,
    CancelChunkResult,
    Capabilities,
    CloseSessionResult,
    CreateSessionResult,
    FinishResult,
    HealthStatus,
    ImageEncoding,
    GetObsResult,
    MetadataInfo,
    ResetResult,
    RewardMode,
    ScoreResult,
    TakeActionChunkResult,
    TakeActionResult,
    TaskSpec,
    clone_data,
)
from robosandbox_api.data_format import (
    ActionSpec,
    RobotDescription,
    robot_description,
)


def serialize_tasks(
    tasks: str | Sequence[str] | Mapping[str, int],
) -> str | list[str] | dict[str, int]:
    if isinstance(tasks, str):
        return tasks
    if isinstance(tasks, Mapping):
        return {str(k): int(v) for k, v in tasks.items()}
    if isinstance(tasks, Sequence):
        return [str(t) for t in tasks]
    raise TypeError(
        f"tasks must be str, sequence of str, or mapping[str, int], got {type(tasks).__name__}"
    )


def serialize_max_steps(
    max_steps: int | Sequence[int] | Mapping[str, int] | None,
) -> int | list[int] | dict[str, int] | None:
    if max_steps is None:
        return None
    if isinstance(max_steps, int) and not isinstance(max_steps, bool):
        return max_steps
    if isinstance(max_steps, Mapping):
        return {str(k): int(v) for k, v in max_steps.items()}
    if isinstance(max_steps, Sequence) and not isinstance(max_steps, (str, bytes)):
        return [int(v) for v in max_steps]
    raise TypeError(
        f"max_steps must be int, sequence of int, mapping[str, int], or None; "
        f"got {type(max_steps).__name__}"
    )


def _session_params(
    *, sensors: dict[str, bool], image_encoding: ImageEncoding, jpeg_quality: int,
    auto_reset: bool, terminate_on_success: bool, force: bool, reward_mode: RewardMode | None,
    tasks: str | Sequence[str] | Mapping[str, int] | None, task_name: str | None,
    env_cfg_type: str | None, num_envs: int | None,
    max_steps: int | Sequence[int] | Mapping[str, int] | None, output_subdir: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "sensors": sensors,
        "image_encoding": image_encoding,
        "jpeg_quality": int(jpeg_quality),
        "auto_reset": bool(auto_reset),
        "terminate_on_success": bool(terminate_on_success),
        "force": bool(force),
    }
    if reward_mode is not None:
        payload["reward_mode"] = reward_mode
    if tasks is not None:
        payload["tasks"] = serialize_tasks(tasks)
    if task_name is not None:
        payload["task_name"] = str(task_name)
    if env_cfg_type is not None:
        payload["env_cfg_type"] = str(env_cfg_type)
    if num_envs is not None:
        payload["num_envs"] = int(num_envs)
    if max_steps is not None:
        payload["max_steps"] = serialize_max_steps(max_steps)
    if output_subdir is not None:
        payload["output_subdir"] = str(output_subdir)
    return payload


def _reset_params(
    num_envs: int | None, *, env_ids: Sequence[int] | None, seeds: Sequence[int] | None,
    layout_ids: Sequence[str | int | None] | None,
    max_steps: int | Sequence[int] | Mapping[str, int] | None,
    record_video: bool, hard_reset: bool, video_tag: str | None, batch_id: str | None,
    has_episode: bool = True,
) -> tuple[dict[str, Any], list[int] | None]:
    ids = validate_reset(
        dict(env_ids=env_ids, seeds=seeds, layout_ids=layout_ids, max_steps=max_steps),
        num_envs, has_episode=has_episode,
    )
    payload: dict[str, Any] = {"record_video": bool(record_video), "hard_reset": bool(hard_reset)}
    for key, values in (("env_ids", ids), ("seeds", seeds), ("layout_ids", layout_ids)):
        if values is not None:
            payload[key] = list(values)
    if max_steps is not None:
        payload["max_steps"] = serialize_max_steps(max_steps)
    if video_tag is not None:
        payload["video_tag"] = str(video_tag)
    if batch_id is not None:
        payload["batch_id"] = str(batch_id)
    return payload, ids


def _score_vector(values: Any, key: str, expected: int | None) -> list[Any]:
    """Check the provider's vectors before converting native scalar types."""
    vector = isinstance(values, Sequence) or (isinstance(values, np.ndarray) and values.ndim == 1)
    if (
        not vector
        or isinstance(values, (str, bytes, bytearray, memoryview))
        or (expected is not None and len(values) != expected)
    ):
        raise invalid_provider_result(f"{key} must match the requested slots")
    return list(values)


def _normalize_score_result(raw: Mapping[str, Any], *, expected: int | None = None) -> ScoreResult:
    if not isinstance(raw, Mapping):
        raise invalid_provider_result("score result must be a mapping")
    values = _score_vector(raw.get("scores"), "scores", expected)
    message = "scores must contain finite real numbers"
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in values):
        raise invalid_provider_result(message)
    try:
        scores = [float(v) for v in values]
    except (ValueError, OverflowError) as exc:
        raise invalid_provider_result(message) from exc
    if not all(math.isfinite(v) for v in scores):
        raise invalid_provider_result(message)
    n = len(scores)

    def flags(key: str, default: list[bool]) -> list[bool]:
        items = _score_vector(raw.get(key, default), key, n)
        if any(not isinstance(v, (bool, np.bool_)) for v in items):
            raise invalid_provider_result(f"{key} must contain booleans")
        return [bool(v) for v in items]

    goal_success = flags("goal_success", [s >= 1.0 for s in scores])
    dones = flags("dones", [False] * n)
    counts = _score_vector(raw.get("step_counts", [0] * n), "step_counts", n)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v < 0 for v in counts):
        raise invalid_provider_result("step_counts must contain nonnegative integers")

    raw_bd = raw.get("reward_breakdown")
    if not isinstance(raw_bd, Sequence) or isinstance(raw_bd, (str, bytes)) or len(raw_bd) != n:
        raw_bd = [None] * n
    normalized_bd = []
    for i, item in enumerate(raw_bd):
        entry = dict(item) if isinstance(item, Mapping) else {}
        entry.setdefault("total", scores[i])
        entry.setdefault("progress", scores[i])
        entry.setdefault("success", goal_success[i])
        entry.setdefault("goal_success", goal_success[i])
        normalized_bd.append(entry)

    return ScoreResult(
        scores=scores,
        goal_success=goal_success,
        dones=dones,
        step_counts=[int(c) for c in counts],
        reward_breakdown=normalized_bd,
    )


def _normalize_finish_result(
    raw: Mapping[str, Any], *, expected: int | None = None, snapshot: Mapping[str, Any] | None = None,
) -> FinishResult:
    # A minimal score hook may omit execution data. Only backfill from the
    # committed episode, before normalization loses the distinction from False/0.
    if snapshot is not None and isinstance(raw, Mapping):
        raw = {"dones": snapshot["dones"], "step_counts": snapshot["step_counts"], **raw}
    res: dict[str, Any] = dict(_normalize_score_result(raw, expected=expected))
    for key in ("artifacts", "video_paths"):
        if key in raw:
            res[key] = raw[key]
    scores: list[float] = res["scores"]
    goal_success: list[bool] = res["goal_success"]
    n = len(scores)
    # score() tolerates missing details. At finish, a malformed supplied
    # vector could silently discard a sim_crash entry during normalization.
    breakdown = raw.get("reward_breakdown")
    if breakdown is not None and (
        not isinstance(breakdown, (list, tuple)) or len(breakdown) != n
        or any(not isinstance(entry, Mapping) for entry in breakdown)
    ):
        raise invalid_provider_result("finish reward_breakdown must provide one mapping per slot")
    summary = raw.get("summary", {})
    if not isinstance(summary, Mapping):
        raise invalid_provider_result("finish summary must be a mapping")
    summary = dict(summary)
    count = summary.setdefault("num_envs", n)
    if type(count) is not int or count != n:
        raise invalid_provider_result("summary.num_envs must match the session slots")
    summary.setdefault("mean_score", sum(scores) / n if n else 0.0)
    summary.setdefault("success_rate", sum(goal_success) / n if n else 0.0)
    res["summary"] = summary
    return res  # type: ignore[return-value]


class BaseEnv(ABC):
    """Base class for direct source-code environment adapters.

    Lifecycle state machine:
        ``create_session()`` -> ``reset()`` -> (``take_action()`` / ``take_action_chunk()`` /
        ``get_obs()`` / ``score()``)* -> ``finish()`` | ``abort()`` ->
        ``reset()`` (reuse session with fresh ``batch_id``) | ``close_session()``.
    """

    def __init__(self) -> None:
        self._write_lock = threading.RLock()
        self._session = SessionState()
        self._step_accepts_ids = accepts_env_ids(self._on_take_action)
        self._chunk_accepts_ids = accepts_env_ids(self._on_take_action_chunk)
        self._cancel_event = threading.Event()
        self._chunk_active = False
        self._cancel_boundary_ids: frozenset[int] | None = None
        self._active_session_id: str | None = None
        self._active_batch_id: str | None = None
        self._active_action_spec: dict[str, Any] | None = None
        self._active_env_cfg_type: str | None = None
        self._active_task_specs: tuple[dict[str, Any], ...] = ()
        self._closed: bool = False

    def is_cancel_requested(self, env_id: int | None = None) -> bool:
        """Return whether a chunk cancellation applies to the whole call or one slot."""
        episode = self._session.current
        if episode is None:
            return False
        if env_id is not None and self._chunk_active and self._cancel_boundary_ids is not None:
            return env_id in self._cancel_boundary_ids
        if env_id is not None and not self._chunk_active:
            return False
        return episode.is_cancel_requested(env_id)

    def _capture_cancel_boundary(self, num_envs: int) -> None:
        self._cancel_boundary_ids = frozenset(
            i for i in range(num_envs) if self.is_cancel_requested(i)
        )

    def _clear_cancel_boundary(self) -> None:
        self._cancel_boundary_ids = None

    @property
    def session_id(self) -> str | None:
        return self._active_session_id

    @property
    def action_spec(self) -> ActionSpec | None:
        """Slot 0's action spec. Read ``task_specs[i]`` when slots differ."""
        return clone_data(self._active_action_spec)

    @property
    def task_specs(self) -> tuple[TaskSpec, ...]:
        return clone_data(self._active_task_specs)

    def control_status(self) -> dict[str, list]:
        """Read committed counters and flags locally without fetching camera frames."""
        snapshot = self._session.require().snapshot
        return {key: list(snapshot[key]) for key in ("step_counts", "dones")}

    # ------------------------------------------------------------------
    # Subclass hooks (implement the environment logic here)
    # ------------------------------------------------------------------

    def _on_health(self) -> dict[str, Any]:
        return {
            "ok": not self._closed,
            "ready": not self._closed,
            "status": "closed" if self._closed else "ready",
            "active_session_id": self._active_session_id,
            "protocol_version": PROTOCOL_VERSION,
        }

    @abstractmethod
    def capabilities(self) -> Capabilities:
        """Return static capability flags and available task_ids."""

    @abstractmethod
    def _on_create_session(self, params: dict[str, Any]) -> dict[str, Any]:
        """Allocate/bind simulation slots for a new session."""

    def _on_close_session(self, session_id: str) -> dict[str, Any]:
        return {"ok": True, "session_id": session_id}

    @abstractmethod
    def _on_reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Reset all slots or a subset specified by ``params['env_ids']``."""

    @abstractmethod
    def _on_take_action(
        self, session_id: str, actions: Any, *, batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Step selected slots in request order and report all slots in session order."""

    def _on_take_action_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        raise SandboxError(
            ErrorCode.UNSUPPORTED_OPERATION,
            f"{type(self).__name__} does not implement take_action_chunk()",
        )

    def _on_get_obs(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any] | None:
        """Override for a live snapshot. By default get_obs() reads the committed frames."""
        return None

    @abstractmethod
    def _on_score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Evaluate current (or final) scores/progress without ending the active batch."""

    def _on_finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        """Finalize the active batch; defaults to ``_on_score(final_check=True)``."""
        return self._on_score(session_id, batch_id=batch_id, final_check=True)

    def _on_abort(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "aborted_batch_id": batch_id,
            "terminal_reason": "aborted",
            "reason": reason,
        }

    def _on_close(self) -> None:
        return None

    def _on_get_robot_description(
        self, spec: TaskSpec, env_cfg_type: str | None
    ) -> dict[str, Any]:
        """Describe the robot in ``spec``. Override to add a parsed ``urdf``."""
        return dict(robot_description(spec))

    def _on_get_doc(
        self, task_specs: list[TaskSpec], robot: RobotDescription | None
    ) -> str:
        """Render the formats and calls. Override to append benchmark notes."""
        return render_doc(capabilities=self.capabilities(), task_specs=task_specs, robot=robot)

    # ------------------------------------------------------------------
    # Public SandboxEnv API
    # ------------------------------------------------------------------

    def health(self) -> HealthStatus:
        return clone_data(self._on_health())

    def get_robot_description(
        self, env_ids: Sequence[int] | None = None
    ) -> list[RobotDescription]:
        """Describe the robots selected from the active session."""
        self._ensure_open()
        specs = self._active_task_specs
        if not specs:
            raise SandboxError(
                ErrorCode.SESSION_NOT_FOUND,
                "create_session() must be called before get_robot_description()",
            )
        ids = list(range(len(specs))) if env_ids is None else select_env_ids(env_ids, len(specs))
        return [
            clone_data(self._on_get_robot_description(specs[i], self._active_env_cfg_type))
            for i in ids
        ]

    def get_meta_info(self, env_ids: Sequence[int] | None = None) -> list[MetadataInfo]:
        """Return public static metadata for selected active session slots."""
        self._ensure_open()
        specs = self._active_task_specs
        if not specs:
            raise SandboxError(
                ErrorCode.SESSION_NOT_FOUND,
                "create_session() must be called before get_meta_info()",
            )
        ids = list(range(len(specs))) if env_ids is None else select_env_ids(env_ids, len(specs))
        return [
            clone_data(specs[i].get("metadata") or {})  # type: ignore[return-value]
            for i in ids
        ]

    def get_doc(self) -> str:
        """Explain the observation and action formats and the available calls.

        Documents the active session, or lists the available tasks when there is none.
        """
        self._ensure_open()
        robot: RobotDescription | None = None
        specs: list[TaskSpec] = []
        if self._active_task_specs:
            specs = distinct_specs(self._active_task_specs)  # type: ignore[arg-type]
            robot = self._on_get_robot_description(specs[0], self._active_env_cfg_type)  # type: ignore[assignment]
        return str(self._on_get_doc(clone_data(specs), clone_data(robot)))

    def create_session(
        self,
        *,
        tasks: str | Sequence[str] | Mapping[str, int] | None = None,
        task_name: str | None = None,
        env_cfg_type: str | None = None,
        num_envs: int | None = None,
        sensors: SensorConfig | None = None,
        reward_mode: RewardMode | None = None,
        image_encoding: ImageEncoding = "raw",
        jpeg_quality: int = 95,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        auto_reset: bool = False,
        terminate_on_success: bool = False,
        output_subdir: str | None = None,
        force: bool = False,
        extra: Mapping[str, Any] | None = None,
    ) -> CreateSessionResult:
        """Prepare a task. By default success is recorded without stopping early."""
        with self._write_lock:
            self._ensure_open()
            if tasks is None and task_name is None:
                raise SandboxError(
                    ErrorCode.INVALID_FRAME, "either 'tasks' or 'task_name' is required"
                )
            if self._active_session_id is not None and not force:
                raise SandboxError(
                    ErrorCode.SLOT_BUSY,
                    f"active session {self._active_session_id!r} exists; pass force=True to replace it",
                )

            caps = self.capabilities()
            supported_rewards = caps.get("supported_reward_modes") or []
            if reward_mode is not None and reward_mode not in supported_rewards:
                raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "unsupported reward mode")
            resolved_reward_mode = reward_mode or next(iter(supported_rewards), None)
            params = _session_params(
                sensors=sensor_options(sensors, caps), image_encoding=image_encoding, jpeg_quality=jpeg_quality,
                auto_reset=auto_reset, terminate_on_success=terminate_on_success, force=force,
                reward_mode=resolved_reward_mode, tasks=tasks, task_name=task_name, env_cfg_type=env_cfg_type,
                num_envs=num_envs, max_steps=max_steps, output_subdir=output_subdir,
            )
            if extra:
                if set(extra).intersection(params):
                    raise SandboxError(ErrorCode.INVALID_FRAME, "duplicate session parameters")
                params.update(extra)

            sid = self._active_session_id
            self._session.end()
            try:
                res = dict(self._on_create_session(params))
                sid = str(res.setdefault("session_id", f"sess-{uuid4().hex[:12]}"))
                for key in ("sensors", "terminate_on_success", "auto_reset"):
                    res.setdefault(key, params[key])
                resolved_specs = self._resolve_session_task_specs(res)
                result = build_session_result(res, params, resolved_specs)
                self._session.create(result)
            except BaseException:
                # A failed force replacement may already have mutated the provider.
                self._clear_session()
                if sid is not None:
                    with suppress(Exception):
                        self._on_close_session(sid)
                raise

            self._active_session_id = sid
            self._active_batch_id = None
            self._active_env_cfg_type = env_cfg_type
            self._active_task_specs = tuple(clone_data(s) for s in result["task_specs"])
            self._active_action_spec = session_action_spec(self._active_task_specs)
            return clone_data(result)

    def _resolve_session_task_specs(self, res: Mapping[str, Any]) -> list[dict[str, Any]]:
        return session_task_specs(res)

    def close_session(self, session_id: str | None = None) -> CloseSessionResult:
        with self._write_lock:
            sid = self._resolve_session_id(session_id)
            res = dict(self._on_close_session(sid))
            if sid == self._active_session_id and res.get("ok", True) is True:
                self._clear_session()
            res.setdefault("ok", True)
            res.setdefault("session_id", sid)
            return clone_data(res)

    def reset(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        seeds: Sequence[int] | None = None,
        layout_ids: Sequence[str | int | None] | None = None,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        record_video: bool = False,
        hard_reset: bool = False,
        video_tag: str | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ResetResult:
        """Start a new attempt. Read the initial frames with get_obs()."""
        with self._write_lock:
            self._ensure_open()
            sid = self._resolve_session_id(session_id)
            previous = self._session.current
            count = self._session.config["num_envs"]
            if env_ids is not None and self.capabilities().get("supports_independent_reset") is False:
                if select_env_ids(env_ids, count, code=ErrorCode.INVALID_FRAME) != list(range(count)):
                    raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "partial reset is unsupported")
                # A full selection in session order needs no independent reset support.
                env_ids = None
            params, ids = _reset_params(
                count, has_episode=previous is not None,
                env_ids=env_ids, seeds=seeds, layout_ids=layout_ids, max_steps=max_steps,
                record_video=record_video, hard_reset=hard_reset, video_tag=video_tag, batch_id=batch_id,
            )

            # Hide the old generation from lock-free readers before any mutation.
            # Keep its snapshot private only for merging a successful partial reset.
            self._session.end()
            self._active_batch_id = None
            self._cancel_event.clear()
            result = self._session.reset(
                self._on_reset(sid, params), previous=previous, requested_ids=ids,
            )
            episode = self._session.require(result["episode_id"])
            self._active_batch_id = episode.batch_id
            self._cancel_event = episode.cancel
            return result

    def take_action(
        self,
        actions: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionResult:
        with self._write_lock:
            cancel = cancel_before_exec.get()
            if cancel is not None and cancel.is_set():
                raise SandboxError(ErrorCode.STALE_EPISODE, "action cancelled before execution")
            sid, bid = self._resolve_episode_ids(session_id, batch_id)
            episode = self._session.require()
            ids = action_env_ids(actions, env_ids, episode.num_envs)
            actions, options, _ = episode.action_args(actions, ids, self._step_accepts_ids)
            try:
                res = self._on_take_action(sid, actions, batch_id=bid, **options)
                return self._session.require(episode.generation).take_action(res, env_ids=ids)
            except BaseException as exc:
                self._action_failed(episode, exc)
                raise

    def take_action_chunk(
        self,
        action_chunks: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionChunkResult:
        with self._write_lock:
            cancel = cancel_before_exec.get()
            if cancel is not None and cancel.is_set():
                raise SandboxError(ErrorCode.STALE_EPISODE, "action cancelled before execution")
            sid, bid = self._resolve_episode_ids(session_id, batch_id)
            episode = self._session.require()
            ids = action_env_ids(action_chunks, env_ids, episode.num_envs)
            action_chunks, options, steps = episode.action_args(
                action_chunks, ids, self._chunk_accepts_ids, chunk=True,
            )
            episode.clear_cancel()
            self._chunk_active = True
            self._cancel_boundary_ids = None
            try:
                res = self._on_take_action_chunk(sid, action_chunks, batch_id=bid, **options)
                return self._session.require(episode.generation).take_action_chunk(res, env_ids=ids, steps=steps)
            except BaseException as exc:
                self._action_failed(episode, exc)
                raise
            finally:
                self._cancel_boundary_ids = None
                self._chunk_active = False
                episode.clear_cancel()

    def _action_failed(self, episode: Episode, exc: BaseException) -> None:
        """Keep a rejected call retryable only if the provider confirms no motion."""
        if self._session.current is not episode:
            return
        if self._chunk_active and type(self)._on_take_action_chunk is BaseEnv._on_take_action_chunk:
            return
        if isinstance(exc, SandboxError) and exc.code in (
            ErrorCode.INVALID_ACTION, ErrorCode.UNSUPPORTED_OPERATION, ErrorCode.INVALID_FRAME,
        ):
            # A cached observation cannot confirm that the provider has not advanced.
            with suppress(Exception):
                live = None
                if "observations" in episode.snapshot:
                    live = self._on_get_obs(episode.session_id, batch_id=episode.batch_id, env_ids=None)
                if live is None and exc.code == ErrorCode.INVALID_ACTION:
                    live = self._on_score(episode.session_id, batch_id=episode.batch_id, final_check=False)
                if live is not None and step_status(live, episode.num_envs) == (
                    episode.snapshot["step_counts"], episode.snapshot["dones"]
                ):
                    return
        self._session.retire_for_abort(episode)

    def cancel_chunk(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> CancelChunkResult:
        """Lock-free signal requesting selected slots to stop at the next step boundary."""
        episode = self._session.require()
        if session_id is not None and session_id != episode.session_id:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "inactive session")
        if batch_id is not None and batch_id != episode.batch_id:
            raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
        episode.request_cancel(slot_ids(env_ids, episode.num_envs))
        return {"ok": True}

    def get_obs(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> GetObsResult:
        # Intentionally does NOT acquire _write_lock so concurrent read tools can
        # run while take_action / take_action_chunk is executing on another thread.
        episode = self._session.require()
        sid, bid = self._resolve_episode_ids(session_id, batch_id, operation="get_obs()")
        resolved_ids = slot_ids(env_ids, episode.num_envs)
        res = self._on_get_obs(sid, batch_id=bid, env_ids=resolved_ids)
        self._session.require(episode.generation)
        return clone_data(episode.get_obs(resolved_ids, res))

    def score(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ScoreResult:
        with self._write_lock:
            sid, bid = self._resolve_episode_ids(session_id, batch_id)
            num_envs = self._session.require().num_envs
            ids = select_env_ids(env_ids, num_envs)
            options = {"env_ids": ids} if ids is not None else {}
            raw = self._on_score(sid, batch_id=bid, final_check=bool(final_check), **options)
            expected = len(ids) if ids is not None else num_envs
            return clone_data(_normalize_score_result(raw, expected=expected))

    def finish(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> FinishResult:
        with self._write_lock:
            sid, bid = self._resolve_episode_ids(session_id, batch_id)
            episode = self._session.require()
            raw = self._on_finish(sid, batch_id=bid)
            res = _normalize_finish_result(raw, expected=episode.num_envs, snapshot=episode.snapshot)
            self._active_batch_id = None
            self._session.end()
            return clone_data(res)

    def abort(
        self,
        *,
        reason: str = "",
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> AbortResult:
        # Signal any in-flight take_action_chunk lock-free before acquiring _write_lock
        # so abort cuts off long chunks at the next step boundary immediately.
        sid = self._resolve_session_id(session_id)
        generation, bid = self._session.abort_target(batch_id)
        episode = self._session.current
        if episode is not None and episode.generation == generation:
            if episode.session_id != sid:
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            episode.request_cancel()
        with self._write_lock:
            self._ensure_open()
            self._resolve_session_id(sid)
            if self._session.abort_target(batch_id) != (generation, bid) or bid != self._active_batch_id:
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            if episode is not None:
                self._session.retire_for_abort(episode)
            res = dict(self._on_abort(sid, batch_id=bid, reason=str(reason)))
            self._session.end()
            self._active_batch_id = None
            self._cancel_event.clear()
            return clone_data(res)

    def close(self) -> None:
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._active_session_id is not None:
                    self._on_close_session(self._active_session_id)
            finally:
                self._clear_session()
                self._on_close()

    def __enter__(self) -> BaseEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal state helpers
    # ------------------------------------------------------------------

    def _clear_session(self) -> None:
        self._active_session_id = None
        self._active_batch_id = None
        self._session.end()
        self._session.config = {}
        self._active_action_spec = None
        self._active_env_cfg_type = None
        self._active_task_specs = ()

    def _ensure_open(self) -> None:
        if self._closed:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "environment is closed")

    def _resolve_session_id(self, session_id: str | None) -> str:
        active = self._active_session_id
        sid = session_id if session_id is not None else active
        if sid is None or sid != active:
            raise SandboxError(
                ErrorCode.SESSION_NOT_FOUND,
                f"unknown or inactive session_id: {sid!r}",
            )
        return sid

    def _resolve_episode_ids(
        self, session_id: str | None, batch_id: str | None, operation: str = "stepping or scoring",
    ) -> tuple[str, str]:
        self._ensure_open()
        sid = self._resolve_session_id(session_id)
        bid = self._active_batch_id
        if bid is None:
            raise SandboxError(ErrorCode.STALE_EPISODE, f"reset() must be called before {operation}")
        if batch_id is not None and str(batch_id) != bid:
            raise SandboxError(
                ErrorCode.STALE_EPISODE,
                f"batch_id {batch_id!r} does not match active batch {bid!r}",
            )
        return sid, bid


def open_source(factory: type[BaseEnv], *args: Any, **kwargs: Any) -> BaseEnv:
    """Construct an in-process provider without opening a network listener."""
    return factory(*args, **kwargs)
