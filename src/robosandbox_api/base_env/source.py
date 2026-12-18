"""Peer Provider 1: Source Adapter base class for open-source environments.

Environments that provide source code (e.g. RoboTwin, RoboDojo, MuJoCo, or custom
Python simulators) inherit :class:`BaseEnv` and implement the protected lifecycle
hooks. Consumers import and call them directly with zero RPC or Docker overhead.
Any :class:`BaseEnv` can also be exposed over WebSocket via ``robosandbox_api.base_env.rpc.serve``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
import inspect
import threading
from typing import Any
from uuid import uuid4

from .session import SessionState
from robosandbox_api.base_env.protocol import (
    PROTOCOL_VERSION,
    ErrorCode,
    SandboxError,
)
from robosandbox_api.base_env.doc import distinct_specs, render_doc
from robosandbox_api.base_env.observations import SensorConfig, sensor_options
from robosandbox_api.base_env.types import (
    AbortResult,
    ActionType,
    CancelChunkResult,
    Capabilities,
    CloseSessionResult,
    CreateSessionResult,
    FinishResult,
    HealthStatus,
    ImageEncoding,
    ObserveResult,
    ResetResult,
    RewardMode,
    ScoreResult,
    StepChunkResult,
    StepResult,
    TaskSpec,
    clone_data,
)
from robosandbox_api.data_format import ActionSpec, RobotDescription, robot_description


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


def _call_describe_task_compat(
    describe_fn: Any,
    task_name: str,
    env_cfg_type: str | None,
    action_type: ActionType | None,
) -> dict[str, Any]:
    """Call ``describe_task`` passing ``action_type`` only if supported by the implementation."""
    if action_type is not None:
        try:
            sig = inspect.signature(describe_fn)
            if "action_type" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return dict(describe_fn(task_name, env_cfg_type, action_type=action_type))
        except (TypeError, ValueError):
            pass
    return dict(describe_fn(task_name, env_cfg_type))


def _normalize_score_result(
    raw: Mapping[str, Any],
    *,
    session_id: str,
    batch_id: str,
    final_check: bool,
) -> ScoreResult:
    res: dict[str, Any] = dict(raw)
    res.setdefault("session_id", session_id)
    res.setdefault("batch_id", batch_id)
    res["final_check"] = bool(final_check)

    scores = [float(s) for s in (res.get("scores") or ())]
    res["scores"] = scores
    n = len(scores)

    raw_success = res.get("goal_success")
    if isinstance(raw_success, Sequence) and not isinstance(raw_success, (str, bytes)):
        goal_success = [bool(g) for g in raw_success]
    else:
        goal_success = [s >= 1.0 for s in scores]
    res["goal_success"] = goal_success

    raw_counts = res.get("step_counts")
    if isinstance(raw_counts, Sequence) and not isinstance(raw_counts, (str, bytes)):
        res["step_counts"] = [int(c) for c in raw_counts]
    else:
        res["step_counts"] = [0] * n

    raw_bd = res.get("reward_breakdown")
    if not isinstance(raw_bd, Sequence) or isinstance(raw_bd, (str, bytes)) or len(raw_bd) != n:
        res["reward_breakdown"] = [
            {
                "total": scores[i],
                "progress": scores[i],
                "success": goal_success[i] if i < len(goal_success) else False,
                "goal_success": goal_success[i] if i < len(goal_success) else False,
            }
            for i in range(n)
        ]
    else:
        normalized_bd: list[dict[str, Any]] = []
        for i, item in enumerate(raw_bd):
            entry = dict(item) if isinstance(item, Mapping) else {}
            entry.setdefault("total", scores[i])
            entry.setdefault("progress", scores[i])
            g = goal_success[i] if i < len(goal_success) else False
            entry.setdefault("success", g)
            entry.setdefault("goal_success", g)
            normalized_bd.append(entry)
        res["reward_breakdown"] = normalized_bd

    return res  # type: ignore[return-value]


def _normalize_finish_result(
    raw: Mapping[str, Any],
    *,
    session_id: str,
    batch_id: str,
) -> FinishResult:
    res: dict[str, Any] = dict(
        _normalize_score_result(
            raw, session_id=session_id, batch_id=batch_id, final_check=True
        )
    )
    scores: list[float] = res["scores"]
    goal_success: list[bool] = res["goal_success"]
    n = len(scores)
    summary = dict(res["summary"]) if isinstance(res.get("summary"), Mapping) else {}
    summary.setdefault("num_envs", n)
    summary.setdefault("mean_score", sum(scores) / n if n else 0.0)
    summary.setdefault(
        "success_rate",
        sum(1 for g in goal_success if g) / n if n else 0.0,
    )
    res["summary"] = summary
    return res  # type: ignore[return-value]


class BaseEnv(ABC):
    """Base class for direct source-code environment adapters.

    Lifecycle state machine:
        ``create_session()`` -> ``reset()`` -> (``step()`` / ``step_chunk()`` /
        ``observe()`` / ``score()``)* -> ``finish()`` | ``abort()`` ->
        ``reset()`` (reuse session with fresh ``batch_id``) | ``close_session()``.
    """

    def __init__(self) -> None:
        self._write_lock = threading.RLock()
        self._session = SessionState()
        self._cancel_event = threading.Event()
        self._active_session_id: str | None = None
        self._active_batch_id: str | None = None
        self._active_action_type: ActionType | None = None
        self._active_action_spec: dict[str, Any] | None = None
        self._active_env_cfg_type: str | None = None
        self._active_task_specs: tuple[dict[str, Any], ...] = ()
        self._closed: bool = False

    def is_cancel_requested(self) -> bool:
        """Return True when an in-flight chunk cancel or abort has been signaled."""
        return self._cancel_event.is_set()

    @property
    def session_id(self) -> str | None:
        return self._active_session_id

    @property
    def action_type(self) -> ActionType | None:
        return self._active_action_type

    @property
    def action_spec(self) -> ActionSpec | None:
        """Slot 0's action spec. Read ``task_specs[i]`` when slots differ."""
        return clone_data(self._active_action_spec) if self._active_action_spec is not None else None

    @property
    def task_specs(self) -> tuple[TaskSpec, ...]:
        return tuple(clone_data(s) for s in self._active_task_specs)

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
    def describe_task(
        self,
        task_name: str,
        env_cfg_type: str | None = None,
        *,
        action_type: ActionType | None = None,
    ) -> TaskSpec:
        """Return the static TaskSpec: instruction, limits and v2.0 metadata for one slot."""

    @abstractmethod
    def _on_create_session(self, params: dict[str, Any]) -> dict[str, Any]:
        """Allocate/bind simulation slots for a new session."""

    def _on_close_session(self, session_id: str) -> dict[str, Any]:
        return {"ok": True, "session_id": session_id}

    @abstractmethod
    def _on_reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Reset all slots or a subset specified by ``params['env_ids']``."""

    @abstractmethod
    def _on_step(
        self, session_id: str, actions: Any, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        """Advance simulation by one control step."""

    def _on_step_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]:
        raise SandboxError(
            ErrorCode.UNSUPPORTED_OPERATION,
            f"{type(self).__name__} does not implement step_chunk()",
        )

    def _on_observe(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        raise SandboxError(
            ErrorCode.UNSUPPORTED_OPERATION,
            f"{type(self).__name__} does not implement observe()",
        )

    @abstractmethod
    def _on_score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
    ) -> dict[str, Any]:
        """Evaluate current (or final) scores/progress without ending the active batch."""

    def _on_finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        """Finalize the active batch; defaults to ``_on_score(final_check=True)``."""
        return dict(self._on_score(session_id, batch_id=batch_id, final_check=True))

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

    def get_robot_description(self, env_cfg_type: str | None = None) -> RobotDescription:
        """Describe the session's robot, or the robot of ``env_cfg_type``."""
        self._ensure_open()
        specs = self._active_task_specs
        if specs and env_cfg_type in (None, self._active_env_cfg_type):
            return clone_data(self._on_get_robot_description(specs[0], self._active_env_cfg_type))
        task_ids = self.capabilities().get("task_ids") or []
        if not task_ids:
            raise SandboxError(ErrorCode.TASK_NOT_FOUND, "no task is available to describe the robot")
        spec = _call_describe_task_compat(self.describe_task, str(task_ids[0]), env_cfg_type, None)
        return clone_data(self._on_get_robot_description(spec, env_cfg_type))

    def get_doc(
        self,
        task_name: str | None = None,
        env_cfg_type: str | None = None,
        *,
        action_type: ActionType | None = None,
    ) -> str:
        """Explain the observation and action formats and the available calls.

        With ``task_name``, document that task like ``describe_task``. Otherwise
        document the active session, or list the tasks when there is none.
        """
        self._ensure_open()
        robot: RobotDescription | None = None
        specs: list[TaskSpec] = []
        if task_name is not None:
            specs = [_call_describe_task_compat(self.describe_task, task_name, env_cfg_type, action_type)]
            robot = self._on_get_robot_description(specs[0], env_cfg_type)  # type: ignore[assignment]
        elif self._active_task_specs:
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
        action_type: ActionType = "joint",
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
            params: dict[str, Any] = {
                "sensors": sensor_options(sensors, caps),
                "action_type": action_type,
                "image_encoding": image_encoding,
                "jpeg_quality": int(jpeg_quality),
                "auto_reset": bool(auto_reset),
                "terminate_on_success": bool(terminate_on_success),
                "force": bool(force),
            }
            if resolved_reward_mode is not None:
                params["reward_mode"] = resolved_reward_mode
            if tasks is not None:
                params["tasks"] = serialize_tasks(tasks)
            if task_name is not None:
                params["task_name"] = str(task_name)
            if env_cfg_type is not None:
                params["env_cfg_type"] = str(env_cfg_type)
            if num_envs is not None:
                params["num_envs"] = int(num_envs)
            if max_steps is not None:
                params["max_steps"] = serialize_max_steps(max_steps)
            if output_subdir is not None:
                params["output_subdir"] = str(output_subdir)
            if extra:
                if set(extra).intersection(params):
                    raise SandboxError(ErrorCode.INVALID_FRAME, "duplicate session parameters")
                params.update(extra)

            self._session.end()
            res = dict(self._on_create_session(params))
            sid = str(res.setdefault("session_id", f"sess-{uuid4().hex[:12]}"))
            for key in ("sensors", "terminate_on_success", "auto_reset"):
                res.setdefault(key, params[key])
            res.setdefault("action_type", action_type)

            # Cache per-slot task_specs and the session action_spec for consumer tools.
            resolved_specs = self._resolve_session_task_specs(
                res, env_cfg_type=env_cfg_type, action_type=action_type
            )
            if resolved_specs:
                res.setdefault("task_specs", list(resolved_specs))
                res.setdefault("task_spec", dict(resolved_specs[0]))

            resolved_spec = self._resolve_session_action_spec(res, resolved_specs)
            if resolved_spec is not None:
                res["action_spec"] = resolved_spec

            self._active_session_id = sid
            self._session.create(res)
            self._active_batch_id = None
            self._active_action_type = action_type
            self._active_action_spec = clone_data(resolved_spec) if resolved_spec is not None else None
            self._active_env_cfg_type = env_cfg_type
            self._active_task_specs = tuple(clone_data(s) for s in resolved_specs)
            return clone_data(res)

    def _resolve_session_task_specs(
        self,
        res: Mapping[str, Any],
        *,
        env_cfg_type: str | None,
        action_type: ActionType,
    ) -> list[dict[str, Any]]:
        raw_specs = res.get("task_specs")
        if isinstance(raw_specs, Sequence) and not isinstance(raw_specs, (str, bytes)) and raw_specs:
            return [dict(s) for s in raw_specs if isinstance(s, Mapping)]

        raw_single = res.get("task_spec")
        task_names = res.get("task_names")
        n = len(task_names) if isinstance(task_names, Sequence) and not isinstance(task_names, (str, bytes)) else int(res.get("num_envs") or 1)
        if isinstance(raw_single, Mapping):
            return [dict(raw_single) for _ in range(max(1, n))]

        if isinstance(task_names, Sequence) and not isinstance(task_names, (str, bytes)) and task_names:
            cache: dict[str, dict[str, Any]] = {}
            specs: list[dict[str, Any]] = []
            for tname in task_names:
                key = str(tname)
                if key not in cache:
                    try:
                        cache[key] = _call_describe_task_compat(
                            self.describe_task, key, env_cfg_type, action_type
                        )
                    except SandboxError:
                        return []
                specs.append(dict(cache[key]))
            return specs
        return []

    @staticmethod
    def _resolve_session_action_spec(
        res: Mapping[str, Any],
        specs: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any] | None:
        explicit = res.get("action_spec")
        if isinstance(explicit, Mapping) and explicit:
            return dict(explicit)
        if specs:
            spec = (specs[0].get("metadata") or {}).get("action_spec")
            if isinstance(spec, Mapping) and spec:
                return dict(spec)
        return None

    def close_session(self, session_id: str | None = None) -> CloseSessionResult:
        with self._write_lock:
            sid = self._resolve_session_id(session_id)
            res = dict(self._on_close_session(sid))
            if sid == self._active_session_id:
                self._active_session_id = None
                self._active_batch_id = None
                self._session.end()
                self._clear_session_specs()
            res.setdefault("ok", True)
            res.setdefault("session_id", sid)
            return clone_data(res)

    def reset(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        seeds: Sequence[int] | None = None,
        layout_ids: Sequence[str | int] | None = None,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        record_video: bool = False,
        hard_reset: bool = False,
        video_tag: str | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ResetResult:
        with self._write_lock:
            self._ensure_open()
            sid = self._resolve_session_id(session_id)
            self._cancel_event.clear()
            params: dict[str, Any] = {
                "record_video": bool(record_video),
                "hard_reset": bool(hard_reset),
            }
            if env_ids is not None:
                params["env_ids"] = [int(i) for i in env_ids]
            if seeds is not None:
                params["seeds"] = [int(s) for s in seeds]
            if layout_ids is not None:
                params["layout_ids"] = list(layout_ids)
            if max_steps is not None:
                params["max_steps"] = serialize_max_steps(max_steps)
            if video_tag is not None:
                params["video_tag"] = str(video_tag)
            if batch_id is not None:
                params["batch_id"] = str(batch_id)

            res = dict(self._on_reset(sid, params))
            is_partial = bool(res.get("is_partial", False))
            bid = res.get("batch_id")
            if bid is None:
                if is_partial and self._active_batch_id is not None:
                    bid = self._active_batch_id
                else:
                    bid = f"batch-{uuid4().hex[:12]}"
                res["batch_id"] = bid
            self._active_batch_id = str(bid)
            res["session_id"] = sid
            res.pop("episode_id", None)
            self._session.reset(res)
            self._cancel_event = self._session.require().cancel
            return clone_data(res)

    def step(
        self,
        actions: Any,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> StepResult:
        with self._write_lock:
            self._ensure_open()
            sid = self._resolve_session_id(session_id)
            bid = self._resolve_batch_id(batch_id)
            res = dict(self._on_step(sid, actions, batch_id=bid))
            self._session.require().update(res)
            return clone_data(res)

    def step_chunk(
        self,
        action_chunks: Any,
        *,
        return_intermediate_obs: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> StepChunkResult:
        with self._write_lock:
            self._ensure_open()
            sid = self._resolve_session_id(session_id)
            bid = self._resolve_batch_id(batch_id)
            self._cancel_event.clear()
            try:
                res = dict(
                    self._on_step_chunk(
                        sid,
                        action_chunks,
                        batch_id=bid,
                        return_intermediate_obs=bool(return_intermediate_obs),
                    )
                )
            finally:
                self._cancel_event.clear()
            self._session.require().update(res)
            return clone_data(res)

    def cancel_chunk(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> CancelChunkResult:
        """Lock-free signal requesting an in-flight step_chunk to stop at the next step boundary."""
        episode = self._session.require()
        if session_id is not None and session_id != episode.session_id:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "inactive session")
        if batch_id is not None and batch_id != episode.batch_id:
            raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
        episode.cancel.set()
        return {"ok": True, "cancelled": True, "session_id": episode.session_id,
                "batch_id": episode.batch_id}

    def observe(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ObserveResult:
        # Intentionally does NOT acquire _write_lock so concurrent read tools can
        # run while step / step_chunk is executing on another thread.
        episode = self._session.require()
        closed = self._closed
        active_sid = self._active_session_id
        active_bid = self._active_batch_id
        if closed:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "environment is closed")
        sid = session_id if session_id is not None else active_sid
        if sid is None or sid != active_sid:
            raise SandboxError(
                ErrorCode.SESSION_NOT_FOUND,
                f"unknown or inactive session_id: {sid!r}",
            )
        if active_bid is None:
            raise SandboxError(
                ErrorCode.STALE_EPISODE, "reset() must be called before observe()"
            )
        if batch_id is not None and str(batch_id) != active_bid:
            raise SandboxError(
                ErrorCode.STALE_EPISODE,
                f"batch_id {batch_id!r} does not match active batch {active_bid!r}",
            )
        resolved_ids = [int(i) for i in env_ids] if env_ids is not None else None
        res = dict(self._on_observe(sid, batch_id=active_bid, env_ids=resolved_ids))
        self._session.require(episode.generation)
        return clone_data(res)

    def score(
        self,
        *,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ScoreResult:
        with self._write_lock:
            self._ensure_open()
            sid = self._resolve_session_id(session_id)
            bid = self._resolve_batch_id(batch_id)
            raw = self._on_score(sid, batch_id=bid, final_check=bool(final_check))
            return clone_data(
                _normalize_score_result(
                    raw, session_id=sid, batch_id=bid, final_check=bool(final_check)
                )
            )

    def finish(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> FinishResult:
        with self._write_lock:
            self._ensure_open()
            sid = self._resolve_session_id(session_id)
            bid = self._resolve_batch_id(batch_id)
            raw = self._on_finish(sid, batch_id=bid)
            res = _normalize_finish_result(raw, session_id=sid, batch_id=bid)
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
        # Signal any in-flight step_chunk lock-free before acquiring _write_lock
        # so abort cuts off long chunks at the next step boundary immediately.
        episode = self._session.current
        if episode and session_id in (None, episode.session_id):
            self.cancel_chunk(session_id=session_id, batch_id=batch_id)
        with self._write_lock:
            self._ensure_open()
            sid = self._resolve_session_id(session_id)
            bid = batch_id if batch_id is not None else self._active_batch_id
            res = dict(self._on_abort(sid, batch_id=bid, reason=str(reason)))
            self._active_batch_id = None
            self._session.end()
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
                self._active_session_id = None
                self._active_batch_id = None
                self._session.end()
                self._clear_session_specs()
                self._on_close()

    def __enter__(self) -> BaseEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal state helpers
    # ------------------------------------------------------------------

    def _clear_session_specs(self) -> None:
        self._active_action_type = None
        self._active_action_spec = None
        self._active_env_cfg_type = None
        self._active_task_specs = ()

    def _ensure_open(self) -> None:
        if self._closed:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "environment is closed")

    def _resolve_session_id(self, session_id: str | None) -> str:
        sid = session_id if session_id is not None else self._active_session_id
        if sid is None or sid != self._active_session_id:
            raise SandboxError(
                ErrorCode.SESSION_NOT_FOUND,
                f"unknown or inactive session_id: {sid!r}",
            )
        return sid

    def _resolve_batch_id(self, batch_id: str | None) -> str:
        if self._active_batch_id is None:
            raise SandboxError(
                ErrorCode.STALE_EPISODE, "reset() must be called before stepping or scoring"
            )
        if batch_id is not None and str(batch_id) != self._active_batch_id:
            raise SandboxError(
                ErrorCode.STALE_EPISODE,
                f"batch_id {batch_id!r} does not match active batch {self._active_batch_id!r}",
            )
        self._session.require()
        return self._active_batch_id


def open_source(factory: type[BaseEnv], *args: Any, **kwargs: Any) -> BaseEnv:
    """Construct an in-process provider without opening a network listener."""
    return factory(*args, **kwargs)
