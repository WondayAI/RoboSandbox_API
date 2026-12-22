"""Peer Provider 1: Source Adapter base class for open-source environments.

Environments that provide source code (e.g. RoboTwin, RoboDojo, MuJoCo, or custom
Python simulators) inherit :class:`BaseEnv` and implement the protected lifecycle
hooks. Consumers import and call them directly with zero RPC or Docker overhead.
Any :class:`BaseEnv` can also be exposed over WebSocket via ``robosandbox_api.base_env.rpc.serve``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
import logging
import threading
from time import perf_counter
from typing import Any
from uuid import uuid4

from .errors import RequestRejected, crashed_slots, error_source, request_id
from .session import (
    Episode,
    SessionState,
    action_env_ids,
    build_session_result,
    cancel_before_exec,
    check_score,
    chunk_length,
    invalid_provider_result,
    select_env_ids,
    session_action_spec,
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
    payload = {
        "sensors": sensors, "image_encoding": image_encoding, "jpeg_quality": int(jpeg_quality),
        "auto_reset": bool(auto_reset), "terminate_on_success": bool(terminate_on_success), "force": bool(force),
        "reward_mode": reward_mode, "task_name": task_name, "env_cfg_type": env_cfg_type,
        "tasks": serialize_tasks(tasks) if tasks is not None else None, "num_envs": num_envs,
        "max_steps": serialize_max_steps(max_steps), "output_subdir": output_subdir,
    }
    return {key: value for key, value in payload.items() if value is not None}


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
    payload = {
        "record_video": bool(record_video), "hard_reset": bool(hard_reset), "env_ids": ids,
        "seeds": list(seeds) if seeds is not None else None,
        "layout_ids": list(layout_ids) if layout_ids is not None else None,
        "max_steps": serialize_max_steps(max_steps), "video_tag": video_tag, "batch_id": batch_id,
    }
    return {key: value for key, value in payload.items() if value is not None}, ids


logger = logging.getLogger(__name__)


def _operation(fn):
    """Record the original result before link projection or RPC replay."""
    @wraps(fn)
    def call(self, *args, **kwargs):
        start = perf_counter()
        episode = self._session.current
        context = dict(operation=fn.__name__, request_id=request_id.get(), session_id=self.session_id,
                       episode_id=episode.generation if episode else None)
        try:
            result = fn(self, *args, **kwargs)
        except SandboxError as exc:
            chain = []
            cause = exc.__cause__
            while cause is not None and len(chain) < 8:
                chain.append(type(cause).__name__)
                cause = cause.__cause__
            logger.warning("sandbox call failed", extra=dict(
                context, code=exc.code.value, source=exc.source, write_state=exc.write_state,
                causes=chain, elapsed_s=perf_counter() - start,
            ))
            raise
        logger.info("sandbox call completed", extra=dict(context, elapsed_s=perf_counter() - start))
        if fn.__name__ == "finish" and (slots := crashed_slots(result)):
            logger.warning("simulator crash reported at finish", extra=dict(
                context, code=ErrorCode.SIMULATOR_CRASHED.value, source="provider", env_ids=slots,
            ))
        if fn.__name__ not in ("take_action", "take_action_chunk"):
            return result
        for item in result.get("info", ()):
            details = item["details"]
            logger.info("action diagnostic", extra=dict(
                context, code=item["code"], source="provider", env_id=details.get("env_id"),
                step=details.get("step"), parts=details.get("parts"),
            ))
        return result
    return call


def _provider(hook, *args, **kwargs):
    token = error_source.set("provider")
    try:
        return hook(*args, **kwargs)
    except (SandboxError, InterruptedError):
        raise
    except Exception as exc:
        name = getattr(hook, "__name__", type(hook).__name__)
        raise SandboxError(ErrorCode.INTERNAL, f"{name} failed: {type(exc).__name__}") from exc
    finally:
        error_source.reset(token)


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
        self._closed = False

    def is_cancel_requested(self, env_id: int | None = None) -> bool:
        """Check for cancellation between steps of a chunk."""
        episode = self._session.current
        return episode is not None and episode.is_cancel_requested(env_id)

    @property
    def session_id(self) -> str | None:
        return self._session.config.get("session_id")

    @property
    def action_spec(self) -> ActionSpec | None:
        """Slot 0's action spec. Read ``task_specs[i]`` when slots differ."""
        return clone_data(session_action_spec(self._session.config.get("task_specs", ())))

    @property
    def task_specs(self) -> tuple[TaskSpec, ...]:
        return tuple(clone_data(self._session.config.get("task_specs", ())))

    def control_status(self) -> dict[str, list]:
        """Read committed counters and flags locally without fetching camera frames."""
        episode = self._session.require()
        episode.require_slots()
        snapshot = episode.snapshot
        return {key: list(snapshot[key]) for key in ("step_counts", "dones")}

    # ------------------------------------------------------------------
    # Subclass hooks (implement the environment logic here)
    # ------------------------------------------------------------------

    def _on_health(self) -> dict[str, Any]:
        return {
            "ok": not self._closed,
            "ready": not self._closed,
            "status": "closed" if self._closed else "ready",
            "active_session_id": self.session_id,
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
        raise RequestRejected(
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

    @abstractmethod
    def _on_finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        """Return the final per-slot scores and the provider's aggregate summary."""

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

    def _specs(self, env_ids: Sequence[int] | None) -> list[TaskSpec]:
        self._ensure_open()
        specs = self._session.config.get("task_specs")
        if not specs:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "create_session() must precede slot queries")
        ids = select_env_ids(env_ids, len(specs))
        return specs if ids is None else [specs[i] for i in ids]

    def get_robot_description(
        self, env_ids: Sequence[int] | None = None
    ) -> list[RobotDescription]:
        """Describe the robots selected from the active session."""
        return [
            clone_data(self._on_get_robot_description(spec, self._session.env_cfg_type))
            for spec in self._specs(env_ids)
        ]

    def get_meta_info(self, env_ids: Sequence[int] | None = None) -> list[MetadataInfo]:
        """Return public static metadata for selected active session slots."""
        return [clone_data(spec.get("metadata") or {}) for spec in self._specs(env_ids)]

    def get_doc(self) -> str:
        """Document the active session, or list available tasks before creation."""
        self._ensure_open()
        specs = clone_data(distinct_specs(self._session.config.get("task_specs", ())))
        robot = self._on_get_robot_description(specs[0], self._session.env_cfg_type) if specs else None
        return self._on_get_doc(specs, robot)

    @_operation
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
            sid = self.session_id
            if sid is not None and not force:
                raise SandboxError(
                    ErrorCode.SLOT_BUSY,
                    f"active session {sid!r} exists; pass force=True to replace it",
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

            self._session.end()
            try:
                raw = _provider(self._on_create_session, params)
                if not isinstance(raw, Mapping):
                    raise invalid_provider_result("create_session must return a mapping")
                res = dict(raw)
                sid = str(res.setdefault("session_id", f"sess-{uuid4().hex[:12]}"))
                result = build_session_result(res, params)
                self._session.create(result, env_cfg_type=env_cfg_type)
                return clone_data(result)
            except BaseException as error:
                # A failed force replacement may already have mutated the provider.
                self._session.clear()
                if sid is not None:
                    try:
                        _provider(self._on_close_session, sid)
                    except SandboxError as cleanup:
                        raise error from cleanup
                raise

    @_operation
    def close_session(self, session_id: str | None = None) -> CloseSessionResult:
        with self._write_lock:
            sid = self._resolve_session_id(session_id)
            res = dict(_provider(self._on_close_session, sid))
            res.setdefault("ok", True)
            res.setdefault("session_id", sid)
            if res["ok"] is True:
                self._session.clear()
            return clone_data(res)

    @_operation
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
            sid = self._resolve_session_id(session_id)
            previous = self._session.current
            count = self._session.config["num_envs"]
            if env_ids is not None and self.capabilities().get("supports_independent_reset") is False:
                if select_env_ids(env_ids, count, code=ErrorCode.INVALID_FRAME) != list(range(count)):
                    raise RequestRejected(ErrorCode.UNSUPPORTED_OPERATION, "partial reset is unsupported")
                # A full selection in session order needs no independent reset support.
                env_ids = None
            params, ids = _reset_params(
                count, has_episode=previous is not None,
                env_ids=env_ids, seeds=seeds, layout_ids=layout_ids, max_steps=max_steps,
                record_video=record_video, hard_reset=hard_reset, video_tag=video_tag, batch_id=batch_id,
            )

            if previous and previous.write_pending and ids is not None and len(ids) != count:
                raise SandboxError(ErrorCode.SLOT_BUSY, "unconfirmed action requires full reset", write_state="pending")
            # Hide the old generation from lock-free readers before any mutation.
            # Keep its snapshot private only for merging a successful partial reset.
            self._session.end()
            try:
                raw = _provider(self._on_reset, sid, params)
                return self._session.reset(raw, previous=previous, requested_ids=ids)
            except SandboxError as exc:
                if exc.write_state == "unchanged":
                    self._session.current = previous
                elif exc.write_state is None:
                    exc.write_state = "lost"
                raise

    @contextmanager
    def _action(self, episode: Episode, *, chunk: bool = False):
        cancel = cancel_before_exec.get()
        if cancel is not None and cancel.is_set():
            raise RequestRejected(ErrorCode.STALE_EPISODE, "action cancelled before execution")
        if chunk:
            episode.clear_cancel()
        try:
            with self._episode_call(episode, advancing=True):
                yield
        finally:
            if chunk:
                episode.clear_cancel()

    @_operation
    def take_action(
        self,
        actions: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionResult:
        with self._write_lock:
            episode = self._episode(session_id, batch_id)
            ids = action_env_ids(actions, env_ids, episode.num_envs)
            episode.require_writable(ids)
            with self._action(episode):
                res = _provider(self._on_take_action, episode.session_id, actions,
                                batch_id=episode.batch_id, env_ids=ids)
                return self._session.require(episode.generation).record_steps(res, ids, 1, chunk=False)

    @_operation
    def take_action_chunk(
        self,
        action_chunks: Any,
        env_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> TakeActionChunkResult:
        with self._write_lock:
            episode = self._episode(session_id, batch_id)
            ids = action_env_ids(action_chunks, env_ids, episode.num_envs)
            steps = chunk_length(action_chunks)
            episode.require_writable(ids)
            with self._action(episode, chunk=True):
                res = _provider(
                    self._on_take_action_chunk, episode.session_id, action_chunks, batch_id=episode.batch_id, env_ids=ids,
                )
                return self._session.require(episode.generation).record_steps(res, ids, steps, chunk=True)

    @contextmanager
    def _episode_call(self, episode: Episode, *, advancing: bool = False):
        """Keep an episode only while its committed progress is trustworthy."""
        try:
            yield
        except SandboxError as exc:
            if exc.write_state == "unchanged" or (not advancing and exc.write_state is None):
                raise
            if exc.write_state is None and exc.code in (
                ErrorCode.INVALID_ACTION, ErrorCode.UNSUPPORTED_OPERATION, ErrorCode.INVALID_FRAME,
            ):
                # Observation frames can predate a failed step. Compare live counters
                # with the snapshot, including any prefix the provider committed.
                try:
                    live = _provider(self._on_score, episode.session_id, batch_id=episode.batch_id,
                                     final_check=False, env_ids=None)
                    counts, dones = step_status(live, episode.num_envs)
                except SandboxError as check_error:
                    self._session.retire_for_abort(episode)
                    exc.write_state = "lost"
                    raise exc from check_error
                if counts == episode.snapshot["step_counts"] and dones == episode.snapshot["dones"]:
                    raise
            if exc.write_state == "pending":
                episode.write_pending = True
                raise
            affected = exc.details.get("env_ids") if exc.write_state == "lost" else None
            caps = self.capabilities() if affected else {}
            if caps.get("supports_independent_reset") and caps.get("supports_independent_step"):
                episode.unavailable.update(affected)
            else:
                self._session.retire_for_abort(episode)
                exc.write_state = "lost"
            raise
        except BaseException:
            if advancing:
                self._session.retire_for_abort(episode)
            raise

    @_operation
    def cancel_chunk(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> CancelChunkResult:
        """Lock-free signal requesting selected slots to stop at the next step boundary."""
        episode = self._episode(session_id, batch_id)
        episode.request_cancel(slot_ids(env_ids, episode.num_envs))
        return {"ok": True}

    @_operation
    def get_obs(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> GetObsResult:
        # Intentionally does NOT acquire _write_lock so concurrent read tools can
        # run while take_action / take_action_chunk is executing on another thread.
        episode = self._episode(session_id, batch_id)
        resolved_ids = slot_ids(env_ids, episode.num_envs)
        episode.require_slots(resolved_ids)
        with self._episode_call(episode):
            res = _provider(self._on_get_obs, episode.session_id, batch_id=episode.batch_id, env_ids=resolved_ids)
        self._session.require(episode.generation)
        return clone_data(episode.get_obs(resolved_ids, res))

    @_operation
    def score(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> ScoreResult:
        with self._write_lock:
            episode = self._episode(session_id, batch_id)
            ids = select_env_ids(env_ids, episode.num_envs)
            if final_check:
                episode.require_writable(ids)
            else:
                episode.require_slots(ids)
            with self._episode_call(episode):
                raw = _provider(self._on_score, episode.session_id, batch_id=episode.batch_id,
                                final_check=final_check, env_ids=ids)
            check_score(raw, episode.num_envs if ids is None else len(ids))
            return clone_data({key: raw[key] for key in ScoreResult.__annotations__})

    @_operation
    def finish(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> FinishResult:
        with self._write_lock:
            episode = self._episode(session_id, batch_id)
            episode.require_writable()
            with self._episode_call(episode):
                raw = _provider(self._on_finish, episode.session_id, batch_id=episode.batch_id)
            check_score(raw, episode.num_envs, final=True)
            self._session.end()
            return clone_data({key: raw[key] for key in FinishResult.__annotations__ if key in raw})

    @_operation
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
            self._resolve_session_id(sid)
            if self._session.abort_target(batch_id) != (generation, bid):
                raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
            if episode is not None:
                self._session.retire_for_abort(episode)
            res = dict(_provider(self._on_abort, sid, batch_id=bid, reason=str(reason)))
            self._session.end()
            return clone_data(res)

    def close(self) -> None:
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self.session_id is not None:
                    self._on_close_session(self.session_id)
            finally:
                self._session.clear()
                self._on_close()

    def __enter__(self) -> BaseEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal state helpers
    # ------------------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._closed:
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, "environment is closed")

    def _resolve_session_id(self, session_id: str | None) -> str:
        self._ensure_open()
        active = self.session_id
        sid = session_id if session_id is not None else active
        if sid is None or sid != active:
            raise SandboxError(
                ErrorCode.SESSION_NOT_FOUND,
                f"unknown or inactive session_id: {sid!r}",
            )
        return sid

    def _episode(self, sid: str | None, bid: str | None) -> Episode:
        self._ensure_open()
        episode = self._session.require()
        if sid not in (None, episode.session_id):
            raise SandboxError(ErrorCode.SESSION_NOT_FOUND, f"inactive session {sid!r}")
        if bid not in (None, episode.batch_id):
            raise SandboxError(ErrorCode.STALE_EPISODE, f"inactive batch {bid!r}")
        return episode


def open_source(factory: type[BaseEnv], *args: Any, **kwargs: Any) -> BaseEnv:
    """Construct an in-process provider without opening a network listener."""
    return factory(*args, **kwargs)
