"""Authoritative episode lifetime and coherent snapshots shared by all transports."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event, Lock
from typing import Any, Mapping, Sequence
from uuid import uuid4

from ..data_format import check_action_spec
from .errors import ErrorCode, SandboxError
from .observations import SensorConfig, sensor_options
from .types import (
    CreateSessionResult,
    GetObsResult,
    ResetResult,
    TakeActionChunkResult,
    TakeActionResult,
    TaskSpec,
    clone_data,
)

# Carries a caller's expected generation across a scheduling boundary.
expected_episode: ContextVar[str | None] = ContextVar("expected_episode", default=None)


def _is_list(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and bool(value)


def select_env_ids(
    env_ids: Sequence[int] | None, num_envs: int | None = None
) -> list[int] | None:
    """Validate a nonempty, duplicate-free sequence of session slot IDs."""
    if env_ids is None:
        return None
    if not _is_list(env_ids) or isinstance(env_ids, (bytearray, memoryview)):
        raise SandboxError(ErrorCode.INVALID_ACTION, "env_ids must be a nonempty sequence of integers")
    ids = list(env_ids)
    if any(type(i) is not int or i < 0 or (num_envs is not None and i >= num_envs) for i in ids):
        raise SandboxError(ErrorCode.INVALID_ACTION, "env_ids must contain valid session slot IDs")
    if len(set(ids)) != len(ids):
        raise SandboxError(ErrorCode.INVALID_ACTION, "env_ids must be unique")
    return ids


def action_env_ids(
    actions: Any, env_ids: Sequence[int] | None, num_envs: int | None = None
) -> list[int] | None:
    """Validate a compact selection before it can be serialized or reach a simulator."""
    ids = select_env_ids(env_ids, num_envs)
    if ids is None:
        if num_envs is not None and isinstance(actions, (list, tuple)) and len(actions) != num_envs:
            raise SandboxError(ErrorCode.INVALID_ACTION, f"expected {num_envs} actions")
        return None
    if not isinstance(actions, (list, tuple)) or len(actions) != len(ids):
        raise SandboxError(ErrorCode.INVALID_ACTION, "expected one action per selected slot")
    return ids


def session_task_specs(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read a provider's per-slot declarations in order."""
    if _is_list(result.get("task_specs")):
        specs = result["task_specs"]
        invalid = [slot for slot, spec in enumerate(specs) if not isinstance(spec, Mapping)]
        if invalid:
            raise ValueError(f"task_specs entries {invalid} are not TaskSpec mappings")
        return [dict(spec) for spec in specs]
    return []


def session_action_spec(task_specs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Slot 0's action fields for the environment and session link properties."""
    spec = (task_specs[0].get("metadata") or {}).get("action_spec") if task_specs else None
    return dict(spec) if isinstance(spec, Mapping) and spec else None


def build_session_result(
    result: Mapping[str, Any], params: Mapping[str, Any], task_specs: list[TaskSpec]
) -> CreateSessionResult:
    """Publish the provider's effective settings and resolved slots."""
    sid = result.get("session_id")
    if not isinstance(sid, str) or not sid:
        raise ValueError("session_id must be a nonempty string")
    count = result["num_envs"]
    if type(count) is not int or not task_specs or len(task_specs) != count:
        raise ValueError("task_specs must contain one TaskSpec per slot in num_envs")
    limits = result.get("max_steps_per_env")
    if not isinstance(limits, list) or len(limits) != count or any(
        type(n) is not int for n in limits
    ):
        raise ValueError("max_steps_per_env must provide one integer per slot")

    for spec in task_specs:
        if action_spec := (spec.get("metadata") or {}).get("action_spec"):
            check_action_spec(action_spec)

    auto_reset = result.get("auto_reset", params.get("auto_reset", False))
    terminate = result.get("terminate_on_success", True)
    if not isinstance(auto_reset, bool) or not isinstance(terminate, bool):
        raise ValueError("auto_reset and terminate_on_success must be booleans")
    return CreateSessionResult(
        session_id=sid,
        num_envs=count,
        task_specs=task_specs,
        sensors=SensorConfig(**sensor_options(result.get("sensors"))),
        auto_reset=auto_reset,
        terminate_on_success=terminate,
        max_steps_per_env=limits,
    )


@dataclass
class Episode:
    session_id: str
    batch_id: str
    generation: str
    config: dict[str, Any]
    num_envs: int
    snapshot: dict[str, Any]
    cancel: Event = field(default_factory=Event)
    cancel_lock: Lock = field(default_factory=Lock)
    cancel_all: bool = False
    cancel_env_ids: set[int] = field(default_factory=set)

    def clear_cancel(self) -> None:
        with self.cancel_lock:
            self.cancel_all = False
            self.cancel_env_ids.clear()
            self.cancel.clear()

    def request_cancel(self, env_ids: Sequence[int] | None = None) -> None:
        with self.cancel_lock:
            if env_ids is None:
                self.cancel_all = True
            else:
                self.cancel_env_ids.update(env_ids)
            self.cancel.set()

    def is_cancel_requested(self, env_id: int | None = None) -> bool:
        with self.cancel_lock:
            if self.cancel_all:
                return True
            if env_id is None:
                return bool(self.cancel_env_ids)
            return env_id in self.cancel_env_ids

    def take_action(
        self, result: Mapping[str, Any], *, env_ids: list[int] | None = None
    ) -> TakeActionResult:
        """Record one control step. Providers may supply frames for the snapshot."""
        if result.get("env_ids") and result["env_ids"] != list(range(self.num_envs)):
            raise SandboxError(ErrorCode.INVALID_FRAME, "take_action returned slots out of order")
        for key in ("step_counts", "dones"):
            if not isinstance(result.get(key), list) or len(result[key]) != self.num_envs:
                raise SandboxError(ErrorCode.INVALID_FRAME, f"{key} must match the session slots")
        counts = result["step_counts"]
        if "executed" in result:
            executed = result["executed"]
            if not isinstance(executed, list) or len(executed) != self.num_envs or not all(
                isinstance(flag, bool) for flag in executed
            ):
                raise SandboxError(ErrorCode.INVALID_FRAME, "executed must contain one bool per slot")
        else:
            # A final action advances its counter. A previously stopped slot stays put.
            executed = [bool(now > prev) for now, prev in zip(counts, self.snapshot["step_counts"])]
        if env_ids is not None:
            selected = set(env_ids)
            for i, done in enumerate(self.snapshot["dones"]):
                if (done or i not in selected) and (
                    executed[i] or counts[i] != self.snapshot["step_counts"][i]
                    or result["dones"][i] != done
                ):
                    raise SandboxError(ErrorCode.INVALID_FRAME, f"provider advanced skipped slot {i}")
        self.update(result)
        return TakeActionResult(
            step_counts=list(counts), dones=list(result["dones"]), executed=list(executed)
        )

    def take_action_chunk(
        self, result: Mapping[str, Any], *, env_ids: list[int] | None = None
    ) -> TakeActionChunkResult:
        """Cache any provider frames and report execution per slot."""
        if result.get("env_ids") and result["env_ids"] != list(range(self.num_envs)):
            raise SandboxError(ErrorCode.INVALID_FRAME, "take_action_chunk returned slots out of order")
        for key in ("step_counts", "dones", "executed_steps"):
            if not isinstance(result.get(key), list) or len(result[key]) != self.num_envs:
                raise SandboxError(ErrorCode.INVALID_FRAME, f"{key} must match the session slots")
        if any(type(n) is not int or n < 0 for n in result["executed_steps"]):
            raise SandboxError(ErrorCode.INVALID_FRAME, "executed_steps must contain nonnegative integers")
        cancelled = result.get("cancelled", False)
        if not isinstance(cancelled, bool):
            raise SandboxError(ErrorCode.INVALID_FRAME, "cancelled must be a bool")
        if env_ids is not None:
            selected = set(env_ids)
            for i, done in enumerate(self.snapshot["dones"]):
                if (done or i not in selected) and (
                    result["executed_steps"][i] != 0
                    or result["step_counts"][i] != self.snapshot["step_counts"][i]
                    or result["dones"][i] != done
                ):
                    raise SandboxError(ErrorCode.INVALID_FRAME, f"provider advanced skipped slot {i}")
        self.update(result)
        return TakeActionChunkResult(
            step_counts=list(result["step_counts"]),
            dones=list(result["dones"]),
            executed_steps=list(result["executed_steps"]),
            cancelled=cancelled,
        )

    def update(self, result: Mapping[str, Any]) -> None:
        snapshot = self.snapshot.copy()
        for key in ("observations", "step_counts", "dones"):
            values = result.get(key)
            if isinstance(values, (list, tuple)) and len(values) == self.num_envs:
                snapshot[key] = list(values)
        self.snapshot = snapshot

    def get_obs(
        self, env_ids: list[int] | None, result: Mapping[str, Any] | None = None
    ) -> GetObsResult:
        """Read a provider snapshot or select the requested slots from the cached frames."""
        ids = list(range(self.num_envs)) if env_ids is None else env_ids
        if any(i < 0 or i >= self.num_envs for i in ids):
            raise SandboxError(ErrorCode.INVALID_FRAME, "invalid env_ids")
        if result is None:
            snapshot = self.snapshot
            return GetObsResult(
                observations=[snapshot["observations"][i] for i in ids],
                step_counts=[snapshot["step_counts"][i] for i in ids],
                dones=[snapshot["dones"][i] for i in ids],
            )

        # Session links apply each slot's visibility rules in request order.
        if "env_ids" in result and result["env_ids"] != ids:
            raise SandboxError(ErrorCode.INVALID_FRAME, "get_obs returned slots out of order")
        for key in ("observations", "step_counts", "dones"):
            if not isinstance(result.get(key), list) or len(result[key]) != len(ids):
                raise SandboxError(ErrorCode.INVALID_FRAME, f"{key} must match the requested slots")
        return GetObsResult(
            observations=result["observations"],
            step_counts=result["step_counts"],
            dones=result["dones"],
        )


class SessionState:
    """Writers publish a new episode on reset, even when a batch ID is reused."""

    def __init__(self) -> None:
        self.host = None
        self.config: dict[str, Any] = {}
        self.current: Episode | None = None

    def create(self, config: Mapping[str, Any]) -> None:
        self.current = None
        self.config = clone_data(dict(config))

    def require(self, generation: str | None = None) -> Episode:
        episode = self.current
        expected = generation if generation is not None else expected_episode.get()
        if episode is None or (expected is not None and episode.generation != expected):
            raise SandboxError(ErrorCode.STALE_EPISODE, "episode is no longer active")
        return episode

    def reset(self, result: Mapping[str, Any]) -> ResetResult:
        """Keep initial frames and batch identity internal to the episode."""
        previous = self.current
        num_envs = self.config["num_envs"]
        partial = bool(result.get("is_partial", False))
        ids = result["env_ids"] if partial else range(num_envs)
        if partial and previous is None and list(ids) != list(range(num_envs)):
            raise SandboxError(ErrorCode.STALE_EPISODE, "reset all slots before a partial reset")

        seeds = list(result.get("seeds", []))
        limits = result.get("max_steps_per_env")
        if limits is None:
            limits = [self.config["max_steps_per_env"][i] for i in ids]
        if len(result["observations"]) != len(ids) or len(limits) != len(ids) or (
            seeds and len(seeds) != len(ids)
        ):
            raise SandboxError(ErrorCode.INVALID_FRAME, "reset results must match the selected slots")

        batch_id = result.get("batch_id")
        if batch_id is None:
            batch_id = previous.batch_id if partial and previous else f"batch-{uuid4().hex[:12]}"
        # A provider may exclude slots at reset (e.g. unstable layouts or an
        # incomplete final batch). The first grant must already see them as done.
        dones = result.get("dones", [False] * len(ids))
        if (
            not isinstance(dones, (list, tuple))
            or len(dones) != len(ids)
            or any(type(done) is not bool for done in dones)
        ):
            raise SandboxError(ErrorCode.INVALID_FRAME, "reset dones must provide one bool per selected slot")
        current = {
            "observations": result["observations"],
            "step_counts": [0] * len(ids),
            "dones": list(dones),
        }
        if partial and previous is not None:
            for key, values in current.items():
                merged = list(previous.snapshot[key])
                for i, value in zip(ids, values):
                    merged[i] = value
                current[key] = merged

        self.current = Episode(
            self.config["session_id"], str(batch_id), uuid4().hex, self.config, num_envs, current
        )
        return ResetResult(
            episode_id=self.current.generation,
            is_partial=partial,
            max_steps_per_env=list(limits),
            seeds=seeds,
        )

    def end(self) -> None:
        self.current = None
