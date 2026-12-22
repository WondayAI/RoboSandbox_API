"""Authoritative episode lifetime and coherent snapshots shared by all transports."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from math import isfinite
from threading import Event, Lock
from typing import Any, Mapping, Sequence
from uuid import uuid4

from ..data_format import check_action_spec
from .errors import ERROR_CLASSIFICATION, Diagnostic, ErrorCode, RequestRejected, SandboxError
from .observations import SensorConfig, sensor_options
from .types import (
    CreateSessionResult,
    GetObsResult,
    ResetResult,
    clone_data,
)

# Carries a caller's expected generation across a scheduling boundary.
expected_episode: ContextVar[str | None] = ContextVar("expected_episode", default=None)
# Commits the reply of an already-transmitted async action if its waiter is cancelled.
late_action_result: ContextVar[Any] = ContextVar("late_action_result", default=None)
# Signals a queued synchronous action that its async caller already cancelled.
cancel_before_exec: ContextVar[Event | None] = ContextVar("cancel_before_exec", default=None)


def invalid_provider_result(message: str) -> SandboxError:
    """Malformed hook output belongs to the simulator, even before policy inference."""
    return SandboxError(ErrorCode.INVALID_PROVIDER_RESULT, message, source="provider")


def _is_list(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and bool(value)


def slot_ids(
    env_ids: Sequence[int] | None, num_envs: int | None = None, *,
    code: ErrorCode = ErrorCode.INVALID_FRAME,
) -> list[int] | None:
    """Read and cancellation requests may repeat slots or request no slots."""
    if env_ids is None:
        return None
    if not isinstance(env_ids, Sequence) or isinstance(env_ids, (str, bytes, bytearray, memoryview)):
        raise RequestRejected(code, "env_ids must be a sequence of integers")
    ids = list(env_ids)
    if any(type(i) is not int or i < 0 or (num_envs is not None and i >= num_envs) for i in ids):
        raise RequestRejected(code, "env_ids must contain valid session slot IDs")
    return ids


def select_env_ids(
    env_ids: Sequence[int] | None, num_envs: int | None = None, *,
    code: ErrorCode = ErrorCode.INVALID_ACTION,
) -> list[int] | None:
    """Validate a nonempty, duplicate-free sequence of session slot IDs."""
    ids = slot_ids(env_ids, num_envs, code=code)
    if ids is not None and (not ids or len(set(ids)) != len(ids)):
        raise RequestRejected(code, "env_ids must be nonempty and unique")
    return ids


def validate_reset(
    params: Mapping[str, Any], num_envs: int | None = None, *, has_episode: bool = True,
) -> list[int] | None:
    """Reject malformed requests before a provider can reset any live slots."""
    ids = select_env_ids(params.get("env_ids"), num_envs, code=ErrorCode.INVALID_FRAME)
    count = num_envs if ids is None else len(ids)
    for key in ("seeds", "layout_ids", "max_steps"):
        values = params.get(key)
        if values is None:
            continue
        if key == "max_steps":
            if type(values) is int:
                continue
            if isinstance(values, Mapping):
                if any(type(k) is not str or type(v) is not int for k, v in values.items()):
                    raise RequestRejected(ErrorCode.INVALID_FRAME, "max_steps must map task names to integers")
                continue
        if (
            not _is_list(values) or isinstance(values, (bytearray, memoryview))
            or (count is not None and len(values) != count)
        ):
            raise RequestRejected(ErrorCode.INVALID_FRAME, f"{key} must match the selected slots")
        allowed = (int, str, type(None)) if key == "layout_ids" else (int,)
        if any(type(value) not in allowed for value in values):
            raise RequestRejected(ErrorCode.INVALID_FRAME, f"invalid {key} entry")
    if ids is not None and not has_episode and num_envs is not None and ids != list(range(num_envs)):
        raise RequestRejected(ErrorCode.STALE_EPISODE, "reset all slots before a partial reset")
    return ids


def action_env_ids(
    actions: Any, env_ids: Sequence[int] | None, num_envs: int | None = None
) -> list[int] | None:
    """Validate a compact selection before it can be serialized or reach a simulator."""
    ids = select_env_ids(env_ids, num_envs)
    if ids is None:
        if num_envs is not None and isinstance(actions, (list, tuple)) and len(actions) != num_envs:
            raise RequestRejected(ErrorCode.INVALID_ACTION, f"expected {num_envs} actions")
        return None
    if not isinstance(actions, (list, tuple)) or len(actions) != len(ids):
        raise RequestRejected(ErrorCode.INVALID_ACTION, "expected one action per selected slot")
    return ids


def chunk_length(chunks: Sequence[Sequence[Any]]) -> int:
    if not _is_list(chunks) or not all(_is_list(row) for row in chunks):
        raise RequestRejected(ErrorCode.INVALID_ACTION, "expected a nonempty action chunk per slot")
    if any(len(row) != len(chunks[0]) for row in chunks):
        raise RequestRejected(ErrorCode.INVALID_ACTION, "action chunks must have equal length")
    return len(chunks[0])


def step_status(result: Mapping[str, Any], size: int) -> tuple[list[int], list[bool]]:
    """Validate the counters and flags before publishing or comparing a snapshot."""
    if not isinstance(result, Mapping):
        raise invalid_provider_result("step status must be a mapping")
    counts, dones = result.get("step_counts"), result.get("dones")
    if not isinstance(counts, list) or len(counts) != size or any(type(n) is not int or n < 0 for n in counts):
        raise invalid_provider_result("expected a nonnegative integer step count per slot")
    if not isinstance(dones, list) or len(dones) != size or any(type(d) is not bool for d in dones):
        raise invalid_provider_result("expected one boolean done flag per slot")
    return counts, dones


def session_task_specs(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read a provider's per-slot declarations in order."""
    if _is_list(result.get("task_specs")):
        specs = result["task_specs"]
        invalid = [slot for slot, spec in enumerate(specs) if not isinstance(spec, Mapping)]
        if invalid:
            raise invalid_provider_result(f"task_specs entries {invalid} are not TaskSpec mappings")
        return [dict(spec) for spec in specs]
    return []


def session_action_spec(task_specs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Slot 0's action fields for the environment and session link properties."""
    spec = (task_specs[0].get("metadata") or {}).get("action_spec") if task_specs else None
    return dict(spec) if isinstance(spec, Mapping) and spec else None


def build_session_result(
    result: Mapping[str, Any], params: Mapping[str, Any],
) -> CreateSessionResult:
    """Publish the provider's effective settings and resolved slots."""
    sid = result.get("session_id")
    if not isinstance(sid, str) or not sid:
        raise invalid_provider_result("session_id must be a nonempty string")
    task_specs = session_task_specs(result)
    count = result.get("num_envs")
    if type(count) is not int or not task_specs or len(task_specs) != count:
        raise invalid_provider_result("task_specs must contain one TaskSpec per slot in num_envs")
    limits = result.get("max_steps_per_env")
    if not isinstance(limits, list) or len(limits) != count or any(
        type(n) is not int for n in limits
    ):
        raise invalid_provider_result("max_steps_per_env must provide one integer per slot")

    for spec in task_specs:
        if action_spec := (spec.get("metadata") or {}).get("action_spec"):
            try:
                check_action_spec(action_spec)
            except ValueError as exc:
                raise invalid_provider_result(str(exc)) from exc

    auto_reset = result.get("auto_reset", params["auto_reset"])
    terminate = result.get("terminate_on_success", params["terminate_on_success"])
    if not isinstance(auto_reset, bool) or not isinstance(terminate, bool):
        raise invalid_provider_result("auto_reset and terminate_on_success must be booleans")
    return CreateSessionResult(
        session_id=sid,
        num_envs=count,
        task_specs=task_specs,
        sensors=SensorConfig(**sensor_options(result.get("sensors", params["sensors"]))),
        auto_reset=auto_reset,
        terminate_on_success=terminate,
        max_steps_per_env=limits,
    )


@dataclass(eq=False)
class Episode:
    session_id: str
    batch_id: str
    generation: str
    config: dict[str, Any]
    num_envs: int
    snapshot: dict[str, Any]
    cancel: Event = field(default_factory=Event)
    cancel_lock: Lock = field(default_factory=Lock)
    cancel_env_ids: set[int] = field(default_factory=set)
    write_pending: bool = False
    unavailable: set[int] = field(default_factory=set)

    def require_slots(self, ids: list[int] | None = None) -> None:
        blocked = self.unavailable if ids is None else self.unavailable.intersection(ids)
        if blocked:
            raise SandboxError(ErrorCode.STALE_EPISODE, f"reset unavailable slots {sorted(blocked)}",
                               write_state="lost", details={"env_ids": sorted(blocked)})

    def require_writable(self, ids: list[int] | None = None) -> None:
        self.require_slots(ids)
        if self.write_pending:
            raise SandboxError(ErrorCode.SLOT_BUSY, "action progress is unconfirmed", write_state="pending")

    def clear_cancel(self) -> None:
        with self.cancel_lock:
            self.cancel_env_ids.clear()
            self.cancel.clear()

    def request_cancel(self, env_ids: Sequence[int] | None = None) -> None:
        with self.cancel_lock:
            self.cancel_env_ids.update(range(self.num_envs) if env_ids is None else env_ids)
            if self.cancel_env_ids:
                self.cancel.set()

    def is_cancel_requested(self, env_id: int | None = None) -> bool:
        with self.cancel_lock:
            return self.cancel.is_set() if env_id is None else env_id in self.cancel_env_ids

    def record_steps(
        self, result: Mapping[str, Any], env_ids: list[int] | None, steps: int, *, chunk: bool,
    ) -> dict[str, Any]:
        """Commit only progress covered by this call, in session order."""
        counts, dones = step_status(result, self.num_envs)
        if result.get("env_ids") and result["env_ids"] != list(range(self.num_envs)):
            raise invalid_provider_result("action returned slots out of order")

        previous = self.snapshot["step_counts"]
        key, kind = ("executed_steps", int) if chunk else ("executed", bool)
        executed = result.get(key)
        if not chunk and key not in result:
            executed = [now > prev for now, prev in zip(counts, previous)]
        if not isinstance(executed, list) or len(executed) != self.num_envs:
            raise invalid_provider_result(f"{key} must match the session slots")
        selected = range(self.num_envs) if env_ids is None else set(env_ids)
        for i, ran in enumerate(executed):
            if type(ran) is not kind or not 0 <= ran <= steps:
                raise invalid_provider_result(f"invalid {key} for slot {i}")
            limit = self.snapshot["max_steps_per_env"][i]
            if not self.config["auto_reset"] and limit > 0 and (
                counts[i] > limit or (counts[i] == limit and not dones[i])
            ):
                raise invalid_provider_result(f"slot {i} did not stop at its step limit {limit}")
            done = self.snapshot["dones"][i]
            if i not in selected or done:
                if ran or counts[i] != previous[i] or dones[i] != done:
                    raise invalid_provider_result(f"provider advanced skipped slot {i}")
                continue
            # With auto-reset a counter can restart inside this call.
            if counts[i] != previous[i] + ran and not (self.config["auto_reset"] and counts[i] <= ran):
                raise invalid_provider_result(f"step count disagrees with {key} for slot {i}")
        out = {"step_counts": list(counts), "dones": list(dones), key: list(executed)}
        if chunk:
            cancelled = result.get("cancelled", False)
            if type(cancelled) is not bool:
                raise invalid_provider_result("cancelled must be a bool")
            out["cancelled"] = cancelled
        info = result.get("info", [])
        if not isinstance(info, list):
            raise invalid_provider_result("action info must be a list of diagnostics")
        if info:
            out["info"] = [self._diagnostic(item, previous, executed) for item in info]
        self.update(result)
        return out

    def _diagnostic(self, item: Diagnostic, previous: list[int], executed: list[int]) -> Diagnostic:
        if (not isinstance(item, Mapping) or not isinstance(item.get("code"), str) or item["code"] not in ERROR_CLASSIFICATION
                or not isinstance(item.get("message"), str) or not isinstance(item.get("details"), dict)):
            raise invalid_provider_result("diagnostic requires a known code, message and details")
        details = item["details"]
        if item["code"] == ErrorCode.TARGET_NOT_APPLIED:
            slot, step, parts = details.get("env_id"), details.get("step"), details.get("parts")
            if (type(slot) is not int or not 0 <= slot < self.num_envs or type(step) is not int
                    or not previous[slot] < step <= previous[slot] + executed[slot]
                    or not isinstance(parts, list) or not parts or not all(isinstance(p, str) for p in parts)
                    or not isinstance(details.get("reason"), str)):
                raise invalid_provider_result(f"invalid TargetNotApplied at env_id={slot!r}, step={step!r}")
        return Diagnostic(code=ErrorCode(item["code"]).value, message=item["message"], details=clone_data(details))

    def update(self, result: Mapping[str, Any]) -> None:
        frames = result.get("observations")
        if frames is not None and (
            not isinstance(frames, (list, tuple))
            or len(frames) not in (0, self.num_envs)
            or any(not isinstance(frame, Mapping) for frame in frames)
        ):
            raise invalid_provider_result("expected one observation mapping per slot or no frames")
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
        counts, dones = step_status(result, len(ids))
        if "env_ids" in result and result["env_ids"] != ids:
            raise invalid_provider_result("get_obs returned slots out of order")
        frames = result.get("observations")
        if not isinstance(frames, list) or len(frames) != len(ids) or any(not isinstance(f, Mapping) for f in frames):
            raise invalid_provider_result("get_obs must return an observation mapping per requested slot")
        return GetObsResult(observations=frames, step_counts=counts, dones=dones)


def check_score(result: Mapping[str, Any], size: int, *, final: bool = False) -> None:
    """Reject malformed verdicts without deriving or changing any provider value."""
    step_status(result, size)
    for key, kind in (("scores", float), ("goal_success", bool), ("reward_breakdown", dict)):
        items = result.get(key)
        if not isinstance(items, list) or len(items) != size or any(type(v) is not kind for v in items):
            raise invalid_provider_result(f"{key} must contain {size} {kind.__name__} entries, got {items!r}")
    if not all(isfinite(score) for score in result["scores"]):
        raise invalid_provider_result(f"scores must be finite, got {result['scores']!r}")
    if final:
        summary = result.get("summary")
        if not isinstance(summary, dict):
            raise invalid_provider_result(f"expected a finish summary, got {summary!r}")
        count = summary.get("num_envs")
        if type(count) is not int or count != size:
            raise invalid_provider_result(f"expected summary.num_envs={size}, got {count!r}")
        for key in ("mean_score", "success_rate"):
            if type(summary.get(key)) is not float or not isfinite(summary[key]):
                raise invalid_provider_result(f"summary.{key} must be a finite float, got {summary.get(key)!r}")


class SessionState:
    """Writers publish a new episode on reset, even when a batch ID is reused."""

    def __init__(self) -> None:
        self.host = None
        self.config: dict[str, Any] = {}
        self.env_cfg_type: str | None = None
        self.generation: str | None = None
        self.current: Episode | None = None
        self._pending_abort: tuple[str | None, str | None] = (None, None)

    def create(self, config: Mapping[str, Any], *, env_cfg_type: str | None = None) -> None:
        self.end()
        self.config = clone_data(dict(config))
        self.env_cfg_type = env_cfg_type
        self.generation = uuid4().hex

    def clear(self) -> None:
        self.end()
        self.config = {}
        self.env_cfg_type = None
        self.generation = None

    def require(self, generation: str | None = None) -> Episode:
        episode = self.current
        expected = generation if generation is not None else expected_episode.get()
        if episode is None or (expected is not None and episode.generation != expected):
            raise SandboxError(ErrorCode.STALE_EPISODE, "episode is no longer active")
        return episode

    def reset(
        self, result: Mapping[str, Any], *, previous: Episode | None = None,
        requested_ids: list[int] | None = None,
    ) -> ResetResult:
        """Keep initial frames and batch identity internal to the episode."""
        num_envs = self.config["num_envs"]
        if not isinstance(result, Mapping):
            raise invalid_provider_result("reset must return a mapping")
        partial = result.get("is_partial", False)
        all_ids = list(range(num_envs))
        ids = requested_ids if requested_ids is not None else all_ids
        try:
            returned_ids = slot_ids(result.get("env_ids"), num_envs)
        except SandboxError as exc:
            raise invalid_provider_result("reset returned invalid slot IDs") from exc
        if (
            type(partial) is not bool
            or (partial and (requested_ids is None or returned_ids is None))
            or (not partial and ids != all_ids)
            or (returned_ids is not None and returned_ids != ids)
        ):
            raise invalid_provider_result("reset returned unexpected slots")
        if previous is None and ids != all_ids:
            raise SandboxError(ErrorCode.STALE_EPISODE, "reset all slots before a partial reset")

        seeds = result.get("seeds", [])
        limits = result.get("max_steps_per_env")
        if limits is None:
            limits = [self.config["max_steps_per_env"][i] for i in ids]
        if (
            not isinstance(limits, (list, tuple)) or len(limits) != len(ids)
            or not isinstance(seeds, (list, tuple)) or (seeds and len(seeds) != len(ids))
            or any(type(n) is not int for n in (*seeds, *limits))
        ):
            raise invalid_provider_result("reset results must match the selected slots")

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
            raise invalid_provider_result("reset dones must provide one bool per selected slot")
        current = {
            "max_steps_per_env": list(limits),
            "step_counts": [0] * len(ids),
            "dones": list(dones),
        }
        if "observations" in result:
            observations = result["observations"]
            if (
                not isinstance(observations, (list, tuple)) or len(observations) != len(ids)
                or any(not isinstance(frame, Mapping) for frame in observations)
            ):
                raise invalid_provider_result("reset observations must match the selected slots")
            current["observations"] = list(observations)
        if partial and previous is not None:
            for key, values in current.items():
                merged = list(previous.snapshot[key])
                for i, value in zip(ids, values):
                    merged[i] = value
                current[key] = merged

        self.current = Episode(
            self.config["session_id"], str(batch_id), uuid4().hex, self.config, num_envs, current
        )
        if partial and previous is not None:
            self.current.unavailable = previous.unavailable.difference(ids)
        return ResetResult(
            episode_id=self.current.generation,
            is_partial=partial,
            max_steps_per_env=list(limits),
            seeds=list(seeds),
        )

    def retire_for_abort(self, episode: Episode) -> None:
        """Discard the unreliable snapshot but allow cleanup of this exact generation."""
        if self.current is episode:
            self._pending_abort = (episode.generation, episode.batch_id)
            self.current = None

    def abort_target(self, batch_id: str | None) -> tuple[str | None, str | None]:
        episode = self.current
        generation, bid = (
            self._pending_abort if episode is None else (episode.generation, episode.batch_id)
        )
        expected = expected_episode.get()
        if (expected is not None and generation != expected) or (batch_id is not None and bid != batch_id):
            raise SandboxError(ErrorCode.STALE_EPISODE, "inactive batch")
        return generation, bid

    def end(self) -> None:
        self._pending_abort = (None, None)
        self.current = None
