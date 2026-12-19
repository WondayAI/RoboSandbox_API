"""Authoritative episode lifetime and coherent snapshots shared by all transports."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Mapping, Sequence
from uuid import uuid4

from .errors import ErrorCode, SandboxError
from .types import clone_data

# Carries a caller's expected generation across a scheduling boundary.
expected_episode: ContextVar[str | None] = ContextVar("expected_episode", default=None)


def _is_list(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and bool(value)


def session_task_specs(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each slot's ``TaskSpec`` from a ``create_session`` result.

    ``task_specs`` lists one per slot. Otherwise a single ``task_spec`` describes
    every slot. Clients, servers and session links all read slots this way.
    Raises ``ValueError`` when an entry of ``task_specs`` is not a mapping,
    because skipping it would give later slots the wrong declarations.
    """
    if _is_list(result.get("task_specs")):
        specs = result["task_specs"]
        invalid = [slot for slot, spec in enumerate(specs) if not isinstance(spec, Mapping)]
        if invalid:
            raise ValueError(f"task_specs entries {invalid} are not TaskSpec mappings")
        return [dict(spec) for spec in specs]
    single = result.get("task_spec")
    if not isinstance(single, Mapping):
        return []
    names = result.get("task_names")
    count = len(names) if _is_list(names) else int(result.get("num_envs") or 1)
    return [dict(single) for _ in range(max(1, count))]


def session_action_spec(task_specs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Slot 0's ``metadata.action_spec``, which the session-level ``action_spec`` mirrors.

    An empty spec counts as absent.
    """
    spec = (task_specs[0].get("metadata") or {}).get("action_spec") if task_specs else None
    return dict(spec) if isinstance(spec, Mapping) and spec else None


def write_session_specs(
    result: dict[str, Any], task_specs: Sequence[Mapping[str, Any]]
) -> dict[str, Any] | None:
    """Record the specs a session uses in its ``create_session`` result.

    Replaces any ``task_specs`` and ``action_spec`` the Provider returned with
    the slots in order and the derived ``action_spec``, so every reader of the
    result sees the same slots. A Provider's own ``task_spec`` may summarize the
    session and stays; without one it defaults to slot 0. Returns the session
    ``action_spec``.
    """
    result.pop("action_spec", None)
    if task_specs:
        result["task_specs"] = [dict(spec) for spec in task_specs]
        result.setdefault("task_spec", dict(task_specs[0]))
    action_spec = session_action_spec(task_specs)
    if action_spec is not None:
        result["action_spec"] = action_spec
    return action_spec


@dataclass
class Episode:
    session_id: str
    batch_id: str
    generation: str
    config: dict[str, Any]
    num_envs: int
    snapshot: dict[str, Any]
    cancel: Event = field(default_factory=Event)

    def update(self, result: Mapping[str, Any]) -> None:
        fields = ("observations", "step_counts", "dones")
        if "observations" not in result:
            return
        self.snapshot = {**self.snapshot, **{k: result[k] for k in fields if k in result}}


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

    def reset(self, result: dict[str, Any], *, cache_observations: bool = True) -> None:
        previous = self.current
        current = {
            k: result[k]
            for k in ("observations", "task_names", "instructions", "step_counts", "dones")
            if k in result
        }
        n = len(current.get("observations", []))
        current.setdefault("step_counts", [0] * n)
        current.setdefault("dones", [False] * n)
        if result.get("is_partial") and previous is not None:
            n = previous.num_envs
            combined = previous.snapshot.copy()
            for key, values in current.items():
                if key in combined:
                    merged = list(combined[key])
                    for i, value in zip(result["env_ids"], values):
                        merged[i] = value
                    combined[key] = merged
            current = combined
        self.current = Episode(
            str(result["session_id"]),
            str(result["batch_id"]),
            result.setdefault("episode_id", uuid4().hex),
            self.config,
            n,
            current if cache_observations else {},
        )

    def end(self) -> None:
        self.current = None
