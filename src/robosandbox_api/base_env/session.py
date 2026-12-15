"""Authoritative episode lifetime and coherent snapshots shared by all transports."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Mapping
from uuid import uuid4

from .errors import ErrorCode, SandboxError
from .types import clone_data

# Carries a caller's expected generation across a scheduling boundary.
expected_episode: ContextVar[str | None] = ContextVar("expected_episode", default=None)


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
