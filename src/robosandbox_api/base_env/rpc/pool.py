"""Async multi-Pod lease pool for Kubernetes StatefulSet / multi-GPU RL clusters.

Each stateful GPU simulator Pod owns one exclusive active session at a time.
:class:`AsyncPodPool` manages a list of fixed per-Pod WebSocket URLs (such as
Kubernetes ``StatefulSet`` + Headless Service DNS endpoints produced by
:func:`statefulset_pod_urls`) using an ``asyncio.Queue`` lease pool:

- **Zero ``SlotBusy`` collisions**: each rollout exclusively borrows one Pod
  lease and returns it on completion.
- **Fault-aware retries**: integrates :func:`classify_exception` to separate
  retryable ``infra`` / ``sim`` failures (``has_valid_reward=False``) from
  non-retryable ``policy`` contract bugs, quarantining unhealthy Pods briefly
  and transparently failing over to healthy Pods.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from robosandbox_api.base_env.errors import (
    ErrorClassification,
    ErrorCode,
    SandboxError,
    classify_exception,
)
from robosandbox_api.base_env.rpc.client import AsyncRpcEnv, RpcConfig


def statefulset_pod_urls(
    statefulset_name: str,
    headless_service: str,
    replicas: int,
    *,
    namespace: str | None = None,
    port: int = 19100,
    scheme: str = "ws",
    cluster_domain: str = "cluster.local",
) -> list[str]:
    """Build deterministic WebSocket URLs for a Kubernetes ``StatefulSet`` + Headless Service.

    Example::

        >>> statefulset_pod_urls("wondersim-server", "wondersim-headless", 2)
        ['ws://wondersim-server-0.wondersim-headless:19100',
         'ws://wondersim-server-1.wondersim-headless:19100']
        >>> statefulset_pod_urls("wondersim-server", "wondersim-headless", 2, namespace="rl")
        ['ws://wondersim-server-0.wondersim-headless.rl.svc.cluster.local:19100',
         'ws://wondersim-server-1.wondersim-headless.rl.svc.cluster.local:19100']
    """
    if replicas < 1:
        raise ValueError(f"replicas must be >= 1, got {replicas!r}")
    if not statefulset_name.strip() or not headless_service.strip():
        raise ValueError("statefulset_name and headless_service must be non-empty")
    suffix = (
        f"{headless_service.strip()}.{namespace.strip()}.svc.{cluster_domain}"
        if namespace and namespace.strip()
        else headless_service.strip()
    )
    return [
        f"{scheme}://{statefulset_name.strip()}-{i}.{suffix}:{int(port)}"
        for i in range(int(replicas))
    ]


@dataclass
class PodSlot:
    """Single GPU Pod endpoint managed by :class:`AsyncPodPool`."""

    url: str
    client: AsyncRpcEnv | None = None
    session_key: tuple[str, str | None, str, str] | None = None
    unhealthy_until: float = 0.0
    consecutive_failures: int = 0


@dataclass
class RolloutOutcome:
    """Result of one fault-classified RL rollout episode."""

    episode_idx: int
    pod_url: str
    ok: bool
    has_valid_reward: bool
    score: float = 0.0
    goal_success: bool = False
    steps: int = 0
    attempts: int = 1
    fault_owner: str | None = None
    error_code: str | None = None
    error: str | None = None
    wall_s: float = 0.0


@dataclass
class PoolStats:
    """Aggregate statistics across a batch of pooled RL rollouts."""

    total_rollouts: int = 0
    succeeded: int = 0
    infra_retries: int = 0
    sim_retries: int = 0
    policy_failures: int = 0
    dropped_invalid_reward: int = 0
    outcomes: list[RolloutOutcome] = field(default_factory=list)


class AsyncPodPool:
    """Exclusive async lease pool over fixed stateful SimServer Pod URLs."""

    def __init__(
        self,
        urls: Sequence[str],
        *,
        auth_token: str | None = None,
        request_timeout_s: float = 1260.0,
        quarantine_s: float = 10.0,
    ) -> None:
        if not urls:
            raise ValueError("AsyncPodPool requires at least one Pod URL")
        self._auth_token = auth_token
        self._request_timeout_s = float(request_timeout_s)
        self._quarantine_s = float(quarantine_s)
        self._slots: list[PodSlot] = [PodSlot(url=u.strip()) for u in urls if u.strip()]
        if not self._slots:
            raise ValueError("AsyncPodPool received no non-empty Pod URLs")
        self._queue: asyncio.Queue[PodSlot] = asyncio.Queue()
        self._pending_requeues: set[asyncio.TimerHandle] = set()
        self._closed = False
        for slot in self._slots:
            self._queue.put_nowait(slot)

    @classmethod
    def from_statefulset(
        cls,
        statefulset_name: str,
        headless_service: str,
        replicas: int,
        *,
        namespace: str | None = None,
        port: int = 19100,
        auth_token: str | None = None,
        request_timeout_s: float = 1260.0,
        quarantine_s: float = 10.0,
    ) -> AsyncPodPool:
        """Construct an :class:`AsyncPodPool` directly from Kubernetes StatefulSet coordinates."""
        urls = statefulset_pod_urls(
            statefulset_name,
            headless_service,
            replicas,
            namespace=namespace,
            port=port,
        )
        return cls(
            urls,
            auth_token=auth_token,
            request_timeout_s=request_timeout_s,
            quarantine_s=quarantine_s,
        )

    @property
    def size(self) -> int:
        return len(self._slots)

    @property
    def urls(self) -> tuple[str, ...]:
        return tuple(s.url for s in self._slots)

    async def acquire(self) -> PodSlot:
        """Borrow one healthy Pod lease exclusively (quarantined Pods wait off-queue)."""
        while True:
            slot = await self._queue.get()
            now = time.monotonic()
            if slot.unhealthy_until <= now:
                return slot
            # Defensive fallback if a slot was placed early: defer until quarantine expires.
            delay = slot.unhealthy_until - now
            self._schedule_requeue(slot, delay)

    def _schedule_requeue(self, slot: PodSlot, delay_s: float) -> None:
        if self._closed:
            return
        if delay_s <= 0.0:
            self._queue.put_nowait(slot)
            return
        loop = asyncio.get_running_loop()
        handle_box: list[asyncio.TimerHandle] = []

        def _put_back() -> None:
            if handle_box:
                self._pending_requeues.discard(handle_box[0])
            if not self._closed:
                self._queue.put_nowait(slot)

        handle = loop.call_later(delay_s, _put_back)
        handle_box.append(handle)
        self._pending_requeues.add(handle)

    async def release(
        self,
        slot: PodSlot,
        *,
        mark_unhealthy: bool = False,
        reset_client: bool = False,
    ) -> None:
        """Return a Pod lease to the pool, deferring quarantined Pods off-queue."""
        if reset_client or mark_unhealthy:
            if slot.client is not None:
                try:
                    await slot.client.close()
                except Exception:
                    pass
                slot.client = None
            slot.session_key = None
        if mark_unhealthy:
            slot.consecutive_failures += 1
            backoff = min(self._quarantine_s * slot.consecutive_failures, 60.0)
            slot.unhealthy_until = time.monotonic() + backoff
            self._schedule_requeue(slot, backoff)
        else:
            slot.consecutive_failures = 0
            slot.unhealthy_until = 0.0
            if not self._closed:
                self._queue.put_nowait(slot)

    @asynccontextmanager
    async def lease(self) -> AsyncIterator[PodSlot]:
        """Borrow a :class:`PodSlot` exclusively and automatically release / quarantine on error."""
        slot = await self.acquire()
        unhealthy = False
        reset_client = False
        try:
            yield slot
        except Exception as exc:
            err_cls = classify_exception(exc)
            if err_cls.fault_owner != "policy":
                reset_client = True
                if (
                    isinstance(exc, SandboxError)
                    and exc.code in (ErrorCode.SIMULATOR_CRASHED, ErrorCode.ENV_TIMEOUT)
                ) or err_cls.fault_owner == "infra":
                    unhealthy = True
            raise
        finally:
            await self.release(slot, mark_unhealthy=unhealthy, reset_client=reset_client)

    async def ensure_session(
        self,
        slot: PodSlot,
        *,
        task_name: str,
        env_cfg_type: str | None = None,
        action_type: str = "joint",
        image_encoding: str = "jpeg",
        max_steps: int = 20,
    ) -> AsyncRpcEnv:
        """Connect to ``slot.url`` and reuse its active train session when config matches."""
        if slot.client is None:
            slot.client = AsyncRpcEnv(
                RpcConfig(
                    url=slot.url,
                    auth_token=self._auth_token,
                    request_timeout_s=self._request_timeout_s,
                    max_connect_attempts=2,
                    connect_retry_delay_s=0.2,
                )
            )
            await slot.client.connect()

        desired_key = (task_name, env_cfg_type, action_type, image_encoding)
        if slot.session_key != desired_key or not slot.client.session_id:
            if slot.client.session_id:
                try:
                    await slot.client.close_session()
                except SandboxError:
                    pass
            await slot.client.create_session(
                tasks=task_name,
                env_cfg_type=env_cfg_type,
                num_envs=1,
                terminate_on_success=True,
                action_type=action_type,
                image_encoding=image_encoding,
                max_steps=max_steps,
                force=True,
            )
            slot.session_key = desired_key
        return slot.client

    async def run_rollout(
        self,
        *,
        episode_idx: int,
        task_name: str,
        env_cfg_type: str | None = None,
        action_type: str = "joint",
        image_encoding: str = "jpeg",
        max_steps: int = 5,
        seed: int = 0,
        max_attempts: int = 3,
        policy_fn: Callable[[dict[str, Any], dict[str, Any] | None], Any]
        | Callable[[dict[str, Any], dict[str, Any] | None], Awaitable[Any]]
        | None = None,
        stats: PoolStats | None = None,
    ) -> RolloutOutcome:
        """Run one rollout with fault-classified retry & automatic Pod failover."""
        t0 = time.perf_counter()
        last_cls: ErrorClassification | None = None
        last_err: str | None = None
        last_url = ""

        for attempt in range(1, max(1, max_attempts) + 1):
            slot = await self.acquire()
            last_url = slot.url
            unhealthy = False
            reset_client = False
            try:
                env = await self.ensure_session(
                    slot,
                    task_name=task_name,
                    env_cfg_type=env_cfg_type,
                    action_type=action_type,
                    image_encoding=image_encoding,
                    max_steps=max_steps,
                )
                rst = await env.reset(seeds=[seed])
                obs = rst["observations"][0]
                schema = env.action_schema
                steps_run = 0

                for _ in range(max_steps):
                    action = (
                        await _maybe_await(policy_fn(obs, schema))
                        if policy_fn is not None
                        else _zero_action_from_schema(schema, obs)
                    )
                    step_res = await env.step([action])
                    steps_run += 1
                    obs = step_res["observations"][0]
                    if step_res["dones"][0]:
                        break

                fin = await env.finish()
                score = float((fin.get("scores") or [0.0])[0])
                goal_success = bool((fin.get("goal_success") or [False])[0])
                outcome = RolloutOutcome(
                    episode_idx=episode_idx,
                    pod_url=slot.url,
                    ok=True,
                    has_valid_reward=True,
                    score=score,
                    goal_success=goal_success,
                    steps=steps_run,
                    attempts=attempt,
                    wall_s=round(time.perf_counter() - t0, 4),
                )
                if stats is not None:
                    stats.total_rollouts += 1
                    stats.succeeded += 1
                    stats.outcomes.append(outcome)
                return outcome

            except Exception as exc:
                err_cls = classify_exception(exc)
                last_cls = err_cls
                last_err = str(exc)

                if err_cls.fault_owner == "policy":
                    if slot.client is not None and slot.client.session_id:
                        try:
                            await slot.client.abort(reason="policy_error")
                        except Exception:
                            reset_client = True
                    if stats is not None:
                        stats.policy_failures += 1
                    break

                reset_client = True
                if (
                    isinstance(exc, SandboxError)
                    and exc.code in (ErrorCode.SIMULATOR_CRASHED, ErrorCode.ENV_TIMEOUT)
                ) or err_cls.fault_owner == "infra":
                    unhealthy = True
                if stats is not None:
                    if err_cls.fault_owner == "infra":
                        stats.infra_retries += 1
                    else:
                        stats.sim_retries += 1
                if not err_cls.retryable or attempt >= max_attempts:
                    break
            finally:
                await self.release(
                    slot, mark_unhealthy=unhealthy, reset_client=reset_client
                )

        outcome = RolloutOutcome(
            episode_idx=episode_idx,
            pod_url=last_url,
            ok=False,
            has_valid_reward=False,
            attempts=max_attempts if (last_cls and last_cls.retryable) else 1,
            fault_owner=last_cls.fault_owner if last_cls else "sim",
            error_code=(
                last_cls.code.value
                if (last_cls and last_cls.code is not None)
                else None
            ),
            error=last_err,
            wall_s=round(time.perf_counter() - t0, 4),
        )
        if stats is not None:
            stats.total_rollouts += 1
            stats.dropped_invalid_reward += 1
            stats.outcomes.append(outcome)
        return outcome

    async def close(self) -> None:
        self._closed = True
        for handle in list(self._pending_requeues):
            handle.cancel()
        self._pending_requeues.clear()
        for slot in self._slots:
            if slot.client is not None:
                try:
                    if slot.client.session_id:
                        await slot.client.close_session()
                except Exception:
                    pass
                try:
                    await slot.client.close()
                except Exception:
                    pass
                slot.client = None
            slot.session_key = None

    async def __aenter__(self) -> AsyncPodPool:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


async def _maybe_await(val: Any) -> Any:
    if asyncio.iscoroutine(val) or isinstance(val, asyncio.Future):
        return await val
    return val


def _zero_action_from_schema(
    schema: dict[str, Any] | None, obs: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Build a valid hold/zero action from either Schema v2.0 ``fields`` or legacy ``keys``."""
    state = (obs.get("state") if isinstance(obs, dict) else None) or {}
    if not isinstance(schema, dict):
        return {"noop": 0.0}

    fields = schema.get("fields")
    if isinstance(fields, dict) and fields:
        action: dict[str, Any] = {}
        for key, fspec in fields.items():
            if not isinstance(fspec, dict):
                continue
            shape = fspec.get("shape")
            if isinstance(shape, (list, tuple)) and shape:
                dim = int(np.prod([int(s) for s in shape]))
            elif "dim" in fspec:
                dim = int(fspec["dim"])
            else:
                continue
            if key == "base_twist_b":
                action[key] = np.zeros(dim, dtype=np.float32)
                continue
            cur = state.get(key) if isinstance(state, dict) else None
            if cur is not None:
                arr = np.asarray(cur, dtype=np.float32).reshape(-1)
                if arr.size == dim:
                    action[key] = arr.copy()
                    continue
            vec = np.zeros(dim, dtype=np.float32)
            rep = fspec.get("representation")
            if rep in ("xyz_wxyz", "pos_quat_wxyz") and dim >= 7:
                vec[3] = 1.0
            elif rep == "xyz_xyzw" and dim >= 7:
                vec[6] = 1.0
            action[key] = vec
        if action:
            return action

    keys = schema.get("keys")
    if isinstance(keys, dict) and keys:
        action = {}
        fmap = fields if isinstance(fields, dict) else {}
        for key, dim in keys.items():
            vec = np.zeros(int(dim), dtype=np.float32)
            fspec = fmap.get(key)
            if isinstance(fspec, dict) and fspec.get("representation") in ("xyz_wxyz", "pos_quat_wxyz") and int(dim) >= 7:
                vec[3] = 1.0
            action[key] = vec
        return action

    return {"noop": 0.0}


__all__ = [
    "AsyncPodPool",
    "PodSlot",
    "PoolStats",
    "RolloutOutcome",
    "statefulset_pod_urls",
]
