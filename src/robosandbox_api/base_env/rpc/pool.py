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
import inspect
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from robosandbox_api.base_env.errors import (
    Diagnostic,
    ErrorClassification,
    ErrorCode,
    SandboxError,
    ServerRestartedError,
    classify_exception,
    raise_for_sim_crash,
)
from robosandbox_api.base_env.rpc.client import AsyncRpcEnv, RpcConfig
from robosandbox_api.base_env.session import check_score, invalid_provider_result
from robosandbox_api.base_env.types import clone_data
from robosandbox_api.data_format import hold_action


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
    session_key: tuple[str, str | None, str, int] | None = None
    unhealthy_until: float = 0.0
    consecutive_failures: int = 0
    _session_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, init=False, repr=False, compare=False
    )
    # SessionState.create publishes a fresh config even if a provider recycles
    # the same session ID. A lease holder can also replace the session directly.
    _session_config: Mapping[str, Any] | None = field(default=None, init=False, repr=False, compare=False)
    _pending_close: AsyncRpcEnv | None = field(default=None, init=False, repr=False, compare=False)

    def _detach(self) -> AsyncRpcEnv | None:
        client = self.client or self._pending_close
        self.client = self._pending_close = None
        self.session_key = None
        self._session_config = None
        return client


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
    source: str | None = None
    write_state: str | None = None
    request_id: str | None = None
    info: list[Diagnostic] = field(default_factory=list)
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
    retained_episodes: int = 0
    pending: int = 0
    diagnostics: int = 0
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
        async_env_cls: type[AsyncRpcEnv] = AsyncRpcEnv,
    ) -> None:
        if not urls:
            raise ValueError("AsyncPodPool requires at least one Pod URL")
        self._auth_token = auth_token
        self._request_timeout_s = float(request_timeout_s)
        self._quarantine_s = float(quarantine_s)
        self._async_env_cls = async_env_cls
        self._slots: list[PodSlot] = []
        seen: set[tuple[str, str, int | None, str, str]] = set()
        for raw_url in urls:
            url = raw_url.strip()
            if not url:
                continue
            parts = urlsplit(url)
            scheme = parts.scheme.lower()
            port = parts.port or (443 if scheme == "wss" else 80 if scheme == "ws" else None)
            key = (
                scheme,
                (parts.hostname or "").lower(),
                port,
                parts.path.rstrip("/"),
                parts.query,
            )
            if key in seen:
                raise ValueError(
                    f"AsyncPodPool requires unique Pod URLs (duplicate: {url!r})"
                )
            seen.add(key)
            self._slots.append(PodSlot(url=url))
        if not self._slots:
            raise ValueError("AsyncPodPool received no non-empty Pod URLs")
        self._queue: asyncio.Queue[PodSlot | None] = asyncio.Queue()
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
        async_env_cls: type[AsyncRpcEnv] = AsyncRpcEnv,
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
            async_env_cls=async_env_cls,
        )

    @property
    def size(self) -> int:
        return len(self._slots)

    @property
    def urls(self) -> tuple[str, ...]:
        return tuple(s.url for s in self._slots)

    async def acquire(self) -> PodSlot:
        """Borrow one healthy Pod lease exclusively (quarantined Pods wait off-queue)."""
        while not self._closed:
            slot = await self._queue.get()
            if slot is None or self._closed:
                # Pass the shutdown signal on to other blocked borrowers.
                self._queue.put_nowait(None)
                break
            now = time.monotonic()
            if slot.unhealthy_until <= now:
                return slot
            # Defensive fallback if a slot was placed early: defer until quarantine expires.
            delay = slot.unhealthy_until - now
            self._schedule_requeue(slot, delay)
        raise RuntimeError("AsyncPodPool is closed")

    def _schedule_requeue(self, slot: PodSlot, delay_s: float) -> None:
        if self._closed:
            return
        if delay_s <= 0.0:
            self._queue.put_nowait(slot)
            return

        def _put_back() -> None:
            self._pending_requeues.discard(handle)
            if not self._closed:
                self._queue.put_nowait(slot)

        handle = asyncio.get_running_loop().call_later(delay_s, _put_back)
        self._pending_requeues.add(handle)

    async def release(
        self,
        slot: PodSlot,
        *,
        mark_unhealthy: bool = False,
        reset_client: bool = False,
    ) -> None:
        """Return a Pod lease to the pool, deferring quarantined Pods off-queue."""
        try:
            if reset_client or mark_unhealthy or self._closed:
                await _complete_before_cancel(_close_slot(slot))
        finally:
            if mark_unhealthy:
                slot.consecutive_failures += 1
                backoff = min(self._quarantine_s * slot.consecutive_failures, 60.0)
                slot.unhealthy_until = time.monotonic() + backoff
            else:
                slot.consecutive_failures = 0
                slot.unhealthy_until = 0.0
                backoff = 0.0
            self._schedule_requeue(slot, backoff)

    @asynccontextmanager
    async def lease(self) -> AsyncIterator[PodSlot]:
        """Borrow a :class:`PodSlot` exclusively and automatically release / quarantine on error."""
        slot = await self.acquire()
        unhealthy = False
        completed = False
        try:
            yield slot
            completed = True
        except Exception as exc:
            completed = _can_continue(slot, exc)
            unhealthy = not completed and _needs_quarantine(classify_exception(exc))
            raise
        finally:
            await self.release(slot, mark_unhealthy=unhealthy, reset_client=not completed)

    async def ensure_session(
        self,
        slot: PodSlot,
        *,
        task_name: str,
        env_cfg_type: str | None = None,
        image_encoding: str = "jpeg",
        max_steps: int = 20,
    ) -> AsyncRpcEnv:
        """Connect to ``slot.url`` and reuse its active train session when config matches."""
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        async with slot._session_lock:
            if slot.client is not None:
                slot.client._require_confirmed_actions(slot.client.session_id)
            if self._closed:
                raise RuntimeError("AsyncPodPool is closed")
            desired_key = (task_name, env_cfg_type, image_encoding, max_steps)
            if (
                slot.client is not None and slot.client.session_id and slot.client.is_connected
                and slot.session_key == desired_key
                and slot._session_config is slot.client._session.config
            ):
                return slot.client

            # A caller can catch errors inside lease(). Retire the old binding
            # before the first await and publish only a verified replacement.
            client = slot._detach()
            if client is not None and client.session_id:
                try:
                    reusable = await _complete_before_cancel(_release_session(client, attempts=2))
                except BaseException:
                    if client.session_id:
                        slot._pending_close = client
                    with suppress(Exception):
                        await client.close()
                    raise
                if not reusable:
                    await client.close()
                    client = None
            elif client is not None and not client.is_connected:
                await client.close()
                client = None
            if client is None:
                client = self._async_env_cls(
                    RpcConfig(
                        url=slot.url,
                        auth_token=self._auth_token,
                        request_timeout_s=self._request_timeout_s,
                        max_connect_attempts=2,
                        connect_retry_delay_s=0.2,
                    )
                )
            try:
                if not client.is_connected:
                    await client.connect()
                await _complete_before_cancel(
                    client.create_session(
                        tasks=task_name,
                        env_cfg_type=env_cfg_type,
                        num_envs=1,
                        terminate_on_success=True,
                        image_encoding=image_encoding,
                        max_steps=max_steps,
                    )
                )
                specs = client.task_specs
                if len(specs) != 1 or specs[0].get("task_name") != task_name:
                    raise invalid_provider_result(f"expected one slot for task {task_name!r}")
                profile = specs[0].get("env_cfg_type")
                if env_cfg_type is not None and profile is not None and (
                    not isinstance(profile, str)
                    or profile.casefold().replace("-", "_") != env_cfg_type.casefold().replace("-", "_")
                ):
                    raise invalid_provider_result(f"requested robot {env_cfg_type!r}, provider resolved {profile!r}")
                if self._closed:
                    raise RuntimeError("AsyncPodPool is closed")
            except BaseException:
                await _complete_before_cancel(_close_client(slot, client))
                raise

            slot.client = client
            slot._session_config = client._session.config
            slot.session_key = desired_key
            return client

    async def run_rollout(
        self,
        *,
        episode_idx: int,
        task_name: str,
        env_cfg_type: str | None = None,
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

        infra_retries = sim_retries = 0
        for attempt in range(1, max(1, max_attempts) + 1):
            slot = await self.acquire()
            outcome = RolloutOutcome(
                episode_idx=episode_idx, pod_url=slot.url, ok=False, has_valid_reward=False, attempts=attempt
            )
            unhealthy = retained = False
            try:
                env = await self.ensure_session(
                    slot,
                    task_name=task_name,
                    env_cfg_type=env_cfg_type,
                    image_encoding=image_encoding,
                    max_steps=max_steps,
                )
                outcome.score, outcome.goal_success, outcome.steps = await _run_episode(
                    env, seed, max_steps, policy_fn, outcome.info
                )
                outcome.ok = outcome.has_valid_reward = True
                break
            except Exception as exc:
                error = classify_exception(exc)
                outcome.fault_owner = error.fault_owner
                outcome.error_code = error.code.value if error.code is not None else None
                outcome.error = str(exc)
                if isinstance(exc, SandboxError):
                    outcome.source = exc.source
                    outcome.write_state = exc.write_state
                    outcome.request_id = exc.details.get("request_id")
                retained = _can_continue(slot, exc)
                if retained:
                    break
                unhealthy = _needs_quarantine(error)
                if outcome.write_state == "pending" or not error.retryable or attempt >= max_attempts:
                    break
                if error.fault_owner == "infra":
                    infra_retries += 1
                else:
                    sim_retries += 1
            finally:
                try:
                    await self.release(slot, mark_unhealthy=unhealthy, reset_client=not (outcome.ok or retained))
                except (SandboxError, ConnectionError, OSError):
                    # A hung or crashed Pod may refuse close_session() right now.
                    # _close_client kept _pending_close and release() quarantined it;
                    # allow failover to a healthy Pod rather than aborting the rollout.
                    if outcome.ok:
                        raise

        # Reporting failures must never trigger another rollout.
        outcome.wall_s = round(time.perf_counter() - t0, 4)
        if stats is not None:
            stats.outcomes.append(outcome)
            stats.total_rollouts += 1
            stats.infra_retries += infra_retries
            stats.sim_retries += sim_retries
            stats.diagnostics += len(outcome.info)
            stats.retained_episodes += int(retained)
            if outcome.write_state == "pending":
                stats.pending += 1
            elif outcome.ok:
                stats.succeeded += 1
            else:
                stats.dropped_invalid_reward += 1
                if outcome.fault_owner == "policy":
                    stats.policy_failures += 1
        return outcome

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put_nowait(None)
        for handle in list(self._pending_requeues):
            handle.cancel()
        self._pending_requeues.clear()
        results = await _complete_before_cancel(
            asyncio.gather(*(_close_slot(slot) for slot in self._slots), return_exceptions=True)
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def __aenter__(self) -> AsyncPodPool:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


def _can_continue(slot: PodSlot, exc: Exception) -> bool:
    return (isinstance(exc, SandboxError) and slot.client is not None
            and (exc.write_state == "pending" or (exc.write_state != "lost" and slot.client._session.current is not None)))


def _needs_quarantine(error: ErrorClassification) -> bool:
    return error.fault_owner == "infra" or (
        error.fault_owner == "sim" and error.code in (ErrorCode.SIMULATOR_CRASHED, ErrorCode.ENV_TIMEOUT)
    )


async def _complete_before_cancel(operation: Awaitable[Any]) -> Any:
    # Don't lose a newly allocated session ID or requeue a slot halfway through cleanup.
    task = asyncio.ensure_future(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(Exception):
            await task
        raise


async def _close_slot(slot: PodSlot) -> None:
    async with slot._session_lock:
        client = slot._detach()
        if client is not None:
            await _close_client(slot, client)


async def _release_session(client: AsyncRpcEnv, *, attempts: int = 1) -> bool:
    """Close any previous reservation on ``client``. Return False if the server restarted."""
    for attempt in range(attempts):
        if not client.session_id:
            return True
        try:
            if not client.is_connected:
                await client.connect()
            if (await client.close_session()).get("ok", True) is not True:
                raise invalid_provider_result("provider did not confirm session close")
            return True
        except ServerRestartedError:
            return False
        except (SandboxError, ConnectionError, OSError) as exc:
            if isinstance(exc, SandboxError) and exc.code == ErrorCode.SESSION_NOT_FOUND:
                if client.session_id:
                    client._clear_session()
                return True
            if attempt + 1 >= attempts:
                raise
    return True


async def _close_client(slot: PodSlot, client: AsyncRpcEnv) -> None:
    try:
        # Retry only the original reservation. A recycled ID belongs to someone else.
        await _release_session(client, attempts=2)
    except BaseException:
        # Retain the original session generation for cleanup, never for reuse.
        if client.session_id:
            slot._pending_close = client
        raise
    finally:
        await client.close()


def _single(result: Mapping[str, Any], key: str, kind: type) -> Any:
    """Read one typed slot without treating boolean flags as step counts."""
    values = result.get(key)
    if not isinstance(values, list) or len(values) != 1 or type(values[0]) is not kind:
        raise invalid_provider_result(f"expected one {kind.__name__} in {key}")
    return values[0]


async def _run_episode(
    env: AsyncRpcEnv,
    seed: int,
    max_steps: int,
    policy_fn: Callable[[dict[str, Any], dict[str, Any] | None], Any] | None,
    info: list[Diagnostic],
) -> tuple[float, bool, int]:
    reset = await env.reset(seeds=[seed])
    limit = _single(reset, "max_steps_per_env", int)
    if limit < 1:
        raise invalid_provider_result("reset must report one positive step limit")

    # Either limit can stop the loop. Only a confirmed terminal step earns a reward.
    for steps in range(1, min(max_steps, limit) + 1):
        snapshot = await env.get_obs()
        if _single(snapshot, "dones", bool) or _single(snapshot, "step_counts", int) != steps - 1:
            raise invalid_provider_result("expected an active slot at the previous control step")
        obs = snapshot["observations"][0]
        if policy_fn is None:
            state_spec = (env.task_specs[0].get("metadata") or {}).get("state_spec") if env.task_specs else None
            action = _default_action(env.action_spec, obs, state_spec=state_spec)
        else:
            try:
                action = policy_fn(obs, clone_data(env.action_spec))
                if inspect.isawaitable(action):
                    action = await action
            except Exception as exc:
                raise SandboxError(ErrorCode.INVALID_ACTION, f"policy failed: {exc}") from exc
        step = await env.take_action([action])
        info.extend(step.get("info", ()))
        if not _single(step, "executed", bool) or _single(step, "step_counts", int) != steps:
            raise invalid_provider_result("expected one executed step and a matching step count")
        if _single(step, "dones", bool):
            break
    else:
        raise invalid_provider_result("step limit reached without a terminal state")

    fin = await env.finish()
    check_score(fin, 1, final=True)
    raise_for_sim_crash(fin)
    summary = fin["summary"]
    if (
        fin["dones"] != [True]
        or fin["step_counts"] != [steps]
        or type(summary.get("valid_count", 1)) is not int
        or summary.get("valid_count", 1) != 1
        or summary.get("invalid_env_ids", []) != []
    ):
        raise invalid_provider_result("finish did not confirm a valid, completed rollout")
    return fin["scores"][0], fin["goal_success"][0], steps


def _default_action(
    spec: dict[str, Any] | None,
    obs: dict[str, Any] | None = None,
    *,
    state_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Hold each absolute field at its reading, with zero targets where a reading is missing."""
    if not spec:
        raise SandboxError(
            ErrorCode.INVALID_ACTION, "the session declares no action_spec; pass policy_fn"
        )
    action = hold_action(obs or {}, spec, fill_missing=True)
    if isinstance(state_spec, Mapping):
        for part, fields in action.items():
            if "joint_state" not in fields:
                continue
            target = (spec.get(part) or {}).get("joint_state") or {}
            names = ((state_spec.get(part) or {}).get("joint_state") or {}).get("names")
            if (
                target.get("mode", "absolute") == "absolute"
                and names
                and target.get("names")
                and list(names) != list(target["names"])
            ):
                raise SandboxError(
                    ErrorCode.INVALID_ACTION,
                    f"inconsistent state and action joint order for {part}; pass policy_fn",
                )
    return action


__all__ = [
    "AsyncPodPool",
    "PodSlot",
    "PoolStats",
    "RolloutOutcome",
    "statefulset_pod_urls",
]
