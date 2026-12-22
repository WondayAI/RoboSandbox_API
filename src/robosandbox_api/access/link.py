"""A limited API for an initialized episode, independent of its transport."""

from __future__ import annotations

import threading

from ..base_env.doc import LINK_OPERATIONS, distinct_specs, render_doc
from ..base_env.errors import ErrorCode, SandboxError
from ..base_env.session import action_env_ids, select_env_ids, slot_ids
from ..base_env.types import (
    GetObsResult,
    TakeActionChunkResult,
    TakeActionResult,
    clone_data,
)
from ..data_format import robot_description
from .grants import SessionAuth
from .local import Local


class _Snapshot:
    def __init__(self, transport, initial):
        self._transport = transport
        self._data = initial
        self._lock = threading.Lock()
        self._closed = False

    def _check_open(self):
        if self._closed:
            raise SandboxError(ErrorCode.STALE_EPISODE, "session link closed")

    def _update(self, result):
        with self._lock:
            # A fixed episode cannot lose steps or reactivate a finished slot.
            for key in ("step_counts", "dones"):
                if any(new < old for new, old in zip(result[key], self._data[key])):
                    return result
            self._data["step_counts"] = list(result["step_counts"])
            self._data["dones"] = list(result["dones"])
        return result

    @property
    def num_envs(self):
        return len(self._data["observations"])

    @property
    def task_names(self):
        return tuple(self._data["task_names"])

    @property
    def instructions(self):
        return tuple(self._data["instructions"])

    @property
    def max_steps_per_env(self) -> list[int]:
        if "max_steps_per_env" in self._data:
            return list(self._data["max_steps_per_env"])
        return [spec["max_steps"] for spec in self._data["task_specs"]]

    @property
    def task_specs(self):
        return tuple(clone_data(self._data["task_specs"]))

    @property
    def action_spec(self):
        return clone_data(self._data["action_spec"])

    @property
    def step_counts(self):
        with self._lock:
            return list(self._data["step_counts"])

    @property
    def is_done(self):
        with self._lock:
            return all(self._data["dones"])

    @property
    def active_env_ids(self):
        with self._lock:
            return [i for i, done in enumerate(self._data["dones"]) if not done]

    def initial_obs(self, env_ids=None):
        """Copy the initial frames without an RPC."""
        self._check_open()
        ids = slot_ids(env_ids, self.num_envs)
        with self._lock:
            observations = self._data["observations"]
            return clone_data(
                observations if ids is None else [observations[i] for i in ids]
            )

    def _action_payload(self, value, env_ids, *, key="actions"):
        ids = action_env_ids(value, env_ids, self.num_envs)
        return {key: value} if ids is None else {key: value, "env_ids": ids}

    def get_robot_description(self, env_ids=None):
        """Describe selected robots from the specs this link may see."""
        self._check_open()
        specs = self._data["task_specs"]
        ids = list(range(len(specs))) if env_ids is None else select_env_ids(env_ids, len(specs))
        return [robot_description(specs[i]) for i in ids]

    def get_meta_info(self, env_ids=None):
        """Return public metadata for selected slots in this session link."""
        self._check_open()
        specs = self._data["task_specs"]
        ids = list(range(len(specs))) if env_ids is None else select_env_ids(env_ids, len(specs))
        return [clone_data(specs[i].get("metadata") or {}) for i in ids]

    def get_doc(self):
        """Explain the formats and the calls available on this link."""
        self._check_open()
        specs = self._data["task_specs"]
        with self._lock:
            cameras = [
                camera
                for obs in self._data["observations"]
                for camera in (obs.get("vision") or {}).values()
            ]
        # Document the camera fields this link's frames carry.
        sensors = {
            "supports_depth": any("depth" in camera for camera in cameras),
            "supports_camera_meta": any("intrinsics" in camera for camera in cameras),
        }
        return render_doc(
            capabilities=sensors,
            task_specs=distinct_specs(specs),
            robot=robot_description(specs[0]) if specs else None,
            operations=LINK_OPERATIONS,
            notes=self._data.get("doc_notes", ""),
        )


class SessionLink(_Snapshot):
    def _call(self, method, **payload):
        self._check_open()
        return self._transport.call(method, payload)

    def get_obs(self, env_ids=None) -> GetObsResult:
        return self._call("get_obs", env_ids=slot_ids(env_ids, self.num_envs))

    def take_action(self, actions, env_ids=None) -> TakeActionResult:
        return self._update(self._call("take_action", **self._action_payload(actions, env_ids)))

    def take_action_chunk(self, action_chunks, env_ids=None) -> TakeActionChunkResult:
        return self._update(
            self._call("take_action_chunk", **self._action_payload(action_chunks, env_ids, key="action_chunks"))
        )

    def recover_action(self, request_id: str) -> TakeActionResult | TakeActionChunkResult:
        return self._update(self._call("recover_action", request_id=request_id))

    def cancel_chunk(self, env_ids=None):
        return self._call("cancel_chunk", env_ids=slot_ids(env_ids, self.num_envs))

    def close(self):
        if not self._closed:
            self._closed = True
            self._transport.close()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()


class AsyncSessionLink(_Snapshot):
    async def _call(self, method, *, on_result=None, **payload):
        self._check_open()
        if on_result is None:
            return await self._transport.call_async(method, payload)
        return await self._transport.call_async(method, payload, on_result=on_result)

    async def get_obs(self, env_ids=None) -> GetObsResult:
        return await self._call("get_obs", env_ids=slot_ids(env_ids, self.num_envs))

    async def take_action(self, actions, env_ids=None) -> TakeActionResult:
        return self._update(
            await self._call(
                "take_action", on_result=self._update, **self._action_payload(actions, env_ids)
            )
        )

    async def take_action_chunk(self, action_chunks, env_ids=None) -> TakeActionChunkResult:
        return self._update(
            await self._call(
                "take_action_chunk",
                on_result=self._update,
                **self._action_payload(action_chunks, env_ids, key="action_chunks"),
            )
        )

    async def recover_action(self, request_id: str) -> TakeActionResult | TakeActionChunkResult:
        return self._update(await self._call("recover_action", request_id=request_id))

    async def cancel_chunk(self, env_ids=None):
        return await self._call("cancel_chunk", env_ids=slot_ids(env_ids, self.num_envs))

    async def close(self):
        if not self._closed:
            self._closed = True
            await self._transport.close_async()

    async def __aenter__(self):
        self._check_open()
        return self

    async def __aexit__(self, *exc):
        await self.close()


def _transport(env, auth, sensors, asynchronous):
    if (env is None) == (auth is None):
        raise ValueError("provide exactly one of env or auth")
    if env is not None:
        return Local(env, sensors)
    if not isinstance(auth, SessionAuth) or not auth.token or sensors is not None:
        raise ValueError("a SessionAuth binds both the target and visible sensors")
    from .rpc import Remote

    return Remote(auth, asynchronous=asynchronous)


def link_session(*, env=None, auth: SessionAuth | None = None, sensors=None) -> SessionLink:
    transport = _transport(env, auth, sensors, False)
    try:
        return SessionLink(transport, transport.connect())
    except BaseException:
        transport.close()
        raise


async def link_session_async(
    *, env=None, auth: SessionAuth | None = None, sensors=None
) -> AsyncSessionLink:
    transport = _transport(env, auth, sensors, True)
    try:
        initial = await transport.open()
        return AsyncSessionLink(transport, initial)
    except BaseException:
        await transport.close_async()
        raise
