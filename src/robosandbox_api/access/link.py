"""A limited API for an initialized episode, independent of its transport."""

from __future__ import annotations

import threading

from ..base_env.doc import LINK_OPERATIONS, distinct_specs, render_doc
from ..base_env.errors import ErrorCode, SandboxError
from ..base_env.types import clone_data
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
            for key in ("observations", "dones", "step_counts"):
                if key in result:
                    self._data[key] = clone_data(result[key])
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
    def task_specs(self):
        return tuple(clone_data(self._data["task_specs"]))

    @property
    def action_type(self):
        return self._data["action_type"]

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

    def get_obs(self, env_ids=None):
        """Copy the last delivered public observations without an RPC."""
        self._check_open()
        with self._lock:
            observations = self._data["observations"]
            return clone_data(
                observations if env_ids is None else [observations[i] for i in env_ids]
            )

    def get_robot_description(self, slot=0):
        """Describe the robot of one slot from the specs this link may see."""
        self._check_open()
        specs = self._data["task_specs"]
        return robot_description(specs[slot] if specs else {})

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
        )


class SessionLink(_Snapshot):
    def _call(self, method, **payload):
        self._check_open()
        return self._transport.call(method, payload)

    def observe(self, env_ids=None):
        return self._call("observe", env_ids=env_ids)

    def step(self, actions):
        return self._update(self._call("step", actions=actions))

    def step_chunk(self, action_chunks, *, return_intermediate_obs=False):
        return self._update(
            self._call(
                "step_chunk",
                action_chunks=action_chunks,
                return_intermediate_obs=return_intermediate_obs,
            )
        )

    def cancel_chunk(self):
        return self._call("cancel_chunk")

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
    async def _call(self, method, **payload):
        self._check_open()
        return await self._transport.call_async(method, payload)

    async def observe(self, env_ids=None):
        return await self._call("observe", env_ids=env_ids)

    async def step(self, actions):
        return self._update(await self._call("step", actions=actions))

    async def step_chunk(self, action_chunks, *, return_intermediate_obs=False):
        return self._update(
            await self._call(
                "step_chunk",
                action_chunks=action_chunks,
                return_intermediate_obs=return_intermediate_obs,
            )
        )

    async def cancel_chunk(self):
        return await self._call("cancel_chunk")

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
