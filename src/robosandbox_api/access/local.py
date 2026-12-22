"""Same-process guard against accidental use of the control API."""

from __future__ import annotations

import asyncio
import inspect
import threading
import weakref
from uuid import uuid4

from ..base_env.errors import ErrorCode, SandboxError
from ..base_env.session import cancel_before_exec, expected_episode, late_action_result
from .gateway import SessionGateway


# A handle carries no backend, bound method, control connection or raw snapshot.
_bindings: dict[str, tuple[weakref.ReferenceType, SessionGateway]] = {}


class Local:
    def __init__(self, env, sensors):
        state = env._session
        gateway = SessionGateway(state, state.require(), sensors)
        self._pending: set[str] = set()
        self.key = uuid4().hex
        _bindings[self.key] = (weakref.ref(env), gateway)
        weakref.finalize(self, _bindings.pop, self.key, None)

    def _binding(self):
        ref, gate = _bindings[self.key]
        env = ref()
        if env is None:
            raise SandboxError(ErrorCode.STALE_EPISODE, "environment released")
        return env, gate

    def connect(self):
        env, gate = self._binding()
        read = getattr(env, "_session_snapshot", None)
        if inspect.iscoroutinefunction(read):
            raise TypeError("use link_session_async with an asynchronous environment")
        return gate.snapshot(read(gate.generation) if read else None)

    async def open(self):
        env, gate = self._binding()
        read = getattr(env, "_session_snapshot", None)
        if inspect.iscoroutinefunction(read):
            return gate.snapshot(await read(gate.generation))
        return await asyncio.to_thread(self.connect)

    def _prepare(self, method, payload):
        env, gate = self._binding()
        if isinstance(payload.get("env_ids"), list):
            payload["env_ids"] = tuple(payload["env_ids"])
        if method == "recover_action":
            gate.check()
            if payload["request_id"] not in self._pending:
                raise SandboxError(ErrorCode.INVALID_FRAME, "unknown action request")
            return gate, env.recover_action, payload
        gate.authorize(method, env_ids=payload.get("env_ids"))
        return (
            gate,
            getattr(env, method),
            dict(payload, session_id=gate.session_id, batch_id=gate.batch_id),
        )

    def _public_error(self, gate, exc):
        public = gate.error(exc)
        if request_id := exc.pending_action_id:
            self._pending.add(request_id)
            public.details["request_id"] = request_id
        return public

    def call(self, method, payload):
        gate, fn, params = self._prepare(method, payload)
        token = expected_episode.set(gate.generation)
        try:
            ids = params.get("env_ids") if method == "get_obs" else None
            result = fn(**params)
            if method == "recover_action":
                self._pending.discard(params["request_id"])
            return gate.project(result, env_ids=ids)
        except SandboxError as exc:
            raise self._public_error(gate, exc) from None
        finally:
            expected_episode.reset(token)

    async def call_async(self, method, payload, *, on_result=None):
        gate, fn, params = self._prepare(method, payload)
        if not inspect.iscoroutinefunction(fn):
            cancelled = threading.Event()
            loop = asyncio.get_running_loop()

            def run():
                if cancelled.is_set():
                    return None
                cancel_token = cancel_before_exec.set(cancelled)
                try:
                    result = self.call(method, payload)
                except SandboxError:
                    if cancelled.is_set():
                        return None
                    raise
                finally:
                    cancel_before_exec.reset(cancel_token)
                if cancelled.is_set() and on_result is not None:
                    try:
                        loop.call_soon_threadsafe(on_result, result)
                    except RuntimeError:
                        pass
                return result

            try:
                return await asyncio.to_thread(run)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        token = expected_episode.set(gate.generation)
        ids = params.get("env_ids") if method == "get_obs" else None
        late_token = None
        if on_result is not None:
            late_token = late_action_result.set(
                lambda raw: on_result(gate.project(raw, env_ids=ids))
            )
        try:
            result = await fn(**params)
            if method == "recover_action":
                self._pending.discard(params["request_id"])
            return gate.project(result, env_ids=ids)
        except SandboxError as exc:
            raise self._public_error(gate, exc) from None
        finally:
            if late_token is not None:
                late_action_result.reset(late_token)
            expected_episode.reset(token)

    def close(self):
        _bindings.pop(self.key, None)

    async def close_async(self):
        self.close()
