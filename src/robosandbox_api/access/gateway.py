"""Short checks around dispatch. No simulation call holds an authorization lock."""

from __future__ import annotations

from time import monotonic
from uuid import uuid4

from ..base_env.errors import ErrorCode, SandboxError
from ..base_env.observations import sensor_options
from ..base_env.session import Episode, SessionState
from .policy import OPERATIONS, ObservationPolicy, initial_data, public_error, public_result


def denied() -> SandboxError:
    return SandboxError(ErrorCode.UNAUTHORIZED, "session access denied")


class SessionGateway:
    def __init__(
        self, state: SessionState, episode: Episode, sensors=None, *, deadline: float = float("inf")
    ):
        self._state = state
        self.session_id = episode.session_id
        self.batch_id = episode.batch_id
        self.generation = episode.generation
        self.grant_id = uuid4().hex
        self.deadline = deadline
        self.revoked = False
        self.sensors = sensor_options(sensors)
        config = episode.config
        self._policy = ObservationPolicy(config)
        if config.get("auto_reset", False) or config.get("terminate_on_success", True):
            raise SandboxError(
                ErrorCode.UNSUPPORTED_OPERATION,
                "exam links require fixed-length episodes without auto-reset",
            )
        captured = sensor_options(config.get("sensors"))
        for name, enabled in self.sensors.items():
            if enabled and not captured[name]:
                raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "sensor was not enabled")
        if not episode.num_envs:
            raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, "no current observation")

    def check(self) -> Episode:
        if self.revoked or monotonic() >= self.deadline:
            raise denied()
        return self._state.require(self.generation)

    def authorize(self, method, *, env_ids=None):
        episode = self.check()
        if method not in OPERATIONS:
            raise denied()
        if env_ids is not None:
            n = episode.num_envs
            if not isinstance(env_ids, (list, tuple)) or any(
                type(i) is not int or not 0 <= i < n for i in env_ids
            ):
                raise denied()

    def authorize_request(self, frame):
        self.check()
        if frame.message_type in ("hello", "health", "close"):
            return
        for name in ("session_id", "batch_id"):
            required = getattr(self, name)
            if (
                getattr(frame, name) not in (None, required)
                or frame.payload.get(name, required) != required
            ):
                raise denied()
            setattr(frame, name, required)
        if frame.message_type != "heartbeat":
            self.authorize(frame.message_type, env_ids=frame.payload.get("env_ids"))

    def snapshot(self, data=None):
        episode = self.check()
        snapshot = episode.snapshot if data is None else data
        return initial_data(snapshot, episode.config, self.sensors, self._policy)

    def error(self, exc: SandboxError) -> SandboxError:
        return public_error(exc, self._policy)

    def project(self, data, *, env_ids=None):
        self.check()
        return public_result(data, self.sensors, self._policy, env_ids=env_ids)
