"""Sensor capture options. Visibility on a shared connection is decided separately."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .errors import ErrorCode, SandboxError


@dataclass(frozen=True)
class SensorConfig:
    calibration: bool = False
    depth: bool = False


def sensor_options(
    sensors: SensorConfig | Mapping[str, bool] | None,
    capabilities: Mapping[str, Any] | None = None,
) -> dict[str, bool]:
    if isinstance(sensors, Mapping):
        try:
            sensors = SensorConfig(**sensors)
        except TypeError as exc:
            raise SandboxError(ErrorCode.INVALID_FRAME, "invalid sensor options") from exc
    if sensors is None:
        sensors = SensorConfig()
    if not isinstance(sensors, SensorConfig) or not all(
        isinstance(v, bool) for v in asdict(sensors).values()
    ):
        raise SandboxError(ErrorCode.INVALID_FRAME, "sensor options must be boolean")
    if capabilities is not None:
        for key, flag in (("depth", "supports_depth"), ("calibration", "supports_camera_meta")):
            if getattr(sensors, key) and not capabilities.get(flag):
                raise SandboxError(ErrorCode.UNSUPPORTED_OPERATION, f"unsupported sensor: {key}")
    return asdict(sensors)
