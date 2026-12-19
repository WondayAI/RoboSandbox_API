"""Build and walk ``state_spec`` and ``action_spec``.

A spec mirrors the data paths: ``state_spec["left_arm"]["joint_state"]``
describes ``state/left_arm/joint_state``. Providers declare fields with the
builders below, and every helper visits fields in declaration order.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from math import prod
from typing import Any

import numpy as np

from .types import ActionFieldSpec, ActionMode, DataSource
from .vocabulary import ACTION_MODES, DATA_SOURCES, FRAMES, POSE_NAMES

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def field_spec(
    shape: int | Sequence[int],
    *,
    dtype: str = "float64",
    unit: str | None = None,
    frame: str | None = None,
    reference_link: str | None = None,
    source: DataSource | None = None,
    names: Sequence[str] | None = None,
    bounds: Sequence[float] | Sequence[Sequence[float]] | None = None,
    description: str | None = None,
    privileged: bool | None = None,
    mode: ActionMode | None = None,
) -> ActionFieldSpec:
    """Describe one field, omitting attributes that are not given.

    ``reference_link`` names the link a ``base``-frame value is measured from
    when it is not ``robot_spec.base_link``.
    """
    dims = [int(shape)] if isinstance(shape, (int, np.integer)) else [int(d) for d in shape]
    if not dims or any(d <= 0 for d in dims):
        raise ValueError(f"field shape must contain positive dimensions, got {shape!r}")
    if frame is not None and frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")
    if source is not None and source not in DATA_SOURCES:
        raise ValueError(f"source must be one of {DATA_SOURCES}, got {source!r}")
    if mode is not None and mode not in ACTION_MODES:
        raise ValueError(f"mode must be one of {ACTION_MODES}, got {mode!r}")
    if names is not None and len(names) != prod(dims):
        raise ValueError(f"{len(names)} names do not match shape {dims}")
    optional = {
        "unit": unit,
        "frame": frame,
        "reference_link": reference_link,
        "source": source,
        "names": list(names) if names is not None else None,
        "bounds": _plain(bounds),
        "description": description,
        "privileged": privileged,
        "mode": mode,
    }
    spec: dict[str, Any] = {"shape": dims, "dtype": dtype}
    spec.update({key: value for key, value in optional.items() if value is not None})
    return spec  # type: ignore[return-value]


def joint_spec(
    names: Sequence[str],
    *,
    unit: str = "rad",
    source: DataSource | None = None,
    bounds: Sequence[float] | Sequence[Sequence[float]] | None = None,
    mode: ActionMode | None = None,
    description: str | None = None,
) -> ActionFieldSpec:
    """A ``joint_state`` vector in the order of ``names``."""
    return field_spec(
        len(names), unit=unit, source=source, names=names, bounds=bounds, mode=mode,
        description=description,
    )


def pose_spec(
    frame: str,
    *,
    reference_link: str | None = None,
    source: DataSource | None = None,
    mode: ActionMode | None = None,
    description: str | None = None,
) -> ActionFieldSpec:
    """A ``[x, y, z, qw, qx, qy, qz]`` pose in ``frame`` with translation in m."""
    return field_spec(
        len(POSE_NAMES), unit="m", frame=frame, reference_link=reference_link, source=source,
        mode=mode, names=POSE_NAMES, description=description,
    )


def gripper_spec(
    *,
    source: DataSource | None = None,
    mode: ActionMode | None = None,
    description: str = "Gripper opening: 0 closed, 1 fully open.",
) -> ActionFieldSpec:
    """A one-value gripper ``joint_state`` normalized to ``[0, 1]``."""
    return field_spec(
        1, unit="normalized", bounds=(0.0, 1.0), source=source, mode=mode, names=("opening",),
        description=description,
    )


# ---------------------------------------------------------------------------
# Traversal
# ---------------------------------------------------------------------------


def iter_fields(
    spec: Mapping[str, Mapping[str, Any]] | None,
) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    """Yield ``(part, field, field_spec)`` in declaration order."""
    for part, fields in (spec or {}).items():
        if isinstance(fields, Mapping):
            for name, field in fields.items():
                if isinstance(field, Mapping):
                    yield str(part), str(name), field


def spec_paths(spec: Mapping[str, Mapping[str, Any]] | None) -> list[str]:
    """``part/field`` of every declared field, in declaration order."""
    return [f"{part}/{name}" for part, name, _ in iter_fields(spec)]


def field_shape(field: Mapping[str, Any]) -> list[int]:
    """The declared shape of one value, ``[1]`` when the spec omits it."""
    return [int(d) for d in field.get("shape") or [1]]


def field_size(field: Mapping[str, Any]) -> int:
    """Number of scalars in one value of the field."""
    return prod(field_shape(field))


def get_field(data: Mapping[str, Any], path: str) -> Any:
    """Read a ``/``-separated path such as ``state/left_arm/joint_state``; ``None`` if absent."""
    node: Any = data
    for key in path.strip("/").split("/"):
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node


def _plain(value: Any) -> Any:
    """Nested lists of floats for JSON and msgpack."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return float(value) if isinstance(value, (int, float, np.number)) else value
