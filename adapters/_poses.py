"""Rigid transforms of poses ``[x, y, z, qw, qx, qy, qz]`` for the adapters.

Quaternions need not be normalized on input. Returned poses carry unit
quaternions.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def quat_matrix(quat_wxyz: Any) -> np.ndarray:
    """The 3x3 rotation of a ``[qw, qx, qy, qz]`` quaternion."""
    w, x, y, z = _unit(quat_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def pose_matrix(pose: Any) -> np.ndarray:
    """The 4x4 transform of a pose."""
    pose = np.asarray(pose, dtype=np.float64).reshape(7)
    matrix = np.eye(4)
    matrix[:3, :3] = quat_matrix(pose[3:])
    matrix[:3, 3] = pose[:3]
    return matrix


def compose_poses(first: Any, second: Any) -> np.ndarray:
    """Express ``second``, a pose in the frame of ``first``, in the frame ``first`` is given in."""
    a = np.asarray(first, dtype=np.float64).reshape(7)
    b = np.asarray(second, dtype=np.float64).reshape(7)
    w1, x1, y1, z1 = _unit(a[3:])
    w2, x2, y2, z2 = _unit(b[3:])
    quat = [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
    return np.concatenate([a[:3] + quat_matrix(a[3:]) @ b[:3], _unit(quat)])


def invert_pose(pose: Any) -> np.ndarray:
    """The pose of the outer frame seen from ``pose``."""
    pose = np.asarray(pose, dtype=np.float64).reshape(7)
    w, x, y, z = _unit(pose[3:])
    inverse = np.array([w, -x, -y, -z])
    return np.concatenate([-(quat_matrix(inverse) @ pose[:3]), inverse])


def _unit(quat: Any) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    return quat / np.linalg.norm(quat)
