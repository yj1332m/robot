"""Common interface and data types for VR input backends.

A backend is responsible for talking to one brand of VR headset/controller or
gamepad and turning its native data into a normalized :class:`VrState`.

Backends are polled from the ROS node's timer (``poll(now, dt)``), so they
should never block.  This keeps everything on the rclpy executor thread and
makes backends easy to test.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Optional

import numpy as np


@dataclass
class ControllerState:
    """Normalized state of one controller (left or right hand).

    Pose is in the VR tracking frame (by default OpenXR/OpenVR convention:
    x right, y up, -z forward).
    """

    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    # Quaternion [x, y, z, w].
    orientation: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    )
    trigger: float = 0.0  # 0.0 .. 1.0 (gripper close amount)
    grip: bool = False    # clutch / grip button
    valid: bool = False   # pose is currently tracked
    buttons: dict[str, bool] = field(default_factory=dict)


@dataclass
class VrState:
    """A complete snapshot published on the /vr/* topics."""

    left: ControllerState = field(default_factory=ControllerState)
    right: ControllerState = field(default_factory=ControllerState)
    tracking: bool = False   # global tracking valid flag
    connected: bool = True   # backend has a live device/session
    info: dict[str, Any] = field(default_factory=dict)  # extra status JSON fields


class VrBackend(ABC):
    """Base class for VR/gamepad input backends.

    Subclasses set ``name`` (used as the ``backend`` ROS parameter),
    ``description`` and ``PARAMS`` (backend-specific ROS parameters).  Every
    entry in ``PARAMS`` maps a parameter name to ``(default_value, help_text)``.
    The bridge node declares all backends' parameters and passes the resolved
    values of the selected backend as ``params``.
    """

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    default_frame_id: ClassVar[str] = "vr_world"
    PARAMS: ClassVar[dict[str, tuple[Any, str]]] = {}

    def __init__(
        self,
        params: dict[str, Any],
        logger: logging.Logger,
        reset_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.params = params
        self.logger = logger
        self._reset_callback = reset_callback

    @abstractmethod
    def poll(self, now: float, dt: float) -> VrState:
        """Read new hardware data and return the current normalized state.

        Must not block.  ``now`` is a monotonic timestamp in seconds and ``dt``
        is the time since the previous poll (also seconds, clamped > 0).
        """

    def close(self) -> None:
        """Release hardware / file handles (called on shutdown)."""

    @property
    def exit_requested(self) -> bool:
        """Node should shut down (e.g. mock backend got Ctrl-D / stdin closed)."""
        return False

    def request_reset(self, payload: str = "reset") -> None:
        if self._reset_callback is not None:
            self._reset_callback(payload)


# ----------------------------------------------------------------- math utils
def normalize_quaternion(q: Any) -> np.ndarray:
    """Return a unit quaternion [x, y, z, w]; falls back to identity."""
    try:
        arr = np.asarray(q, dtype=np.float64).reshape(4)
    except (TypeError, ValueError):
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if not np.isfinite(n) or n < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return arr / n


def matrix_to_quaternion(R: Any) -> np.ndarray:
    """Rotation matrix (3x3) -> unit quaternion [x, y, z, w] with w >= 0."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q /= n
    if q[3] < 0.0:
        q = -q
    return q


def orthonormalize_3x3(matrix: Any) -> np.ndarray:
    """Validate a 9-element row-major matrix and project it to a rotation."""
    M = np.asarray(matrix, dtype=np.float64)
    if M.size != 9:
        raise ValueError("matrix parameter must have 9 elements")
    M = M.reshape(3, 3)
    U, _S, Vt = np.linalg.svd(M)
    return U @ Vt
