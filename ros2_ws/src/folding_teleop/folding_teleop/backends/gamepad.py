"""Linux joystick / gamepad backend (Xbox, PlayStation, Switch Pro, ...).

Reads the kernel joystick API device ``/dev/input/js*`` (no Python
dependencies; the device node is created by the ``joydev`` module, usually
present by default).  Default mapping follows the common Linux layout used by
xpad / sony / nintendo drivers:

    axes    0,1 = left stick x,y        axes 2,3 = right stick x,y
    axes    4,5 = left/right trigger    axis 7   = D-pad vertical (z motion)
    buttons 4,5 = left/right shoulder (LB/RB, L1/R1) -> clutch/grip

The two sticks drive virtual controller poses in the VR tracking frame (like
the mock backend, integrated from stick input), so the same clutch-relative
retargeting works unchanged.  Pushing a stick left/right/fore/back moves the
corresponding arm in the robot's horizontal plane; D-pad up/down moves it
vertically; LB/RB engage the clutch; LT/RT control the gripper.
"""

from __future__ import annotations

import errno
import os
import struct
import time
from typing import Any, Optional

import numpy as np

from .base import (
    ControllerState,
    VrBackend,
    VrState,
    orthonormalize_3x3,
)

# struct js_event { __u32 time; __s16 value; __u8 type; __u8 number; }
_JS_EVENT = struct.Struct("IhBB")
_JS_EVENT_TYPE_BUTTON = 1
_JS_EVENT_TYPE_AXIS = 2
_JS_EVENT_INIT = 0x80


class GamepadBackend(VrBackend):
    name = "gamepad"
    description = "Gamepad / joystick via Linux /dev/input/js* (Xbox, PS, Switch Pro, ...)"
    PARAMS = {
        "gamepad_device": ("/dev/input/js0", "Linux joystick device node"),
        "gamepad_move_speed": (0.12, "m/s at full stick deflection"),
        "gamepad_deadzone": (0.15, "stick deadzone fraction 0..1"),
        "gamepad_left_xy_axes": ([0, 1], "left stick axes [x, y]"),
        "gamepad_right_xy_axes": ([2, 3], "right stick axes [x, y]"),
        "gamepad_left_z_axis": (7, "left arm vertical axis (7 = D-pad Y), -1 disables"),
        "gamepad_right_z_axis": (7, "right arm vertical axis (7 = D-pad Y), -1 disables"),
        "gamepad_trigger_axes": ([4, 5], "trigger axes [left, right], -1 disables"),
        "gamepad_trigger_rest": (-32767, "raw trigger axis value when released"),
        "gamepad_trigger_full": (32767, "raw trigger axis value when fully pressed"),
        "gamepad_grip_buttons": ([4, 5], "clutch buttons [left, right], -1 disables"),
        "gamepad_vr_to_robot_matrix": (
            [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "3x3 row-major VR tracking -> robot world rotation (must match vr_retarget_node)",
        ),
    }

    def __init__(self, params: dict[str, Any], logger, reset_callback=None) -> None:
        super().__init__(params, logger, reset_callback)
        self._device = str(params["gamepad_device"])
        self._speed = max(0.0, float(params["gamepad_move_speed"]))
        self._deadzone = min(max(float(params["gamepad_deadzone"]), 0.0), 0.95)
        self._left_xy = [int(v) for v in params["gamepad_left_xy_axes"]]
        self._right_xy = [int(v) for v in params["gamepad_right_xy_axes"]]
        self._left_z = int(params["gamepad_left_z_axis"])
        self._right_z = int(params["gamepad_right_z_axis"])
        trigger_axes = [int(v) for v in params["gamepad_trigger_axes"]]
        self._trigger_axis = {
            "left": trigger_axes[0] if len(trigger_axes) > 0 else -1,
            "right": trigger_axes[1] if len(trigger_axes) > 1 else -1,
        }
        self._trigger_rest = float(params["gamepad_trigger_rest"])
        span = float(params["gamepad_trigger_full"]) - self._trigger_rest
        self._trigger_span = span if abs(span) > 1e-6 else 1.0
        grip_buttons = [int(v) for v in params["gamepad_grip_buttons"]]
        self._grip_button = {
            "left": grip_buttons[0] if len(grip_buttons) > 0 else -1,
            "right": grip_buttons[1] if len(grip_buttons) > 1 else -1,
        }
        R_map = orthonormalize_3x3(params["gamepad_vr_to_robot_matrix"])
        self._R_map_inv = R_map.T
        for name, axes in (("left", self._left_xy), ("right", self._right_xy)):
            if len(axes) != 2:
                raise ValueError(f"gamepad_{name}_xy_axes must have 2 elements")
        if len(trigger_axes) != 2:
            raise ValueError("gamepad_trigger_axes must have 2 elements")
        if len(grip_buttons) != 2:
            raise ValueError("gamepad_grip_buttons must have 2 elements")

        self._fd: Optional[int] = None
        self._read_buf = b""
        self._axes: dict[int, int] = {}
        self._buttons: dict[int, bool] = {}
        self._vr_pos = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64),
        }
        self._last_open_attempt = -1e9
        self._open_warned = False
        self._try_open(time.monotonic())

    # ---------------------------------------------------------------- device
    def _try_open(self, now: float) -> None:
        self._last_open_attempt = now
        if self._fd is not None:
            return
        try:
            self._fd = os.open(self._device, os.O_RDONLY | os.O_NONBLOCK)
        except OSError as exc:
            if not self._open_warned:
                self.logger.warning(
                    f"gamepad device {self._device!r} not available yet ({exc}); will retry"
                )
                self._open_warned = True
            self._fd = None
            return
        self._read_buf = b""
        self._axes.clear()
        self._buttons.clear()
        self._open_warned = False
        self.logger.info(f"gamepad device opened: {self._device}")

    def _close_fd(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
        self._fd = None
        self._read_buf = b""

    def _read_events(self) -> None:
        if self._fd is None:
            return
        while True:
            try:
                data = os.read(self._fd, 4096)
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno == errno.EAGAIN:
                    break
                self.logger.warning(f"gamepad read failed ({exc}); reopening {self._device}")
                self._close_fd()
                return
            if not data:
                break
            self._read_buf += data
            while len(self._read_buf) >= _JS_EVENT.size:
                _t, value, ev_type, number = _JS_EVENT.unpack_from(self._read_buf, 0)
                self._read_buf = self._read_buf[_JS_EVENT.size:]
                ev_type &= ~_JS_EVENT_INIT
                if ev_type == _JS_EVENT_TYPE_AXIS:
                    self._axes[number] = value
                elif ev_type == _JS_EVENT_TYPE_BUTTON:
                    self._buttons[number] = value != 0

    # --------------------------------------------------------------- mapping
    def _stick_axis(self, index: int) -> float:
        if index < 0:
            return 0.0
        raw = float(self._axes.get(index, 0))
        v = max(-1.0, min(1.0, raw / 32767.0))
        if abs(v) < self._deadzone:
            return 0.0
        # Rescale past the deadzone so full deflection still reaches 1.0.
        sign = 1.0 if v > 0.0 else -1.0
        return sign * min(1.0, (abs(v) - self._deadzone) / max(1e-6, 1.0 - self._deadzone))

    def _trigger(self, arm: str) -> float:
        index = self._trigger_axis[arm]
        if index < 0:
            return 0.0
        raw = float(self._axes.get(index, self._trigger_rest))
        t = (raw - self._trigger_rest) / self._trigger_span
        if not np.isfinite(t) or t < 0.02:
            return 0.0
        return float(min(1.0, max(0.0, t)))

    def _grip(self, arm: str) -> bool:
        index = self._grip_button[arm]
        if index < 0:
            return False
        return bool(self._buttons.get(index, False))

    def poll(self, now: float, dt: float) -> VrState:
        if self._fd is None and now - self._last_open_attempt >= 1.0:
            self._try_open(now)
        self._read_events()

        connected = self._fd is not None
        state = VrState(tracking=connected, connected=connected)
        if not connected:
            state.info = {"device": self._device, "connected": False}
            return state

        for arm in ("left", "right"):
            xy_axes = self._left_xy if arm == "left" else self._right_xy
            z_axis = self._left_z if arm == "left" else self._right_z
            nx = self._stick_axis(xy_axes[0])
            ny = self._stick_axis(xy_axes[1])
            nz = self._stick_axis(z_axis)
            # Robot frame: x forward, y left, z up.  Sticks report right/down
            # as positive, so flip x/y; D-pad up is negative, so flip z too.
            d_robot = np.array([-ny, -nx, -nz], dtype=np.float64)
            self._vr_pos[arm] = self._vr_pos[arm] + self._R_map_inv @ (
                d_robot * self._speed * dt
            )
            ctrl = ControllerState(
                position=self._vr_pos[arm].copy(),
                orientation=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                trigger=self._trigger(arm),
                grip=self._grip(arm),
                valid=True,
                buttons={"clutch": self._grip(arm)},
            )
            setattr(state, arm, ctrl)

        state.info = {
            "device": self._device,
            "connected": True,
            "axes": len(self._axes),
            "buttons": sum(1 for v in self._buttons.values() if v),
        }
        return state

    def close(self) -> None:
        self._close_fd()
