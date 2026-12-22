"""Mock VR backend: keyboard input in the terminal (no VR hardware needed).

Same key bindings as the original ``mock_vr_bridge_node``:
    Right controller:  W/S = forward/back (+x/-x), A/D = left/right (+y/-y),
                       Q/E = up/down (+z/-z)
    Left controller:   I/K = forward/back (+x/-x), J/L = left/right (+y/-y),
                       U/O = up/down (+z/-z)
    G = toggle right clutch (grip button),  H = toggle left clutch
    Z = toggle right gripper (closed/open), X = toggle left gripper
    R = publish /sim/reset and release both clutches
    Ctrl+C / Ctrl-D / closed stdin = quit
"""

from __future__ import annotations

import os
import select
import sys
import time
from typing import Any, Optional

import numpy as np

from .base import ControllerState, VrBackend, VrState, orthonormalize_3x3

# Robot-frame directions for each movement key.
RIGHT_KEYS = {
    "w": np.array([1.0, 0.0, 0.0]),
    "s": np.array([-1.0, 0.0, 0.0]),
    "a": np.array([0.0, 1.0, 0.0]),
    "d": np.array([0.0, -1.0, 0.0]),
    "q": np.array([0.0, 0.0, 1.0]),
    "e": np.array([0.0, 0.0, -1.0]),
}
LEFT_KEYS = {
    "i": np.array([1.0, 0.0, 0.0]),
    "k": np.array([-1.0, 0.0, 0.0]),
    "j": np.array([0.0, 1.0, 0.0]),
    "l": np.array([0.0, -1.0, 0.0]),
    "u": np.array([0.0, 0.0, 1.0]),
    "o": np.array([0.0, 0.0, -1.0]),
}


class MockBackend(VrBackend):
    name = "mock"
    description = "Keyboard mock backend (no hardware; for testing the teleop chain)"
    PARAMS = {
        "move_speed": (0.12, "m/s while a movement key is held"),
        "key_hold_time": (0.10, "s each key event keeps moving (covers terminal repeat)"),
        "vr_to_robot_matrix": (
            [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "3x3 row-major VR tracking -> robot world rotation (must match vr_retarget_node)",
        ),
    }

    def __init__(self, params: dict[str, Any], logger, reset_callback=None) -> None:
        super().__init__(params, logger, reset_callback)
        self._move_speed = max(0.0, float(params["move_speed"]))
        self._key_hold_time = max(0.0, float(params["key_hold_time"]))
        R_map = orthonormalize_3x3(params["vr_to_robot_matrix"])
        self._R_map_inv = R_map.T  # orthonormal -> inverse = transpose

        self._vr_pos = {
            "right": np.zeros(3, dtype=np.float64),
            "left": np.zeros(3, dtype=np.float64),
        }
        self._grip = {"right": False, "left": False}
        self._gripper_closed = {"right": False, "left": False}
        self._key_active: dict[str, float] = {}
        self._exit_requested = False

        # stdin setup for non-blocking keyboard input.
        self._fd: Optional[int] = None
        self._old_term = None
        self._is_tty = False
        try:
            if sys.stdin is not None:
                self._fd = sys.stdin.fileno()
                self._is_tty = sys.stdin.isatty()
                if self._is_tty:
                    import termios
                    import tty

                    self._old_term = termios.tcgetattr(self._fd)
                    tty.setcbreak(self._fd)
        except Exception as exc:
            self.logger.warning(f"keyboard input unavailable: {exc}")
            self._fd = None

        self.logger.info(
            "mock backend ready (speed=%.2f m/s)\n"
            "  right arm: W/S 前后(+x/-x)  A/D 左右(+y/-y)  Q/E 上下(+z/-z)   G 切换右clutch\n"
            "  left  arm: I/K 前后(+x/-x)  J/L 左右(+y/-y)  U/O 上下(+z/-z)   H 切换左clutch\n"
            "  Z 切换右夹爪(闭/开)   X 切换左夹爪   R 重置仿真   Ctrl+C 退出"
            % self._move_speed
        )
        if self._fd is None or not self._is_tty:
            self.logger.info(
                "stdin is not an interactive terminal; key events must be sent on stdin as bytes"
            )

    @property
    def exit_requested(self) -> bool:
        return self._exit_requested

    # --------------------------------------------------------------- keyboard
    def _poll_keys(self) -> None:
        if self._fd is None:
            return
        try:
            ready, _, _ = select.select([self._fd], [], [], 0.0)
        except Exception:
            return
        if not ready:
            return
        try:
            data = os.read(self._fd, 64)
        except OSError:
            self._fd = None
            return
        if not data:
            self._fd = None
            self.logger.info("stdin closed; exiting")
            self._exit_requested = True
            return
        for b in data:
            ch = chr(b)
            if ch in ("\r", "\n"):
                continue
            self._handle_key(ch.lower())

    def _handle_key(self, ch: str) -> None:
        now = time.monotonic()
        if ch == "\x04":  # Ctrl-D
            self._exit_requested = True
            return
        if ch in RIGHT_KEYS or ch in LEFT_KEYS:
            self._key_active[ch] = now
        elif ch == "g":
            self._grip["right"] = not self._grip["right"]
            self.logger.info(f"right clutch (grip) -> {'PRESSED' if self._grip['right'] else 'released'}")
        elif ch == "h":
            self._grip["left"] = not self._grip["left"]
            self.logger.info(f"left clutch (grip) -> {'PRESSED' if self._grip['left'] else 'released'}")
        elif ch == "z":
            self._gripper_closed["right"] = not self._gripper_closed["right"]
            self.logger.info(
                f"right gripper -> {'CLOSED (trigger=1)' if self._gripper_closed['right'] else 'OPEN (trigger=0)'}"
            )
        elif ch == "x":
            self._gripper_closed["left"] = not self._gripper_closed["left"]
            self.logger.info(
                f"left gripper -> {'CLOSED (trigger=1)' if self._gripper_closed['left'] else 'OPEN (trigger=0)'}"
            )
        elif ch == "r":
            self._grip = {"right": False, "left": False}
            self._key_active.clear()
            self._vr_pos = {"right": np.zeros(3), "left": np.zeros(3)}
            self.request_reset("reset")
            self.logger.info("published /sim/reset; clutches released")

    # ------------------------------------------------------------------- poll
    def poll(self, now: float, dt: float) -> VrState:
        self._poll_keys()

        # Apply active movement keys (decays key_hold_time after last key event).
        for key, ts in list(self._key_active.items()):
            if now - ts > self._key_hold_time:
                del self._key_active[key]
                continue
            if key in RIGHT_KEYS:
                arm = "right"
                d_robot = RIGHT_KEYS[key]
            else:
                arm = "left"
                d_robot = LEFT_KEYS[key]
            d_vr = self._R_map_inv @ (d_robot * self._move_speed * dt)
            self._vr_pos[arm] = self._vr_pos[arm] + d_vr

        state = VrState(tracking=True, connected=True, info={"mock": True})
        for arm in ("left", "right"):
            ctrl = ControllerState(
                position=self._vr_pos[arm].copy(),
                orientation=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                trigger=1.0 if self._gripper_closed[arm] else 0.0,
                grip=bool(self._grip[arm]),
                valid=True,
                buttons={"clutch": bool(self._grip[arm])},
            )
            setattr(state, arm, ctrl)
        return state

    def close(self) -> None:
        if self._is_tty and self._old_term is not None and self._fd is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)
            except Exception:
                pass
        self._is_tty = False
