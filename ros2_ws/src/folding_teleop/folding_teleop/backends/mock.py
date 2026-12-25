"""Mock VR backend: keyboard input in the terminal (no VR hardware needed).

Same key bindings as the original ``mock_vr_bridge_node``:
    Left controller:   W/S = forward/back (+x/-x), A/D = left/right (+y/-y),
                       Q/E = up/down (+z/-z)
    Right controller:  I/K = forward/back (+x/-x), J/L = left/right (+y/-y),
                       U/O = up/down (+z/-z)
    G = toggle left clutch (grip button),   H = toggle right clutch
    Z = toggle left gripper (closed/open), X = toggle right gripper
    T/V = pitch left  wrist forward (horizontal) / back (vertical)
    Y/N = pitch right wrist forward (horizontal) / back (vertical)
    R = publish /sim/reset, release both clutches and zero wrist pitch
    Ctrl+C / Ctrl-D / closed stdin = quit

Keyboard source
---------------
On an interactive X11 session the mock backend polls the X11 keymap directly
(``XQueryKeymap``) instead of reading terminal characters: held keys are true
press/release states, so multiple keys can be held at once (e.g. W+D diagonal)
and there is no OS key-repeat delay.  Without X11 / interactive terminal it
falls back to reading stdin bytes (``keyboard_source: auto| x11| stdin``).
"""

from __future__ import annotations

import os
import select
import sys
import time
from typing import Any, Optional

import numpy as np

from .base import ControllerState, VrBackend, VrState, matrix_to_quaternion, orthonormalize_3x3

# Robot-frame directions for each movement key.
LEFT_KEYS = {
    "w": np.array([1.0, 0.0, 0.0]),
    "s": np.array([-1.0, 0.0, 0.0]),
    "a": np.array([0.0, 1.0, 0.0]),
    "d": np.array([0.0, -1.0, 0.0]),
    "q": np.array([0.0, 0.0, 1.0]),
    "e": np.array([0.0, 0.0, -1.0]),
}
RIGHT_KEYS = {
    "i": np.array([1.0, 0.0, 0.0]),
    "k": np.array([-1.0, 0.0, 0.0]),
    "j": np.array([0.0, 1.0, 0.0]),
    "l": np.array([0.0, -1.0, 0.0]),
    "u": np.array([0.0, 0.0, 1.0]),
    "o": np.array([0.0, 0.0, -1.0]),
}

# Wrist pitch keys: (arm, sign) with sign=-1 tilting the gripper forward
# (from pointing down at ready toward horizontal +x), +1 tilting back.
ROT_KEYS = {
    "t": ("left", -1.0),
    "v": ("left", 1.0),
    "y": ("right", -1.0),
    "n": ("right", 1.0),
}



class _X11Keyboard:
    """Poll which keys are physically held using X11 XQueryKeymap (no extra deps)."""

    CHARS = "wasdqeijkluoghzxrtyvn"

    def __init__(self) -> None:
        import ctypes
        import ctypes.util

        lib = ctypes.util.find_library("X11") or "libX11.so.6"
        x11 = ctypes.CDLL(lib)
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XStringToKeysym.restype = ctypes.c_ulong
        x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
        x11.XKeysymToKeycode.restype = ctypes.c_ubyte
        x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        display = x11.XOpenDisplay(None)
        if not display:
            raise RuntimeError("XOpenDisplay failed (no X11 display?)")
        self._x11 = x11
        self._display = display
        self._keycodes: dict[str, int] = {}
        for ch in self.CHARS:
            keysym = x11.XStringToKeysym(ch.encode())
            keycode = int(x11.XKeysymToKeycode(display, keysym)) if keysym else 0
            if keycode:
                self._keycodes[ch] = keycode
        if not self._keycodes:
            x11.XCloseDisplay(display)
            self._display = None
            raise RuntimeError("could not map any keyboard keys via X11")

    def pressed(self) -> set[str]:
        import ctypes

        if self._display is None:
            return set()
        buf = (ctypes.c_ubyte * 32)()
        self._x11.XQueryKeymap(self._display, ctypes.addressof(buf))
        down: set[str] = set()
        for ch, kc in self._keycodes.items():
            if buf[kc >> 3] & (1 << (kc & 7)):
                down.add(ch)
        return down

    def close(self) -> None:
        if self._display is not None:
            try:
                self._x11.XCloseDisplay(self._display)
            except Exception:
                pass
            self._display = None


class MockBackend(VrBackend):
    name = "mock"
    description = "Keyboard mock backend (no hardware; for testing the teleop chain)"
    PARAMS = {
        "move_speed": (0.12, "m/s while a movement key is held"),
        "pitch_speed": (1.5, "rad/s while a wrist pitch key (T/V/Y/N) is held"),
        "key_hold_time": (0.10, "s each key event keeps moving (stdin fallback only)"),
        "keyboard_source": ("auto", "keyboard input source: auto | x11 | stdin"),
        "vr_to_robot_matrix": (
            [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "3x3 row-major VR tracking -> robot world rotation (must match vr_retarget_node)",
        ),
    }

    def __init__(self, params: dict[str, Any], logger, reset_callback=None) -> None:
        super().__init__(params, logger, reset_callback)
        self._move_speed = max(0.0, float(params["move_speed"]))
        self._pitch_speed = max(0.0, float(params.get("pitch_speed", 1.5)))
        self._key_hold_time = max(0.0, float(params["key_hold_time"]))
        R_map = orthonormalize_3x3(params["vr_to_robot_matrix"])
        self._R_map = R_map
        self._R_map_inv = R_map.T  # orthonormal -> inverse = transpose
        self._pitch = {"right": 0.0, "left": 0.0}

        self._vr_pos = {
            "right": np.zeros(3, dtype=np.float64),
            "left": np.zeros(3, dtype=np.float64),
        }
        self._grip = {"right": False, "left": False}
        self._gripper_closed = {"right": False, "left": False}
        self._key_active: dict[str, float] = {}
        self._exit_requested = False
        self._x11: Optional[_X11Keyboard] = None
        self._x11_prev_down: set[str] = set()
        self._fd: Optional[int] = None
        self._old_term = None
        self._is_tty = False
        try:
            self._is_tty = bool(sys.stdin is not None and sys.stdin.isatty())
        except Exception:
            self._is_tty = False

        requested_source = str(params.get("keyboard_source", "auto")).strip().lower()
        if requested_source not in ("auto", "x11", "stdin"):
            raise ValueError("keyboard_source must be 'auto', 'x11' or 'stdin'")
        use_x11 = (
            requested_source == "x11"
            or (requested_source == "auto" and self._is_tty and bool(os.environ.get("DISPLAY")))
        )
        if use_x11 and requested_source != "stdin":
            try:
                self._x11 = _X11Keyboard()
                self._keyboard_source = "x11"
            except Exception as exc:
                if requested_source == "x11":
                    raise RuntimeError(f"X11 keyboard source unavailable: {exc}") from exc
                self.logger.warning(f"X11 keyboard unavailable ({exc}); falling back to stdin")
        if self._x11 is None:
            self._keyboard_source = "stdin"
            # stdin setup for non-blocking keyboard input.
            try:
                if sys.stdin is not None:
                    self._fd = sys.stdin.fileno()
                    if self._is_tty:
                        import termios
                        import tty

                        self._old_term = termios.tcgetattr(self._fd)
                        tty.setcbreak(self._fd)
            except Exception as exc:
                self.logger.warning(f"keyboard input unavailable: {exc}")
                self._fd = None

        self.logger.info(
            "mock backend ready (speed=%.2f m/s, pitch=%.2f rad/s, keyboard=%s)\n"
            "  left  arm: W/S 前后(+x/-x)  A/D 左右(+y/-y)  Q/E 上下(+z/-z)   G 切换左clutch   T/V 左腕前倾/后仰\n"
            "  right arm: I/K 前后(+x/-x)  J/L 左右(+y/-y)  U/O 上下(+z/-z)   H 切换右clutch   Y/N 右腕前倾/后仰\n"
            "  Z 切换左夹爪(闭/开)   X 切换右夹爪   R 重置仿真(回正手腕)   Ctrl+C 退出"
            % (self._move_speed, self._pitch_speed, self._keyboard_source)
        )
        if self._keyboard_source == "x11":
            self.logger.info(
                "X11 keymap polling active: 可直接按住多个键（如 W+D 斜向）、松手即停、无连发延迟"
            )
        elif self._fd is None or not self._is_tty:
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
        if ch in RIGHT_KEYS or ch in LEFT_KEYS or ch in ROT_KEYS:
            self._key_active[ch] = now
        elif ch == "g":
            self._grip["left"] = not self._grip["left"]
            self.logger.info(f"left clutch (grip) -> {'PRESSED' if self._grip['left'] else 'released'}")
        elif ch == "h":
            self._grip["right"] = not self._grip["right"]
            self.logger.info(f"right clutch (grip) -> {'PRESSED' if self._grip['right'] else 'released'}")
        elif ch == "z":
            self._gripper_closed["left"] = not self._gripper_closed["left"]
            self.logger.info(
                f"left gripper -> {'CLOSED (trigger=1)' if self._gripper_closed['left'] else 'OPEN (trigger=0)'}"
            )
        elif ch == "x":
            self._gripper_closed["right"] = not self._gripper_closed["right"]
            self.logger.info(
                f"right gripper -> {'CLOSED (trigger=1)' if self._gripper_closed['right'] else 'OPEN (trigger=0)'}"
            )
        elif ch == "r":
            self._grip = {"right": False, "left": False}
            self._key_active.clear()
            self._vr_pos = {"right": np.zeros(3), "left": np.zeros(3)}
            self._pitch = {"right": 0.0, "left": 0.0}
            self.request_reset("reset")
            self.logger.info("published /sim/reset; clutches released, wrist pitch reset")

    def _poll_x11(self) -> tuple[set[str], set[str]]:
        """Return (keys_being_held, newly_pressed_keys) from X11 keymap."""
        assert self._x11 is not None
        down = self._x11.pressed()
        newly = down - self._x11_prev_down
        self._x11_prev_down = down
        for ch in sorted(newly):
            if ch in RIGHT_KEYS or ch in LEFT_KEYS or ch in ROT_KEYS:
                continue
            self._handle_key(ch)
        return down, newly

    # ------------------------------------------------------------------- poll
    def poll(self, now: float, dt: float) -> VrState:
        if self._x11 is not None:
            down, _newly = self._poll_x11()
            held_keys = down
        else:
            self._poll_keys()
            held_keys = set()
            for key, ts in list(self._key_active.items()):
                if now - ts > self._key_hold_time:
                    del self._key_active[key]
                else:
                    held_keys.add(key)

        # Apply held movement keys (multiple keys may be combined, e.g. W+D).
        for arm, keymap in (("right", RIGHT_KEYS), ("left", LEFT_KEYS)):
            d_robot = np.zeros(3, dtype=np.float64)
            for ch, vec in keymap.items():
                if ch in held_keys:
                    d_robot += vec
            norm = float(np.linalg.norm(d_robot))
            if norm > 1.0:
                d_robot /= norm
            if norm > 0.0:
                d_vr = self._R_map_inv @ (d_robot * self._move_speed * dt)
                self._vr_pos[arm] = self._vr_pos[arm] + d_vr

        # Apply held wrist-pitch keys (robot-frame rotation about +y).
        for ch, (arm, sign) in ROT_KEYS.items():
            if ch in held_keys:
                self._pitch[arm] = float(
                    np.clip(self._pitch[arm] + sign * self._pitch_speed * dt, -1.65, 1.65)
                )

        state = VrState(tracking=True, connected=True, info={"mock": True})
        for arm in ("left", "right"):
            # Map the robot-frame pitch rotation into the virtual VR tracking
            # frame; vr_retarget_node maps it back to robot world via R_map.
            a = self._pitch[arm]
            c, s_p = float(np.cos(a)), float(np.sin(a))
            R_robot = np.array([[c, 0.0, s_p], [0.0, 1.0, 0.0], [-s_p, 0.0, c]], dtype=np.float64)
            R_vr = self._R_map.T @ R_robot @ self._R_map
            ctrl = ControllerState(
                position=self._vr_pos[arm].copy(),
                orientation=matrix_to_quaternion(R_vr),
                trigger=1.0 if self._gripper_closed[arm] else 0.0,
                grip=bool(self._grip[arm]),
                valid=True,
                buttons={"clutch": bool(self._grip[arm])},
            )
            setattr(state, arm, ctrl)
        return state

    def close(self) -> None:
        if self._x11 is not None:
            self._x11.close()
            self._x11 = None
        if self._is_tty and self._old_term is not None and self._fd is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)
            except Exception:
                pass
        self._is_tty = False
