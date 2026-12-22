"""Generic UDP JSON backend.

Accepts normalized controller data over UDP from any custom sender: a WebXR
page on Quest/Pico, a Unity/Unreal app, a phone app, a custom tracking script,
etc.  Uses only the Python standard library.

Protocol (one JSON object per datagram, UTF-8), canonical form::

    {
      "left":  {"pose": [x, y, z, qx, qy, qz, qw],
                "trigger": 0.0, "grip": false},
      "right": {"pose": [x, y, z, qx, qy, qz, qw],
                "trigger": 0.0, "grip": false},
      "tracking": true
    }

Pose is in the VR tracking frame (OpenXR/OpenVR convention: x right, y up,
-z forward; quaternion order x, y, z, w).  ``pose`` may also be a dict
``{"position": [x, y, z], "orientation": [qx, qy, qz, qw]}``.  Flat top-level
aliases are accepted too: ``left_pos``/``right_pos``, ``left_quat``/
``right_quat``, ``trigger_left``/``trigger_right``, ``grip_left``/``grip_right``.
Fields may be omitted to keep the previous value; a side is only published
once a pose has been received for it.
"""

from __future__ import annotations

import json
import socket
from typing import Any, Optional

import numpy as np

from .base import (
    ControllerState,
    VrBackend,
    VrState,
    normalize_quaternion,
)


def _vec3(value: Any) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(3)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def _vec4(value: Any) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(4)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return normalize_quaternion(arr)


def _parse_pose_field(value: Any) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Parse a ``pose`` field; returns (position, orientation) with None for
    parts that were not provided / invalid."""
    if value is None:
        return None, None
    if isinstance(value, dict):
        pos = value.get("position", value.get("pos", value.get("translation")))
        ori = value.get(
            "orientation",
            value.get("quat", value.get("rotation", value.get("orientation_xyzw"))),
        )
        return _vec3(pos) if pos is not None else None, (
            _vec4(ori) if ori is not None else None
        )
    try:
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None, None
    if flat.size == 7:
        pos = _vec3(flat[:3])
        ori = _vec4(flat[3:7])
        return pos, ori
    if flat.size == 3:
        return _vec3(flat), None
    if flat.size == 4:
        return None, _vec4(flat)
    return None, None


def _as_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) > 0.5
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on", "pressed"):
            return True
        if low in ("0", "false", "no", "off", "released"):
            return False
    return None


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(out):
        return default
    return out


class UdpBackend(VrBackend):
    name = "udp"
    description = "Generic JSON-over-UDP backend (custom apps, WebXR, phone, tracking scripts)"
    PARAMS = {
        "udp_host": ("0.0.0.0", "UDP bind address"),
        "udp_port": (8765, "UDP listen port"),
        "udp_timeout": (1.0, "seconds without packets before tracking is considered lost"),
    }

    def __init__(self, params: dict[str, Any], logger, reset_callback=None) -> None:
        super().__init__(params, logger, reset_callback)
        host = str(params["udp_host"])
        port = int(params["udp_port"])
        self._timeout = max(0.05, float(params["udp_timeout"]))
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.setblocking(False)
            self._sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"failed to bind UDP {host}:{port}: {exc}") from exc

        self._pos = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64),
        }
        self._ori = {
            "left": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            "right": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        }
        self._has_pose = {"left": False, "right": False}
        self._trigger = {"left": 0.0, "right": 0.0}
        self._grip = {"left": False, "right": False}
        self._buttons: dict[str, dict[str, bool]] = {"left": {}, "right": {}}
        self._packet_tracking: Optional[bool] = None
        self._last_rx: Optional[float] = None
        self._last_sender: Optional[str] = None
        self._packets = 0
        self._parse_errors = 0
        self._last_error_log = -1e9
        self.logger.info(f"udp backend ready: listening on udp://{host}:{port}")

    # ---------------------------------------------------------------- parsing
    def _warn_throttled(self, now: float, message: str) -> None:
        if now - self._last_error_log >= 1.0:
            self.logger.warning(message)
            self._last_error_log = now

    def _apply_side(self, arm: str, data: dict[str, Any]) -> None:
        sub = data.get(arm)
        if isinstance(sub, dict):
            pos, ori = _parse_pose_field(sub.get("pose", sub.get("position")))
            # Also allow separate position/orientation keys directly in "left"/"right".
            if pos is None and "position" in sub:
                pos = _vec3(sub["position"])
            if ori is None and ("orientation" in sub or "quat" in sub):
                ori = _vec4(sub.get("orientation", sub.get("quat")))
            if pos is not None:
                self._pos[arm] = pos
                self._has_pose[arm] = True
            if ori is not None:
                self._ori[arm] = ori
            if "trigger" in sub:
                t = _as_float(sub["trigger"])
                if t is not None:
                    self._trigger[arm] = min(1.0, max(0.0, t))
            if "grip" in sub:
                g = _as_bool(sub["grip"])
                if g is not None:
                    self._grip[arm] = g
            if isinstance(sub.get("buttons"), dict):
                btns = {
                    str(k): bool(v)
                    for k, v in sub["buttons"].items()
                    if isinstance(k, str)
                }
                self._buttons[arm] = btns
        # Flat top-level aliases.
        alias = "l" if arm == "left" else "r"
        for key in (f"{arm}_pos", f"{arm}_position", f"pos_{alias}"):
            if key in data:
                pos = _vec3(data[key])
                if pos is not None:
                    self._pos[arm] = pos
                    self._has_pose[arm] = True
        for key in (f"{arm}_quat", f"{arm}_orientation", f"quat_{alias}"):
            if key in data:
                ori = _vec4(data[key])
                if ori is not None:
                    self._ori[arm] = ori
        for key in (f"trigger_{arm}", f"trigger_{alias}", f"{arm}_trigger"):
            if key in data:
                t = _as_float(data[key])
                if t is not None:
                    self._trigger[arm] = min(1.0, max(0.0, t))
        for key in (f"grip_{arm}", f"clutch_{arm}", f"grip_{alias}", f"{arm}_grip"):
            if key in data:
                g = _as_bool(data[key])
                if g is not None:
                    self._grip[arm] = g

    def _handle_packet(self, raw: bytes, sender: Any, now: float) -> None:
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("datagram JSON must be an object")
        except Exception as exc:
            self._parse_errors += 1
            self._warn_throttled(now, f"ignoring invalid UDP packet from {sender}: {exc}")
            return
        self._packets += 1
        self._last_rx = now
        self._last_sender = f"{sender[0]}:{sender[1]}"
        self._packet_tracking = None
        for key in ("tracking", "tracking_ok", "valid", "ok"):
            if key in data:
                val = _as_bool(data[key])
                if val is not None:
                    self._packet_tracking = val
                break
        for arm in ("left", "right"):
            self._apply_side(arm, data)

    # ------------------------------------------------------------------- poll
    def poll(self, now: float, dt: float) -> VrState:
        while True:
            try:
                raw, sender = self._sock.recvfrom(65535)
            except BlockingIOError:
                break
            except OSError:
                break
            self._handle_packet(raw, sender, now)

        state = VrState()
        if self._last_rx is None:
            state.tracking = False
            state.connected = False
            state.info = {"packets": 0, "parse_errors": self._parse_errors}
            return state

        age = now - self._last_rx
        fresh = age <= self._timeout
        tracking_ok = fresh and self._packet_tracking is not False
        state.connected = fresh
        state.tracking = tracking_ok
        for arm in ("left", "right"):
            ctrl = ControllerState(
                position=self._pos[arm].copy(),
                orientation=self._ori[arm].copy(),
                trigger=float(self._trigger[arm]),
                grip=bool(self._grip[arm]),
                valid=bool(tracking_ok and self._has_pose[arm]),
                buttons=dict(self._buttons[arm]),
            )
            setattr(state, arm, ctrl)
        state.info = {
            "packets": self._packets,
            "parse_errors": self._parse_errors,
            "age": round(float(age), 3),
            "sender": self._last_sender,
        }
        return state

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass
