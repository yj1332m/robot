"""OpenVR / SteamVR backend.

Works with any SteamVR-tracked controllers: HTC Vive wands, Valve Index
Knuckles, Tundra/ Vive trackers, and Meta Quest / Pico / WMR headsets streamed
into SteamVR (ALVR, Virtual Desktop, Steam Link, WiVRn, ...).

Requires the ``openvr`` Python package (``pip install openvr``) and a running
SteamVR runtime.  Poses are taken in the standing tracking universe, which
already uses the convention expected by ``vr_retarget_node``:
x right, y up, -z forward.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from .base import (
    ControllerState,
    VrBackend,
    VrState,
    matrix_to_quaternion,
    normalize_quaternion,
)

# OpenVR button ids (EVRButtonId) -> bit position in ulButtonPressed.
_BTN_SYSTEM = 0
_BTN_MENU = 1
_BTN_GRIP = 2
_BTN_A = 7
_BTN_B = 8
_BTN_TOUCHPAD = 32
_BTN_TRIGGER = 33


def _int_const(module: Any, name: str, default: int) -> int:
    try:
        return int(getattr(module, name))
    except Exception:
        return default


def _extract_poses(result: Any, count: int) -> Optional[Any]:
    """Normalize the many return shapes of getDeviceToAbsoluteTrackingPose."""
    candidates = result if isinstance(result, tuple) else (result,)
    for item in candidates:
        if item is None:
            continue
        try:
            if len(item) >= count:
                return item
        except TypeError:
            continue
    return None


def _extract_controller_state(result: Any) -> Optional[Any]:
    """Normalize the return shapes of getControllerState."""
    if result is None:
        return None
    if not isinstance(result, tuple):
        return result if hasattr(result, "rAxis") or hasattr(result, "ulButtonPressed") else None
    state = None
    for item in result:
        if item is not None and (hasattr(item, "rAxis") or hasattr(item, "ulButtonPressed")):
            state = item
            break
    if state is None:
        return None
    # Check an optional status/result first element (bool: True=ok; int: 0=ok).
    first = result[0] if result else None
    if isinstance(first, bool) and not first:
        return None
    if isinstance(first, int) and not isinstance(first, bool) and first != 0:
        return None
    return state


def _pose_matrix(pose: Any) -> Optional[np.ndarray]:
    """Return the 3x4 pose matrix (TRS) from a TrackedDevicePose_t."""
    try:
        if not bool(getattr(pose, "bPoseIsValid", True)):
            return None
        m = pose.mDeviceToAbsoluteTracking
    except Exception:
        return None
    try:
        raw = getattr(m, "m", m)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.size == 12:
            return arr.reshape(3, 4)
    except Exception:
        pass
    try:
        arr = np.array([[float(m[r][c]) for c in range(4)] for r in range(3)], dtype=np.float64)
        return arr
    except Exception:
        return None


class OpenVrBackend(VrBackend):
    name = "openvr"
    description = (
        "SteamVR / OpenVR controllers (HTC Vive, Valve Index, Quest/Pico via SteamVR streaming)"
    )
    PARAMS = {
        "openvr_app_type": (
            "background",
            "OpenVR application type: background | other | overlay",
        ),
    }

    def __init__(self, params: dict[str, Any], logger, reset_callback=None) -> None:
        super().__init__(params, logger, reset_callback)
        try:
            import openvr  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "the 'openvr' backend requires the openvr Python package. "
                "Install it with: pip install openvr (or apt install python3-openvr)"
            ) from exc
        self._openvr = openvr

        app_type_name = str(params.get("openvr_app_type", "background")).strip().lower()
        app_types = {
            "background": getattr(openvr, "VRApplication_Background", 3),
            "other": getattr(openvr, "VRApplication_Other", 0),
            "overlay": getattr(openvr, "VRApplication_Overlay", 2),
        }
        if app_type_name not in app_types:
            raise ValueError(
                f"openvr_app_type must be one of {sorted(app_types)}, got {app_type_name!r}"
            )
        try:
            self._vr = openvr.init(app_types[app_type_name])
        except Exception as exc:
            raise RuntimeError(
                f"failed to initialise OpenVR ({exc}). Is SteamVR running?"
            ) from exc
        self._system = openvr.VRSystem()
        self._controllers: dict[str, Optional[int]] = {"left": None, "right": None}
        self._last_discover = -1e9
        self._discover(time.monotonic())
        self.logger.info(
            "openvr backend ready (app_type=%s, left=%s, right=%s)"
            % (app_type_name, self._controllers["left"], self._controllers["right"])
        )

    # -------------------------------------------------------------- discovery
    def _discover(self, now: float) -> None:
        self._last_discover = now
        ovr = self._openvr
        max_devices = _int_const(ovr, "k_unMaxTrackedDeviceCount", 64)
        controller_class = _int_const(ovr, "TrackedDeviceClass_Controller", 2)
        role_left = _int_const(ovr, "TrackedControllerRole_LeftHand", 1)
        role_right = _int_const(ovr, "TrackedControllerRole_RightHand", 2)

        unassigned: list[int] = []
        left: Optional[int] = None
        right: Optional[int] = None
        for idx in range(max_devices):
            try:
                if int(self._system.getTrackedDeviceClass(idx)) != controller_class:
                    continue
                role = int(self._system.getControllerRoleForTrackedDeviceIndex(idx))
            except Exception:
                continue
            if role == role_left:
                left = idx
            elif role == role_right:
                right = idx
            else:
                unassigned.append(idx)
        # Fall back to first-come assignment if roles are not reported.
        for idx in unassigned:
            if left is None:
                left = idx
            elif right is None:
                right = idx
        if (left, right) != (self._controllers["left"], self._controllers["right"]):
            self.logger.info(f"openvr controllers discovered: left={left}, right={right}")
        self._controllers = {"left": left, "right": right}

    # ---------------------------------------------------------------- polling
    def _get_poses(self) -> Optional[Any]:
        ovr = self._openvr
        max_devices = _int_const(ovr, "k_unMaxTrackedDeviceCount", 64)
        standing = _int_const(ovr, "TrackingUniverseStanding", 1)
        try:
            result = self._system.getDeviceToAbsoluteTrackingPose(standing, 0.0, max_devices)
        except TypeError:
            try:
                result = self._system.getDeviceToAbsoluteTrackingPose(
                    standing, 0.0, ovr.TrackedDevicePose_t(max_devices)
                )
            except Exception:
                return None
        except Exception:
            return None
        return _extract_poses(result, max_devices)

    def _get_controller_state(self, idx: int) -> Optional[Any]:
        try:
            result = self._system.getControllerState(idx)
        except TypeError:
            try:
                state = self._openvr.VRControllerState_t()
                result = self._system.getControllerState(idx, state)
            except Exception:
                return None
        except Exception:
            return None
        return _extract_controller_state(result)

    def _read_controller(self, idx: Optional[int], poses: Optional[Any]) -> ControllerState:
        ctrl = ControllerState()
        if idx is None or poses is None:
            return ctrl
        try:
            pose = poses[idx]
        except Exception:
            return ctrl
        M = _pose_matrix(pose)
        if M is None:
            return ctrl
        try:
            tracking_result = int(getattr(pose, "eTrackingResult", 0))
            ok_result = _int_const(self._openvr, "TrackingResult_Running_OK", 200)
            if tracking_result != 0 and tracking_result != ok_result:
                return ctrl
        except Exception:
            pass

        ctrl.position = M[:, 3].astype(np.float64).copy()
        ctrl.orientation = matrix_to_quaternion(M[:, :3])
        ctrl.valid = bool(np.all(np.isfinite(ctrl.position)))

        state = self._get_controller_state(idx)
        if state is None:
            return ctrl
        try:
            pressed = int(getattr(state, "ulButtonPressed", 0))
        except Exception:
            pressed = 0

        def is_pressed(btn_id: int) -> bool:
            return bool(pressed & (1 << btn_id))

        trigger = 0.0
        try:
            axes = state.rAxis
            trigger = float(axes[0].x)
        except Exception:
            trigger = 1.0 if is_pressed(_BTN_TRIGGER) else 0.0
        if not np.isfinite(trigger):
            trigger = 0.0
        trigger = float(np.clip(trigger, 0.0, 1.0))

        grip_id = _int_const(self._openvr, "k_EButton_Grip", _BTN_GRIP)
        grip = is_pressed(grip_id)
        if not grip:
            grip = is_pressed(_BTN_GRIP)

        ctrl.trigger = trigger
        ctrl.grip = grip
        ctrl.buttons = {
            "menu": is_pressed(_BTN_MENU),
            "system": is_pressed(_BTN_SYSTEM),
            "trigger": is_pressed(_BTN_TRIGGER) or trigger > 0.5,
            "touchpad": is_pressed(_BTN_TOUCHPAD),
            "grip": grip,
            "a": is_pressed(_BTN_A),
            "b": is_pressed(_BTN_B),
        }
        return ctrl

    def poll(self, now: float, dt: float) -> VrState:
        # Periodically re-discover controllers (they can be powered on late).
        if now - self._last_discover > 1.0:
            self._discover(now)

        poses = self._get_poses()
        left = self._read_controller(self._controllers["left"], poses)
        right = self._read_controller(self._controllers["right"], poses)
        tracking = bool(left.valid or right.valid)
        info = {
            "left_device": self._controllers["left"],
            "right_device": self._controllers["right"],
            "left_tracked": bool(left.valid),
            "right_tracked": bool(right.valid),
        }
        return VrState(left=left, right=right, tracking=tracking, connected=True, info=info)

    def close(self) -> None:
        try:
            if self._vr is not None:
                self._openvr.shutdown()
        except Exception:
            pass
        self._vr = None
