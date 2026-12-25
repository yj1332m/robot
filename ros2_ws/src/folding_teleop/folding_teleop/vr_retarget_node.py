#!/usr/bin/env python3
"""VR retargeting node: VR controller poses + buttons -> robot TCP targets + gripper.

Subscribes
----------
    /vr/right_controller/pose   geometry_msgs/PoseStamped  (VR tracking frame)
    /vr/left_controller/pose    geometry_msgs/PoseStamped  (VR tracking frame)
    /vr/inputs                  std_msgs/String (JSON)
        canonical keys:
            {"trigger_left": 0.0..1.0, "trigger_right": 0.0..1.0,
             "grip_left": true/false, "grip_right": true/false}
        (also accepts aliases like trigger_l/r, clutch_*, or nested {"left": {...}})
    /vr/status                  std_msgs/String (JSON, optional)
        e.g. {"tracking": true} (tracking loss pauses following)
    /joint_states               sensor_msgs/JointState
        used for forward kinematics to know the current robot TCP pose
    /sim/reset                  std_msgs/String (optional, disengages clutch)

Publishes
---------
    /right_arm/target_pose      geometry_msgs/PoseStamped  (robot world frame TCP target)
    /left_arm/target_pose       geometry_msgs/PoseStamped
    /right_gripper/command      std_msgs/Float32           (0 = closed, 1 = open)
    /left_gripper/command       std_msgs/Float32
    /teleop/state               std_msgs/String (JSON status)

Control model
-------------
Relative teleoperation with clutch:
  * While a controller's grip/clutch button is NOT pressed the TCP target is
    held at its last value (the robot holds still).  It is reset to the ready
    pose when /sim/reset is received.
  * When grip becomes pressed, the current controller pose and the current TCP
    target are captured as reference.  While pressed and tracking is valid:
        p_target = p_robot_ref + scale * R_map @ (p_controller - p_controller_ref)
        R_target = R_map @ (R_controller @ R_controller_ref^T) @ R_map^T @ R_robot_ref
    (orientation_mode="clutch_ref" keeps R_robot_ref fixed instead).
  * Releasing grip stops following and holds the last target.
  * trigger (0..1) maps to gripper open fraction: open = 1 - trigger.

Input controller poses are expected in a right-handed VR tracking frame
(x right, y up, -z forward by default) and deltas are mapped into the robot
world frame (x forward, y left, z up) through the configurable 3x3
``vr_to_robot_matrix``.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Optional

import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, String


ARM_JOINT_NAMES = {
    "right": [f"right_arm_joint_{i}" for i in range(1, 7)],
    "left": [f"left_arm_joint_{i}" for i in range(1, 7)],
}

# "ready" keyframe arm joint angles from robot.xml (used as the initial TCP
# pose before the first /joint_states message arrives).
READY_Q = {
    "right": [1.6153, 1.5003, 1.5224, 1.615, -1.5761, -0.1188],
    "left": [-1.6153, 1.5003, 1.5223, -1.615, -1.5761, 3.2604],
}


# --------------------------------------------------------------- math helpers
def _q2m(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _m2q(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion [x, y, z, w] (unit, w >= 0)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[3] < 0.0:
        q = -q
    return q


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# Robot kinematic constants taken from robot.xml (RM65-B-V on the torso).
_P_BASE = {
    "right": np.array([0.0, -0.09, 1.42]),
    "left": np.array([0.0, 0.09, 1.42]),
}
# Quaternions in robot.xml are written (w, x, y, z); _q2m takes (x, y, z, w).
_R_BASE = {
    "right": _q2m(0.5, -0.5, 0.5, 0.5),
    "left": _q2m(0.5, 0.5, 0.5, -0.5),
}
_P_LINK1 = np.array([0.0, 0.0, 0.2405])
_R_LINK2 = _q2m(
    0.49999999999662686,
    -0.49999999999662686,
    0.5000018366025516,
    0.4999981633974483,
)
_P_LINK3 = np.array([0.256, 0.0, 0.0])
_R_LINK3 = _q2m(0.0, 0.0, 0.7071080798594735, 0.7071054825112363)
_P_LINK4 = np.array([0.0, -0.21, 0.0])
_R_LINK4 = _q2m(0.7071080798594735, 0.0, 0.0, 0.7071054825112363)
_R_LINK5 = _q2m(-0.7071080798594735, 0.0, 0.0, 0.7071054825112363)
_P_LINK6 = np.array([0.0, -0.16748, 0.0])
_R_LINK6 = _q2m(0.7071080798594735, 0.0, 0.0, 0.7071054825112363)
_P_SITE = np.array([0.0, 0.0, 0.03 + 0.085])  # gripper base 0.03 + grasp site 0.085


def fk_arm(side: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics of the grasp site (TCP) in the robot world frame."""
    q = np.asarray(q, dtype=np.float64)
    p = _P_BASE[side].copy()
    R = _R_BASE[side].copy()
    p = p + R @ _P_LINK1
    R = R @ _rz(q[0])
    R = R @ _R_LINK2 @ _rz(q[1])
    p = p + R @ _P_LINK3
    R = R @ _R_LINK3 @ _rz(q[2])
    p = p + R @ _P_LINK4
    R = R @ _R_LINK4 @ _rz(q[3])
    R = R @ _R_LINK5 @ _rz(q[4])
    p = p + R @ _P_LINK6
    R = R @ _R_LINK6 @ _rz(q[5])
    return p + R @ _P_SITE, R


# ------------------------------------------------------------ input JSON helpers
def _coerce_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v) > 0.5
    if isinstance(v, dict):
        for key in ("pressed", "value", "state", "down"):
            if key in v:
                return _coerce_bool(v[key])
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on", "pressed", "down")
    return False


def _coerce_float(v: Any) -> float:
    if isinstance(v, dict):
        for key in ("value", "analog", "amount"):
            if key in v:
                return _coerce_float(v[key])
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _lookup(data: dict, arm: str, flat_keys: list[str], nested_keys: list[str]) -> Optional[Any]:
    for key in flat_keys:
        if key in data:
            return data[key]
    sub = data.get(arm)
    if isinstance(sub, dict):
        for key in nested_keys:
            if key in sub:
                return sub[key]
    return None


def get_grip(data: dict, arm: str) -> bool:
    flat = [f"grip_{arm}", f"clutch_{arm}", f"{arm}_grip", f"{arm}_clutch"]
    alias = "l" if arm == "left" else "r"
    flat += [f"grip_{alias}", f"clutch_{alias}"]
    val = _lookup(data, arm, flat, ["grip", "clutch"])
    return _coerce_bool(val) if val is not None else False


def get_trigger(data: dict, arm: str) -> float:
    flat = [f"trigger_{arm}", f"{arm}_trigger"]
    alias = "l" if arm == "left" else "r"
    flat += [f"trigger_{alias}"]
    val = _lookup(data, arm, flat, ["trigger"])
    return max(0.0, min(1.0, _coerce_float(val))) if val is not None else 0.0


class VrRetargetNode(Node):
    def __init__(self) -> None:
        super().__init__("vr_retarget_node")
        self._declare_parameters()
        self._load_parameters()

        # Validate / normalize vr_to_robot_matrix.
        M = np.asarray(self._vr_to_robot_matrix, dtype=np.float64)
        if M.size != 9:
            raise ValueError("vr_to_robot_matrix must have 9 elements")
        M = M.reshape(3, 3)
        U, _S, Vt = np.linalg.svd(M)
        M_ortho = U @ Vt
        if np.abs(M_ortho - M).max() > 1e-3:
            self.get_logger().warning(
                "vr_to_robot_matrix is not orthonormal; using its nearest rotation"
            )
        self._R_map = M_ortho
        self._scale = float(self._workspace_scale)
        self._ws_min = np.asarray(self._workspace_min, dtype=np.float64)
        self._ws_max = np.asarray(self._workspace_max, dtype=np.float64)
        if self._ws_min.shape != (3,) or self._ws_max.shape != (3,):
            raise ValueError("workspace_min / workspace_max must have 3 elements")
        if np.any(self._ws_min > self._ws_max):
            raise ValueError("workspace_min must be <= workspace_max elementwise")

        # Per-arm state.
        self._target_pos: dict[str, np.ndarray] = {}
        self._target_R: dict[str, np.ndarray] = {}
        for arm in ("right", "left"):
            p, R = fk_arm(arm, READY_Q[arm])
            self._target_pos[arm] = p
            self._target_R[arm] = R
        self._robot_tcp: dict[str, Optional[tuple[np.ndarray, np.ndarray]]] = {
            "right": None,
            "left": None,
        }
        self._ctrl_pose: dict[str, Optional[tuple[np.ndarray, np.ndarray]]] = {
            "right": None,
            "left": None,
        }
        self._ctrl_time: dict[str, float] = {"right": -1e9, "left": -1e9}
        self._engaged = {"right": False, "left": False}
        self._needs_reattach = {"right": False, "left": False}
        self._ctrl_ref: dict[str, Optional[tuple[np.ndarray, np.ndarray]]] = {
            "right": None,
            "left": None,
        }
        self._robot_ref: dict[str, Optional[tuple[np.ndarray, np.ndarray]]] = {
            "right": None,
            "left": None,
        }
        self._inputs: dict[str, Any] = {}
        self._grip = {"right": False, "left": False}
        self._trigger = {"right": 0.0, "left": 0.0}
        self._tracking_ok = True
        self._warned_no_pose = {"right": False, "left": False}
        # Before the first sync, target_pos/R hold the ready-keyframe fallback
        # above.  As soon as /joint_states arrives (or after the reset settles),
        # targets are synced to the robot's measured pose so environments with
        # a different reset keyframe (CarryEnv's side-grasp "carry_ready") keep
        # their arms in place instead of being pulled to the vertical ready pose.
        self._state_synced = False
        self._init_time = time.monotonic()
        self._reset_stamp_ns: Optional[int] = None
        self._reset_time: Optional[float] = None

        # ROS interfaces.
        self.create_subscription(
            PoseStamped, self._right_pose_topic,
            lambda msg: self._on_pose("right", msg), 10,
        )
        self.create_subscription(
            PoseStamped, self._left_pose_topic,
            lambda msg: self._on_pose("left", msg), 10,
        )
        self.create_subscription(String, self._inputs_topic, self._on_inputs, 10)
        if self._vr_status_topic:
            self.create_subscription(String, self._vr_status_topic, self._on_status, 10)
        self.create_subscription(JointState, self._joint_states_topic, self._on_joints, 10)
        if self._sim_reset_topic:
            self.create_subscription(String, self._sim_reset_topic, self._on_sim_reset, 10)

        self._pub_target = {
            "right": self.create_publisher(PoseStamped, self._right_target_topic, 10),
            "left": self.create_publisher(PoseStamped, self._left_target_topic, 10),
        }
        self._pub_gripper = {
            "right": self.create_publisher(Float32, self._right_gripper_topic, 10),
            "left": self.create_publisher(Float32, self._left_gripper_topic, 10),
        }
        self._pub_state = self.create_publisher(String, self._teleop_state_topic, 10)

        self._timer = self.create_timer(1.0 / self._publish_rate, self._on_timer)
        self.get_logger().info(
            "vr_retarget_node ready: rate=%.1f Hz, scale=%.2f, orientation_mode=%s, "
            "map det=%.2f"
            % (
                self._publish_rate, self._scale, self._orientation_mode,
                float(np.linalg.det(self._R_map)),
            )
        )

    # -------------------------------------------------------------- parameters
    def _declare_parameters(self) -> None:
        defaults = {
            "publish_rate": 30.0,
            "robot_frame": "world",
            "vr_to_robot_matrix": [
                0.0, 0.0, -1.0,
                -1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
            ],
            "workspace_scale": 1.0,
            "orientation_mode": "relative",
            "workspace_min": [0.05, -0.45, 1.02],
            "workspace_max": [0.60, 0.45, 1.45],
            "tracking_timeout": 0.5,
            "left_pose_topic": "/vr/left_controller/pose",
            "right_pose_topic": "/vr/right_controller/pose",
            "inputs_topic": "/vr/inputs",
            "vr_status_topic": "/vr/status",
            "joint_states_topic": "/joint_states",
            "left_target_topic": "/left_arm/target_pose",
            "right_target_topic": "/right_arm/target_pose",
            "left_gripper_topic": "/left_gripper/command",
            "right_gripper_topic": "/right_gripper/command",
            "teleop_state_topic": "/teleop/state",
            "sim_reset_topic": "/sim/reset",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self) -> None:
        gp = self.get_parameter
        self._publish_rate = max(1.0, float(gp("publish_rate").value))
        self._robot_frame = str(gp("robot_frame").value)
        self._vr_to_robot_matrix = list(gp("vr_to_robot_matrix").value)
        self._workspace_scale = float(gp("workspace_scale").value)
        self._orientation_mode = str(gp("orientation_mode").value)
        if self._orientation_mode not in ("relative", "clutch_ref"):
            raise ValueError("orientation_mode must be 'relative' or 'clutch_ref'")
        self._workspace_min = list(gp("workspace_min").value)
        self._workspace_max = list(gp("workspace_max").value)
        self._tracking_timeout = float(gp("tracking_timeout").value)
        self._left_pose_topic = str(gp("left_pose_topic").value)
        self._right_pose_topic = str(gp("right_pose_topic").value)
        self._inputs_topic = str(gp("inputs_topic").value)
        self._vr_status_topic = str(gp("vr_status_topic").value)
        self._joint_states_topic = str(gp("joint_states_topic").value)
        self._left_target_topic = str(gp("left_target_topic").value)
        self._right_target_topic = str(gp("right_target_topic").value)
        self._left_gripper_topic = str(gp("left_gripper_topic").value)
        self._right_gripper_topic = str(gp("right_gripper_topic").value)
        self._teleop_state_topic = str(gp("teleop_state_topic").value)
        self._sim_reset_topic = str(gp("sim_reset_topic").value)

    # ---------------------------------------------------------------- callbacks
    def _on_pose(self, arm: str, msg: PoseStamped) -> None:
        o = msg.pose.orientation
        if (o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w) < 1e-8:
            return
        p = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float64,
        )
        R = _q2m(o.x, o.y, o.z, o.w)
        self._ctrl_pose[arm] = (p, R)
        self._ctrl_time[arm] = time.monotonic()

    def _on_inputs(self, msg: String) -> None:
        text = (msg.data or "").strip()
        if not text:
            self._inputs = {}
        else:
            try:
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise ValueError("JSON must be an object")
                self._inputs = parsed
            except Exception as exc:
                self.get_logger().warning(f"ignoring invalid /vr/inputs JSON: {exc}")
                return
        for arm in ("right", "left"):
            self._grip[arm] = get_grip(self._inputs, arm)
            self._trigger[arm] = get_trigger(self._inputs, arm)
        for key in ("tracking", "tracking_ok", "valid", "ok"):
            if key in self._inputs:
                self._tracking_ok = _coerce_bool(self._inputs[key])
                break

    def _on_status(self, msg: String) -> None:
        text = (msg.data or "").strip()
        if not text:
            return
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                for key in ("tracking", "tracking_ok", "valid", "ok", "tracking_valid"):
                    if key in data:
                        self._tracking_ok = _coerce_bool(data[key])
                        return
        except Exception:
            low = text.lower()
            if "lost" in low or "invalid" in low:
                self._tracking_ok = False
            elif "ok" in low or "valid" in low or "tracking" in low:
                self._tracking_ok = True

    def _sync_targets_to_robot(self) -> None:
        for arm in ("right", "left"):
            tcp = self._robot_tcp.get(arm)
            if tcp is not None:
                self._target_pos[arm] = tcp[0].copy()
                self._target_R[arm] = tcp[1].copy()
        self._state_synced = True
        self._reset_stamp_ns = None
        self._reset_time = None
        self.get_logger().info(
            "target synced to measured robot pose "
            f"(left [{self._target_pos['left'][0]:.3f}, {self._target_pos['left'][1]:.3f}, "
            f"{self._target_pos['left'][2]:.3f}], "
            f"right [{self._target_pos['right'][0]:.3f}, {self._target_pos['right'][1]:.3f}, "
            f"{self._target_pos['right'][2]:.3f}])"
        )

    def _maybe_sync_targets(self, now: float) -> None:
        if self._state_synced:
            return
        if self._reset_stamp_ns is not None or self._reset_time is not None:
            if self._reset_time is not None and now - self._reset_time > 2.0:
                self._reset_stamp_ns = None
                self._reset_time = None
            else:
                return
        tcp_l = self._robot_tcp.get("left")
        tcp_r = self._robot_tcp.get("right")
        if tcp_l is not None and tcp_r is not None:
            self._sync_targets_to_robot()
        elif now - self._init_time > 2.0:
            # No /joint_states available: fall back to READY_Q targets.
            self._state_synced = True

    def _on_joints(self, msg: JointState) -> None:
        if self._reset_stamp_ns is not None:
            stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
            if stamp_ns <= self._reset_stamp_ns:
                return  # stale state from before the simulator reset
            self._reset_stamp_ns = None
            self._reset_time = None
        by_name = {n: float(p) for n, p in zip(msg.name, msg.position)}
        for arm in ("right", "left"):
            names = ARM_JOINT_NAMES[arm]
            if all(n in by_name for n in names):
                q = np.array([by_name[n] for n in names], dtype=np.float64)
                self._robot_tcp[arm] = fk_arm(arm, q)
        if not self._state_synced:
            if self._robot_tcp.get("left") is not None and self._robot_tcp.get("right") is not None:
                self._sync_targets_to_robot()

    def _on_sim_reset(self, _msg: String) -> None:
        for arm in ("right", "left"):
            if self._engaged[arm]:
                self.get_logger().info(f"sim reset: disengaging {arm} clutch")
            self._engaged[arm] = False
            self._needs_reattach[arm] = False
            self._ctrl_ref[arm] = None
            self._robot_ref[arm] = None
        # The env may reset the arms to a different keyframe (e.g. CarryEnv's
        # side-grasp pose).  Drop stale joint states and resync the targets to
        # the measured post-reset robot pose once fresh states arrive.
        self._state_synced = False
        self._init_time = time.monotonic()
        self._robot_tcp = {"right": None, "left": None}
        try:
            self._reset_stamp_ns = int(self.get_clock().now().nanoseconds)
        except Exception:
            self._reset_stamp_ns = None
        self._reset_time = time.monotonic()

    # -------------------------------------------------------------- control loop
    def _engage(self, arm: str, pose: tuple[np.ndarray, np.ndarray]) -> None:
        p_c, R_c = pose
        current_target = (self._target_pos[arm].copy(), self._target_R[arm].copy())
        self._ctrl_ref[arm] = (p_c.copy(), R_c.copy())
        self._robot_ref[arm] = current_target
        self._engaged[arm] = True
        self._needs_reattach[arm] = False
        self._warned_no_pose[arm] = False
        self.get_logger().info(
            f"{arm} clutch engaged at target "
            f"[{current_target[0][0]:.3f}, {current_target[0][1]:.3f}, {current_target[0][2]:.3f}]"
        )

    def _update_arm(self, arm: str, now: float) -> None:
        pose = self._ctrl_pose[arm]
        fresh = (
            pose is not None
            and self._tracking_ok
            and (now - self._ctrl_time[arm]) <= self._tracking_timeout
        )
        if not self._engaged[arm]:
            # Disengaged: hold the last TCP target (no feedback chasing of the
            # measured robot pose, which would drift under servo gravity sag).
            if self._grip[arm]:
                if fresh:
                    self._engage(arm, pose)
                elif not self._warned_no_pose[arm]:
                    self.get_logger().warning(
                        f"{arm} grip pressed but no fresh controller pose/tracking; waiting"
                    )
                    self._warned_no_pose[arm] = True
            return

        # Engaged: release stops following; next tick resyncs target to robot.
        if not self._grip[arm]:
            self._engaged[arm] = False
            self._needs_reattach[arm] = False
            self.get_logger().info(f"{arm} clutch released")
            return

        if not fresh:
            self._needs_reattach[arm] = True
            return
        if self._needs_reattach[arm]:
            # Tracking came back: re-anchor without a jump.
            self._ctrl_ref[arm] = (pose[0].copy(), pose[1].copy())
            self._robot_ref[arm] = (
                self._target_pos[arm].copy(),
                self._target_R[arm].copy(),
            )
            self._needs_reattach[arm] = False

        p_c, R_c = pose
        p_c0, R_c0 = self._ctrl_ref[arm]
        p_r0, R_r0 = self._robot_ref[arm]

        dp_vr = p_c - p_c0
        p_new = p_r0 + self._scale * (self._R_map @ dp_vr)
        p_new = np.clip(p_new, self._ws_min, self._ws_max)

        if self._orientation_mode == "relative":
            R_delta_vr = R_c @ R_c0.T
            R_delta_robot = self._R_map @ R_delta_vr @ self._R_map.T
            R_new = R_delta_robot @ R_r0
        else:  # clutch_ref
            R_new = R_r0.copy()

        # SVD re-orthonormalization protects against numerical drift.
        U, _S, Vt = np.linalg.svd(R_new)
        self._target_pos[arm] = p_new
        self._target_R[arm] = U @ Vt

    def _on_timer(self) -> None:
        now = time.monotonic()
        stamp = self.get_clock().now().to_msg()
        self._maybe_sync_targets(now)

        for arm in ("right", "left"):
            if self._state_synced:
                self._update_arm(arm, now)

        arms_state = {}
        for arm in ("right", "left"):
            q = _m2q(self._target_R[arm])
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = self._robot_frame
            p = self._target_pos[arm]
            msg.pose.position.x = float(p[0])
            msg.pose.position.y = float(p[1])
            msg.pose.position.z = float(p[2])
            msg.pose.orientation.x = float(q[0])
            msg.pose.orientation.y = float(q[1])
            msg.pose.orientation.z = float(q[2])
            msg.pose.orientation.w = float(q[3])
            if self._state_synced:
                self._pub_target[arm].publish(msg)

            gripper_open = 1.0 - self._trigger[arm]
            self._pub_gripper[arm].publish(Float32(data=float(gripper_open)))

            pose = self._ctrl_pose[arm]
            fresh = (
                pose is not None
                and self._tracking_ok
                and (now - self._ctrl_time[arm]) <= self._tracking_timeout
            )
            arms_state[arm] = {
                "engaged": bool(self._engaged[arm]),
                "grip": bool(self._grip[arm]),
                "trigger": float(self._trigger[arm]),
                "gripper_open": float(gripper_open),
                "has_controller_pose": pose is not None,
                "controller_pose_fresh": bool(fresh),
                "has_robot_state": self._robot_tcp[arm] is not None,
                "target_pos": [float(v) for v in p],
                "target_quat": [float(v) for v in q],
            }

        state = {
            "tracking_ok": bool(self._tracking_ok),
            "orientation_mode": self._orientation_mode,
            "workspace_scale": self._scale,
            "arms": arms_state,
        }
        self._pub_state.publish(String(data=json.dumps(state, separators=(",", ":"))))

    def destroy_node(self) -> None:
        try:
            self._timer.cancel()
        except Exception:
            pass
        super().destroy_node()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[VrRetargetNode] = None
    try:
        node = VrRetargetNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
