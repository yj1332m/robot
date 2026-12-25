#!/usr/bin/env python3
"""Arm controller node: TCP target pose -> IK -> joint trajectory.

Run one instance per arm (parameter ``arm`` = "left" or "right").

Subscribes
----------
    /<arm>_arm/target_pose   geometry_msgs/PoseStamped  (TCP target in robot world frame)
    /joint_states            sensor_msgs/JointState     (current joint positions)

Publishes
---------
    /<arm>_arm/joint_trajectory  trajectory_msgs/JointTrajectory (6 joint positions -> sim/driver)
    /<arm>_arm/status            std_msgs/String (JSON: status, errors, joints, target)

Algorithm
---------
Every control tick (default 30 Hz):
  1. Seed from the measured joints (+ /joint_states) and run damped-least-squares IK
     (up to ``ik_iterations`` iterations) toward the latest TCP target pose using
     the exact RM65-B-V forward kinematics / analytic Jacobian from robot.xml.
  2. Clamp to joint limits, limit the per-tick change to ``max_joint_velocity * dt``.
  3. Publish the result as a single-point JointTrajectory (held by sim_robot_node
     until the next command).
Status values: "idle" (no target yet), "moving", "reached", "error" (target
non-finite or far outside reachable pose).
"""

from __future__ import annotations

import json
import math
import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


ARM_JOINT_NAMES = {
    "right": [f"right_arm_joint_{i}" for i in range(1, 7)],
    "left": [f"left_arm_joint_{i}" for i in range(1, 7)],
}

# "ready" keyframe arm joint angles from robot.xml (initial seed before joint_states).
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


# Robot kinematic constants from robot.xml (RM65-B-V on the torso).
_P_BASE = {
    "right": np.array([0.0, -0.09, 1.42]),
    "left": np.array([0.0, 0.09, 1.42]),
}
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
_P_SITE = np.array([0.0, 0.0, 0.03 + 0.085])


def fk_jac_arm(side: str, q: np.ndarray):
    """Forward kinematics + spatial Jacobian (6x6) of the grasp site in world frame."""
    q = np.asarray(q, dtype=np.float64)
    p = _P_BASE[side].copy()
    R = _R_BASE[side].copy()
    axes = []
    origins = []

    # link 1 / joint 1
    p = p + R @ _P_LINK1
    axes.append(R[:, 2].copy()); origins.append(p.copy())
    R = R @ _rz(q[0])
    # link 2 / joint 2
    R = R @ _R_LINK2
    axes.append(R[:, 2].copy()); origins.append(p.copy())
    R = R @ _rz(q[1])
    # link 3 / joint 3
    p = p + R @ _P_LINK3
    R = R @ _R_LINK3
    axes.append(R[:, 2].copy()); origins.append(p.copy())
    R = R @ _rz(q[2])
    # link 4 / joint 4
    p = p + R @ _P_LINK4
    R = R @ _R_LINK4
    axes.append(R[:, 2].copy()); origins.append(p.copy())
    R = R @ _rz(q[3])
    # link 5 / joint 5
    R = R @ _R_LINK5
    axes.append(R[:, 2].copy()); origins.append(p.copy())
    R = R @ _rz(q[4])
    # link 6 / joint 6
    p = p + R @ _P_LINK6
    R = R @ _R_LINK6
    axes.append(R[:, 2].copy()); origins.append(p.copy())
    R = R @ _rz(q[5])
    # grasp site
    p_site = p + R @ _P_SITE

    J = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        z = axes[i]
        J[:3, i] = np.cross(z, p_site - origins[i])
        J[3:, i] = z
    return p_site, R, J


def rotation_error(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """World-frame rotation vector that rotates R_current to R_target."""
    R_err = R_target @ R_current.T
    q = _m2q(R_err)
    v = q[:3]
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.zeros(3)
    angle = 2.0 * math.atan2(n, float(q[3]))
    return v * (angle / n)


class ArmControllerNode(Node):
    def __init__(self) -> None:
        super().__init__("arm_controller_node")
        self._declare_parameters()
        self._load_parameters()
        self._arm = self.arm
        if self._arm not in ("left", "right"):
            raise ValueError("parameter 'arm' must be 'left' or 'right'")

        self._q_measured: Optional[np.ndarray] = None
        self._q_cmd: Optional[np.ndarray] = None
        self._target_pos: Optional[np.ndarray] = None
        self._target_R: Optional[np.ndarray] = None
        self._last_target_pos: Optional[np.ndarray] = None
        self._last_target_R: Optional[np.ndarray] = None
        self._last_cmd_reached = False
        self._reset_time: Optional[float] = None
        self._reset_stamp_ns: Optional[int] = None
        self._last_status = ""
        self._last_status_log_time = 0.0
        self._dt = 1.0 / self._control_rate

        self.create_subscription(PoseStamped, self._target_pose_topic, self._on_target_pose, 10)
        self.create_subscription(JointState, self._joint_states_topic, self._on_joint_states, 10)
        if self._sim_reset_topic:
            self.create_subscription(String, self._sim_reset_topic, self._on_sim_reset, 10)

        self._pub_traj = self.create_publisher(JointTrajectory, self._trajectory_topic, 10)
        self._pub_status = self.create_publisher(String, self._status_topic, 10)

        self._timer = self.create_timer(self._dt, self._on_timer)
        self.get_logger().info(
            "arm_controller_node ready: arm=%s rate=%.1f Hz target=%s traj=%s"
            % (self._arm, self._control_rate, self._target_pose_topic, self._trajectory_topic)
        )

    # -------------------------------------------------------------- parameters
    def _declare_parameters(self) -> None:
        defaults = {
            "arm": "right",
            "control_rate": 30.0,
            "damping": 0.05,
            "orientation_weight": 0.8,
            "ik_iterations": 20,
            "ik_step_limit": 0.2,
            "ik_pos_tolerance": 1e-4,
            "ik_rot_tolerance": 1e-4,
            "position_tolerance": 0.01,
            "orientation_tolerance": 0.05,
            "error_position_tolerance": 0.15,
            "error_orientation_tolerance": 0.6,
            "max_joint_velocity": 1.5,
            "joint_lower_limits": [-3.106, -2.2689, -2.356, -3.106, -2.234, -6.28],
            "joint_upper_limits": [3.106, 2.2689, 2.356, 3.106, 2.234, 6.28],
            "joint_states_topic": "/joint_states",
            "target_pose_topic": "",
            "trajectory_topic": "",
            "status_topic": "",
            "sim_reset_topic": "/sim/reset",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self) -> None:
        gp = self.get_parameter
        self.arm = str(gp("arm").value)
        self._control_rate = max(1.0, float(gp("control_rate").value))
        self._damping = max(1e-4, float(gp("damping").value))
        self._orientation_weight = max(0.0, float(gp("orientation_weight").value))
        self._ik_iterations = max(1, int(gp("ik_iterations").value))
        self._ik_step_limit = max(1e-3, float(gp("ik_step_limit").value))
        self._ik_pos_tol = max(1e-7, float(gp("ik_pos_tolerance").value))
        self._ik_rot_tol = max(1e-7, float(gp("ik_rot_tolerance").value))
        self._pos_tol = float(gp("position_tolerance").value)
        self._rot_tol = float(gp("orientation_tolerance").value)
        self._err_pos_tol = float(gp("error_position_tolerance").value)
        self._err_rot_tol = float(gp("error_orientation_tolerance").value)
        self._max_vel = max(0.0, float(gp("max_joint_velocity").value))
        self._q_low = np.asarray(gp("joint_lower_limits").value, dtype=np.float64)
        self._q_high = np.asarray(gp("joint_upper_limits").value, dtype=np.float64)
        if self._q_low.shape != (6,) or self._q_high.shape != (6,):
            raise ValueError("joint limits must have 6 elements")
        self._joint_states_topic = str(gp("joint_states_topic").value)
        arm = self.arm
        self._target_pose_topic = str(gp("target_pose_topic").value) or f"/{arm}_arm/target_pose"
        self._trajectory_topic = str(gp("trajectory_topic").value) or f"/{arm}_arm/joint_trajectory"
        self._status_topic = str(gp("status_topic").value) or f"/{arm}_arm/status"
        self._sim_reset_topic = str(gp("sim_reset_topic").value)

    # ---------------------------------------------------------------- callbacks
    def _on_target_pose(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        o = msg.pose.orientation
        vals = [p.x, p.y, p.z, o.x, o.y, o.z, o.w]
        if not all(math.isfinite(float(v)) for v in vals):
            self.get_logger().warning(f"{self._arm}: ignoring non-finite target_pose")
            return
        if (o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w) < 1e-8:
            self.get_logger().warning(f"{self._arm}: ignoring target_pose with zero quaternion")
            return
        self._target_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self._target_R = _q2m(o.x, o.y, o.z, o.w)

    def _on_sim_reset(self, _msg: String) -> None:
        # The simulator jumps to the ready pose only after it finishes its reset
        # (which can take ~0.2-1 s with randomized garment/model rebuild).  Drop
        # the old command and ignore /joint_states stamped before this reset;
        # solve again only once a fresh post-reset joint state arrives so the
        # IK seed is the real ready pose (avoids getting stuck in a wrong IK
        # branch after the arm was moved before reset).
        self._q_cmd = None
        self._q_measured = None
        self._target_pos = None
        self._target_R = None
        self._last_target_pos = None
        self._last_target_R = None
        self._last_cmd_reached = False
        self._reset_time = time.monotonic()
        try:
            self._reset_stamp_ns = int(self.get_clock().now().nanoseconds)
        except Exception:
            self._reset_stamp_ns = None

    def _on_joint_states(self, msg: JointState) -> None:
        if self._reset_stamp_ns is not None:
            stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
            if stamp_ns <= self._reset_stamp_ns:
                return  # stale state from before the simulator reset
            self._reset_stamp_ns = None
            self._reset_time = None
        names = ARM_JOINT_NAMES[self._arm]
        by_name = {n: float(v) for n, v in zip(msg.name, msg.position)}
        if all(n in by_name for n in names):
            self._q_measured = np.array([by_name[n] for n in names], dtype=np.float64)

    # ---------------------------------------------------------------------- IK
    def _solve_ik(
        self, q_seed: np.ndarray, p_target: np.ndarray, R_target: np.ndarray
    ) -> tuple[np.ndarray, float, float, bool]:
        q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), self._q_low, self._q_high)
        converged = False
        ep_n = er_n = float("inf")
        for _ in range(self._ik_iterations):
            p, R, J = fk_jac_arm(self._arm, q)
            ep = p_target - p
            er = rotation_error(R_target, R)
            ep_n = float(np.linalg.norm(ep))
            er_n = float(np.linalg.norm(er))
            if ep_n <= self._ik_pos_tol and er_n <= self._ik_rot_tol:
                converged = True
                break
            w = self._orientation_weight
            Jw = J.copy()
            Jw[3:, :] *= w
            e = np.concatenate([ep, w * er])
            A = Jw @ Jw.T + (self._damping ** 2) * np.eye(6)
            try:
                y = np.linalg.solve(A, e)
            except np.linalg.LinAlgError:
                y = np.linalg.lstsq(A, e, rcond=None)[0]
            dq = Jw.T @ y
            max_dq = float(np.max(np.abs(dq)))
            if max_dq > self._ik_step_limit:
                dq *= self._ik_step_limit / max_dq
            q = np.clip(q + dq, self._q_low, self._q_high)
        # Final errors at the returned solution.
        p, R, _J = fk_jac_arm(self._arm, q)
        ep_n = float(np.linalg.norm(p_target - p))
        er_n = float(np.linalg.norm(rotation_error(R_target, R)))
        if ep_n <= self._ik_pos_tol and er_n <= self._ik_rot_tol:
            converged = True
        return q, ep_n, er_n, converged

    # -------------------------------------------------------------- control loop
    def _on_timer(self) -> None:
        stamp = self.get_clock().now().to_msg()
        if self._target_pos is None or self._target_R is None:
            self._publish_status(stamp, "idle", False, 0.0, 0.0, None)
            return
        if self._reset_stamp_ns is not None:
            # Wait for the first post-reset /joint_states; fall back after 2 s
            # in case the simulator publishes no stamped state.
            if self._reset_time is not None and time.monotonic() - self._reset_time > 2.0:
                self._reset_stamp_ns = None
                self._reset_time = None
            else:
                return
        elif self._reset_time is not None:
            # Fresh post-reset state already received.
            self._reset_time = None
        if self._q_measured is None and self._q_cmd is None:
            # Wait for the first real /joint_states before seeding IK; seeding
            # from READY_Q can pick the wrong IK branch for a custom reset
            # pose such as CarryEnv's side-grasp carry_ready keyframe.
            self._publish_status(stamp, "idle", False, 0.0, 0.0, None)
            return

        target_unchanged = (
            self._last_target_pos is not None
            and self._last_target_R is not None
            and np.allclose(self._target_pos, self._last_target_pos, atol=1e-9, rtol=0.0)
            and np.allclose(self._target_R, self._last_target_R, atol=1e-9, rtol=0.0)
        )
        if (
            target_unchanged
            and self._q_cmd is not None
            and self._last_cmd_reached
        ):
            # Target unchanged and already at an exact IK solution: keep the
            # command fixed (no feedback with measured joints, no jitter).
            q_cmd = self._q_cmd.copy()
            pos_err = 0.0
            rot_err = 0.0
            converged = True
        else:
            if self._q_cmd is not None:
                seed = self._q_cmd
            elif self._q_measured is not None:
                seed = self._q_measured
            else:
                seed = np.array(READY_Q[self._arm], dtype=np.float64)

            q_sol, pos_err, rot_err, converged = self._solve_ik(
                seed, self._target_pos, self._target_R
            )

            # Velocity limit relative to the previous commanded joint positions.
            prev = self._q_cmd if self._q_cmd is not None else seed
            delta = q_sol - prev
            max_delta = self._max_vel * self._dt
            if max_delta > 0.0:
                max_abs = float(np.max(np.abs(delta)))
                if max_abs > max_delta:
                    delta *= max_delta / max_abs
            q_cmd = np.clip(prev + delta, self._q_low, self._q_high)
            self._q_cmd = q_cmd
            self._last_target_pos = self._target_pos.copy()
            self._last_target_R = self._target_R.copy()

        # Publish single-point trajectory (position target held by sim_robot_node).
        traj = JointTrajectory()
        traj.header.stamp = stamp
        traj.joint_names = list(ARM_JOINT_NAMES[self._arm])
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q_cmd]
        pt.time_from_start.sec = 0
        pt.time_from_start.nanosec = 0
        traj.points = [pt]
        self._pub_traj.publish(traj)

        # Evaluate command pose error (what the robot is being commanded toward).
        p_cmd, R_cmd, _ = fk_jac_arm(self._arm, q_cmd)
        cmd_pos_err = float(np.linalg.norm(self._target_pos - p_cmd))
        cmd_rot_err = float(np.linalg.norm(rotation_error(self._target_R, R_cmd)))

        # Status classification.
        if cmd_pos_err <= self._pos_tol and cmd_rot_err <= self._rot_tol:
            status = "reached"
        elif cmd_pos_err > self._err_pos_tol or cmd_rot_err > self._err_rot_tol:
            status = "error"
        else:
            status = "moving"
        reached = status == "reached"
        # Only cache/reuse the command once it actually equals an exact IK
        # solution (tight tolerance), not merely when within status tolerance.
        self._last_cmd_reached = bool(
            converged
            and cmd_pos_err <= self._ik_pos_tol
            and cmd_rot_err <= self._ik_rot_tol
        )
        self._publish_status(
            stamp, status, reached, cmd_pos_err, cmd_rot_err,
            q_cmd, converged=converged, seed_err=(pos_err, rot_err),
        )
        self._maybe_log_status(status, cmd_pos_err, cmd_rot_err)

    def _publish_status(
        self,
        stamp,
        status: str,
        reached: bool,
        pos_err: float,
        rot_err: float,
        q_cmd: Optional[np.ndarray],
        converged: bool = False,
        seed_err: Optional[tuple[float, float]] = None,
    ) -> None:
        msg = {
            "arm": self._arm,
            "status": status,
            "reached": bool(reached),
            "pos_error": float(pos_err),
            "rot_error": float(rot_err),
            "ik_converged": bool(converged),
            "joints": [float(v) for v in q_cmd] if q_cmd is not None else None,
            "target_pos": [float(v) for v in self._target_pos] if self._target_pos is not None else None,
            "target_quat": [float(v) for v in _m2q(self._target_R)] if self._target_R is not None else None,
            "sim_time": float(self.get_clock().now().nanoseconds * 1e-9),
        }
        if seed_err is not None:
            msg["seed_pos_error"] = float(seed_err[0])
            msg["seed_rot_error"] = float(seed_err[1])
        self._pub_status.publish(String(data=json.dumps(msg, separators=(",", ":"))))

    def _maybe_log_status(self, status: str, pos_err: float, rot_err: float) -> None:
        if status == self._last_status:
            return
        now = time.monotonic()
        if status == "error" or now - self._last_status_log_time > 0.5:
            self.get_logger().info(
                f"{self._arm}: {self._last_status or 'init'} -> {status} "
                f"(pos_err={pos_err * 1000:.1f}mm, rot_err={rot_err:.3f}rad)"
            )
            self._last_status_log_time = now
        self._last_status = status

    def destroy_node(self) -> None:
        try:
            self._timer.cancel()
        except Exception:
            pass
        super().destroy_node()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[ArmControllerNode] = None
    try:
        node = ArmControllerNode()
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
