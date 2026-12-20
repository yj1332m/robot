#!/usr/bin/env python3
"""Mock VR bridge node for testing the teleoperation chain without VR hardware.

Pretends to be ``vr_bridge_node``: publishes controller poses and buttons on
the standard /vr/* topics at a fixed rate, driven by keyboard input in the
terminal where it runs.

Keys (operate on the robot TCP target directions; robot world frame):
    Right controller:  W/S = forward/back (+x/-x), A/D = left/right (+y/-y),
                       Q/E = up/down (+z/-z)
    Left controller:   I/K = forward/back (+x/-x), J/L = left/right (+y/-y),
                       U/O = up/down (+z/-z)
    G = toggle right clutch (grip button),  H = toggle left clutch
    Z = toggle right gripper (closed/open), X = toggle left gripper
    R = publish /sim/reset and release both clutches
    Ctrl+C = quit

Published topics (same contract as vr_bridge_node):
    /vr/right_controller/pose, /vr/left_controller/pose   geometry_msgs/PoseStamped
    /vr/inputs                                             std_msgs/String (JSON)
    /vr/status                                             std_msgs/String (JSON)
    /sim/reset                                             std_msgs/String (on key R)

Note: controller poses are sent in the VR tracking frame. The movement keys
specify a delta in the robot frame, which is converted to the VR frame with the
inverse of ``vr_to_robot_matrix`` (must match vr_retarget_node's parameter).
"""

from __future__ import annotations

import json
import os
import select
import sys
import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String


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


class MockVrBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("vr_bridge_node")
        self._declare_parameters()
        self._load_parameters()

        M = np.asarray(self._vr_to_robot_matrix, dtype=np.float64)
        if M.size != 9:
            raise ValueError("vr_to_robot_matrix must have 9 elements")
        M = M.reshape(3, 3)
        U, _S, Vt = np.linalg.svd(M)
        self._R_map = U @ Vt
        self._R_map_inv = self._R_map.T  # orthonormal -> inverse = transpose

        self._vr_pos = {
            "right": np.zeros(3, dtype=np.float64),
            "left": np.zeros(3, dtype=np.float64),
        }
        self._grip = {"right": False, "left": False}
        self._gripper_closed = {"right": False, "left": False}
        self._key_active: dict[str, float] = {}
        self._exit_requested = False
        self._dt = 1.0 / self._publish_rate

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
            self.get_logger().warning(f"keyboard input unavailable: {exc}")
            self._fd = None

        self._pub_pose = {
            "right": self.create_publisher(PoseStamped, self._right_pose_topic, 10),
            "left": self.create_publisher(PoseStamped, self._left_pose_topic, 10),
        }
        self._pub_inputs = self.create_publisher(String, self._inputs_topic, 10)
        self._pub_status = self.create_publisher(String, self._status_topic, 10)
        self._pub_reset = self.create_publisher(String, self._sim_reset_topic, 10)

        self._timer = self.create_timer(self._dt, self._on_timer)
        self.get_logger().info(
            "mock vr_bridge_node ready (%.1f Hz, speed=%.2f m/s)\n"
            "  right arm: W/S 前后(+x/-x)  A/D 左右(+y/-y)  Q/E 上下(+z/-z)   G 切换右clutch\n"
            "  left  arm: I/K 前后(+x/-x)  J/L 左右(+y/-y)  U/O 上下(+z/-z)   H 切换左clutch\n"
            "  Z 切换右夹爪(闭/开)   X 切换左夹爪   R 重置仿真   Ctrl+C 退出"
            % (self._publish_rate, self._move_speed)
        )
        if self._fd is None or not self._is_tty:
            self.get_logger().info(
                "stdin is not an interactive terminal; key events must be sent on stdin as bytes"
            )

    def _declare_parameters(self) -> None:
        defaults = {
            "publish_rate": 30.0,
            "move_speed": 0.12,       # m/s while a movement key is held
            "key_hold_time": 0.10,    # s each key event keeps moving (covers terminal repeat)
            "vr_to_robot_matrix": [
                0.0, 0.0, -1.0,
                -1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
            ],
            "frame_id": "vr_world",
            "left_pose_topic": "/vr/left_controller/pose",
            "right_pose_topic": "/vr/right_controller/pose",
            "inputs_topic": "/vr/inputs",
            "status_topic": "/vr/status",
            "sim_reset_topic": "/sim/reset",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self) -> None:
        gp = self.get_parameter
        self._publish_rate = max(1.0, float(gp("publish_rate").value))
        self._move_speed = max(0.0, float(gp("move_speed").value))
        self._key_hold_time = max(0.0, float(gp("key_hold_time").value))
        self._vr_to_robot_matrix = list(gp("vr_to_robot_matrix").value)
        self._frame_id = str(gp("frame_id").value)
        self._left_pose_topic = str(gp("left_pose_topic").value)
        self._right_pose_topic = str(gp("right_pose_topic").value)
        self._inputs_topic = str(gp("inputs_topic").value)
        self._status_topic = str(gp("status_topic").value)
        self._sim_reset_topic = str(gp("sim_reset_topic").value)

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
            self.get_logger().info("stdin closed; exiting")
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
            self.get_logger().info(f"right clutch (grip) -> {'PRESSED' if self._grip['right'] else 'released'}")
        elif ch == "h":
            self._grip["left"] = not self._grip["left"]
            self.get_logger().info(f"left clutch (grip) -> {'PRESSED' if self._grip['left'] else 'released'}")
        elif ch == "z":
            self._gripper_closed["right"] = not self._gripper_closed["right"]
            self.get_logger().info(
                f"right gripper -> {'CLOSED (trigger=1)' if self._gripper_closed['right'] else 'OPEN (trigger=0)'}"
            )
        elif ch == "x":
            self._gripper_closed["left"] = not self._gripper_closed["left"]
            self.get_logger().info(
                f"left gripper -> {'CLOSED (trigger=1)' if self._gripper_closed['left'] else 'OPEN (trigger=0)'}"
            )
        elif ch == "r":
            self._grip = {"right": False, "left": False}
            self._key_active.clear()
            self._vr_pos = {"right": np.zeros(3), "left": np.zeros(3)}
            self._pub_reset.publish(String(data="reset"))
            self.get_logger().info("published /sim/reset; clutches released")

    # ------------------------------------------------------------- main timer
    def _on_timer(self) -> None:
        self._poll_keys()
        now = time.monotonic()
        dt = self._dt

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

        stamp = self.get_clock().now().to_msg()
        for arm in ("right", "left"):
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = self._frame_id
            p = self._vr_pos[arm]
            msg.pose.position.x = float(p[0])
            msg.pose.position.y = float(p[1])
            msg.pose.position.z = float(p[2])
            msg.pose.orientation.w = 1.0
            self._pub_pose[arm].publish(msg)

        trigger_right = 1.0 if self._gripper_closed["right"] else 0.0
        trigger_left = 1.0 if self._gripper_closed["left"] else 0.0
        inputs = {
            "trigger_left": trigger_left,
            "trigger_right": trigger_right,
            "grip_left": bool(self._grip["left"]),
            "grip_right": bool(self._grip["right"]),
            "tracking": True,
        }
        self._pub_inputs.publish(String(data=json.dumps(inputs, separators=(",", ":"))))
        self._pub_status.publish(
            String(data=json.dumps({"tracking": True, "mock": True}, separators=(",", ":")))
        )

    def destroy_node(self) -> None:
        try:
            self._timer.cancel()
        except Exception:
            pass
        if self._is_tty and self._old_term is not None and self._fd is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)
            except Exception:
                pass
        super().destroy_node()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[MockVrBridgeNode] = None
    try:
        node = MockVrBridgeNode()
        while rclpy.ok() and not node._exit_requested:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
