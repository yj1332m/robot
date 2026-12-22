#!/usr/bin/env python3
"""VR bridge node: hardware backend -> normalized /vr/* ROS topics.

Selects a backend with the ``backend`` parameter (``mock``, ``openvr``,
``gamepad``, ``udp``) and publishes the same interface that
``vr_retarget_node`` expects:

Publishes
---------
    /vr/right_controller/pose   geometry_msgs/PoseStamped (VR tracking frame)
    /vr/left_controller/pose    geometry_msgs/PoseStamped (VR tracking frame)
    /vr/inputs                  std_msgs/String (JSON)
        {"trigger_left", "trigger_right", "grip_left", "grip_right", "tracking"}
    /vr/status                  std_msgs/String (JSON)
        {"tracking", "connected", "backend", "left_valid", "right_valid", ...}

Also forwards reset requests from the backend (e.g. mock key R) to
``/sim/reset``.

Poses are only published for controllers that are currently tracked; a
backend marks untracked controllers via ``tracking: false`` and/or by not
publishing fresh poses, which ``vr_retarget_node`` handles as tracking loss.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

from .backends import BACKENDS, VrBackend, VrState, create_backend, resolve_backend_name
from .backends.base import normalize_quaternion


class VrBridgeNode(Node):
    def __init__(self, default_backend: str = "mock") -> None:
        super().__init__("vr_bridge_node")
        self.declare_parameter("backend", default_backend)
        self.declare_parameter("publish_rate", 30.0)
        self.declare_parameter("frame_id", "vr_world")
        self.declare_parameter("left_pose_topic", "/vr/left_controller/pose")
        self.declare_parameter("right_pose_topic", "/vr/right_controller/pose")
        self.declare_parameter("inputs_topic", "/vr/inputs")
        self.declare_parameter("status_topic", "/vr/status")
        self.declare_parameter("sim_reset_topic", "/sim/reset")

        # Declare every backend's parameters so a single YAML file can hold
        # configuration for all backends and switching only needs `backend`.
        for cls in BACKENDS.values():
            for param_name, spec in cls.PARAMS.items():
                default = spec[0] if isinstance(spec, (tuple, list)) else spec
                self.declare_parameter(param_name, default)

        gp = self.get_parameter
        self._backend_name = resolve_backend_name(str(gp("backend").value))
        self._publish_rate = max(1.0, float(gp("publish_rate").value))
        self._frame_id = str(gp("frame_id").value)
        if not self._frame_id:
            self._frame_id = BACKENDS[self._backend_name].default_frame_id
        self._left_pose_topic = str(gp("left_pose_topic").value)
        self._right_pose_topic = str(gp("right_pose_topic").value)
        self._inputs_topic = str(gp("inputs_topic").value)
        self._status_topic = str(gp("status_topic").value)
        self._sim_reset_topic = str(gp("sim_reset_topic").value)

        backend_cls = BACKENDS[self._backend_name]
        backend_params = {
            name: gp(name).value for name in backend_cls.PARAMS
        }
        self._backend: VrBackend = create_backend(
            self._backend_name,
            backend_params,
            self.get_logger(),
            reset_callback=self._publish_reset,
        )

        self._pub_pose = {
            "left": self.create_publisher(PoseStamped, self._left_pose_topic, 10),
            "right": self.create_publisher(PoseStamped, self._right_pose_topic, 10),
        }
        self._pub_inputs = self.create_publisher(String, self._inputs_topic, 10)
        self._pub_status = self.create_publisher(String, self._status_topic, 10)
        self._pub_reset = self.create_publisher(String, self._sim_reset_topic, 10)

        self._dt_nominal = 1.0 / self._publish_rate
        self._last_tick: Optional[float] = None
        self._timer = self.create_timer(self._dt_nominal, self._on_timer)
        self.get_logger().info(
            "vr_bridge_node ready: backend=%s (%s), rate=%.1f Hz, frame=%s"
            % (
                self._backend_name,
                self._backend.description,
                self._publish_rate,
                self._frame_id,
            )
        )

    @property
    def exit_requested(self) -> bool:
        return bool(self._backend.exit_requested)

    def _publish_reset(self, payload: str = "reset") -> None:
        self._pub_reset.publish(String(data=payload))

    # ---------------------------------------------------------------- publish
    def _on_timer(self) -> None:
        now = time.monotonic()
        if self._last_tick is None:
            dt = self._dt_nominal
        else:
            dt = now - self._last_tick
            if dt <= 0.0:
                dt = self._dt_nominal
            dt = min(dt, 0.1)  # avoid huge jumps after pauses
        self._last_tick = now

        try:
            state: VrState = self._backend.poll(now, dt)
        except Exception as exc:  # keep the node alive, report clearly
            self.get_logger().error(f"backend {self._backend_name} poll failed: {exc}")
            state = VrState(tracking=False, connected=False, info={"error": str(exc)})

        stamp = self.get_clock().now().to_msg()
        for arm in ("left", "right"):
            ctrl = getattr(state, arm)
            if not (state.tracking and ctrl.valid):
                continue
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = self._frame_id
            p = np.asarray(ctrl.position, dtype=np.float64).reshape(3)
            msg.pose.position.x = float(p[0])
            msg.pose.position.y = float(p[1])
            msg.pose.position.z = float(p[2])
            q = normalize_quaternion(ctrl.orientation)
            msg.pose.orientation.x = float(q[0])
            msg.pose.orientation.y = float(q[1])
            msg.pose.orientation.z = float(q[2])
            msg.pose.orientation.w = float(q[3])
            self._pub_pose[arm].publish(msg)

        left = state.left
        right = state.right
        inputs = {
            "trigger_left": round(float(np.clip(left.trigger, 0.0, 1.0)), 4),
            "trigger_right": round(float(np.clip(right.trigger, 0.0, 1.0)), 4),
            "grip_left": bool(left.grip),
            "grip_right": bool(right.grip),
            "tracking": bool(state.tracking),
        }
        self._pub_inputs.publish(String(data=json.dumps(inputs, separators=(",", ":"))))

        status = {
            "tracking": bool(state.tracking),
            "connected": bool(state.connected),
            "backend": self._backend_name,
            "frame_id": self._frame_id,
            "left_valid": bool(state.tracking and left.valid),
            "right_valid": bool(state.tracking and right.valid),
        }
        if left.buttons:
            status["left_buttons"] = {k: bool(v) for k, v in left.buttons.items()}
        if right.buttons:
            status["right_buttons"] = {k: bool(v) for k, v in right.buttons.items()}
        if state.info:
            for key, value in state.info.items():
                status.setdefault(key, value)
        self._pub_status.publish(
            String(data=json.dumps(status, separators=(",", ":"), default=str))
        )

    def destroy_node(self) -> None:
        try:
            self._timer.cancel()
        except Exception:
            pass
        try:
            self._backend.close()
        except Exception:
            pass
        super().destroy_node()


def main(args: Optional[list[str]] = None, default_backend: str = "mock") -> None:
    rclpy.init(args=args)
    node: Optional[VrBridgeNode] = None
    exit_code = 0
    try:
        node = VrBridgeNode(default_backend=default_backend)
        while rclpy.ok() and not node.exit_requested:
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        print(f"[vr_bridge_node] ERROR: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
