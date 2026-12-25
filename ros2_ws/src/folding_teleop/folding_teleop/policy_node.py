#!/usr/bin/env python3
"""Policy inference node: LeRobot policy checkpoint -> robot joint targets.

Runs a trained LeRobot policy in closed loop.  Like ``sim_robot_node`` and
``data_recorder_node``, the actual LeRobot/torch inference happens in a
subprocess (``lerobot_policy_worker.py``) running with the project's
``.venv-lerobot`` Python 3.12 environment, while this ROS 2 node (Python 3.10)
handles topics and action conversion.

Subscribed topics
-----------------
    /sim/observation               std_msgs/Float32MultiArray  (64-dim obs -> observation.state)
    /camera/color/image_raw        sensor_msgs/Image           (head camera RGB -> observation.images.head)
    /camera/left_wrist/image_raw   sensor_msgs/Image           (optional: observation.images.left_wrist)
    /camera/right_wrist/image_raw  sensor_msgs/Image           (optional: observation.images.right_wrist)
    /sim/cloth_state               std_msgs/String             (garment -> task string)
    /joint_states                  sensor_msgs/JointState      (measured arm joints for safety rate limit)
    /sim/reset                     std_msgs/String             (reset policy queue + wait for fresh obs)
    /policy/command                std_msgs/String             ("pause", "resume", "reset")

Published topics
----------------
    /right_arm/joint_trajectory    trajectory_msgs/JointTrajectory  (6 joint position targets)
    /left_arm/joint_trajectory     trajectory_msgs/JointTrajectory
    /right_gripper/command         std_msgs/Float32  (0 = closed, 1 = open)
    /left_gripper/command          std_msgs/Float32
    /policy/state                  std_msgs/String   (JSON status, 1 Hz)

Do NOT run ``vr_retarget_node`` / ``arm_controller_node`` at the same time:
they publish the same joint_trajectory / gripper topics.  In policy mode run
only the simulator (or real robot driver) + this node (and optionally the data
recorder for evaluation videos).

Action mapping (matches the recorded LeRobot dataset / FoldingEnv action):
    action[0:6]   right arm joints, normalized [-1, 1] -> lower + (a+1)/2*(upper-lower)
    action[6:12]  left arm joints
    action[12]    right gripper: 1 - 2*open  ->  open = (1 - a) / 2
    action[13]    left gripper
"""

from __future__ import annotations

import json
import os
import select
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32, Float32MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .garment_tasks import task_for_garment


ARM_JOINT_NAMES = {
    "right": [f"right_arm_joint_{i}" for i in range(1, 7)],
    "left": [f"left_arm_joint_{i}" for i in range(1, 7)],
}


# ------------------------------------------------------------ worker framing
def _read_exact(stream, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_msg(stream):
    hdr = _read_exact(stream, 4)
    if len(hdr) < 4:
        return None
    (header_len,) = struct.unpack(">I", hdr)
    if header_len <= 0 or header_len > 64 * 1024 * 1024:
        raise ValueError(f"invalid header length {header_len}")
    data = _read_exact(stream, header_len)
    if len(data) < header_len:
        return None
    header = json.loads(data.decode("utf-8"))
    payload_len = int(header.pop("payload_len", 0))
    payload = _read_exact(stream, payload_len) if payload_len > 0 else b""
    if payload_len > 0 and len(payload) < payload_len:
        return None
    return header, payload


def send_msg(stream, header: dict, payload: bytes = b"") -> None:
    header = dict(header)
    header["payload_len"] = len(payload)
    data = json.dumps(header, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack(">I", len(data)))
    stream.write(data)
    if payload:
        stream.write(payload)
    stream.flush()


def _find_project_roots() -> list[Path]:
    roots: list[Path] = []
    env_home = os.environ.get("FOLDING_HOME")
    if env_home:
        roots.append(Path(env_home).expanduser().resolve())
    here = Path(__file__).resolve()
    for base in [here.parent] + list(here.parents):
        if (base / "folding_env.py").is_file():
            roots.append(base)
            break
    roots.append(Path.home() / "桌面" / "robot")
    roots.append(Path.cwd())
    return roots


def _image_to_rgb_bytes(msg: Image) -> Optional[tuple[int, int, bytes]]:
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    encoding = (msg.encoding or "").strip().lower()
    data = bytes(msg.data)
    if encoding in ("rgb8", "8uc3"):
        if len(data) != h * w * 3:
            return None
        return h, w, data
    if encoding == "bgr8":
        if len(data) != h * w * 3:
            return None
        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        return h, w, np.ascontiguousarray(arr[:, :, ::-1]).tobytes()
    if encoding in ("rgba8", "bgra8"):
        if len(data) != h * w * 4:
            return None
        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        if encoding == "bgra8":
            arr = arr[:, :, ::-1]
        return h, w, np.ascontiguousarray(arr).tobytes()
    if encoding == "mono8":
        if len(data) != h * w:
            return None
        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w)
        return h, w, np.ascontiguousarray(np.repeat(arr[:, :, None], 3, axis=2)).tobytes()
    return None


class PolicyNode(Node):
    def __init__(self) -> None:
        super().__init__("policy_node")
        self._declare_parameters()
        self._load_parameters()

        self._worker: Optional[subprocess.Popen] = None
        self._worker_lock = threading.RLock()
        self._shutting_down = False
        self._exit_requested = False
        self._paused = not self._enabled_param
        self._last_worker_error_log = -1e9

        # Latest observations / state.
        self._last_obs: Optional[list[float]] = None
        self._images: dict[str, dict[str, Any]] = {}
        self._current_garment: Optional[str] = None
        self._current_env_task: Optional[str] = None
        self._env_type: Optional[str] = None
        self._measured_arms: dict[str, Optional[list[float]]] = {"right": None, "left": None}
        self._last_targets: dict[str, Optional[list[float]]] = {"right": None, "left": None}
        self._skip_until = 0.0

        # Status.
        self._policy_info: dict[str, Any] = {}
        self._last_action: Optional[list[float]] = None
        self._last_infer_ms = 0.0
        self._last_queued = 0
        self._action_count = 0
        self._infer_errors = 0
        self._last_message = "starting"

        # Keyboard (optional interactive terminal).
        self._fd: Optional[int] = None
        self._old_term = None
        self._is_tty = False
        self._setup_keyboard()

        self._required_image_features: list[str] = []
        self._start_worker()

        # ROS interfaces.
        self.create_subscription(Float32MultiArray, self._observation_topic, self._on_observation, 10)
        for feature_name in self._required_image_features:
            topic = self._camera_topics[feature_name]
            self.create_subscription(
                Image, topic, lambda msg, k=feature_name: self._on_image(k, msg), 2
            )
        self.create_subscription(String, self._cloth_state_topic, self._on_cloth_state, 10)
        self.create_subscription(JointState, self._joint_states_topic, self._on_joint_states, 10)
        self.create_subscription(String, self._reset_topic, self._on_sim_reset, 10)
        self.create_subscription(String, self._command_topic, self._on_command, 10)

        self._pub_traj = {
            "right": self.create_publisher(JointTrajectory, self._right_traj_topic, 10),
            "left": self.create_publisher(JointTrajectory, self._left_traj_topic, 10),
        }
        self._pub_gripper = {
            "right": self.create_publisher(Float32, self._right_gripper_topic, 10),
            "left": self.create_publisher(Float32, self._left_gripper_topic, 10),
        }
        self._pub_status = self.create_publisher(String, self._status_topic, 10)

        self._timer = self.create_timer(1.0 / self._control_rate, self._on_timer)
        self._status_timer = self.create_timer(1.0, self._on_status_timer)

        self.get_logger().info(
            "policy_node ready: type=%s device=%s rate=%.1f Hz checkpoint=%s "
            "state_dim=%s images=%s action_dim=%s paused=%s"
            % (
                self._policy_info.get("policy_type"),
                self._policy_info.get("device"),
                self._control_rate,
                self._checkpoint,
                self._policy_info.get("state_dim"),
                [f["name"] for f in self._policy_info.get("image_features", [])],
                self._policy_info.get("action_dim"),
                self._paused,
            )
        )
        if self._is_tty:
            self.get_logger().info("keys: P 暂停/继续  R 重置策略  Q 退出")

    # -------------------------------------------------------------- parameters
    def _declare_parameters(self) -> None:
        defaults = {
            "checkpoint": "outputs/act_folding/checkpoints/last/pretrained_model",
            "device": "auto",
            "control_rate": 10.0,
            "robot_type": "rm65_dual_arm",
            "enabled": True,
            "task": "fold the t-shirt",
            "use_garment_task": True,
            "image_key": "head",
            "wrist_cameras": True,
            "left_wrist_image_key": "left_wrist",
            "right_wrist_image_key": "right_wrist",
            "reset_grace": 0.15,
            "max_joint_velocity": 1.5,
            "joint_lower_limits": [-3.106, -2.2689, -2.356, -3.106, -2.234, -6.28],
            "joint_upper_limits": [3.106, 2.2689, 2.356, 3.106, 2.234, 6.28],
            "worker_python": "",
            "worker_script": "",
            "observation_topic": "/sim/observation",
            "camera_topic": "/camera/color/image_raw",
            "left_wrist_camera_topic": "/camera/left_wrist/image_raw",
            "right_wrist_camera_topic": "/camera/right_wrist/image_raw",
            "cloth_state_topic": "/sim/cloth_state",
            "joint_states_topic": "/joint_states",
            "reset_topic": "/sim/reset",
            "command_topic": "/policy/command",
            "status_topic": "/policy/state",
            "right_traj_topic": "/right_arm/joint_trajectory",
            "left_traj_topic": "/left_arm/joint_trajectory",
            "right_gripper_topic": "/right_gripper/command",
            "left_gripper_topic": "/left_gripper/command",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self) -> None:
        gp = self.get_parameter
        checkpoint = str(gp("checkpoint").value).strip()
        if not checkpoint:
            raise ValueError("policy_node requires a non-empty 'checkpoint' parameter")
        ckpt_path = Path(checkpoint).expanduser()
        if not ckpt_path.is_absolute():
            ckpt_path = _find_project_roots()[0] / ckpt_path
        self._checkpoint_param = checkpoint
        self._checkpoint = str(ckpt_path.resolve())
        self._device = str(gp("device").value).strip() or "auto"
        self._control_rate = max(0.5, float(gp("control_rate").value))
        self._robot_type = str(gp("robot_type").value)
        self._enabled_param = bool(gp("enabled").value)
        self._task = str(gp("task").value).strip() or "fold the t-shirt"
        self._use_garment_task = bool(gp("use_garment_task").value)
        self._image_key = str(gp("image_key").value).strip() or "head"
        self._wrist_cameras = bool(gp("wrist_cameras").value)
        self._left_wrist_image_key = str(gp("left_wrist_image_key").value).strip() or "left_wrist"
        self._right_wrist_image_key = str(gp("right_wrist_image_key").value).strip() or "right_wrist"
        camera_configs = [(self._image_key, str(gp("camera_topic").value))]
        if self._wrist_cameras:
            camera_configs.append(
                (self._left_wrist_image_key, str(gp("left_wrist_camera_topic").value))
            )
            camera_configs.append(
                (self._right_wrist_image_key, str(gp("right_wrist_camera_topic").value))
            )
        keys = [k for k, _ in camera_configs]
        if len(set(keys)) != len(keys):
            raise ValueError(f"camera image keys must be unique, got {keys}")
        self._camera_topics: dict[str, str] = {}
        for key, topic in camera_configs:
            if not all(ch.isalnum() or ch in "_-" for ch in key):
                raise ValueError(
                    f"image key must contain only letters/digits/_/-, got {key!r}"
                )
            self._camera_topics[f"observation.images.{key}"] = topic
        self._reset_grace = max(0.0, float(gp("reset_grace").value))
        self._max_joint_velocity = max(0.0, float(gp("max_joint_velocity").value))
        self._lower = [float(v) for v in gp("joint_lower_limits").value]
        self._upper = [float(v) for v in gp("joint_upper_limits").value]
        if len(self._lower) != 6 or len(self._upper) != 6:
            raise ValueError("joint_lower_limits / joint_upper_limits must have 6 elements")
        self._worker_python_param = str(gp("worker_python").value)
        self._worker_script_param = str(gp("worker_script").value)

        self._observation_topic = str(gp("observation_topic").value)
        self._camera_topic = str(gp("camera_topic").value)
        self._cloth_state_topic = str(gp("cloth_state_topic").value)
        self._joint_states_topic = str(gp("joint_states_topic").value)
        self._reset_topic = str(gp("reset_topic").value)
        self._command_topic = str(gp("command_topic").value)
        self._status_topic = str(gp("status_topic").value)
        self._right_traj_topic = str(gp("right_traj_topic").value)
        self._left_traj_topic = str(gp("left_traj_topic").value)
        self._right_gripper_topic = str(gp("right_gripper_topic").value)
        self._left_gripper_topic = str(gp("left_gripper_topic").value)

    # ---------------------------------------------------------- worker process
    def _resolve_python(self) -> str:
        candidates: list[Path] = []
        if self._worker_python_param:
            candidates.append(Path(self._worker_python_param).expanduser())
        env_py = os.environ.get("FOLDING_LEROBOT_PYTHON")
        if env_py:
            candidates.append(Path(env_py).expanduser())
        for root in _find_project_roots():
            candidates.append(root / ".venv-lerobot" / "bin" / "python")
        for cand in candidates:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        raise RuntimeError(
            "LeRobot Python interpreter not found. Create .venv-lerobot and install lerobot "
            "(see README), or set parameter 'worker_python' / FOLDING_LEROBOT_PYTHON "
            f"(tried: {[str(c) for c in candidates]})"
        )

    def _resolve_worker_script(self) -> str:
        if self._worker_script_param:
            p = Path(self._worker_script_param).expanduser()
            if p.is_file():
                return str(p)
            raise RuntimeError(f"worker_script not found: {p}")
        cand = Path(__file__).resolve().with_name("lerobot_policy_worker.py")
        if cand.is_file():
            return str(cand)
        raise RuntimeError(f"lerobot_policy_worker.py not found next to node ({cand})")

    def _start_worker(self) -> None:
        python = self._resolve_python()
        script = self._resolve_worker_script()
        cmd = [python, script]
        self._worker = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None
        )
        hello = recv_msg(self._worker.stdout)
        if hello is None:
            rc = self._worker.poll()
            raise RuntimeError(
                f"policy worker failed to start (exit code {rc}); run manually: {' '.join(cmd)}"
            )
        header, _ = hello
        if not header.get("ok"):
            raise RuntimeError(f"policy worker error: {header.get('error')}")

        try:
            resp, _ = self._worker_request(
                {
                    "cmd": "load",
                    "checkpoint": self._checkpoint,
                    "device": self._device,
                    "robot_type": self._robot_type,
                    "trust_remote_code": False,
                }
            )
            self._policy_info = resp
            # Basic compatibility checks with this project's observation/action layout.
            image_features = resp.get("image_features", [])
            names = [str(f["name"]) for f in image_features]
            missing = [name for name in names if name not in self._camera_topics]
            if missing:
                raise RuntimeError(
                    f"checkpoint requires image feature(s) {missing}, but policy_node is "
                    f"configured for {sorted(self._camera_topics)}. Enable wrist_cameras or set "
                    "camera_topic / left_wrist_camera_topic / right_wrist_camera_topic and "
                    "image_key /*_wrist_image_key to match the checkpoint."
                )
            state_dim = resp.get("state_dim")
            if state_dim is not None and int(state_dim) != 64:
                raise RuntimeError(
                    f"checkpoint expects observation.state dim {state_dim}, but the simulator "
                    "observation/recorder state is 64-dim"
                )
            action_dim = resp.get("action_dim")
            if action_dim is not None and int(action_dim) != 14:
                raise RuntimeError(
                    f"checkpoint expects action dim {action_dim}, but this robot uses 14-dim actions"
                )
        except Exception:
            self._stop_worker_after_failed_load()
            raise
        self._required_image_features = names
        self._last_message = f"policy loaded ({resp.get('policy_type')}, {resp.get('device')})"

    def _stop_worker_after_failed_load(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        try:
            if worker.poll() is None:
                send_msg(worker.stdin, {"cmd": "close"})
                worker.wait(timeout=3.0)
        except Exception:
            try:
                worker.terminate()
                worker.wait(timeout=2.0)
            except Exception:
                pass
        try:
            if worker.stdin is not None:
                worker.stdin.close()
        except Exception:
            pass

    def _worker_request(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        with self._worker_lock:
            if self._worker is None or self._worker.poll() is not None:
                raise RuntimeError("policy worker is not running")
            try:
                send_msg(self._worker.stdin, header, payload)
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(f"policy worker pipe closed: {exc}") from exc
            msg = recv_msg(self._worker.stdout)
            if msg is None:
                raise RuntimeError("policy worker closed the pipe")
            resp, out_payload = msg
            if not resp.get("ok", False):
                raise RuntimeError(resp.get("error", "policy worker error"))
            return resp, out_payload

    # --------------------------------------------------------------- keyboard
    def _setup_keyboard(self) -> None:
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
            self._is_tty = False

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
            return
        for b in data:
            ch = chr(b).lower()
            if ch in ("\r", "\n"):
                continue
            if ch == "\x04":  # Ctrl-D
                self._exit_requested = True
            elif ch == "p":
                self._paused = not self._paused
                self._last_message = "paused" if self._paused else "resumed"
                self.get_logger().info(f"policy {'PAUSED' if self._paused else 'RESUMED'}")
            elif ch == "r":
                self._reset_policy("key r")
            elif ch == "q":
                self._exit_requested = True

    # --------------------------------------------------------------- callbacks
    def _in_grace(self) -> bool:
        return time.monotonic() < self._skip_until

    def _on_observation(self, msg: Float32MultiArray) -> None:
        if self._in_grace():
            return
        values = [float(v) for v in msg.data]
        if values:
            self._last_obs = values

    def _on_image(self, feature_name: str, msg: Image) -> None:
        if self._in_grace():
            return
        converted = _image_to_rgb_bytes(msg)
        if converted is None:
            return
        h, w, rgb = converted
        self._images[feature_name] = {"height": h, "width": w, "bytes": rgb}

    def _on_cloth_state(self, msg: String) -> None:
        if self._in_grace():
            return
        text = (msg.data or "").strip()
        if not text:
            return
        try:
            data = json.loads(text)
        except Exception:
            return
        if isinstance(data, dict):
            env_type = data.get("env_type")
            if isinstance(env_type, str) and env_type.strip():
                self._env_type = env_type.strip()
            task = data.get("task")
            if isinstance(task, str) and task.strip():
                self._current_env_task = task.strip()
            garment = data.get("garment")
            if isinstance(garment, str) and garment.strip():
                self._current_garment = garment.strip()

    def _on_joint_states(self, msg: JointState) -> None:
        if self._in_grace():
            return
        by_name = dict(zip(msg.name, msg.position))
        for side, names in ARM_JOINT_NAMES.items():
            q = [by_name.get(n) for n in names]
            if all(v is not None for v in q):
                self._measured_arms[side] = [float(v) for v in q]

    def _reset_policy(self, reason: str) -> None:
        if self._worker is None:
            return
        try:
            self._worker_request({"cmd": "reset"})
            self._last_message = f"policy reset [{reason}]"
            self.get_logger().info(f"policy action queue/state reset [{reason}]")
        except Exception as exc:
            self.get_logger().warning(f"policy reset failed: {exc}")

    def _on_sim_reset(self, msg: String) -> None:
        if self._shutting_down:
            return
        self._reset_policy("sim reset")
        self._last_obs = None
        self._images = {}
        self._current_garment = None
        self._current_env_task = None
        self._last_targets = {"right": None, "left": None}
        self._skip_until = time.monotonic() + self._reset_grace
        self._last_message = "sim reset: waiting for fresh observation/image"

    def _on_command(self, msg: String) -> None:
        if self._shutting_down:
            return
        text = (msg.data or "").strip()
        if not text:
            return
        cmd = text.lower()
        if text.startswith("{"):
            try:
                payload = json.loads(text)
                if isinstance(payload, dict):
                    cmd = str(payload.get("cmd", payload.get("command", ""))).strip().lower()
            except Exception as exc:
                self.get_logger().warning(f"invalid policy command JSON {text!r}: {exc}")
                return
        if cmd == "pause":
            self._paused = True
            self._last_message = "paused"
            self.get_logger().info("policy PAUSED")
        elif cmd in ("resume", "start"):
            self._paused = False
            self._last_message = "resumed"
            self.get_logger().info("policy RESUMED")
        elif cmd == "reset":
            self._reset_policy("command")
        elif cmd == "stop":
            self._paused = True
            self._last_message = "stopped"
            self.get_logger().info("policy STOPPED (paused)")
        else:
            self.get_logger().warning(
                f"unknown policy command {cmd!r} (use pause|resume|reset|stop)"
            )

    # ------------------------------------------------------------- control loop
    def _task_for_frame(self) -> str:
        if self._use_garment_task:
            if self._current_env_task:
                return self._current_env_task
            return task_for_garment(self._current_garment, fallback=self._task)
        return self._task

    def _convert_and_publish(self, action: list[float]) -> None:
        a = np.asarray(action, dtype=np.float64)
        if a.size != 14:
            raise RuntimeError(f"expected 14-dim action, got {a.size}")
        a = np.clip(a, -1.0, 1.0)
        max_delta = (
            self._max_joint_velocity / self._control_rate
            if self._max_joint_velocity > 0.0
            else None
        )
        q_cmd: dict[str, list[float]] = {}
        for side, lo_idx in (("right", 0), ("left", 6)):
            ref = self._last_targets[side] or self._measured_arms[side]
            q: list[float] = []
            for i in range(6):
                lo, hi = self._lower[i], self._upper[i]
                target = lo + (float(a[lo_idx + i]) + 1.0) * 0.5 * (hi - lo)
                if max_delta is not None and ref is not None:
                    target = ref[i] + float(np.clip(target - ref[i], -max_delta, max_delta))
                target = float(np.clip(target, lo, hi))
                q.append(target)
            q_cmd[side] = q
            self._last_targets[side] = q

        stamp = self.get_clock().now().to_msg()
        for side in ("right", "left"):
            msg = JointTrajectory()
            msg.header.stamp = stamp
            msg.joint_names = list(ARM_JOINT_NAMES[side])
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q_cmd[side]]
            pt.time_from_start.sec = 0
            pt.time_from_start.nanosec = 0
            msg.points = [pt]
            self._pub_traj[side].publish(msg)

        for side, idx in (("right", 12), ("left", 13)):
            open_frac = float(np.clip((1.0 - float(a[idx])) * 0.5, 0.0, 1.0))
            self._pub_gripper[side].publish(Float32(data=open_frac))

    def _on_timer(self) -> None:
        self._poll_keys()
        if self._paused or self._shutting_down:
            return
        now = time.monotonic()
        if now < self._skip_until:
            return
        if self._last_obs is None:
            return
        if self._worker is None:
            return
        if any(name not in self._images for name in self._required_image_features):
            return
        image_metas = []
        chunks = []
        for name in self._required_image_features:
            img = self._images[name]
            image_metas.append(
                {"key": name, "height": img["height"], "width": img["width"]}
            )
            chunks.append(img["bytes"])
        task = self._task_for_frame()
        header = {
            "cmd": "infer",
            "state": self._last_obs,
            "images": image_metas,
            "task": task,
            "robot_type": self._robot_type,
        }
        try:
            resp, _ = self._worker_request(header, payload=b"".join(chunks))
        except Exception as exc:
            self._infer_errors += 1
            now = time.monotonic()
            if now - self._last_worker_error_log >= 1.0:
                self._last_worker_error_log = now
                self._last_message = f"infer failed: {exc}"
                self.get_logger().error(f"policy inference failed: {exc}")
            return
        action = [float(v) for v in resp.get("action", [])]
        self._last_action = list(np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0))
        self._last_infer_ms = float(resp.get("infer_ms", 0.0))
        self._last_queued = int(resp.get("queued", 0))
        try:
            self._convert_and_publish(action)
        except Exception as exc:
            self._last_message = f"action publish failed: {exc}"
            self.get_logger().error(f"failed to publish policy action: {exc}")
            return
        self._action_count += 1
        self._last_message = f"published action #{self._action_count} ({task})"

    def _on_status_timer(self) -> None:
        if self._shutting_down:
            return
        worker_alive = self._worker is not None and self._worker.poll() is None
        status = {
            "loaded": bool(self._policy_info),
            "policy_type": self._policy_info.get("policy_type"),
            "device": self._policy_info.get("device"),
            "checkpoint": self._policy_info.get("checkpoint", self._checkpoint),
            "control_rate": self._control_rate,
            "paused": bool(self._paused),
            "worker_alive": bool(worker_alive),
            "has_observation": self._last_obs is not None,
            "has_image": all(
                name in self._images for name in self._required_image_features
            ),
            "image_features_required": list(self._required_image_features),
            "images_present": [
                name for name in self._required_image_features if name in self._images
            ],
            "garment": self._current_garment,
            "env_type": self._env_type,
            "task": self._task_for_frame(),
            "action_count": int(self._action_count),
            "infer_errors": int(self._infer_errors),
            "last_infer_ms": round(float(self._last_infer_ms), 2),
            "queued_actions": int(self._last_queued),
            "last_action": self._last_action,
            "last_message": self._last_message,
            "chunk_size": self._policy_info.get("chunk_size"),
            "n_action_steps": self._policy_info.get("n_action_steps"),
        }
        self._pub_status.publish(
            String(data=json.dumps(status, separators=(",", ":"), default=str))
        )

    # ---------------------------------------------------------------- shutdown
    def _shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        try:
            self._timer.cancel()
            self._status_timer.cancel()
        except Exception:
            pass
        if self._worker is not None:
            try:
                if self._worker.poll() is None:
                    self._worker_request({"cmd": "close"})
            except Exception:
                pass
            try:
                if self._worker.stdin is not None:
                    self._worker.stdin.close()
            except Exception:
                pass
            try:
                self._worker.wait(timeout=5.0)
            except Exception:
                try:
                    self._worker.terminate()
                    self._worker.wait(timeout=2.0)
                except Exception:
                    pass
            self._worker = None
        if self._is_tty and self._old_term is not None and self._fd is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)
            except Exception:
                pass
            self._is_tty = False

    @property
    def exit_requested(self) -> bool:
        return self._exit_requested

    def destroy_node(self) -> None:
        self._shutdown()
        super().destroy_node()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[PolicyNode] = None
    exit_code = 0
    try:
        node = PolicyNode()
        while rclpy.ok() and not node.exit_requested:
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        print(f"[policy_node] ERROR: {exc}", file=sys.stderr)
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
