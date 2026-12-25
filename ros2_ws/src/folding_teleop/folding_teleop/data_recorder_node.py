#!/usr/bin/env python3
"""Data recorder node: teleoperation + simulation -> LeRobot dataset episodes.

Records episodes as a LeRobot dataset (v0.7 / codebase 3.x format, written by
``lerobot.datasets.lerobot_dataset.LeRobotDataset``).  LeRobot requires
Python >= 3.12 / numpy >= 2 while ROS 2 Humble's rclpy runs on Python 3.10, so
the actual dataset writing happens in a subprocess (``lerobot_worker.py``)
launched with the project's ``.venv-lerobot`` interpreter, using the same
framed JSON pipe approach as ``sim_robot_node``.

Subscribed topics
-----------------
    /sim/observation               std_msgs/Float32MultiArray (64-dim env obs -> observation.state)
    /camera/color/image_raw        sensor_msgs/Image (rgb8 -> observation.images.<image_key>)
    /camera/left_wrist/image_raw   sensor_msgs/Image (rgb8 -> observation.images.left_wrist, optional)
    /camera/right_wrist/image_raw  sensor_msgs/Image (rgb8 -> observation.images.right_wrist, optional)
    /joint_states                  sensor_msgs/JointState (fallback action + consistency)
    /right_arm/joint_trajectory    trajectory_msgs/JointTrajectory (commanded arm targets -> action)
    /left_arm/joint_trajectory     trajectory_msgs/JointTrajectory
    /right_gripper/command         std_msgs/Float32 (1 open, 0 closed -> action)
    /left_gripper/command          std_msgs/Float32
    /sim/reset                     std_msgs/String (episode boundary)
    /data_recorder/command         std_msgs/String ("save", "discard", "pause", "resume")

Published topics
----------------
    /data_recorder/status          std_msgs/String (JSON status, 1 Hz)

Dataset features (per frame)
----------------------------
    observation.state              float32[64]  = /sim/observation (same layout as FoldingEnv obs)
    observation.images.<key>       video        = camera RGB (640x480); keys are "head" (primary) and,
                                                  with wrist_cameras=true, "left_wrist"/"right_wrist"
    action                         float32[14]  = [right_arm_joint_1..6, left_arm_joint_1..6,
                                                   right_gripper, left_gripper]
        Arm joints are normalised to [-1, 1] using the joint limits (the same mapping
        as ``FoldingEnv`` / ``sim_robot_node._build_action``); gripper = 1 - 2*open
        (-1 fully open, +1 fully closed), exactly matching the MuJoCo env action space.

Episode control
---------------
    * Every ``/sim/reset`` (or recorder command ``save``) finishes the current
      episode, encodes/writes it to the LeRobot dataset and starts a new one.
    * ``discard`` drops the buffered episode without writing it.
    * ``pause`` / ``resume`` suspend/resume frame capture.
    * In an interactive terminal: S = save, D = discard, P = pause/resume,
      Q = save & quit.  Ctrl+C also saves the pending episode before exiting.
    * With ``use_garment_task=True`` (default) the LeRobot task string is derived
      from the active simulated garment in ``/sim/cloth_state`` (e.g.
      "fold the towel"), falling back to the ``task`` parameter.
"""

from __future__ import annotations

import json
import os
import select
import signal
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
from trajectory_msgs.msg import JointTrajectory

from .garment_tasks import task_for_garment


READY_Q = {
    "right": [1.6153, 1.5003, 1.5224, 1.615, -1.5761, -0.1188],
    "left": [-1.6153, 1.5003, 1.5223, -1.615, -1.5761, 3.2604],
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
    """Convert a ROS Image message to raw RGB8 bytes (row-major HxWx3)."""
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


class DataRecorderNode(Node):
    def __init__(self) -> None:
        super().__init__("data_recorder_node")
        self._declare_parameters()
        self._load_parameters()

        self._worker: Optional[subprocess.Popen] = None
        self._worker_lock = threading.RLock()
        self._shutting_down = False
        self._exit_requested = False
        self._last_worker_error_log = -1e9

        # Latest sensor/command data.
        self._last_obs: Optional[list[float]] = None
        self._images: dict[str, dict[str, Any]] = {}
        self._arm_positions: dict[str, Optional[list[float]]] = {"right": None, "left": None}
        self._arm_targets: dict[str, Optional[list[float]]] = {"right": None, "left": None}
        self._gripper_open = {"right": 1.0, "left": 1.0}
        self._skip_until = 0.0
        self._current_garment: Optional[str] = None
        self._current_env_task: Optional[str] = None
        self._env_type: Optional[str] = None
        self._warned_no_image_encoding: set[str] = set()

        # Episode bookkeeping.
        self._paused = not self._recording_enabled_param
        self._buffered_frames = 0
        self._session_episodes = 0
        self._session_frames = 0
        self._saved_episodes = 0
        self._saved_frames = 0
        self._last_message = "started"

        # Keyboard (optional interactive terminal).
        self._fd: Optional[int] = None
        self._old_term = None
        self._is_tty = False
        self._setup_keyboard()

        self._start_worker()

        self.create_subscription(
            Float32MultiArray, self._observation_topic, self._on_observation, 10
        )
        for key, topic in self._cameras:
            self.create_subscription(
                Image, topic, lambda msg, k=key: self._on_image(k, msg), 2
            )
        self.create_subscription(
            JointState, self._joint_states_topic, self._on_joint_states, 10
        )
        self.create_subscription(
            JointTrajectory, self._right_traj_topic,
            lambda msg: self._on_trajectory("right", msg), 10,
        )
        self.create_subscription(
            JointTrajectory, self._left_traj_topic,
            lambda msg: self._on_trajectory("left", msg), 10,
        )
        self.create_subscription(
            Float32, self._right_gripper_topic,
            lambda msg: self._on_gripper("right", msg), 10,
        )
        self.create_subscription(
            Float32, self._left_gripper_topic,
            lambda msg: self._on_gripper("left", msg), 10,
        )
        self.create_subscription(
            String, self._reset_topic, self._on_sim_reset, 10
        )
        self.create_subscription(
            String, self._cloth_state_topic, self._on_cloth_state, 10
        )
        self.create_subscription(
            String, self._command_topic, self._on_command, 10
        )
        self._pub_status = self.create_publisher(String, self._status_topic, 10)

        self._timer = self.create_timer(1.0 / self._record_rate, self._on_timer)
        self._status_timer = self.create_timer(1.0, self._on_status_timer)

        self.get_logger().info(
            "data_recorder_node ready: rate=%.1f Hz, repo_id=%s, root=%s, task=%r, "
            "cameras=%s, paused=%s, save_on_reset=%s, min_frames=%d"
            % (
                self._record_rate,
                self._repo_id,
                self._dataset_root,
                self._task,
                [k for k, _ in self._cameras],
                self._paused,
                self._save_on_reset,
                self._min_episode_frames,
            )
        )
        if self._is_tty:
            self.get_logger().info(
                "keys: S 保存当前episode  D 丢弃当前episode  P 暂停/继续  Q 保存并退出"
            )

    # -------------------------------------------------------------- parameters
    def _declare_parameters(self) -> None:
        defaults = {
            "record_rate": 10.0,
            "min_episode_frames": 10,
            "max_episode_frames": 300,
            "save_on_reset": True,
            "use_garment_task": True,
            "recording_enabled": True,
            "reset_grace": 0.15,
            "task": "fold the t-shirt",
            "repo_id": "local/dual_arm_folding",
            "dataset_root": "",
            "robot_type": "rm65_dual_arm",
            "use_videos": True,
            "image_key": "head",
            "wrist_cameras": True,
            "left_wrist_image_key": "left_wrist",
            "right_wrist_image_key": "right_wrist",
            "worker_python": "",
            "worker_script": "",
            "joint_lower_limits": [-3.106, -2.2689, -2.356, -3.106, -2.234, -6.28],
            "joint_upper_limits": [3.106, 2.2689, 2.356, 3.106, 2.234, 6.28],
            "observation_topic": "/sim/observation",
            "cloth_state_topic": "/sim/cloth_state",
            "joint_states_topic": "/joint_states",
            "camera_topic": "/camera/color/image_raw",
            "left_wrist_camera_topic": "/camera/left_wrist/image_raw",
            "right_wrist_camera_topic": "/camera/right_wrist/image_raw",
            "right_traj_topic": "/right_arm/joint_trajectory",
            "left_traj_topic": "/left_arm/joint_trajectory",
            "right_gripper_topic": "/right_gripper/command",
            "left_gripper_topic": "/left_gripper/command",
            "reset_topic": "/sim/reset",
            "command_topic": "/data_recorder/command",
            "status_topic": "/data_recorder/status",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self) -> None:
        gp = self.get_parameter
        self._record_rate = max(0.5, float(gp("record_rate").value))
        self._min_episode_frames = max(1, int(gp("min_episode_frames").value))
        self._max_episode_frames = max(0, int(gp("max_episode_frames").value))
        self._save_on_reset = bool(gp("save_on_reset").value)
        self._use_garment_task = bool(gp("use_garment_task").value)
        self._recording_enabled_param = bool(gp("recording_enabled").value)
        self._reset_grace = max(0.0, float(gp("reset_grace").value))
        self._task = str(gp("task").value).strip() or "fold the t-shirt"
        self._repo_id = str(gp("repo_id").value).strip() or "local/dual_arm_folding"
        self._robot_type = str(gp("robot_type").value).strip()
        self._use_videos = bool(gp("use_videos").value)
        self._image_key = str(gp("image_key").value).strip() or "head"
        self._wrist_cameras = bool(gp("wrist_cameras").value)
        self._left_wrist_image_key = str(gp("left_wrist_image_key").value).strip() or "left_wrist"
        self._right_wrist_image_key = str(gp("right_wrist_image_key").value).strip() or "right_wrist"
        cameras = [(self._image_key, str(gp("camera_topic").value))]
        if self._wrist_cameras:
            cameras.append(
                (self._left_wrist_image_key, str(gp("left_wrist_camera_topic").value))
            )
            cameras.append(
                (self._right_wrist_image_key, str(gp("right_wrist_camera_topic").value))
            )
        keys = [k for k, _ in cameras]
        if len(set(keys)) != len(keys):
            raise ValueError(f"camera image keys must be unique, got {keys}")
        for key in keys:
            if not all(ch.isalnum() or ch in "_-" for ch in key):
                raise ValueError(
                    f"image key must contain only letters/digits/_/-, got {key!r}"
                )
        self._cameras: list[tuple[str, str]] = cameras
        self._lower = [float(v) for v in gp("joint_lower_limits").value]
        self._upper = [float(v) for v in gp("joint_upper_limits").value]
        if len(self._lower) != 6 or len(self._upper) != 6:
            raise ValueError("joint_lower_limits / joint_upper_limits must have 6 elements")
        self._worker_python_param = str(gp("worker_python").value)
        self._worker_script_param = str(gp("worker_script").value)

        self._observation_topic = str(gp("observation_topic").value)
        self._cloth_state_topic = str(gp("cloth_state_topic").value)
        self._joint_states_topic = str(gp("joint_states_topic").value)
        self._camera_topic = str(gp("camera_topic").value)
        self._right_traj_topic = str(gp("right_traj_topic").value)
        self._left_traj_topic = str(gp("left_traj_topic").value)
        self._right_gripper_topic = str(gp("right_gripper_topic").value)
        self._left_gripper_topic = str(gp("left_gripper_topic").value)
        self._reset_topic = str(gp("reset_topic").value)
        self._command_topic = str(gp("command_topic").value)
        self._status_topic = str(gp("status_topic").value)

        root_param = str(gp("dataset_root").value).strip()
        if root_param:
            root_path = Path(root_param).expanduser()
            if not root_path.is_absolute():
                root_path = _find_project_roots()[0] / root_path
            self._dataset_root = root_path.resolve()
        else:
            name = self._repo_id.split("/")[-1]
            self._dataset_root = (_find_project_roots()[0] / "datasets" / name).resolve()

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
            "LeRobot Python interpreter not found. Create .venv-lerobot and install "
            "lerobot (see README), or set parameter 'worker_python' / environment "
            f"variable FOLDING_LEROBOT_PYTHON (tried: {[str(c) for c in candidates]})"
        )

    def _resolve_worker_script(self) -> str:
        if self._worker_script_param:
            p = Path(self._worker_script_param).expanduser()
            if p.is_file():
                return str(p)
            raise RuntimeError(f"worker_script not found: {p}")
        cand = Path(__file__).resolve().with_name("lerobot_worker.py")
        if cand.is_file():
            return str(cand)
        raise RuntimeError(f"lerobot_worker.py not found next to node ({cand})")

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
                f"lerobot worker failed to start (exit code {rc}); "
                f"run manually: {' '.join(cmd)}"
            )
        header, _ = hello
        if not header.get("ok"):
            raise RuntimeError(f"lerobot worker error: {header.get('error')}")

        resp, _ = self._worker_request(
            {
                "cmd": "init",
                "repo_id": self._repo_id,
                "root": str(self._dataset_root),
                "fps": self._record_rate,
                "task": self._task,
                "robot_type": self._robot_type,
                "use_videos": self._use_videos,
                "image_key": self._image_key,
            }
        )
        self._saved_episodes = int(resp.get("total_episodes", 0))
        self._saved_frames = int(resp.get("total_frames", 0))
        if resp.get("dataset_exists"):
            self.get_logger().info(
                "resuming existing LeRobot dataset at %s (episodes=%d, frames=%d)"
                % (self._dataset_root, self._saved_episodes, self._saved_frames)
            )
        else:
            self.get_logger().info(
                "LeRobot dataset will be created at %s on first saved episode"
                % self._dataset_root
            )

    def _worker_request(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        with self._worker_lock:
            if self._worker is None or self._worker.poll() is not None:
                raise RuntimeError("lerobot worker is not running")
            try:
                send_msg(self._worker.stdin, header, payload)
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(f"lerobot worker pipe closed: {exc}") from exc
            msg = recv_msg(self._worker.stdout)
            if msg is None:
                raise RuntimeError("lerobot worker closed the pipe")
            resp, out_payload = msg
            if not resp.get("ok", False):
                raise RuntimeError(resp.get("error", "lerobot worker error"))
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
            elif ch == "s":
                self._save_episode("key s")
            elif ch == "d":
                self._discard_episode("key d")
            elif ch == "p":
                self._paused = not self._paused
                self._last_message = "paused" if self._paused else "resumed"
                self.get_logger().info(f"recording {'PAUSED' if self._paused else 'RESUMED'}")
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

    def _on_image(self, key: str, msg: Image) -> None:
        if self._in_grace():
            return
        converted = _image_to_rgb_bytes(msg)
        if converted is None:
            if key not in self._warned_no_image_encoding:
                self._warned_no_image_encoding.add(key)
                self.get_logger().warning(
                    f"unsupported/empty camera image for {key!r} (encoding={msg.encoding!r}, "
                    f"{msg.width}x{msg.height}); waiting for rgb8 frames"
                )
            return
        h, w, rgb = converted
        self._images[key] = {"height": h, "width": w, "bytes": rgb}

    def _on_joint_states(self, msg: JointState) -> None:
        if self._in_grace():
            return
        by_name = dict(zip(msg.name, msg.position))
        for arm in ("right", "left"):
            q = []
            for i in range(1, 7):
                val = by_name.get(f"{arm}_arm_joint_{i}")
                if val is None:
                    q = None
                    break
                q.append(float(val))
            if q is not None:
                self._arm_positions[arm] = q

    def _on_trajectory(self, arm: str, msg: JointTrajectory) -> None:
        if self._in_grace():
            return
        if not msg.points:
            return
        by_name = dict(zip(msg.joint_names, msg.points[-1].positions))
        q = []
        for i in range(1, 7):
            val = by_name.get(f"{arm}_arm_joint_{i}")
            if val is None:
                return
            q.append(float(val))
        self._arm_targets[arm] = q

    def _on_gripper(self, arm: str, msg: Float32) -> None:
        if self._in_grace():
            return
        val = float(msg.data)
        if np.isfinite(val):
            self._gripper_open[arm] = float(np.clip(val, 0.0, 1.0))

    def _on_sim_reset(self, msg: String) -> None:
        if self._shutting_down:
            return
        if self._save_on_reset:
            self._save_episode("sim reset")
        else:
            self._discard_episode("sim reset")
        # Drop pre-reset caches and wait for fresh post-reset messages.
        self._last_obs = None
        self._images = {}
        self._current_garment = None
        self._current_env_task = None
        self._arm_positions = {"right": None, "left": None}
        self._arm_targets = {"right": None, "left": None}
        self._gripper_open = {"right": 1.0, "left": 1.0}
        self._skip_until = time.monotonic() + self._reset_grace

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
                self.get_logger().warning(f"invalid command JSON {text!r}: {exc}")
                return
        if cmd == "save":
            self._save_episode("command")
        elif cmd == "discard":
            self._discard_episode("command")
        elif cmd == "pause":
            self._paused = True
            self._last_message = "paused"
            self.get_logger().info("recording PAUSED")
        elif cmd in ("resume", "start"):
            self._paused = False
            self._last_message = "resumed"
            self.get_logger().info("recording RESUMED")
        elif cmd == "stop":
            self._save_episode("command stop")
            self._paused = True
            self._last_message = "stopped"
            self.get_logger().info("recording STOPPED (episode saved, paused)")
        else:
            self.get_logger().warning(
                f"unknown recorder command {cmd!r} (use save|discard|pause|resume|stop)"
            )

    # ------------------------------------------------------------ episode ops
    def _save_episode(self, reason: str) -> None:
        if self._buffered_frames <= 0 or self._worker is None:
            self._last_message = f"save ({reason}): no buffered frames"
            self.get_logger().info(self._last_message)
            return
        n = self._buffered_frames
        self.get_logger().info(f"saving episode ({n} frames) [{reason}] ...")
        try:
            resp, _ = self._worker_request(
                {"cmd": "save_episode", "min_frames": self._min_episode_frames}
            )
        except Exception as exc:
            self._last_message = f"save failed: {exc}"
            self.get_logger().error(f"failed to save episode [{reason}]: {exc}")
            self._buffered_frames = 0
            return
        self._buffered_frames = 0
        if resp.get("saved"):
            self._session_episodes += 1
            self._session_frames += int(resp.get("frames", n))
            self._saved_episodes = int(resp.get("total_episodes", self._saved_episodes))
            self._saved_frames = int(resp.get("total_frames", self._saved_frames))
            self._last_message = (
                f"saved episode #{resp.get('episode_index')} "
                f"({resp.get('frames')} frames) to {resp.get('root')}"
            )
            self.get_logger().info(
                "saved episode #%s (%s frames) to %s [total: %d episodes, %d frames]"
                % (
                    resp.get("episode_index"),
                    resp.get("frames"),
                    resp.get("root"),
                    self._saved_episodes,
                    self._saved_frames,
                )
            )
        elif resp.get("reason") == "too_short":
            self._last_message = (
                f"episode too short ({resp.get('frames')} < {self._min_episode_frames} frames), discarded"
            )
            self.get_logger().info(self._last_message)
        else:
            self._last_message = f"episode not saved ({resp.get('reason')})"
            self.get_logger().info(self._last_message)

    def _discard_episode(self, reason: str) -> None:
        if self._buffered_frames <= 0:
            self._last_message = f"discard ({reason}): nothing buffered"
            return
        n = self._buffered_frames
        try:
            if self._worker is not None:
                self._worker_request({"cmd": "discard_episode"})
        except Exception as exc:
            self.get_logger().warning(f"discard episode request failed: {exc}")
        self._buffered_frames = 0
        self._last_message = f"discarded {n} buffered frames [{reason}]"
        self.get_logger().info(self._last_message)

    def _task_for_frame(self) -> str:
        if self._use_garment_task:
            # Carry env provides an explicit task string; folding env provides garment.
            if self._current_env_task:
                return self._current_env_task
            return task_for_garment(self._current_garment, fallback=self._task)
        return self._task

    def _build_action(self) -> list[float]:
        action: list[float] = []
        for arm in ("right", "left"):
            q = self._arm_targets[arm] or self._arm_positions[arm] or READY_Q[arm]
            for i in range(6):
                lo, hi = self._lower[i], self._upper[i]
                val = 2.0 * (q[i] - lo) / (hi - lo) - 1.0 if hi > lo else 0.0
                action.append(float(np.clip(val, -1.0, 1.0)))
        # Matches sim_robot_node._build_action / FoldingEnv action layout.
        action.append(float(1.0 - 2.0 * self._gripper_open["right"]))
        action.append(float(1.0 - 2.0 * self._gripper_open["left"]))
        return action

    # ------------------------------------------------------------------ timers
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
        if any(key not in self._images for key, _ in self._cameras):
            return
        action = self._build_action()
        image_metas = []
        chunks = []
        for key, _ in self._cameras:
            img = self._images[key]
            image_metas.append(
                {"key": key, "height": img["height"], "width": img["width"]}
            )
            chunks.append(img["bytes"])
        header = {
            "cmd": "frame",
            "state": self._last_obs,
            "action": action,
            "images": image_metas,
            "task": self._task_for_frame(),
            "state_layout": "carry" if self._env_type == "carry" else "folding",
        }
        try:
            resp, _ = self._worker_request(header, payload=b"".join(chunks))
        except Exception as exc:
            now = time.monotonic()
            if now - self._last_worker_error_log >= 1.0:
                self._last_worker_error_log = now
                self._last_message = f"frame failed: {exc}"
                self.get_logger().error(f"failed to record frame: {exc}")
            return
        self._buffered_frames = int(resp.get("frames", self._buffered_frames + 1))
        if self._max_episode_frames and self._buffered_frames >= self._max_episode_frames:
            # Safety cap: don't let a forgotten recording grow into a huge
            # episode (saving thousands of frames blocks/encodes for minutes).
            self._save_episode(f"max_episode_frames={self._max_episode_frames}")

    def _on_status_timer(self) -> None:
        if self._shutting_down:
            return
        status = {
            "recording": not self._paused,
            "paused": bool(self._paused),
            "buffered_frames": int(self._buffered_frames),
            "max_episode_frames": int(self._max_episode_frames),
            "dataset_root": str(self._dataset_root),
            "repo_id": self._repo_id,
            "task": self._task,
            "garment": self._current_garment,
            "env_type": self._env_type,
            "frame_task": self._task_for_frame(),
            "record_rate": self._record_rate,
            "use_videos": self._use_videos,
            "image_key": self._image_key,
            "image_keys": [k for k, _ in self._cameras],
            "total_episodes": int(self._saved_episodes),
            "total_frames": int(self._saved_frames),
            "session_episodes": int(self._session_episodes),
            "session_frames": int(self._session_frames),
            "has_observation": self._last_obs is not None,
            "has_image": all(k in self._images for k, _ in self._cameras),
            "images_present": [k for k, _ in self._cameras if k in self._images],
            "last_message": self._last_message,
        }
        self._pub_status.publish(String(data=json.dumps(status, separators=(",", ":"))))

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
        if self._buffered_frames > 0 and self._worker is not None:
            try:
                self._save_episode("shutdown")
            except Exception as exc:
                self.get_logger().error(f"failed to save pending episode on shutdown: {exc}")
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

    def _handle_sigterm(_signum, _frame):
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except Exception:
        pass
    node: Optional[DataRecorderNode] = None
    exit_code = 0
    try:
        node = DataRecorderNode()
        while rclpy.ok() and not node.exit_requested:
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        print(f"[data_recorder_node] ERROR: {exc}", file=sys.stderr)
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
