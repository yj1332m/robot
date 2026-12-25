#!/usr/bin/env python3
"""ROS 2 simulation bridge for the MuJoCo 4 dual-arm cloth-folding scene.

Because ROS 2 Humble uses Python 3.10 while MuJoCo 4 requires Python >= 3.11,
this node runs the physics in a worker subprocess (``sim_worker.py``) started
with the project's MuJoCo 4 virtual environment (``.venv-mujoco4``, Python 3.12)
and talks to it over a framed stdin/stdout pipe.

Subscribed topics
-----------------
    /right_arm/joint_trajectory   trajectory_msgs/JointTrajectory
    /left_arm/joint_trajectory    trajectory_msgs/JointTrajectory
    /right_gripper/command        std_msgs/Float32   (0 = closed, 1 = open)
    /left_gripper/command         std_msgs/Float32   (0 = closed, 1 = open)
    /sim/reset                    std_msgs/String    ("", "reset" or JSON {"seed":..,"randomize":..,
                                                    "garment":..,"domain_randomization":..})

Published topics
----------------
    /joint_states                 sensor_msgs/JointState  (18 robot joints)
    /camera/color/image_raw       sensor_msgs/Image       (rgb8, optional via publish_camera)
    /sim/cloth_state              std_msgs/String         (JSON garment state, incl. garment/domain)
    /sim/status                   std_msgs/String         (JSON simulator/rollout state, incl. garment/domain)
    /sim/observation              std_msgs/Float32MultiArray (the Gym env observation vector)

Parameters ``garment`` (default "tshirt", or "random") and ``domain_randomization``
(default false) configure the worker's FoldingEnv; both can be overridden per reset
via the JSON /sim/reset payload.
"""

from __future__ import annotations

import json
import os
import array
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup

from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32, Float32MultiArray, String
from trajectory_msgs.msg import JointTrajectory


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


class SimRobotNode(Node):
    def __init__(self) -> None:
        super().__init__("sim_robot_node")
        self._declare_parameters()
        self._load_parameters()

        self._worker: Optional[subprocess.Popen] = None
        self._meta: dict = {}
        self._closed = False
        self._lock = threading.RLock()          # protects control/state fields
        self._worker_lock = threading.RLock()   # serializes worker request/response

        # Control / state bookkeeping
        self._arm_joints: list[str] = []
        self._name_to_idx: dict[str, int] = {}
        self._arm_ctrl_low: list[float] = []
        self._arm_ctrl_high: list[float] = []
        self._arm_targets: list[float] = []
        self._gripper_open = {"right": 1.0, "left": 1.0}
        self._traj: dict[str, Optional[dict]] = {"right": None, "left": None}
        self._last_state: Optional[dict] = None
        self._last_info: dict = {}
        self._last_obs: Optional[list] = None
        self._last_reward = 0.0
        self._step_count = 0
        self._episode_count = 0
        self._camera_frames = 0
        self._camera_tick = 0
        self._last_step_wall: Optional[float] = None
        self._last_sim_time = 0.0
        self._rtf = 0.0
        self._terminated = False
        self._truncated = False
        self._last_error = ""

        self._cb_group = ReentrantCallbackGroup()          # subscriptions (must not block on stepping)
        self._timer_cb_group = MutuallyExclusiveCallbackGroup()  # one timer tick at a time
        self._start_worker()

        self._pub_joint = self.create_publisher(JointState, self._joint_states_topic, 10)
        self._pub_cloth = self.create_publisher(String, self._cloth_state_topic, 10)
        self._pub_status = self.create_publisher(String, self._status_topic, 10)
        self._pub_obs = self.create_publisher(Float32MultiArray, self._observation_topic, 10)
        self._pub_image = None
        self._camera_pubs: dict[str, Publisher] = {}
        if self._publish_camera:
            topic_by_camera = {
                self._camera_name: self._camera_topic,
                "left_wrist_camera": self._left_wrist_camera_topic,
                "right_wrist_camera": self._right_wrist_camera_topic,
            }
            for cam in self._meta.get("cameras", [self._camera_name]):
                topic = topic_by_camera.get(cam, f"/camera/{cam}/image_raw")
                self._camera_pubs[cam] = self.create_publisher(Image, topic, 2)

        self.create_subscription(
            JointTrajectory, self._right_traj_topic,
            lambda msg: self._on_trajectory("right", msg), 10,
            callback_group=self._cb_group,
        )
        self.create_subscription(
            JointTrajectory, self._left_traj_topic,
            lambda msg: self._on_trajectory("left", msg), 10,
            callback_group=self._cb_group,
        )
        self.create_subscription(
            Float32, self._right_gripper_topic,
            lambda msg: self._on_gripper("right", msg), 10,
            callback_group=self._cb_group,
        )
        self.create_subscription(
            Float32, self._left_gripper_topic,
            lambda msg: self._on_gripper("left", msg), 10,
            callback_group=self._cb_group,
        )
        self.create_subscription(
            String, self._reset_topic, self._on_reset, 10,
            callback_group=self._cb_group,
        )

        self._timer = self.create_timer(
            1.0 / self._control_rate, self._on_timer,
            callback_group=self._timer_cb_group,
        )

        self.get_logger().info(
            "sim_robot_node ready: MuJoCo %s (worker Py%s), model=%s, dt=%.4fs (%s), %d obs / %d action"
            % (
                self._meta.get("mujoco_version"),
                self._meta.get("python_version"),
                self._meta.get("model_path"),
                self._meta.get("dt", 0.0),
                self._meta.get("obs_mode"),
                self._meta.get("obs_dim", 0),
                self._meta.get("action_dim", 0),
            )
        )

        seed = self._reset_seed if self._reset_seed is not None and self._reset_seed >= 0 else None
        try:
            self._do_reset(seed=seed, randomize=self._randomize, reason="startup")
        except Exception as exc:
            self.get_logger().error(f"startup reset failed: {exc}")

    # ---------------------------------------------------------- parameters
    def _declare_parameters(self) -> None:
        defaults = {
            "model": "",                         # empty -> project robot.xml
            "control_rate": 30.0,                # Hz
            "frame_skip": 0,                     # 0 -> auto from control_rate
            "max_episode_steps": 500,
            "obs_mode": "state",
            "env_type": "folding",               # folding (cloth) | carry (rigid blocks)
            "randomize": True,
            "garment": "tshirt",                 # fixed garment or "random"
            "domain_randomization": False,       # randomized appearance/texture/lighting/friction/elasticity
            "reset_seed": 0,
            "auto_reset": False,
            "publish_camera": True,
            "show_viewer": False,
            "viewer_camera": "head_camera",  # viewer fixed camera name, or "free" for orbit camera
            "camera_name": "head_camera",
            "camera_topic": "/camera/color/image_raw",
            "wrist_cameras": True,
            "left_wrist_camera_topic": "/camera/left_wrist/image_raw",
            "right_wrist_camera_topic": "/camera/right_wrist/image_raw",
            "image_width": 640,
            "image_height": 480,
            "wrist_image_width": 320,
            "wrist_image_height": 240,
            "camera_fps": 5.0,
            "joint_states_topic": "/joint_states",
            "cloth_state_topic": "/sim/cloth_state",
            "status_topic": "/sim/status",
            "reset_topic": "/sim/reset",
            "observation_topic": "/sim/observation",
            "right_traj_topic": "/right_arm/joint_trajectory",
            "left_traj_topic": "/left_arm/joint_trajectory",
            "right_gripper_topic": "/right_gripper/command",
            "left_gripper_topic": "/left_gripper/command",
            "worker_python": "",
            "worker_script": "",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self) -> None:
        gp = self.get_parameter
        self._model_param = str(gp("model").value)
        self._control_rate = max(1.0, float(gp("control_rate").value))
        self._frame_skip = int(gp("frame_skip").value)
        self._max_episode_steps = int(gp("max_episode_steps").value)
        self._obs_mode = str(gp("obs_mode").value)
        self._env_type = str(gp("env_type").value).strip().lower() or "folding"
        if self._env_type not in ("folding", "carry"):
            raise ValueError("env_type must be 'folding' or 'carry'")
        self._randomize = bool(gp("randomize").value)
        self._garment = str(gp("garment").value)
        self._domain_randomization = bool(gp("domain_randomization").value)
        self._reset_seed = int(gp("reset_seed").value)
        self._auto_reset = bool(gp("auto_reset").value)
        self._publish_camera = bool(gp("publish_camera").value)
        self._show_viewer = bool(gp("show_viewer").value)
        self._viewer_camera = str(gp("viewer_camera").value).strip() or "head_camera"
        self._camera_name = str(gp("camera_name").value)
        self._camera_topic = str(gp("camera_topic").value)
        self._wrist_cameras = bool(gp("wrist_cameras").value)
        self._left_wrist_camera_topic = str(gp("left_wrist_camera_topic").value)
        self._right_wrist_camera_topic = str(gp("right_wrist_camera_topic").value)
        self._image_width = int(gp("image_width").value)
        self._image_height = int(gp("image_height").value)
        self._wrist_image_width = int(gp("wrist_image_width").value)
        self._wrist_image_height = int(gp("wrist_image_height").value)
        if self._image_width <= 0 or self._image_height <= 0:
            raise ValueError("image_width/image_height must be positive")
        if self._wrist_image_width <= 0 or self._wrist_image_height <= 0:
            raise ValueError("wrist_image_width/wrist_image_height must be positive")
        self._camera_fps = max(0.1, float(gp("camera_fps").value))
        # Render on an exact control-step cadence (e.g. 30 Hz / 3 = 10 Hz) so
        # camera frames arrive at regular intervals without wall-clock jitter.
        self._camera_period_steps = max(1, int(round(self._control_rate / self._camera_fps)))
        self._joint_states_topic = str(gp("joint_states_topic").value)
        self._cloth_state_topic = str(gp("cloth_state_topic").value)
        self._status_topic = str(gp("status_topic").value)
        self._reset_topic = str(gp("reset_topic").value)
        self._observation_topic = str(gp("observation_topic").value)
        self._right_traj_topic = str(gp("right_traj_topic").value)
        self._left_traj_topic = str(gp("left_traj_topic").value)
        self._right_gripper_topic = str(gp("right_gripper_topic").value)
        self._left_gripper_topic = str(gp("left_gripper_topic").value)
        self._worker_python_param = str(gp("worker_python").value)
        self._worker_script_param = str(gp("worker_script").value)

    # -------------------------------------------------------- worker startup
    def _find_project_roots(self) -> list[Path]:
        roots = []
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

    def _resolve_python(self) -> str:
        candidates = []
        if self._worker_python_param:
            candidates.append(Path(self._worker_python_param).expanduser())
        env_py = os.environ.get("FOLDING_VENV_PYTHON")
        if env_py:
            candidates.append(Path(env_py).expanduser())
        for root in self._find_project_roots():
            candidates.append(root / ".venv-mujoco4" / "bin" / "python")
        for cand in candidates:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        raise RuntimeError(
            "MuJoCo 4 Python interpreter not found. Set parameter 'worker_python' or "
            "environment variable FOLDING_VENV_PYTHON to .venv-mujoco4/bin/python "
            f"(tried: {[str(c) for c in candidates]})"
        )

    def _resolve_worker_script(self) -> str:
        if self._worker_script_param:
            p = Path(self._worker_script_param).expanduser()
            if p.is_file():
                return str(p)
            raise RuntimeError(f"worker_script not found: {p}")
        cand = Path(__file__).resolve().parent / "sim_worker.py"
        if cand.is_file():
            return str(cand)
        raise RuntimeError(f"sim_worker.py not found next to node ({cand})")

    def _start_worker(self) -> None:
        python = self._resolve_python()
        script = self._resolve_worker_script()
        cmd = [
            python, script,
            "--control-rate", str(self._control_rate),
            "--max-episode-steps", str(self._max_episode_steps),
            "--obs-mode", self._obs_mode,
            "--env-type", self._env_type,
            "--garment", self._garment,
            "--camera-name", self._camera_name,
            "--camera-width", str(self._image_width),
            "--camera-height", str(self._image_height),
        ]
        if self._frame_skip > 0:
            cmd += ["--frame-skip", str(self._frame_skip)]
        if not self._randomize:
            cmd += ["--no-randomize"]
        if self._domain_randomization:
            cmd += ["--domain-randomization"]
        if self._publish_camera:
            cmd += ["--render"]
            if self._wrist_cameras:
                cmd += [
                    "--wrist-cameras",
                    "--wrist-width", str(self._wrist_image_width),
                    "--wrist-height", str(self._wrist_image_height),
                ]
        if self._show_viewer:
            cmd += ["--viewer", "--viewer-camera", self._viewer_camera]
        if self._model_param:
            model = str(Path(self._model_param).expanduser())
            if not Path(model).is_file():
                raise RuntimeError(f"model not found: {model}")
            cmd += ["--model", model]

        worker_env = os.environ.copy()
        # Headless-friendly offscreen rendering for the camera topic unless the user overrides it.
        # With the interactive viewer on a display, use GLFW so viewer + camera rendering can
        # coexist (EGL + viewer raises "Failed to make the EGL context current").
        if self._show_viewer and os.environ.get("DISPLAY"):
            worker_env.setdefault("MUJOCO_GL", "glfw")
        else:
            worker_env.setdefault("MUJOCO_GL", "egl")
        self._worker = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, env=worker_env
        )
        msg = recv_msg(self._worker.stdout)
        if msg is None:
            rc = self._worker.poll()
            raise RuntimeError(
                f"simulation worker failed to start (exit code {rc}); run manually: {' '.join(cmd)}"
            )
        hello, _payload = msg
        if not hello.get("ok"):
            raise RuntimeError(f"simulation worker error: {hello.get('error')}")
        self._meta = hello
        self._arm_joints = list(hello["arm_joint_names"])
        self._name_to_idx = {n: i for i, n in enumerate(self._arm_joints)}
        self._arm_ctrl_low = [float(v) for v in hello["arm_ctrl_low"]]
        self._arm_ctrl_high = [float(v) for v in hello["arm_ctrl_high"]]
        self._arm_targets = [0.0] * len(self._arm_joints)

    def _worker_call(self, header: dict, payload: bytes = b""):
        with self._worker_lock:
            if self._worker is None or self._worker.poll() is not None:
                raise RuntimeError("simulation worker is not running")
            send_msg(self._worker.stdin, header, payload)
            msg = recv_msg(self._worker.stdout)
            if msg is None:
                raise RuntimeError("simulation worker closed the pipe")
            resp, out_payload = msg
            if not resp.get("ok", False):
                raise RuntimeError(resp.get("error", "worker error"))
            return resp, out_payload

    # ------------------------------------------------------- command inputs
    def _on_trajectory(self, arm: str, msg: JointTrajectory) -> None:
        with self._lock:
            self._on_trajectory_locked(arm, msg)

    def _on_trajectory_locked(self, arm: str, msg: JointTrajectory) -> None:
        names = list(msg.joint_names)
        if not names:
            self.get_logger().warning(f"ignoring empty JointTrajectory on {arm} arm")
            return
        valid = []  # (position index in msg, action index)
        idxs = []
        for k, name in enumerate(names):
            if name in self._name_to_idx:
                valid.append((k, name))
                idxs.append(self._name_to_idx[name])
            else:
                self.get_logger().warning(f"unknown joint in trajectory: {name}")
        if not idxs:
            return
        start_q = [self._arm_targets[i] for i in idxs]
        waypoints = []
        last_t = 0.0
        for pt in msg.points:
            t = float(pt.time_from_start.sec) + float(pt.time_from_start.nanosec) * 1e-9
            if t < last_t:
                t = last_t
            last_t = t
            pos = []
            for k, name in valid:
                if k < len(pt.positions):
                    pos.append(float(pt.positions[k]))
                else:
                    pos.append(self._arm_targets[self._name_to_idx[name]])
            waypoints.append((t, pos))
        if not waypoints:
            return
        self._traj[arm] = {
            "start": time.monotonic(),
            "idxs": idxs,
            "start_q": start_q,
            "points": waypoints,
            "end_t": waypoints[-1][0],
        }

    def _on_gripper(self, arm: str, msg: Float32) -> None:
        value = float(msg.data)
        with self._lock:
            self._gripper_open[arm] = max(0.0, min(1.0, value))

    def _on_reset(self, msg: String) -> None:
        text = (msg.data or "").strip()
        opts = {}
        if text and text.lower() != "reset":
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    opts = parsed
                else:
                    self.get_logger().warning("reset payload must be a JSON object; using defaults")
            except Exception as exc:
                self.get_logger().warning(f"invalid reset payload {text!r}: {exc}")
        seed = opts.get("seed", None)
        randomize = bool(opts.get("randomize", self._randomize))
        garment = opts.get("garment", None)
        if garment is not None:
            garment = str(garment)
        domain_randomization = opts.get("domain_randomization", None)
        if domain_randomization is not None:
            domain_randomization = bool(domain_randomization)
        try:
            self._do_reset(
                seed=seed,
                randomize=randomize,
                reason="reset topic",
                garment=garment,
                domain_randomization=domain_randomization,
            )
        except Exception as exc:
            self.get_logger().error(f"reset failed: {exc}")

    # ----------------------------------------------------------- core loops
    def _sync_targets_from_state(self) -> None:
        state = self._last_state or {}
        names = state.get("joint_names") or []
        qpos = state.get("qpos") or []
        if len(names) != len(qpos):
            return
        by_name = dict(zip(names, qpos))
        for i, name in enumerate(self._arm_joints):
            if name in by_name:
                self._arm_targets[i] = float(by_name[name])

    def _do_reset(
        self,
        seed,
        randomize: bool,
        reason: str = "reset",
        garment=None,
        domain_randomization=None,
    ) -> None:
        header = {"cmd": "reset", "seed": seed, "randomize": bool(randomize)}
        if garment is not None:
            header["garment"] = str(garment)
        if domain_randomization is not None:
            header["domain_randomization"] = bool(domain_randomization)
        with self._worker_lock:
            with self._lock:
                self._traj = {"right": None, "left": None}
                self._gripper_open = {"right": 1.0, "left": 1.0}
            resp, _ = self._worker_call(header)
            with self._lock:
                self._last_state = resp["state"]
                self._last_info = resp.get("info", {})
                self._last_obs = resp.get("obs", [])
                self._last_reward = 0.0
                self._step_count = 0
                self._episode_count += 1
                self._terminated = False
                self._truncated = False
                self._last_step_wall = None
                self._last_sim_time = float(self._last_info.get("sim_time", 0.0))
                self._rtf = 0.0
                self._camera_tick = 0
                self._sync_targets_from_state()
                self._publish_all()
        progress = float(
            self._last_info.get("progress", self._last_info.get("fold_progress", 0.0))
        )
        self.get_logger().info(
            "reset (%s): episode=%d seed=%s randomize=%s env=%s progress=%.3f"
            % (
                reason, self._episode_count, seed, randomize,
                self._last_info.get("env_type", self._env_type), progress,
            )
        )

    def _eval_trajectory(self, tr: dict, elapsed: float) -> list[float]:
        pts = tr["points"]
        start_q = tr["start_q"]
        t0, p0 = pts[0]
        if elapsed <= 0.0:
            return list(start_q)
        if elapsed < t0:
            a = elapsed / t0 if t0 > 1e-9 else 1.0
            return [s + (p - s) * a for s, p in zip(start_q, p0)]
        prev_t, prev_p = 0.0, start_q
        for t, p in pts:
            if elapsed <= t:
                span = t - prev_t
                a = (elapsed - prev_t) / span if span > 1e-9 else 1.0
                return [a0 + (b0 - a0) * a for a0, b0 in zip(prev_p, p)]
            prev_t, prev_p = t, p
        return list(prev_p)

    def _build_action(self, now: float) -> list[float]:
        for arm in ("right", "left"):
            tr = self._traj[arm]
            if tr is None:
                continue
            elapsed = now - tr["start"]
            q_vals = self._eval_trajectory(tr, elapsed)
            for k, ai in enumerate(tr["idxs"]):
                self._arm_targets[ai] = q_vals[k]
            if elapsed >= tr["end_t"]:
                self._traj[arm] = None
        action = []
        for i in range(len(self._arm_targets)):
            lo = self._arm_ctrl_low[i]
            hi = self._arm_ctrl_high[i]
            val = 2.0 * (self._arm_targets[i] - lo) / (hi - lo) - 1.0 if hi > lo else 0.0
            action.append(max(-1.0, min(1.0, val)))
        # env action layout: [right_arm 6, left_arm 6, right_gripper, left_gripper]
        # env gripper action: -1 = open, +1 = closed  <->  open fraction u in [0,1]
        action.append(1.0 - 2.0 * self._gripper_open["right"])
        action.append(1.0 - 2.0 * self._gripper_open["left"])
        return action

    def _on_timer(self) -> None:
        if self._closed or self._worker is None:
            return
        try:
            # Hold the worker lock across build -> step -> state update so a
            # concurrent /sim/reset cannot be overtaken by a stale action.
            with self._worker_lock:
                with self._lock:
                    now = time.monotonic()
                    action = self._build_action(now)
                    if self._publish_camera:
                        render_due = (self._camera_tick % self._camera_period_steps == 0)
                        self._camera_tick += 1
                    else:
                        render_due = False
                resp, payload = self._worker_call(
                    {"cmd": "step", "action": action, "render": render_due}
                )
                with self._lock:
                    self._step_count += 1
                    self._last_state = resp["state"]
                    self._last_info = resp.get("info", {})
                    self._last_obs = resp.get("obs", [])
                    self._last_reward = float(resp.get("reward", 0.0))
                    self._terminated = bool(resp.get("terminated", False))
                    self._truncated = bool(resp.get("truncated", False))

                    sim_time = float(self._last_info.get("sim_time", 0.0))
                    if self._last_step_wall is not None:
                        dw = now - self._last_step_wall
                        ds = sim_time - self._last_sim_time
                        if dw > 1e-9:
                            self._rtf = 0.8 * self._rtf + 0.2 * (ds / dw)
                    self._last_step_wall = now
                    self._last_sim_time = sim_time

                    self._publish_all()
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self.get_logger().error(f"simulation step failed: {self._last_error}")
            self._stop_worker()
            return

        images = resp.get("images")
        if images is None and "image" in resp:
            images = [dict(resp["image"], name=self._camera_name)]
        if images and self._camera_pubs:
            stamp = self.get_clock().now().to_msg()
            offset = 0
            for meta in images:
                name = str(meta.get("name", self._camera_name))
                height = int(meta.get("height", 0))
                width = int(meta.get("width", 0))
                expected = height * width * 3
                chunk = payload[offset:offset + expected]
                offset += expected
                if len(chunk) < expected or height <= 0 or width <= 0:
                    self.get_logger().warning(
                        f"camera frame size mismatch for {name}: got {len(chunk)} vs {expected}"
                    )
                    break
                pub = self._camera_pubs.get(name)
                if pub is None:
                    continue
                # Assigning bytes to Image.data converts element-by-element in rclpy
                # (~37 ms per 640x480 frame); array.array copies in C (<1 ms).
                data_arr = array.array("B")
                data_arr.frombytes(chunk)
                msg = Image()
                msg.header.stamp = stamp
                msg.header.frame_id = name
                msg.height = height
                msg.width = width
                msg.encoding = "rgb8"
                msg.is_bigendian = 0
                msg.step = width * 3
                msg.data = data_arr
                pub.publish(msg)
                self._camera_frames += 1

        if (self._terminated or self._truncated) and self._auto_reset:
            try:
                self._do_reset(seed=None, randomize=self._randomize, reason="auto")
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self.get_logger().error(f"auto reset failed: {exc}")

    # ------------------------------------------------------------- publishing
    def _publish_all(self) -> None:
        state = self._last_state or {}
        info = self._last_info or {}
        stamp = self.get_clock().now().to_msg()

        js = JointState()
        js.header.stamp = stamp
        js.header.frame_id = "world"
        js.name = [str(n) for n in state.get("joint_names", [])]
        js.position = [float(v) for v in state.get("qpos", [])]
        js.velocity = [float(v) for v in state.get("qvel", [])]
        self._pub_joint.publish(js)

        if self._last_obs is not None:
            obs_msg = Float32MultiArray()
            obs_msg.data = [float(v) for v in self._last_obs]
            self._pub_obs.publish(obs_msg)

        cloth_state = {
            "fold_progress": info.get("fold_progress"),
            "success": info.get("success"),
            "kp_score": info.get("kp_score"),
            "flat_score": info.get("flat_score"),
            "group_errors": info.get("group_errors"),
            "cloth_centroid": info.get("cloth_centroid"),
            "cloth_z_min": info.get("cloth_z_min"),
            "cloth_z_max": info.get("cloth_z_max"),
            "garment": info.get("garment"),
            "domain": info.get("domain"),
            "keypoints": state.get("cloth_keypoints"),
            "tcp_pos": state.get("tcp_pos"),
            "tcp_zaxis": state.get("tcp_zaxis"),
            "env_type": info.get("env_type", self._env_type),
            "task": info.get("task"),
            "objects": info.get("objects"),
            "bag": info.get("bag"),
            "sim_time": info.get("sim_time"),
            "steps": self._step_count,
        }
        self._pub_cloth.publish(String(data=json.dumps(cloth_state, separators=(",", ":"))))

        status = {
            "sim_time": info.get("sim_time"),
            "steps": self._step_count,
            "ncon": info.get("ncon"),
            "reward": self._last_reward,
            "terminated": self._terminated,
            "truncated": self._truncated,
            "success": info.get("success"),
            "unstable": info.get("unstable"),
            "fold_progress": info.get("fold_progress"),
            "rtf": round(self._rtf, 3),
            "control_rate": self._control_rate,
            "dt": self._meta.get("dt"),
            "mujoco_version": self._meta.get("mujoco_version"),
            "camera_enabled": self._publish_camera,
            "cameras": list(self._camera_pubs.keys()),
            "camera_frames": self._camera_frames,
            "garment": info.get("garment"),
            "domain": info.get("domain"),
            "env_type": info.get("env_type", self._env_type),
            "task": info.get("task"),
            "progress": info.get("progress", info.get("fold_progress")),
            "bag": info.get("bag"),
            "reset_count": self._episode_count,
            "worker_ok": self._worker is not None and self._worker.poll() is None,
            "worker_error": self._last_error,
        }
        self._pub_status.publish(String(data=json.dumps(status, separators=(",", ":"))))

    # --------------------------------------------------------------- cleanup
    def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        try:
            if worker.poll() is None and worker.stdin is not None:
                try:
                    send_msg(worker.stdin, {"cmd": "close"})
                except Exception:
                    pass
                try:
                    worker.stdin.close()
                except Exception:
                    pass
                worker.wait(timeout=2.0)
        except Exception:
            pass
        if worker.poll() is None:
            try:
                worker.terminate()
                worker.wait(timeout=2.0)
            except Exception:
                try:
                    worker.kill()
                except Exception:
                    pass
        try:
            if worker.stdout is not None:
                worker.stdout.close()
        except Exception:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._timer.cancel()
        except Exception:
            pass
        self._stop_worker()

    def destroy_node(self) -> None:
        self.close()
        super().destroy_node()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[SimRobotNode] = None
    executor = None
    try:
        node = SimRobotNode()
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
