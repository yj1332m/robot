#!/usr/bin/env python3
"""MuJoCo 4 simulation worker for the ROS 2 folding bridge.

Runs under the project's MuJoCo 4 venv (Python >= 3.11, e.g. ~/桌面/robot/.venv-mujoco4).
Communicates with ``sim_robot_node`` (ROS 2 Humble, Python 3.10) over stdin/stdout
using a simple framed binary protocol:

    [4-byte big-endian uint32 header_len][UTF-8 JSON header][optional raw payload]

The JSON header contains a ``payload_len`` field.  The only payload used is a raw
RGB8 camera frame requested with ``{"cmd": "step", ..., "render": true}``.

Commands
--------
    {"cmd": "reset", "seed": int|null, "randomize": bool,
     "garment": str|null, "domain_randomization": bool|null}
    (``garment`` is used by the folding env; the carry env ignores it.)
    {"cmd": "step", "action": [14 floats], "render": bool}
    {"cmd": "render"}
    {"cmd": "close"}

Reset options
-------------
``garment`` may be a garment name (``tshirt``, ``long_sleeve``, ``sweatshirt``,
``towel``, ``pants``, ``small_tshirt``) or ``"random"``; ``domain_randomization``
toggles randomized garment appearance/texture, lighting, friction, elasticity, etc.
The constructor CLI defaults (``--garment``, ``--domain-randomization``) are used when
a reset omits these keys.  Reset/step ``info`` and ``state()`` report the active
``garment`` and ``domain`` parameters.

This process is spawned by sim_robot_node; it can also be run manually for testing.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np


def _find_project_root() -> Path:
    """Locate the folder that contains folding_env.py (source or installed workspace)."""
    env_home = os.environ.get("FOLDING_HOME")
    if env_home:
        p = Path(env_home).expanduser().resolve()
        if (p / "folding_env.py").is_file():
            return p
    here = Path(__file__).resolve()
    for base in [here.parent] + list(here.parents):
        if (base / "folding_env.py").is_file():
            return base
    raise RuntimeError(
        "Cannot find folding_env.py. Set FOLDING_HOME to the folder containing "
        "folding_env.py and robot.xml."
    )


PROJECT_ROOT = _find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import folding_env  # noqa: E402
from folding_env import FoldingEnv, GRIPPER_MAX, ARM_JOINTS  # noqa: E402


# ----------------------------------------------------------------- framing ---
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


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (float, int, str)) or obj is None:
        return obj
    return str(obj)


class Worker:
    def __init__(self, args: argparse.Namespace):
        model_path = args.model or folding_env.MODEL_PATH
        # Determine control decimation from timestep if not given explicitly.
        probe = mujoco.MjModel.from_xml_path(model_path)
        timestep = float(probe.opt.timestep)
        if args.frame_skip and args.frame_skip > 0:
            frame_skip = int(args.frame_skip)
        else:
            frame_skip = max(1, int(round(1.0 / (float(args.control_rate) * timestep))))

        extra_render_cameras = (
            ["left_wrist_camera", "right_wrist_camera"] if getattr(args, "wrist_cameras", False) else []
        )
        extra_camera_sizes = {}
        if extra_render_cameras:
            ww = int(getattr(args, "wrist_width", 320))
            wh = int(getattr(args, "wrist_height", 240))
            if ww <= 0 or wh <= 0:
                raise ValueError(f"invalid wrist camera dimensions: {ww}x{wh}")
            extra_camera_sizes = {cam: (wh, ww) for cam in extra_render_cameras}
        self.env_type = str(getattr(args, "env_type", "folding") or "folding").strip().lower()
        env_kwargs = dict(
            model_path=model_path,
            frame_skip=frame_skip,
            max_episode_steps=int(args.max_episode_steps),
            obs_mode=args.obs_mode,
            randomize=not args.no_randomize,
            domain_randomization=bool(args.domain_randomization),
            render_mode="rgb_array" if args.render else None,
            render_camera=args.camera_name,
            extra_render_cameras=extra_render_cameras,
            extra_camera_sizes=extra_camera_sizes,
            render_size=(int(args.camera_height), int(args.camera_width)),
        )
        if self.env_type == "carry":
            import carry_env

            self.env = carry_env.CarryEnv(**env_kwargs)
        elif self.env_type == "folding":
            self.env = FoldingEnv(garment=args.garment, **env_kwargs)
        else:
            raise ValueError(f"unknown env_type {self.env_type!r}; use 'folding' or 'carry'")
        self.model = self.env.model
        self.data = self.env.data
        self.model_path = str(model_path)
        self._viewer = None
        self._viewer_enabled = bool(args.viewer)
        self._viewer_camera = str(getattr(args, "viewer_camera", "head_camera") or "head_camera")
        if self._viewer_enabled:
            self._launch_viewer()
        self._build_joint_lists()

    def _launch_viewer(self) -> None:
        """Open a passive viewer bound to the current model/data.

        Defaults to the head/perception camera (same view as the recorded
        camera topic); pass ``--viewer-camera free`` for the orbit camera.
        """
        self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        cam_name = self._viewer_camera
        cid = -1
        if cam_name.lower() != "free":
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        with self._viewer.lock():
            if cid >= 0:
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                self._viewer.cam.fixedcamid = cid
            else:
                if cam_name.lower() != "free":
                    print(
                        f"[sim_worker] viewer camera {cam_name!r} not found; using free camera",
                        file=sys.stderr,
                    )
                # Free camera (mouse orbit/pan/zoom works); initial view similar to scene_camera.
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                self._viewer.cam.lookat[:] = [0.32, 0.0, 1.08]
                self._viewer.cam.distance = 2.0
                self._viewer.cam.azimuth = 159.0
                self._viewer.cam.elevation = -33.0

    def _sync_viewer(self) -> None:
        v = self._viewer
        if v is None:
            return
        try:
            if v.is_running():
                v.sync()
            else:
                v.close()
                self._viewer = None
        except Exception:
            self._viewer = None

    def _close_viewer(self) -> None:
        v = self._viewer
        self._viewer = None
        if v is not None:
            try:
                v.close()
                # Give the viewer UI thread time to release GLFW/X resources
                # before the process exits.
                time.sleep(0.5)
            except Exception:
                pass

    def _build_joint_lists(self) -> None:
        """Collect robot joints (the 18 non-cloth joints) sorted by qpos address."""
        m = self.model
        entries = []
        for j in range(m.njnt):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            qadr = int(m.jnt_qposadr[j])
            if qadr < 18:
                entries.append((qadr, name, int(m.jnt_dofadr[j])))
        entries.sort(key=lambda e: e[0])
        self._robot_joints = entries
        self._robot_joint_names = [e[1] for e in entries]

    def hello(self) -> dict:
        env = self.env
        return {
            "type": "hello",
            "ok": True,
            "mujoco_version": mujoco.__version__,
            "python_version": sys.version.split()[0],
            "model_path": self.model_path,
            "timestep": float(self.model.opt.timestep),
            "frame_skip": int(env.frame_skip),
            "dt": float(env._dt),
            "obs_dim": int(env.observation_space.shape[0]),
            "action_dim": int(env.action_space.shape[0]),
            "obs_mode": env.obs_mode,
            "robot_joint_names": list(self._robot_joint_names),
            "arm_joint_names": list(ARM_JOINTS),
            "arm_ctrl_low": env._arm_ctrl_low.tolist(),
            "arm_ctrl_high": env._arm_ctrl_high.tolist(),
            "gripper_max": float(GRIPPER_MAX),
            "render_enabled": env.render_mode == "rgb_array",
            "render_camera": env.render_camera,
            "cameras": list(env.render_cameras),
            "env_type": self.env_type,
            "task": getattr(env, "_task_name", None),
        }

    @staticmethod
    def _encode_images(images: dict) -> tuple[list[dict], bytes]:
        """Pack rendered camera frames into JSON metadata + concatenated RGB bytes."""
        metas = []
        chunks = []
        for name, img in images.items():
            arr = np.ascontiguousarray(img, dtype=np.uint8)
            metas.append(
                {
                    "name": name,
                    "height": int(arr.shape[0]),
                    "width": int(arr.shape[1]),
                    "channels": int(arr.shape[2]),
                    "encoding": "rgb8",
                }
            )
            chunks.append(arr.tobytes())
        return metas, b"".join(chunks)

    def state(self) -> dict:
        env = self.env
        d = env.data
        qpos = [float(d.qpos[e[0]]) for e in self._robot_joints]
        qvel = [float(d.qvel[e[2]]) for e in self._robot_joints]
        tcp_pos, tcp_z = env._get_tcp_state()
        kp = env._get_keypoints_world()
        return {
            "joint_names": list(self._robot_joint_names),
            "qpos": qpos,
            "qvel": qvel,
            "tcp_pos": tcp_pos.reshape(-1).tolist(),
            "tcp_zaxis": tcp_z.reshape(-1).tolist(),
            "cloth_keypoints": kp.reshape(-1).tolist(),
            "garment": _jsonable(getattr(env, "_garment_name", None)),
            "env_type": self.env_type,
            "task": getattr(env, "_task_name", None),
            "domain": _jsonable(getattr(env, "_domain_params", None)),
        }

    def handle(self, header: dict, payload: bytes):
        cmd = header.get("cmd")
        env = self.env
        if cmd == "reset":
            kwargs = {}
            if "seed" in header and header["seed"] is not None:
                kwargs["seed"] = int(header["seed"])
            options = {}
            if "randomize" in header and header["randomize"] is not None:
                options["randomize"] = bool(header["randomize"])
            if "garment" in header and header["garment"] is not None:
                options["garment"] = str(header["garment"])
            if "domain_randomization" in header and header["domain_randomization"] is not None:
                options["domain_randomization"] = bool(header["domain_randomization"])
            if self._viewer is not None:
                with self._viewer.lock():
                    obs, info = env.reset(**kwargs, options=options or None)
            else:
                obs, info = env.reset(**kwargs, options=options or None)
            # Domain randomization / garment swaps may replace model and data;
            # refresh references and rebuild the passive viewer bound to them.
            if env.model is not self.model:
                self.model = env.model
                self.data = env.data
                self._build_joint_lists()
                if self._viewer_enabled and self._viewer is not None:
                    self._close_viewer()
                    self._launch_viewer()
            state = self.state()
            self._sync_viewer()
            return {
                "ok": True,
                "obs": obs.tolist(),
                "reward": 0.0,
                "terminated": False,
                "truncated": False,
                "info": _jsonable(info),
                "state": state,
            }, b""

        if cmd == "step":
            action = np.asarray(header.get("action", [0.0] * 14), dtype=np.float32)
            want_render = bool(header.get("render")) and env.render_mode == "rgb_array"
            if self._viewer is not None:
                with self._viewer.lock():
                    obs, reward, terminated, truncated, info = env.step(action)
                    state = self.state()
                    images = env.render_all() if want_render else None
            else:
                obs, reward, terminated, truncated, info = env.step(action)
                state = self.state()
                images = env.render_all() if want_render else None
            self._sync_viewer()
            resp = {
                "ok": True,
                "obs": obs.tolist(),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "info": _jsonable(info),
                "state": state,
            }
            out_payload = b""
            if header.get("render"):
                if env.render_mode != "rgb_array":
                    resp["image_error"] = "render not enabled (start worker with --render)"
                elif images:
                    metas, out_payload = self._encode_images(images)
                    resp["images"] = metas
                    # Backward-compatible single-image fields for the primary camera.
                    resp["image"] = {k: v for k, v in metas[0].items() if k != "name"}
            return resp, out_payload

        if cmd == "render":
            if env.render_mode != "rgb_array":
                return {"ok": False, "error": "render not enabled"}, b""
            if self._viewer is not None:
                with self._viewer.lock():
                    images = env.render_all()
            else:
                images = env.render_all()
            self._sync_viewer()
            metas, out_payload = self._encode_images(images)
            return {
                "ok": True,
                "images": metas,
                "image": {k: v for k, v in metas[0].items() if k != "name"},
            }, out_payload

        if cmd == "close":
            return {"ok": True, "bye": True}, b""

        return {"ok": False, "error": f"unknown cmd {cmd!r}"}, b""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MuJoCo 4 folding simulation worker")
    parser.add_argument("--model", default="", help="path to robot.xml (default: project robot.xml)")
    parser.add_argument("--control-rate", type=float, default=30.0, help="control rate Hz (when frame-skip<=0)")
    parser.add_argument("--frame-skip", type=int, default=0, help="physics substeps per control step (0=auto)")
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--obs-mode", default="state", choices=["state", "full"])
    parser.add_argument(
        "--env-type",
        default="folding",
        choices=["folding", "carry"],
        help="task environment: folding (cloth folding) or carry (dual-arm rigid-block carrying)",
    )
    parser.add_argument("--no-randomize", action="store_true", help="disable cloth reset randomization")
    parser.add_argument(
        "--garment",
        default="tshirt",
        help="garment name (tshirt, long_sleeve, sweatshirt, towel, pants, small_tshirt) or 'random'",
    )
    parser.add_argument(
        "--domain-randomization",
        action="store_true",
        help="randomize garment appearance/texture, lighting, friction, elasticity, etc.",
    )
    parser.add_argument("--render", action="store_true", help="enable RGB rendering")
    parser.add_argument("--viewer", action="store_true", help="open a MuJoCo interactive viewer window")
    parser.add_argument(
        "--viewer-camera",
        default="head_camera",
        help="fixed camera shown in the viewer (name from robot.xml) or 'free' for orbit camera",
    )
    parser.add_argument("--camera-name", default="head_camera")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument(
        "--wrist-cameras",
        action="store_true",
        help="also render left_wrist_camera and right_wrist_camera",
    )
    parser.add_argument("--wrist-width", type=int, default=320, help="wrist camera image width")
    parser.add_argument("--wrist-height", type=int, default=240, help="wrist camera image height")
    args = parser.parse_args(argv)

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    try:
        worker = Worker(args)
    except Exception as exc:  # pragma: no cover - startup diagnostics
        try:
            send_msg(stdout, {"type": "hello", "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
        raise

    send_msg(stdout, worker.hello())

    try:
        while True:
            msg = recv_msg(stdin)
            if msg is None:
                break
            header, payload = msg
            try:
                resp, out_payload = worker.handle(header, payload)
            except Exception as exc:
                resp, out_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, b""
            send_msg(stdout, resp, out_payload)
            if header.get("cmd") == "close":
                break
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        try:
            worker._close_viewer()
        except Exception:
            pass
        try:
            worker.env.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
