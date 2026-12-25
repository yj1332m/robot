#!/usr/bin/env python3
"""LeRobot dataset writer worker (runs with the project's .venv-lerobot).

LeRobot 0.7+ needs Python >= 3.12 / numpy >= 2, while ROS 2 Humble's rclpy is
built for Python 3.10.  Like ``sim_worker.py``, this script runs in a separate
subprocess and talks to ``data_recorder_node`` over framed JSON messages on
stdin/stdout (binary payloads carry raw RGB camera frames).

Protocol (node -> worker, one request/response per message):
    {"cmd": "hello"}                         -> {"ok": true, "ready": true}
    {"cmd": "init", "repo_id": ..., "root": ..., "fps": int, "task": ...,
     "robot_type": ..., "use_videos": bool, "image_key": "head"}
                                            -> info about existing dataset
    {"cmd": "frame", "state": [...], "action": [...], "task": ...,
     "images": [{"key": "head", "height": h, "width": w}, ...]}
        + concatenated RGB payload -> {"ok": true, "frames": n}
    (Legacy single-image frames with "height"/"width" fields are also accepted.)
    {"cmd": "save_episode", "min_frames": n} -> {"ok": true, "saved": bool, ...}
    {"cmd": "discard_episode"}              -> {"ok": true, "discarded": n}
    {"cmd": "close"}                        -> finalizes dataset; exits
"""

from __future__ import annotations

import json
import struct
import sys
import traceback
from pathlib import Path
from typing import Any, Optional

import numpy as np

STATE_NAMES_BASE = (
    [f"right_arm_joint_{i}" for i in range(1, 7)]
    + [f"left_arm_joint_{i}" for i in range(1, 7)]
    + [f"right_arm_joint_{i}_vel" for i in range(1, 7)]
    + [f"left_arm_joint_{i}_vel" for i in range(1, 7)]
    + ["right_gripper_opening", "left_gripper_opening"]
    + ["right_gripper_vel", "left_gripper_vel"]
    + [f"right_tcp_pos_{axis}" for axis in "xyz"]
    + [f"left_tcp_pos_{axis}" for axis in "xyz"]
    + [f"right_tcp_zaxis_{axis}" for axis in "xyz"]
    + [f"left_tcp_zaxis_{axis}" for axis in "xyz"]
)

CLOTH_POINT_NAMES = [
    f"cloth_keypoint_{k}_{axis}" for k in range(8) for axis in "xyz"
]

# CarryEnv task points (8 xyz): box pos/vel/target, orientation axes, angular
# velocity, and left/right handle centres.
CARRY_POINT_NAMES = [
    "box_pos_x", "box_pos_y", "box_pos_z",
    "box_vel_x", "box_vel_y", "box_vel_z",
    "box_target_x", "box_target_y", "box_target_z",
    "box_axis_x_x", "box_axis_x_y", "box_axis_x_z",
    "box_axis_y_x", "box_axis_y_y", "box_axis_y_z",
    "box_angvel_x", "box_angvel_y", "box_angvel_z",
    "left_handle_pos_x", "left_handle_pos_y", "left_handle_pos_z",
    "right_handle_pos_x", "right_handle_pos_y", "right_handle_pos_z",
]

STATE_NAMES = STATE_NAMES_BASE + CLOTH_POINT_NAMES
CARRY_STATE_NAMES = STATE_NAMES_BASE + CARRY_POINT_NAMES
STATE_NAMES_BY_LAYOUT = {
    "folding": STATE_NAMES,
    "carry": CARRY_STATE_NAMES,
}

ACTION_NAMES = (
    [f"right_arm_joint_{i}" for i in range(1, 7)]
    + [f"left_arm_joint_{i}" for i in range(1, 7)]
    + ["right_gripper", "left_gripper"]
)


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


class LerobotWriterWorker:
    def __init__(self) -> None:
        self.repo_id: str = "local/dual_arm_folding"
        self.root: Optional[Path] = None
        self.fps: int = 10
        self.task: str = "fold the t-shirt"
        self.robot_type: Optional[str] = "rm65_dual_arm"
        self.use_videos: bool = True
        self.video_codec: str = "h264"
        self.video_preset: str = "ultrafast"
        self.image_key: str = "head"
        self.dataset = None
        self.buffer: list[dict[str, Any]] = []
        self._features_cache: Optional[dict[str, Any]] = None
        self._latest_dataset_root = None

    # ---------------------------------------------------------------- helpers
    def _import_lerobot(self):
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:
            raise RuntimeError(
                "failed to import lerobot in the worker Python. Install it with: "
                "uv pip install --python .venv-lerobot/bin/python 'lerobot[dataset]'"
            ) from exc
        return LeRobotDataset

    def _build_features(self, frames: list[dict[str, Any]]) -> dict[str, Any]:
        first = frames[0]
        state_dim = int(first["state"].shape[0])
        action_dim = int(first["action"].shape[0])
        images = first["images"]
        if not images:
            raise RuntimeError("frame has no camera images")
        for key, img in images.items():
            if img.ndim != 3 or img.shape[2] != 3:
                raise RuntimeError(
                    f"expected RGB camera frames (H,W,3) for {key!r}, got shape {img.shape}"
                )
        layout = str(first.get("state_layout", "folding"))
        if layout not in STATE_NAMES_BY_LAYOUT:
            raise RuntimeError(f"unknown state_layout {layout!r}")
        layout_names = STATE_NAMES_BY_LAYOUT[layout]
        state_names = (
            list(layout_names)
            if state_dim == len(layout_names)
            else [f"state_{i}" for i in range(state_dim)]
        )
        action_names = (
            list(ACTION_NAMES)
            if action_dim == len(ACTION_NAMES)
            else [f"action_{i}" for i in range(action_dim)]
        )
        image_dtype = "video" if self.use_videos else "image"
        features: dict[str, Any] = {
            "observation.state": {
                "dtype": "float32",
                "shape": (state_dim,),
                "names": state_names,
            },
        }
        for key, img in images.items():
            h, w, _c = img.shape
            features[f"observation.images.{key}"] = {
                "dtype": image_dtype,
                "shape": (int(h), int(w), 3),
                "names": ["height", "width", "channels"],
                "info": {"is_depth_map": False},
            }
        features["action"] = {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": action_names,
        }
        return features

    def _validate_existing_features(self, existing: dict[str, Any], expected: dict[str, Any]) -> None:
        existing_images = sorted(k for k in existing if k.startswith("observation.images."))
        expected_images = sorted(k for k in expected if k.startswith("observation.images."))
        if existing_images != expected_images:
            raise RuntimeError(
                f"existing dataset camera features {existing_images} do not match "
                f"configured cameras {expected_images}; use a new dataset_root "
                f"(old single-camera datasets cannot be resumed with wrist cameras)."
            )
        for key, ft in expected.items():
            if key not in existing:
                raise RuntimeError(
                    f"existing dataset is missing feature {key!r} "
                    f"(existing: {sorted(existing)})"
                )
            e = existing[key]
            if e.get("dtype") != ft["dtype"]:
                raise RuntimeError(
                    f"existing dataset feature {key!r} has dtype {e.get('dtype')!r}, "
                    f"expected {ft['dtype']!r}"
                )
            if tuple(e.get("shape", ())) != tuple(ft["shape"]):
                raise RuntimeError(
                    f"existing dataset feature {key!r} has shape {tuple(e.get('shape', ()))} "
                    f"(expected {tuple(ft['shape'])}). Use a new dataset_root or clear the old dataset."
                )
            e_names = e.get("names")
            f_names = ft.get("names")
            if e_names and f_names and list(e_names) != list(f_names):
                raise RuntimeError(
                    f"existing dataset feature {key!r} has a different semantic layout "
                    f"(names differ). Use a new dataset_root (do not mix folding/carry data)."
                )

    def _make_rgb_encoder(self):
        """Fast CPU video encoding (h264/ultrafast) instead of slow SVT-AV1.

        Falls back to LeRobot's default encoder if h264/ultrafast is unavailable.
        """
        try:
            from lerobot.configs.video import RGBEncoderConfig

            return RGBEncoderConfig(vcodec=self.video_codec, preset=self.video_preset)
        except Exception as exc:
            print(
                f"[lerobot_worker] fast encoder {self.video_codec}/{self.video_preset} "
                f"unavailable ({exc}); using LeRobot default encoder",
                file=sys.stderr,
                flush=True,
            )
            return None

    def _ensure_dataset(self, frames: list[dict[str, Any]]):
        if self.dataset is not None:
            return self.dataset
        LeRobotDataset = self._import_lerobot()
        if self.root is None:
            raise RuntimeError("worker not initialized (missing init command)")
        features = self._build_features(frames)
        self._features_cache = features
        root: Path = self.root
        if (root / "meta" / "info.json").is_file():
            ds = LeRobotDataset.resume(self.repo_id, root=root)
            self._validate_existing_features(ds.features, features)
            print(
                f"[lerobot_worker] resuming dataset {self.repo_id} at {root} "
                f"(episodes={ds.meta.total_episodes}, frames={ds.meta.total_frames})",
                file=sys.stderr,
                flush=True,
            )
        else:
            if root.exists():
                if root.is_dir() and not any(root.iterdir()):
                    root.rmdir()
                else:
                    raise RuntimeError(
                        f"dataset_root {root} already exists but is not a LeRobot dataset "
                        f"(no meta/info.json). Use an empty/new directory or delete it."
                    )
            root.parent.mkdir(parents=True, exist_ok=True)
            rgb_encoder = self._make_rgb_encoder()
            ds = LeRobotDataset.create(
                repo_id=self.repo_id,
                fps=self.fps,
                features=features,
                root=root,
                robot_type=self.robot_type,
                use_videos=self.use_videos,
                rgb_encoder=rgb_encoder,
            )
            print(
                f"[lerobot_worker] created dataset {self.repo_id} at {root} "
                f"(fps={self.fps}, use_videos={self.use_videos})",
                file=sys.stderr,
                flush=True,
            )
        self.dataset = ds
        return ds

    # --------------------------------------------------------------- commands
    def handle(self, header: dict, payload: bytes) -> dict:
        cmd = header.get("cmd")
        if cmd == "init":
            self.repo_id = str(header.get("repo_id", self.repo_id))
            self.root = Path(str(header["root"])).expanduser()
            fps_val = float(header.get("fps", 10))
            if abs(fps_val - round(fps_val)) > 1e-6:
                raise RuntimeError(f"LeRobot dataset fps must be an integer, got {fps_val}")
            self.fps = int(round(fps_val))
            self.task = str(header.get("task", self.task))
            self.robot_type = header.get("robot_type", self.robot_type) or None
            self.use_videos = bool(header.get("use_videos", True))
            self.image_key = str(header.get("image_key", self.image_key)).strip() or self.image_key
            if not all(ch.isalnum() or ch in "_-" for ch in self.image_key):
                raise RuntimeError(
                    f"image_key must contain only letters/digits/_/-, got {self.image_key!r}"
                )
            exists = (self.root / "meta" / "info.json").is_file()
            total_episodes = 0
            total_frames = 0
            if exists:
                try:
                    info = json.loads((self.root / "meta" / "info.json").read_text())
                    total_episodes = int(info.get("total_episodes", 0))
                    total_frames = int(info.get("total_frames", 0))
                except Exception:
                    pass
            print(
                f"[lerobot_worker] init repo_id={self.repo_id} root={self.root} "
                f"fps={self.fps} image_key={self.image_key} existing={exists}",
                file=sys.stderr,
                flush=True,
            )
            return {
                "ok": True,
                "repo_id": self.repo_id,
                "root": str(self.root),
                "fps": self.fps,
                "dataset_exists": exists,
                "total_episodes": total_episodes,
                "total_frames": total_frames,
            }

        if cmd == "frame":
            state = np.asarray(header.get("state", []), dtype=np.float32).reshape(-1)
            action = np.asarray(header.get("action", []), dtype=np.float32).reshape(-1)
            if "images" in header:
                metas = list(header.get("images") or [])
            else:
                metas = [
                    {
                        "key": self.image_key,
                        "height": header.get("height", 0),
                        "width": header.get("width", 0),
                    }
                ]
            if not metas:
                raise RuntimeError("frame has no images metadata")
            images: dict[str, np.ndarray] = {}
            offset = 0
            for meta in metas:
                key = str(meta.get("key", "")).strip()
                if not key:
                    raise RuntimeError("frame image entry is missing 'key'")
                if not all(ch.isalnum() or ch in "_-" for ch in key):
                    raise RuntimeError(
                        f"image key must contain only letters/digits/_/-, got {key!r}"
                    )
                if key in images:
                    raise RuntimeError(f"duplicate image key {key!r} in frame")
                h = int(meta.get("height", 0))
                w = int(meta.get("width", 0))
                expected = h * w * 3
                if h <= 0 or w <= 0:
                    raise RuntimeError(f"invalid image shape for {key!r}: {h}x{w}")
                chunk = payload[offset:offset + expected]
                offset += expected
                if len(chunk) != expected:
                    raise RuntimeError(
                        f"invalid frame image payload for {key!r}: got {len(chunk)} bytes, "
                        f"expected {expected} ({h}x{w}x3)"
                    )
                arr = np.frombuffer(chunk, dtype=np.uint8).reshape(h, w, 3)
                images[key] = arr.copy()  # own the buffer so payload bytes can be released
            if offset != len(payload):
                raise RuntimeError(
                    f"trailing bytes in frame payload: consumed {offset} of {len(payload)}"
                )
            if state.size == 0 or action.size == 0:
                raise RuntimeError("frame is missing state or action")
            if not (np.all(np.isfinite(state)) and np.all(np.isfinite(action))):
                raise RuntimeError("frame contains non-finite state or action values")
            first = self.buffer[0] if self.buffer else None
            if first is not None:
                if first["state"].shape != state.shape:
                    raise RuntimeError(
                        f"state shape changed within episode: {first['state'].shape} -> {state.shape}"
                    )
                if first["action"].shape != action.shape:
                    raise RuntimeError(
                        f"action shape changed within episode: {first['action'].shape} -> {action.shape}"
                    )
                if list(first["images"].keys()) != list(images.keys()):
                    raise RuntimeError(
                        f"camera keys changed within episode: "
                        f"{list(first['images'].keys())} -> {list(images.keys())}"
                    )
                for key, img in images.items():
                    if first["images"][key].shape != img.shape:
                        raise RuntimeError(
                            f"image shape changed within episode for {key!r}: "
                            f"{first['images'][key].shape} -> {img.shape}"
                        )
            layout = str(header.get("state_layout", "folding"))
            if layout not in STATE_NAMES_BY_LAYOUT:
                raise RuntimeError(f"unknown state_layout {layout!r}")
            if first is not None and first.get("state_layout") != layout:
                raise RuntimeError(
                    f"state_layout changed within episode: "
                    f"{first.get('state_layout')} -> {layout}"
                )
            self.buffer.append(
                {
                    "state": state,
                    "action": action,
                    "images": images,
                    "task": str(header.get("task") or self.task),
                    "state_layout": layout,
                }
            )
            return {"ok": True, "frames": len(self.buffer)}

        if cmd == "save_episode":
            min_frames = int(header.get("min_frames", 1))
            n = len(self.buffer)
            if n == 0:
                return {"ok": True, "saved": False, "reason": "empty", "frames": 0}
            if n < min_frames:
                self.buffer = []
                return {"ok": True, "saved": False, "reason": "too_short", "frames": n}
            frames = self.buffer
            ds = self._ensure_dataset(frames)
            for fr in frames:
                frame_data: dict[str, Any] = {
                    "observation.state": fr["state"],
                    "action": fr["action"],
                    "task": fr["task"],
                }
                for key, img in fr["images"].items():
                    frame_data[f"observation.images.{key}"] = img
                ds.add_frame(frame_data)
            ds.save_episode()
            episode_index = int(ds.meta.total_episodes) - 1
            total_episodes = int(ds.meta.total_episodes)
            total_frames = int(ds.meta.total_frames)
            self.buffer = []
            print(
                f"[lerobot_worker] saved episode #{episode_index} ({n} frames); "
                f"total episodes={total_episodes}, frames={total_frames}",
                file=sys.stderr,
                flush=True,
            )
            return {
                "ok": True,
                "saved": True,
                "frames": n,
                "episode_index": episode_index,
                "total_episodes": total_episodes,
                "total_frames": total_frames,
                "root": str(ds.root),
            }

        if cmd == "discard_episode":
            n = len(self.buffer)
            self.buffer = []
            return {"ok": True, "discarded": n}

        if cmd == "status":
            return {
                "ok": True,
                "buffered_frames": len(self.buffer),
                "dataset_created": self.dataset is not None,
                "total_episodes": int(self.dataset.meta.total_episodes) if self.dataset is not None else 0,
                "total_frames": int(self.dataset.meta.total_frames) if self.dataset is not None else 0,
            }

        if cmd == "close":
            self.finalize()
            return {"ok": True, "closed": True}

        raise RuntimeError(f"unknown worker command: {cmd!r}")

    def finalize(self) -> None:
        if self.dataset is not None:
            root = self.dataset.root
            self.dataset.finalize()
            print(f"[lerobot_worker] finalized dataset at {root}", file=sys.stderr, flush=True)
            self.dataset = None
        self.buffer = []


def main() -> int:
    worker = LerobotWriterWorker()
    out = sys.stdout.buffer
    send_msg(out, {"ok": True, "ready": True})
    try:
        while True:
            msg = recv_msg(sys.stdin.buffer)
            if msg is None:
                break
            header, payload = msg
            try:
                resp = worker.handle(header, payload)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                send_msg(out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                continue
            send_msg(out, resp)
            if header.get("cmd") == "close":
                break
    except Exception as exc:
        print(f"[lerobot_worker] fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        # Safety net: finalize any pending dataset so metadata/parquet is valid.
        try:
            worker.finalize()
        except Exception as exc:
            print(f"[lerobot_worker] finalize failed: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
