#!/usr/bin/env python3
"""LeRobot policy inference worker (runs with the project's .venv-lerobot).

Loads a LeRobot training checkpoint (``pretrained_model/`` directory containing
``config.json``, ``model.safetensors``, ``policy_preprocessor.json`` and
``policy_postprocessor.json``), runs the official LeRobot pre/post processor
pipelines plus ``policy.select_action`` on observations sent by
``policy_node``, and returns one 14-dim action in the dataset action space
(normalized arm joint targets in [-1, 1] + grippers) per request.

Framed JSON protocol on stdin/stdout (same framing as ``sim_worker.py`` and
``lerobot_worker.py``):

    {"cmd": "load", "checkpoint": path, "device": "auto"|"cuda"|"cpu",
     "robot_type": "rm65_dual_arm", "trust_remote_code": false}
    {"cmd": "infer", "state": [64 floats], "task": "...", "robot_type": "...",
     "images": [{"key": "observation.images.head", "height": h, "width": w}, ...]}
        + concatenated RGB payload
    (Legacy single-image requests with "image_key"/"height"/"width" are also accepted.)
    {"cmd": "reset"}   -> clear policy action queue + processor state
    {"cmd": "status"}
    {"cmd": "close"}   -> exit
"""

from __future__ import annotations

import json
import struct
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import numpy as np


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


class PolicyWorker:
    def __init__(self) -> None:
        self._imports_ready = False
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None
        self.cfg = None
        self.torch = None
        self.device = None
        self.checkpoint_path: Optional[Path] = None
        self.policy_type: Optional[str] = None
        self.state_key: Optional[str] = None
        self.state_dim: Optional[int] = None
        self.state_shape: Optional[tuple[int, ...]] = None
        self.image_features: dict[str, tuple[int, int, int]] = {}  # key -> (C, H, W)
        self.other_features: dict[str, tuple[int, ...]] = {}
        self.action_dim: Optional[int] = None
        self.use_amp = False
        self.robot_type = "rm65_dual_arm"
        self._last_action: Optional[np.ndarray] = None

    # ---------------------------------------------------------------- helpers
    def _import_lerobot(self) -> None:
        if self._imports_ready:
            return
        import torch
        from lerobot.configs import FeatureType, PreTrainedConfig  # noqa: F401
        from lerobot.policies import (
            get_policy_class,
            make_pre_post_processors,
            prepare_observation_for_inference,
        )
        from lerobot.processor import policy_output_to_transition, transition_to_policy_action

        self._torch = torch
        self._FeatureType = FeatureType
        self._PreTrainedConfig = PreTrainedConfig
        self._get_policy_class = get_policy_class
        self._make_pre_post_processors = make_pre_post_processors
        self._prepare_observation = prepare_observation_for_inference
        self._policy_output_to_transition = policy_output_to_transition
        self._transition_to_policy_action = transition_to_policy_action
        self._imports_ready = True

    @staticmethod
    def _resolve_checkpoint(path_str: str) -> Path:
        p = Path(path_str).expanduser()
        candidates = [
            p,
            p / "pretrained_model",
            p / "checkpoints" / "last" / "pretrained_model",
        ]
        # Output dir with numbered checkpoints: pick the highest-numbered one.
        ckpt_root = p / "checkpoints"
        if ckpt_root.is_dir():
            step_dirs = []
            for d in ckpt_root.iterdir():
                if d.is_dir():
                    try:
                        step_dirs.append((int(d.name), d))
                    except ValueError:
                        pass
            if step_dirs:
                step_dirs.sort(key=lambda item: item[0])
                candidates.append(step_dirs[-1][1] / "pretrained_model")
        for cand in candidates:
            if cand.is_dir() and (cand / "config.json").is_file():
                return cand.resolve()
        raise RuntimeError(
            f"LeRobot checkpoint not found at {p} (tried: "
            + ", ".join(str(c) for c in candidates)
            + "). Pass the pretrained_model directory or the training output dir."
        )

    def _resolve_device(self, requested: str):
        torch = self._torch
        req = str(requested or "auto").strip().lower()
        if req in ("", "auto"):
            return "cuda" if torch.cuda.is_available() else "cpu"
        if req.startswith("cuda") and not torch.cuda.is_available():
            print("[policy_worker] CUDA requested but not available; falling back to cpu", file=sys.stderr)
            return "cpu"
        return req

    # --------------------------------------------------------------- commands
    def load(self, header: dict) -> dict:
        self._import_lerobot()
        torch = self._torch
        checkpoint = self._resolve_checkpoint(str(header["checkpoint"]))
        device = self._resolve_device(header.get("device", "auto"))
        trust_remote_code = bool(header.get("trust_remote_code", False))
        self.robot_type = str(header.get("robot_type", self.robot_type))

        print(
            f"[policy_worker] loading checkpoint {checkpoint} on {device} ...",
            file=sys.stderr,
            flush=True,
        )
        t0 = time.perf_counter()
        cfg = self._PreTrainedConfig.from_pretrained(
            checkpoint, trust_remote_code=trust_remote_code
        )
        cfg.device = device
        policy_cls = self._get_policy_class(cfg.type)
        policy = policy_cls.from_pretrained(
            checkpoint,
            config=cfg,
            trust_remote_code=trust_remote_code,
        )
        policy.to(device)
        policy.eval()

        preprocessor, postprocessor = self._make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=checkpoint,
            preprocessor_overrides={
                "device_processor": {"device": device},
                "rename_observations_processor": {"rename_map": {}},
            },
        )

        # Parse expected observation / action features from the checkpoint config.
        input_features = dict(cfg.input_features or {})
        output_features = dict(cfg.output_features or {})
        state_keys = [
            k
            for k, ft in input_features.items()
            if k == "observation.state" or str(ft.type).endswith("STATE")
        ]
        if "observation.state" in state_keys:
            state_key = "observation.state"
        elif state_keys:
            state_key = state_keys[0]
        else:
            state_key = None
        state_shape = None
        state_dim = None
        if state_key is not None:
            state_shape = tuple(int(v) for v in input_features[state_key].shape)
            state_dim = int(np.prod(state_shape))

        image_features: dict[str, tuple[int, int, int]] = {}
        other_features: dict[str, tuple[int, ...]] = {}
        for key, ft in input_features.items():
            if key == state_key:
                continue
            if str(ft.type).endswith("VISUAL") or key.startswith("observation.images"):
                shape = tuple(int(v) for v in ft.shape)
                if len(shape) != 3:
                    raise RuntimeError(f"image feature {key!r} has unsupported shape {shape}")
                # lerobot policy features are channel-first (C, H, W)
                c, h, w = shape
                if c not in (1, 3, 4):
                    # Be forgiving if a checkpoint saved (H, W, C).
                    c, h, w = shape[2], shape[0], shape[1]
                image_features[key] = (c, h, w)
            else:
                other_features[key] = tuple(int(v) for v in ft.shape)

        action_dim = None
        action_ft = output_features.get("action")
        if action_ft is not None:
            action_dim = int(np.prod(tuple(int(v) for v in action_ft.shape)))
        if action_dim is None:
            raise RuntimeError(
                f"checkpoint has no 'action' output feature (output_features={list(output_features)})"
            )

        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.cfg = cfg
        self.torch = torch
        self.device = device
        self.checkpoint_path = checkpoint
        self.policy_type = cfg.type
        self.state_key = state_key
        self.state_dim = state_dim
        self.state_shape = state_shape
        self.image_features = image_features
        self.other_features = other_features
        self.action_dim = action_dim
        self.use_amp = bool(getattr(cfg, "use_amp", False))

        # Warm up the model with a dummy observation (also catches shape errors early).
        warmup_ms = 0.0
        try:
            warmup_ms = self._run_inference(self._dummy_observation(), "warmup")
            self.reset()
        except Exception as exc:
            raise RuntimeError(f"warmup inference failed: {type(exc).__name__}: {exc}") from exc

        load_s = time.perf_counter() - t0
        print(
            f"[policy_worker] loaded policy type={cfg.type} device={device} "
            f"state={state_key}:{state_dim} images={image_features} action_dim={action_dim} "
            f"chunk_size={getattr(cfg, 'chunk_size', None)} "
            f"n_action_steps={getattr(cfg, 'n_action_steps', None)} "
            f"load={load_s:.2f}s warmup={warmup_ms:.1f}ms",
            file=sys.stderr,
            flush=True,
        )
        return {
            "ok": True,
            "policy_type": str(cfg.type),
            "device": device,
            "checkpoint": str(checkpoint),
            "robot_type": self.robot_type,
            "state_key": state_key,
            "state_dim": state_dim,
            "state_shape": list(state_shape) if state_shape else None,
            "image_features": [
                {"name": k, "shape": list(v)} for k, v in image_features.items()
            ],
            "other_features": [{"name": k, "shape": list(v)} for k, v in other_features.items()],
            "action_dim": action_dim,
            "chunk_size": getattr(cfg, "chunk_size", None),
            "n_action_steps": getattr(cfg, "n_action_steps", None),
            "load_ms": round(load_s * 1000.0, 1),
            "warmup_ms": round(warmup_ms, 1),
        }

    def _dummy_observation(self) -> dict[str, Any]:
        obs: dict[str, Any] = {}
        if self.state_key is not None:
            shape = self.state_shape if self.state_shape else (self.state_dim,)
            obs[self.state_key] = np.zeros(shape, dtype=np.float32)
        for key, (_c, h, w) in self.image_features.items():
            obs[key] = np.zeros((h, w, 3), dtype=np.uint8)
        for key, shape in self.other_features.items():
            obs[key] = np.zeros(shape, dtype=np.float32)
        return obs

    def _run_inference(self, obs_numpy: dict[str, Any], task: str) -> float:
        torch = self.torch
        device = self.device
        t0 = time.perf_counter()
        obs = self._prepare_observation(obs_numpy, torch.device(device), task, self.robot_type)
        with torch.inference_mode():
            autocast = (
                torch.autocast(device_type="cuda")
                if self.use_amp and str(device).startswith("cuda")
                else nullcontext()
            )
            with autocast:
                prepared = self.preprocessor(obs)
                transition = self._policy_output_to_transition(self.policy.select_action(prepared))
                action = self.postprocessor(self._transition_to_policy_action(transition))
        arr = action.detach().to("cpu", dtype=torch.float32).reshape(-1).numpy()
        if arr.size != self.action_dim:
            raise RuntimeError(
                f"policy returned action of size {arr.size}, expected {self.action_dim}"
            )
        if not np.all(np.isfinite(arr)):
            raise RuntimeError("policy returned non-finite action values")
        self._last_action = arr.astype(np.float64)
        return (time.perf_counter() - t0) * 1000.0

    def infer(self, header: dict, payload: bytes) -> dict:
        if self.policy is None:
            raise RuntimeError("policy not loaded (send load first)")
        state = np.array(header.get("state", []), dtype=np.float32).reshape(-1)
        if self.state_key is not None:
            if self.state_dim is not None and state.size != self.state_dim:
                raise RuntimeError(
                    f"state dimension mismatch: got {state.size}, checkpoint expects {self.state_dim}"
                )
            if self.state_shape and len(self.state_shape) > 1:
                state = state.reshape(self.state_shape)
        if "images" in header:
            metas = list(header.get("images") or [])
        else:
            legacy_key = str(header.get("image_key", ""))
            metas = (
                [
                    {
                        "key": legacy_key,
                        "height": header.get("height", 0),
                        "width": header.get("width", 0),
                    }
                ]
                if legacy_key
                else []
            )
        obs: dict[str, Any] = {}
        if self.state_key is not None:
            obs[self.state_key] = state
        offset = 0
        seen: set[str] = set()
        for meta in metas:
            key = str(meta.get("key", "")).strip()
            if not key:
                raise RuntimeError("infer image entry is missing 'key'")
            if key in seen:
                raise RuntimeError(f"duplicate image feature {key!r} in infer request")
            seen.add(key)
            h = int(meta.get("height", 0))
            w = int(meta.get("width", 0))
            expected = h * w * 3
            if h <= 0 or w <= 0:
                raise RuntimeError(f"invalid image shape for {key!r}: {h}x{w}")
            chunk = payload[offset:offset + expected]
            offset += expected
            if len(chunk) != expected:
                raise RuntimeError(
                    f"invalid RGB image payload for {key!r}: got {len(chunk)} bytes, "
                    f"expected {expected} ({h}x{w}x3)"
                )
            if key in self.image_features:
                obs[key] = np.frombuffer(chunk, dtype=np.uint8).reshape(h, w, 3).copy()
            # Extra images not used by this checkpoint are ignored (their bytes are skipped).
        if offset != len(payload):
            raise RuntimeError(
                f"trailing bytes in infer payload: consumed {offset} of {len(payload)}"
            )
        missing_images = [k for k in self.image_features if k not in obs]
        if missing_images:
            raise RuntimeError(
                f"checkpoint requires image feature(s) {missing_images} but request "
                f"provided {sorted(seen)}"
            )
        missing_other = [k for k in self.other_features if k not in obs]
        if missing_other:
            raise RuntimeError(
                f"checkpoint requires additional input feature(s) {missing_other} "
                "which this bridge does not provide"
            )

        task = str(header.get("task", "") or "")
        infer_ms = self._run_inference(obs, task)
        queued = 0
        try:
            queued = int(self.policy.count_queued_actions())
        except Exception:
            pass
        return {
            "ok": True,
            "action": [float(v) for v in self._last_action],
            "queued": queued,
            "infer_ms": round(infer_ms, 2),
            "policy_type": self.policy_type,
        }

    def reset(self) -> dict:
        if self.policy is None:
            return {"ok": True, "loaded": False}
        try:
            self.policy.reset()
        except NotImplementedError:
            self.policy.drop_queued_actions()
        try:
            self.preprocessor.reset()
            self.postprocessor.reset()
        except Exception:
            pass
        return {"ok": True, "loaded": True}

    def status(self) -> dict:
        return {
            "ok": True,
            "loaded": self.policy is not None,
            "policy_type": self.policy_type,
            "device": self.device,
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "state_dim": self.state_dim,
            "image_features": [
                {"name": k, "shape": list(v)} for k, v in self.image_features.items()
            ],
            "action_dim": self.action_dim,
        }

    def close(self) -> dict:
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None
        try:
            if self.torch is not None and str(self.device).startswith("cuda"):
                self.torch.cuda.empty_cache()
        except Exception:
            pass
        return {"ok": True}


def main() -> int:
    worker = PolicyWorker()
    out = sys.stdout.buffer
    send_msg(out, {"ok": True, "ready": True})
    try:
        while True:
            msg = recv_msg(sys.stdin.buffer)
            if msg is None:
                break
            header, payload = msg
            cmd = header.get("cmd")
            try:
                if cmd == "load":
                    resp = worker.load(header)
                elif cmd == "infer":
                    resp = worker.infer(header, payload)
                elif cmd == "reset":
                    resp = worker.reset()
                elif cmd == "status":
                    resp = worker.status()
                elif cmd == "close":
                    resp = worker.close()
                else:
                    raise RuntimeError(f"unknown worker command: {cmd!r}")
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                send_msg(out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                if cmd == "close":
                    break
                continue
            send_msg(out, resp)
            if cmd == "close":
                break
    except Exception as exc:
        print(f"[policy_worker] fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
