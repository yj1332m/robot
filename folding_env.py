"""Gymnasium environment for the dual-arm cloth-folding MuJoCo 4 scene.

Scene: robot.xml (RealMan RM65-B-V dual arm + table + deformable garment flexcomp).

Action space (Box, shape (14,), float32, normalized [-1, 1]):
    [right_arm_joint_1..6, left_arm_joint_1..6, right_gripper, left_gripper]
    * arm joints: -1 -> lower joint limit, +1 -> upper joint limit (position target, rad)
    * gripper:    -1 -> fully open (ctrl 0), +1 -> fully closed (ctrl 0.034)

Observation space (Box, float32):
    default (obs_mode="state", dim 64):
        arm_qpos            12  (right 6, left 6)
        arm_qvel            12
        gripper_opening      2  (mean finger slide / 0.034; 0 open, 1 closed; right, left)
        gripper_vel          2
        tcp_pos              6  (right then left grasp site xyz)
        tcp_zaxis            6  (right then left gripper approach axis xyz)
        cloth_keypoints     24  (8 garment keypoints xyz, world frame)
    obs_mode="full" appends all cloth vertex world positions (vertex count depends on
    the garment; 180 vertices -> 604 dims for tshirt; requires a fixed garment).

Task / reward:
    Fold the garment: side flaps/sleeves inward onto the body and the hem/bottom up over
    the body (about the garment mid-line), with per-garment keypoints/targets (T-shirt,
    long sleeve, sweatshirt, towel, pants, small T-shirt).  Rewards are potential-based
    on the folding progress (keypoint alignment to folded targets * flatness), plus a
    success bonus.  Episode terminates on success or numerical instability, truncates
    at max_episode_steps.

Domain randomization (data-collection mode):
    garment="random" samples a garment mesh from ``garment_pool`` on every reset, and
    domain_randomization=True randomizes cloth colour/procedural texture, lighting,
    head-camera jitter, cloth elasticity/mass/thickness/damping/radius, cloth & table
    friction and table/floor colour.  The model is rebuilt from robot.xml (flexcomp
    block replaced) per reset - MuJoCo model compilation takes ~50-100 ms.

Usage:
    import gymnasium as gym
    import folding_env  # registers "FoldingEnv-v0"
    env = gym.make("FoldingEnv-v0")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

    # or directly:
    from folding_env import FoldingEnv
    env = FoldingEnv(render_mode="rgb_array", randomize=False)
"""

from __future__ import annotations

import math
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import gymnasium as gym
from gymnasium import spaces
import numpy as np

try:
    import mujoco
except ImportError as exc:  # pragma: no cover
    raise ImportError("FoldingEnv requires MuJoCo 4 (pip install mujoco==4.2.0)") from exc


MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot.xml")
TABLE_Z = 1.02
READY_KEYFRAME = "ready"

ARM_JOINTS = [f"{arm}_arm_joint_{i}" for arm in ("right", "left") for i in range(1, 7)]
GRIPPER_JOINTS = {
    "right": ["right_gripper_joint_1", "right_gripper_joint_2"],
    "left": ["left_gripper_joint_1", "left_gripper_joint_2"],
}
GRIPPER_MAX = 0.034  # slide range of each finger joint (m)

# Garment rest frame (local 2D coordinates, metres). In robot.xml the T-shirt
# flexcomp is placed at (0.28, 0, 1.022) with its local mesh centred at (0, 0):
#   body    u in [-0.10, 0.10], v in [-0.11, 0.11]
#   sleeves u in [-0.10,  0.00], |v| in [0.11, 0.19]
GARMENT_CENTER_XY = np.array([0.28, 0.0])
GARMENT_Z = 1.022  # base value; FoldingEnv derives actual z from collision radius + 0.5 mm


@dataclass(frozen=True)
class GarmentSpec:
    """Geometry, keypoints and folding targets of one flat 2D garment shell."""

    name: str
    mesh_name: str
    mesh_file: str
    keypoints_local: np.ndarray       # (8, 2) garment-local (u, v)
    folded_targets_local: np.ndarray  # (8, 2) folded target positions (u, v)
    success_groups: dict[str, tuple[list[int], float]]
    default_mass: float = 0.12
    description: str = ""


# ---------------------------------------------------------------- T-shirt (default)
KEYPOINTS_LOCAL = np.array(
    [
        [-0.10, 0.11],   # 0 collar left
        [-0.10, -0.11],  # 1 collar right
        [0.10, 0.11],    # 2 hem left
        [0.10, -0.11],   # 3 hem right
        [-0.10, 0.19],   # 4 left sleeve outer corner (collar side)
        [0.00, 0.19],    # 5 left sleeve outer corner (hem side)
        [-0.10, -0.19],  # 6 right sleeve outer corner (collar side)
        [0.00, -0.19],   # 7 right sleeve outer corner (hem side)
    ],
    dtype=np.float64,
)

FOLDED_TARGETS_LOCAL = np.array(
    [
        [-0.10, 0.11],   # 0 collar left (anchor)
        [-0.10, -0.11],  # 1 collar right (anchor)
        [-0.10, 0.11],   # 2 hem left -> collar left
        [-0.10, -0.11],  # 3 hem right -> collar right
        [-0.10, 0.03],   # 4 left sleeve
        [0.00, 0.03],    # 5 left sleeve
        [-0.10, -0.03],  # 6 right sleeve
        [0.00, -0.03],   # 7 right sleeve
    ],
    dtype=np.float64,
)

SUCCESS_GROUPS = {
    "collar": ([0, 1], 0.045),
    "hem": ([2, 3], 0.035),
    "sleeve_left": ([4, 5], 0.040),
    "sleeve_right": ([6, 7], 0.040),
}

# All garments must fit the table in u: world x = 0.28 + u must stay inside the
# table top (x >= 0.17) and within the arms' top-down reach (hem x <= ~0.38).
GARMENTS: dict[str, GarmentSpec] = {
    "tshirt": GarmentSpec(
        "tshirt", "tshirt_mesh", "tshirt.obj",
        KEYPOINTS_LOCAL, FOLDED_TARGETS_LOCAL, SUCCESS_GROUPS,
        0.12, "Short-sleeve T-shirt",
    ),
    "long_sleeve": GarmentSpec(
        "long_sleeve", "long_sleeve_mesh", "long_sleeve.obj",
        np.array([
            [-0.10, 0.10], [-0.10, -0.10],
            [0.10, 0.10], [0.10, -0.10],
            [-0.10, 0.27], [0.02, 0.27],
            [-0.10, -0.27], [0.02, -0.27],
        ], dtype=np.float64),
        np.array([
            [-0.10, 0.10], [-0.10, -0.10],
            [-0.10, 0.10], [-0.10, -0.10],
            [-0.10, 0.05], [0.02, 0.05],
            [-0.10, -0.05], [0.02, -0.05],
        ], dtype=np.float64),
        {
            "collar": ([0, 1], 0.045),
            "hem": ([2, 3], 0.035),
            "sleeve_left": ([4, 5], 0.050),
            "sleeve_right": ([6, 7], 0.050),
        },
        0.16, "Long-sleeve shirt",
    ),
    "sweatshirt": GarmentSpec(
        "sweatshirt", "sweatshirt_mesh", "sweatshirt.obj",
        np.array([
            [-0.10, 0.12], [-0.10, -0.12],
            [0.10, 0.12], [0.10, -0.12],
            [-0.10, 0.25], [0.02, 0.25],
            [-0.10, -0.25], [0.02, -0.25],
        ], dtype=np.float64),
        np.array([
            [-0.10, 0.12], [-0.10, -0.12],
            [-0.10, 0.12], [-0.10, -0.12],
            [-0.10, 0.06], [0.02, 0.06],
            [-0.10, -0.06], [0.02, -0.06],
        ], dtype=np.float64),
        {
            "collar": ([0, 1], 0.050),
            "hem": ([2, 3], 0.040),
            "sleeve_left": ([4, 5], 0.055),
            "sleeve_right": ([6, 7], 0.055),
        },
        0.20, "Boxy long-sleeve sweatshirt",
    ),
    "towel": GarmentSpec(
        "towel", "towel_mesh", "towel.obj",
        np.array([
            [-0.10, 0.20], [-0.10, -0.20],
            [0.10, 0.20], [0.10, -0.20],
            [-0.05, 0.20], [0.05, 0.20],
            [-0.05, -0.20], [0.05, -0.20],
        ], dtype=np.float64),
        np.array([
            [-0.10, 0.20], [-0.10, -0.20],
            [-0.10, 0.20], [-0.10, -0.20],
            [-0.05, 0.04], [0.05, 0.04],
            [-0.05, -0.04], [0.05, -0.04],
        ], dtype=np.float64),
        {
            "collar": ([0, 1], 0.050),
            "hem": ([2, 3], 0.040),
            "sleeve_left": ([4, 5], 0.050),
            "sleeve_right": ([6, 7], 0.050),
        },
        0.15, "Rectangular towel",
    ),
    "pants": GarmentSpec(
        "pants", "pants_mesh", "pants.obj",
        np.array([
            [-0.10, 0.18], [-0.10, -0.18],
            [0.08, 0.18], [0.08, -0.18],
            [0.08, 0.025], [0.08, -0.025],
            [-0.02, 0.025], [-0.02, -0.025],
        ], dtype=np.float64),
        np.array([
            [-0.10, 0.18], [-0.10, -0.18],
            [-0.10, 0.18], [-0.10, -0.18],
            [-0.10, 0.025], [-0.10, -0.025],
            [-0.02, 0.025], [-0.02, -0.025],
        ], dtype=np.float64),
        {
            "waist": ([0, 1], 0.050),
            "left_leg": ([2, 4], 0.045),
            "right_leg": ([3, 5], 0.045),
            "crotch": ([6, 7], 0.050),
        },
        0.18, "Flat pants (waistband + two legs)",
    ),
    "small_tshirt": GarmentSpec(
        "small_tshirt", "small_tshirt_mesh", "small_tshirt.obj",
        np.array([
            [-0.08, 0.08], [-0.08, -0.08],
            [0.08, 0.08], [0.08, -0.08],
            [-0.08, 0.15], [0.00, 0.15],
            [-0.08, -0.15], [0.00, -0.15],
        ], dtype=np.float64),
        np.array([
            [-0.08, 0.08], [-0.08, -0.08],
            [-0.08, 0.08], [-0.08, -0.08],
            [-0.08, 0.03], [0.00, 0.03],
            [-0.08, -0.03], [0.00, -0.03],
        ], dtype=np.float64),
        {
            "collar": ([0, 1], 0.040),
            "hem": ([2, 3], 0.030),
            "sleeve_left": ([4, 5], 0.040),
            "sleeve_right": ([6, 7], 0.040),
        },
        0.08, "Small / child T-shirt",
    ),
}

FLAT_Z_MAX = TABLE_Z + 0.07
FLAT_Z_MIN = TABLE_Z - 0.01

# Default (non-randomized) cloth/material/physics parameters.
DEFAULT_CLOTH_RGBA = (0.16, 0.38, 0.78)
DEFAULT_CLOTH_PHYS = {
    "young": 6e5,
    "poisson": 0.3,
    "thickness": 0.0015,
    "damping": 0.01,
    "radius": 0.0015,
    "friction": (1.2, 0.05, 0.005),
    "table_friction": (0.9, 0.02, 0.002),
    "table_rgb": (0.78, 0.74, 0.68),
    "floor_rgb": (0.32, 0.33, 0.35),
}


# ------------------------------------------------------------ color / texture
def _hsv_to_rgb(h: float, s: float, v: float) -> np.ndarray:
    h = float(h) % 1.0
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i %= 6
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return np.array([r, g, b], dtype=np.float64)


def _encode_png_rgb(img: np.ndarray) -> bytes:
    """Encode an HxWx3 uint8 array as PNG bytes (stdlib only)."""
    arr = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def _sample_cloth_appearance(rng: np.random.Generator) -> tuple[np.ndarray, str, Optional[bytes]]:
    """Sample a cloth base colour and (sometimes) a procedural pattern texture.

    Returns (base_rgb, pattern_name, png_bytes_or_None).
    """
    if rng.random() < 0.12:
        g = rng.uniform(0.72, 0.95)
        base = np.array([g, g, g]) * rng.uniform(0.97, 1.0, 3)
    elif rng.random() < 0.15:
        g = rng.uniform(0.05, 0.22)
        base = np.array([g, g, g])
    else:
        base = _hsv_to_rgb(rng.uniform(0.0, 1.0), rng.uniform(0.25, 0.90), rng.uniform(0.18, 0.72))

    accent = _hsv_to_rgb(
        rng.uniform(0.0, 1.0), rng.uniform(0.10, 0.80), rng.uniform(0.25, 0.95)
    )
    accent2 = _hsv_to_rgb(
        rng.uniform(0.0, 1.0), rng.uniform(0.10, 0.80), rng.uniform(0.20, 0.95)
    )
    patterns = ["solid", "stripes", "plaid", "checker", "dots", "speckle"]
    weights = np.array([0.24, 0.20, 0.18, 0.08, 0.16, 0.14], dtype=np.float64)
    weights /= weights.sum()
    pattern = str(rng.choice(patterns, p=weights))
    if pattern == "solid":
        return base, pattern, None

    size = 128
    img = np.tile(base[None, None, :], (size, size, 1))
    yy, xx = np.mgrid[0:size, 0:size]
    if pattern == "stripes":
        period = int(rng.integers(8, 34))
        duty = float(rng.uniform(0.25, 0.70))
        direction = int(rng.integers(0, 3))
        phase = yy if direction == 0 else (xx if direction == 1 else xx + yy)
        img[(phase % period) < period * duty] = accent
        if rng.random() < 0.5:
            thin = max(1, period // 8)
            img[(phase % period) < thin] = accent2
    elif pattern == "plaid":
        p1 = int(rng.integers(10, 30))
        p2 = int(rng.integers(10, 30))
        d1 = float(rng.uniform(0.30, 0.65))
        d2 = float(rng.uniform(0.30, 0.65))
        mh = (yy % p1) < p1 * d1
        mv = (xx % p2) < p2 * d2
        img[mh] = 0.55 * base + 0.45 * accent
        img[mv] = 0.55 * base + 0.45 * accent2
        img[mh & mv] = 0.35 * base + 0.35 * accent + 0.30 * accent2
    elif pattern == "checker":
        cell = int(rng.integers(8, 30))
        img[((xx // cell + yy // cell) % 2) == 0] = accent
    elif pattern == "dots":
        img[:] = base
        spacing = int(rng.integers(12, 30))
        radius = float(rng.uniform(2.0, 6.0))
        for cy in range(spacing // 2, size + spacing, spacing):
            for cx in range(spacing // 2, size + spacing, spacing):
                ox = float(rng.uniform(-spacing * 0.25, spacing * 0.25))
                oy = float(rng.uniform(-spacing * 0.25, spacing * 0.25))
                col = accent if rng.random() < 0.65 else accent2
                d2 = (xx - (cx + ox)) ** 2 + (yy - (cy + oy)) ** 2
                img[d2 <= radius ** 2] = col
    else:  # speckle / marled
        noise = rng.normal(0.0, 0.06, (size, size, 1))
        img = np.clip(img + noise, 0.0, 1.0)
        for _ in range(int(rng.integers(80, 240))):
            cy, cx = int(rng.integers(0, size)), int(rng.integers(0, size))
            r = int(rng.integers(1, 3))
            col = accent if rng.random() < 0.5 else accent2
            y0, y1 = max(0, cy - r), min(size, cy + r + 1)
            x0, x1 = max(0, cx - r), min(size, cx + r + 1)
            img[y0:y1, x0:x1] = col

    png = _encode_png_rgb(np.round(np.clip(img, 0.0, 1.0) * 255.0))
    return base, pattern, png


def _rot2(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


class FoldingEnv(gym.Env):
    """Dual-arm garment folding environment backed by MuJoCo 4 flex cloth."""

    metadata = {
        "render_modes": ["rgb_array", "human"],
        "render_fps": 50,
    }

    def __init__(
        self,
        render_mode: Optional[str] = None,
        model_path: str = MODEL_PATH,
        frame_skip: int = 10,
        max_episode_steps: int = 500,
        obs_mode: str = "state",
        randomize: bool = True,
        garment: str = "tshirt",
        garment_pool: Optional[Sequence[str]] = None,
        domain_randomization: bool = False,
        render_camera: str = "head_camera",
        extra_render_cameras: Optional[Sequence[str]] = None,
        extra_camera_sizes: Optional[dict[str, tuple[int, int]]] = None,
        render_size: tuple[int, int] = (480, 640),
        progress_scale: float = 10.0,
        success_bonus: float = 10.0,
        action_penalty: float = 1e-3,
        time_penalty: float = 0.0,
    ):
        super().__init__()
        if obs_mode not in ("state", "full"):
            raise ValueError("obs_mode must be 'state' or 'full'")
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError("render_mode must be None, 'rgb_array' or 'human'")

        garment = str(garment)
        if garment != "random" and garment not in GARMENTS:
            raise ValueError(f"unknown garment {garment!r}; choices: {sorted(GARMENTS)} or 'random'")
        pool = list(garment_pool) if garment_pool else list(GARMENTS.keys())
        if not pool:
            raise ValueError("garment_pool must not be empty")
        for g in pool:
            if g not in GARMENTS:
                raise ValueError(f"unknown garment {g!r} in garment_pool; choices: {sorted(GARMENTS)}")
        if obs_mode == "full" and garment == "random":
            raise ValueError(
                "obs_mode='full' requires a fixed garment because vertex counts differ "
                "between garments; use obs_mode='state' for garment randomization"
            )

        self.model_path = str(model_path)
        self._base_xml = self._load_template(self.model_path)
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.obs_mode = obs_mode
        self.randomize = bool(randomize)
        self._garment_param = garment
        self._garment_pool = pool
        self._domain_randomization = bool(domain_randomization)
        self.render_camera = str(render_camera)
        extras = [str(c) for c in (extra_render_cameras or [])]
        for name in extras:
            if name == self.render_camera:
                raise ValueError(f"extra_render_cameras duplicates primary camera {name!r}")
        if len(set(extras)) != len(extras):
            raise ValueError("extra_render_cameras contains duplicate names")
        self.extra_render_cameras = extras
        self.render_cameras = [self.render_camera] + extras
        self.render_size = tuple(int(v) for v in render_size)
        sizes: dict[str, tuple[int, int]] = {}
        for name, wh in (extra_camera_sizes or {}).items():
            name = str(name)
            if name not in self.render_cameras:
                raise ValueError(
                    f"extra_camera_sizes has unknown camera {name!r}; "
                    f"render cameras are {self.render_cameras}"
                )
            h, w = int(wh[0]), int(wh[1])
            if h <= 0 or w <= 0:
                raise ValueError(f"invalid render size for {name!r}: {(h, w)}")
            sizes[name] = (h, w)
        self.extra_camera_sizes = sizes
        self.progress_scale = float(progress_scale)
        self.success_bonus = float(success_bonus)
        self.action_penalty = float(action_penalty)
        self.time_penalty = float(time_penalty)

        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        # Hide debug sites (e.g. grasp_site red markers) from rendered camera images.
        self._render_option = mujoco.MjvOption()
        self._render_option.sitegroup[:] = 0
        self._viewer = None
        self._viewer_model = None
        self._steps = 0
        self._garment_R = np.eye(2)
        self._garment_t = GARMENT_CENTER_XY.copy()
        self._prev_progress = 0.0
        self._viewer_keyframe = None
        self._spec: Optional[GarmentSpec] = None
        self._garment_name: Optional[str] = None
        self._domain_params: dict[str, Any] = {}
        self._model_randomized = False
        self._garment_z = GARMENT_Z

        initial_spec = GARMENTS[garment if garment != "random" else pool[0]]
        params, assets = self._sample_domain(initial_spec, randomized=False, rng=self.np_random)
        self._load_model(initial_spec, params, assets)
        self._dt = self.model.opt.timestep * self.frame_skip
        self.metadata = dict(self.metadata)
        self.metadata["render_fps"] = int(round(1.0 / self._dt))

    # ------------------------------------------------------- model generation
    def _load_template(self, model_path: str) -> str:
        raw = Path(model_path).read_text(encoding="utf-8")
        for marker in ("<!-- FOLDING_ENV_FLEXCOMP_START -->", "<!-- FOLDING_ENV_FLEXCOMP_END -->"):
            if marker not in raw:
                raise ValueError(f"{model_path} is missing required marker {marker}")
        mesh_dir = (Path(model_path).resolve().parent / "meshes").as_posix()
        if 'meshdir="meshes"' in raw:
            raw = raw.replace('meshdir="meshes"', f'meshdir="{mesh_dir}" texturedir=""')
        return raw

    def _sample_domain(
        self, spec: GarmentSpec, randomized: bool, rng: np.random.Generator
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        if not randomized:
            params = {
                "randomized": False,
                "garment": spec.name,
                "pattern": "solid",
                "texture_file": None,
                "cloth_rgb": list(DEFAULT_CLOTH_RGBA),
                "young": DEFAULT_CLOTH_PHYS["young"],
                "poisson": DEFAULT_CLOTH_PHYS["poisson"],
                "thickness": DEFAULT_CLOTH_PHYS["thickness"],
                "damping": DEFAULT_CLOTH_PHYS["damping"],
                "radius": DEFAULT_CLOTH_PHYS["radius"],
                "mass": spec.default_mass,
                "friction": list(DEFAULT_CLOTH_PHYS["friction"]),
                "table_friction": list(DEFAULT_CLOTH_PHYS["table_friction"]),
                "table_rgb": list(DEFAULT_CLOTH_PHYS["table_rgb"]),
                "floor_rgb": list(DEFAULT_CLOTH_PHYS["floor_rgb"]),
                "light_scale": [1.0, 1.0, 1.0, 1.0],
                "light_dir_jitter": [[0.0, 0.0, 0.0]] * 4,
                "headlight_scale": 1.0,
                "camera_jitter": [0.0, 0.0, 0.0, 0.0],
            }
            return params, {}

        base_rgb, pattern, png = _sample_cloth_appearance(rng)
        assets: dict[str, bytes] = {}
        texture_file = None
        if png is not None:
            texture_file = "cloth_tex.png"
            assets[texture_file] = png

        table_rgb = np.clip(
            np.asarray(DEFAULT_CLOTH_PHYS["table_rgb"]) + rng.uniform(-0.05, 0.05, 3), 0.3, 0.95
        )
        floor_rgb = np.clip(
            np.asarray(DEFAULT_CLOTH_PHYS["floor_rgb"]) + rng.uniform(-0.04, 0.04, 3), 0.1, 0.6
        )
        params = {
            "randomized": True,
            "garment": spec.name,
            "pattern": pattern,
            "texture_file": texture_file,
            "cloth_rgb": [float(v) for v in base_rgb],
            "young": float(np.exp(rng.uniform(math.log(2.0e5), math.log(1.5e6)))),
            "poisson": float(rng.uniform(0.20, 0.45)),
            "thickness": float(rng.uniform(0.0008, 0.0025)),
            "damping": float(rng.uniform(0.005, 0.030)),
            "radius": float(rng.uniform(0.0012, 0.0022)),
            "mass": float(np.clip(spec.default_mass * rng.uniform(0.65, 1.50), 0.05, 0.40)),
            "friction": [
                float(rng.uniform(0.6, 1.6)),
                float(rng.uniform(0.02, 0.12)),
                float(rng.uniform(0.002, 0.012)),
            ],
            "table_friction": [
                float(rng.uniform(0.5, 1.1)),
                float(rng.uniform(0.01, 0.04)),
                float(rng.uniform(0.001, 0.005)),
            ],
            "table_rgb": [float(v) for v in table_rgb],
            "floor_rgb": [float(v) for v in floor_rgb],
            "light_scale": [float(v) for v in rng.uniform(0.55, 1.35, 4)],
            "light_dir_jitter": [
                [float(x) for x in row] for row in rng.uniform(-0.32, 0.32, (4, 3))
            ],
            "headlight_scale": float(rng.uniform(0.75, 1.30)),
            "camera_jitter": [
                float(rng.uniform(-0.006, 0.006)),
                float(rng.uniform(-0.006, 0.006)),
                float(rng.uniform(-0.006, 0.006)),
                float(rng.uniform(-2.5, 2.5)),
            ],
        }
        return params, assets

    def _build_xml(self, spec: GarmentSpec, params: dict[str, Any]) -> str:
        xml = self._base_xml
        r, g, b = params["cloth_rgb"]
        tex = params.get("texture_file")
        if tex:
            mat_def = (
                f'<texture name="cloth_tex" type="2d" file="{tex}" />\n    '
                f'<material name="cloth_blue" texture="cloth_tex" texrepeat="1 1" />'
            )
        else:
            mat_def = f'<material name="cloth_blue" rgba="{r:.4f} {g:.4f} {b:.4f} 1" />'
        old_mat = '<material name="cloth_blue" rgba="0.16 0.38 0.78 1" />'
        if old_mat not in xml:
            raise RuntimeError("robot.xml template is missing the default cloth_blue material")
        xml = xml.replace(old_mat, mat_def)

        radius = float(params["radius"])
        pos_z = TABLE_Z + radius + 0.0005
        fr = params["friction"]
        flex_xml = f"""<flexcomp name="garment" type="mesh" mesh="{spec.mesh_name}" dim="2" dof="full"
              pos="{GARMENT_CENTER_XY[0]:.4f} {GARMENT_CENTER_XY[1]:.4f} {pos_z:.4f}" radius="{radius:.5f}" mass="{params['mass']:.5f}" material="cloth_blue" flatskin="false">
      <elasticity young="{params['young']:.1f}" poisson="{params['poisson']:.4f}" thickness="{params['thickness']:.5f}" elastic2d="both" damping="{params['damping']:.5f}" />
      <contact selfcollide="auto" contype="1" conaffinity="1" condim="4"
               friction="{fr[0]:.4f} {fr[1]:.4f} {fr[2]:.5f}" priority="1"
               solref="0.004 1" solimp="0.95 0.99 0.001" />
    </flexcomp>"""
        start_tag = "<!-- FOLDING_ENV_FLEXCOMP_START -->"
        end_tag = "<!-- FOLDING_ENV_FLEXCOMP_END -->"
        a = xml.index(start_tag)
        b_end = xml.index(end_tag) + len(end_tag)
        xml = xml[:a] + flex_xml + xml[b_end:]
        return xml

    def _apply_post_randomization(self, model: mujoco.MjModel, params: dict[str, Any]) -> None:
        for mat_name, key in (("table_top", "table_rgb"), ("floor_gray", "floor_rgb")):
            mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_name)
            if mid >= 0:
                model.mat_rgba[mid, :3] = np.clip(params[key], 0.0, 1.0)
                model.mat_rgba[mid, 3] = 1.0
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        if gid >= 0:
            model.geom_friction[gid] = np.asarray(params["table_friction"], dtype=np.float64)

        scales = params.get("light_scale", [])
        jitters = params.get("light_dir_jitter", [])
        for i in range(int(model.nlight)):
            scale = float(scales[i]) if i < len(scales) else 1.0
            if scale != 1.0:
                model.light_diffuse[i] = np.clip(model.light_diffuse[i] * scale, 0.0, 1.0)
                model.light_specular[i] = np.clip(model.light_specular[i] * scale, 0.0, 1.0)
            if i < len(jitters) and any(abs(float(v)) > 1e-9 for v in jitters[i]):
                d = np.asarray(model.light_dir0[i], dtype=np.float64) + np.asarray(
                    jitters[i], dtype=np.float64
                )
                n = float(np.linalg.norm(d))
                if n > 1e-6:
                    d = d / n
                    model.light_dir0[i] = d
                    model.light_dir[i] = d
        hs = float(params.get("headlight_scale", 1.0))
        if hs != 1.0:
            try:
                model.vis.headlight.ambient[:] = np.clip(model.vis.headlight.ambient * hs, 0.0, 1.0)
                model.vis.headlight.diffuse[:] = np.clip(model.vis.headlight.diffuse * hs, 0.0, 1.0)
                model.vis.headlight.specular[:] = np.clip(model.vis.headlight.specular * hs, 0.0, 1.0)
            except Exception:
                pass
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, self.render_camera)
        cj = params.get("camera_jitter", [0.0, 0.0, 0.0, 0.0])
        if cam_id >= 0 and len(cj) >= 4 and any(abs(float(v)) > 1e-9 for v in cj):
            model.cam_pos[cam_id] = np.asarray(model.cam_pos[cam_id], dtype=np.float64) + np.asarray(
                cj[:3], dtype=np.float64
            )
            model.cam_fovy[cam_id] = float(
                np.clip(float(model.cam_fovy[cam_id]) + float(cj[3]), 35.0, 70.0)
            )

    def _load_model(
        self,
        spec: GarmentSpec,
        params: dict[str, Any],
        assets: dict[str, bytes],
    ) -> None:
        xml = self._build_xml(spec, params)
        model = mujoco.MjModel.from_xml_string(xml, assets=assets)
        self._apply_post_randomization(model, params)
        self.model = model
        self.data = mujoco.MjData(model)
        self._spec = spec
        self._garment_name = spec.name
        self._domain_params = dict(params)
        self._model_randomized = bool(params.get("randomized", False))
        for renderer in list(self._renderers.values()):
            try:
                renderer.close()
            except Exception:
                pass
        self._renderers.clear()
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
            self._viewer_model = None
        self._setup_indices()
        self._setup_spaces()

    # ------------------------------------------------------------------ setup
    def _setup_indices(self) -> None:
        m = self.model
        self._jnt_qadr = {}
        self._jnt_vadr = {}
        for name in ARM_JOINTS + sum(GRIPPER_JOINTS.values(), []):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"joint {name!r} not found in model")
            self._jnt_qadr[name] = int(m.jnt_qposadr[jid])
            self._jnt_vadr[name] = int(m.jnt_dofadr[jid])

        self._arm_qadr = np.array([self._jnt_qadr[n] for n in ARM_JOINTS], dtype=int)
        self._arm_vadr = np.array([self._jnt_vadr[n] for n in ARM_JOINTS], dtype=int)
        self._gripper_qadr = {
            arm: np.array([self._jnt_qadr[n] for n in names], dtype=int)
            for arm, names in GRIPPER_JOINTS.items()
        }
        self._gripper_vadr = {
            arm: np.array([self._jnt_vadr[n] for n in names], dtype=int)
            for arm, names in GRIPPER_JOINTS.items()
        }

        # Actuators: 6 per arm + 2 gripper fingers per arm.
        self._arm_act = []
        self._arm_ctrl_low = []
        self._arm_ctrl_high = []
        for arm in ("right", "left"):
            for i in range(1, 7):
                aname = f"{arm}_arm_joint_{i}_pos"
                aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                if aid < 0:
                    raise ValueError(f"actuator {aname!r} not found")
                self._arm_act.append(aid)
                lo, hi = m.actuator_ctrlrange[aid]
                self._arm_ctrl_low.append(float(lo))
                self._arm_ctrl_high.append(float(hi))
        self._arm_act = np.array(self._arm_act, dtype=int)
        self._arm_ctrl_low = np.array(self._arm_ctrl_low, dtype=np.float64)
        self._arm_ctrl_high = np.array(self._arm_ctrl_high, dtype=np.float64)

        self._grip_act = {}
        self._grip_ctrl_low = {}
        self._grip_ctrl_high = {}
        for arm, names in GRIPPER_JOINTS.items():
            ids = []
            lows, highs = [], []
            for fn in names:
                aname = fn + "_pos"
                aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                if aid < 0:
                    raise ValueError(f"actuator {aname!r} not found")
                ids.append(aid)
                lo, hi = m.actuator_ctrlrange[aid]
                lows.append(float(lo))
                highs.append(float(hi))
            self._grip_act[arm] = np.array(ids, dtype=int)
            self._grip_ctrl_low[arm] = np.array(lows)
            self._grip_ctrl_high[arm] = np.array(highs)

        self._sites = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_grasp_site"),
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_grasp_site"),
        ]

        # Cloth flex vertices: each vertex is a child body with 3 world-aligned slides.
        if m.nflex != 1:
            raise ValueError(f"expected exactly one flex (garment) in model, found {m.nflex}")
        self._n_cloth_vert = int(m.nflexvert)
        self._vert_body = np.array(m.flex_vertbodyid[: self._n_cloth_vert], dtype=int)
        self._vert_qadr = np.zeros((self._n_cloth_vert, 3), dtype=int)
        self._vert_rest = np.array(m.body_pos[self._vert_body], dtype=np.float64)
        for v, bid in enumerate(self._vert_body):
            j0 = int(m.body_jntadr[bid])
            for k in range(3):
                self._vert_qadr[v, k] = int(m.jnt_qposadr[j0 + k])
        self._vert_rest_local = self._vert_rest[:, :2] - GARMENT_CENTER_XY[None, :]
        self._garment_z = TABLE_Z + float(m.flex_radius[0]) + 0.0005

        # Map the 8 garment keypoints to the nearest mesh vertices (exact matches).
        kp_local = self._spec.keypoints_local
        self._keypoint_vert = np.zeros(len(kp_local), dtype=int)
        for i, uv in enumerate(kp_local):
            d2 = np.sum((self._vert_rest_local - uv[None, :]) ** 2, axis=1)
            self._keypoint_vert[i] = int(np.argmin(d2))
            if d2[self._keypoint_vert[i]] > 1e-8:
                raise ValueError(
                    f"could not map keypoint {i} {uv.tolist()} of garment "
                    f"{self._spec.name!r} to a mesh vertex"
                )

        # Keyframe index for reset.
        self._ready_key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, READY_KEYFRAME)
        if self._ready_key < 0:
            self._ready_key = -1

        self._cam_ids: dict[str, int] = {}
        for name in self.render_cameras:
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                raise ValueError(
                    f"camera {name!r} not found in model; available cameras: "
                    f"{[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]}"
                )
            self._cam_ids[name] = int(cid)
        self._cam_id = self._cam_ids[self.render_camera]

    def _setup_spaces(self) -> None:
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(14,), dtype=np.float32)
        obs_dim = 64 + (self._n_cloth_vert * 3 if self.obs_mode == "full" else 0)
        self.observation_space = spaces.Box(
            low=-1000.0, high=1000.0, shape=(obs_dim,), dtype=np.float32
        )

    # ---------------------------------------------------------------- helpers
    def _set_cloth_pose(self, dx: float, dy: float, yaw: float) -> None:
        """Rigidly translate/rotate the flat cloth in its rest plane (table xy)."""
        R = _rot2(yaw)
        t = GARMENT_CENTER_XY + np.array([dx, dy])
        world_xy = self._vert_rest_local @ R.T + t[None, :]
        target = np.column_stack(
            [world_xy, np.full(self._n_cloth_vert, self._garment_z, dtype=np.float64)]
        )
        offset = target - self._vert_rest
        self.data.qpos[self._vert_qadr] = offset
        self._garment_R = R
        self._garment_t = t

    def _reset_ctrl_to_ready(self) -> None:
        """Set all actuator commands to the ready keyframe (arms hover, grippers open)."""
        if self._ready_key >= 0:
            ctrl = np.array(self.model.key_ctrl[self._ready_key], dtype=np.float64)
            self.data.ctrl[:] = ctrl[: self.model.nu]
        else:
            self.data.ctrl[:] = 0.0
        # Camera joints stay at 0; arm/gripper commands follow ready pose.

    def _get_arm_qpos_qvel(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[self._arm_qadr], self.data.qvel[self._arm_vadr]

    def _get_gripper_state(self) -> tuple[np.ndarray, np.ndarray]:
        opens = np.zeros(2, dtype=np.float64)
        vels = np.zeros(2, dtype=np.float64)
        for k, arm in enumerate(("right", "left")):
            q = self.data.qpos[self._gripper_qadr[arm]]
            v = self.data.qvel[self._gripper_vadr[arm]]
            opens[k] = float(np.mean(q) / GRIPPER_MAX)
            vels[k] = float(np.mean(v))
        return opens, vels

    def _get_tcp_state(self) -> tuple[np.ndarray, np.ndarray]:
        pos = np.zeros((2, 3), dtype=np.float64)
        zaxis = np.zeros((2, 3), dtype=np.float64)
        for k, sid in enumerate(self._sites):
            pos[k] = self.data.site_xpos[sid]
            R = self.data.site_xmat[sid].reshape(3, 3)
            zaxis[k] = R[:, 2]
        return pos, zaxis

    def _get_cloth_world(self) -> np.ndarray:
        vert = self.data.flexvert_xpos if hasattr(self.data, "flexvert_xpos") else None
        if vert is not None and len(vert) >= self._n_cloth_vert:
            return np.array(vert[: self._n_cloth_vert], dtype=np.float64)
        # Fallback: reconstruct from vertex slide qpos (world-aligned axes).
        return self._vert_rest + self.data.qpos[self._vert_qadr]

    def _get_keypoints_world(self) -> np.ndarray:
        cloth = self._get_cloth_world()
        return cloth[self._keypoint_vert]

    def _targets_world(self) -> np.ndarray:
        """Folded target xy in world frame for the current reset garment pose."""
        return self._spec.folded_targets_local @ self._garment_R.T + self._garment_t[None, :]

    def _compute_metrics(self) -> dict[str, Any]:
        kp = self._get_keypoints_world()
        targets = self._targets_world()
        d_xy = np.linalg.norm(kp[:, :2] - targets, axis=1)
        kp_score = float(np.mean(np.exp(-(d_xy**2) / (2.0 * 0.04**2))))

        cloth = self._get_cloth_world()
        z = cloth[:, 2]
        excess = np.clip(z - (TABLE_Z + 0.005), 0.0, None)
        flat_score = float(np.clip(1.0 - np.mean(excess) / 0.06, 0.0, 1.0))
        progress = kp_score * flat_score

        group_errors = {}
        success = bool(np.max(z) < FLAT_Z_MAX and np.min(z) > FLAT_Z_MIN)
        for gname, (idx, tol) in self._spec.success_groups.items():
            err = float(np.max(d_xy[idx]))
            group_errors[gname] = err
            if err > tol:
                success = False

        return {
            "progress": float(progress),
            "kp_score": kp_score,
            "flat_score": flat_score,
            "keypoint_dxy": d_xy,
            "group_errors": group_errors,
            "success": bool(success),
            "cloth_centroid": cloth.mean(axis=0),
            "cloth_z_min": float(np.min(z)),
            "cloth_z_max": float(np.max(z)),
        }

    def _get_obs(self) -> np.ndarray:
        arm_q, arm_v = self._get_arm_qpos_qvel()
        grip_o, grip_v = self._get_gripper_state()
        tcp_p, tcp_z = self._get_tcp_state()
        kp = self._get_keypoints_world().reshape(-1)
        parts = [arm_q, arm_v, grip_o, grip_v, tcp_p.reshape(-1), tcp_z.reshape(-1), kp]
        if self.obs_mode == "full":
            parts.append(self._get_cloth_world().reshape(-1))
        return np.concatenate(parts).astype(np.float32)

    def _apply_action(self, action: np.ndarray) -> None:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if a.shape[0] != 14:
            raise ValueError(f"expected action shape (14,), got {a.shape}")

        arm_a = a[:12]
        arm_target = self._arm_ctrl_low + (arm_a + 1.0) * 0.5 * (
            self._arm_ctrl_high - self._arm_ctrl_low
        )
        self.data.ctrl[self._arm_act] = arm_target

        for k, arm in enumerate(("right", "left")):
            g_a = a[12 + k]
            g_target = self._grip_ctrl_low[arm] + (g_a + 1.0) * 0.5 * (
                self._grip_ctrl_high[arm] - self._grip_ctrl_low[arm]
            )
            self.data.ctrl[self._grip_act[arm]] = g_target

    # --------------------------------------------------------------- gym API
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ):
        super().reset(seed=seed)
        options = options or {}

        request = options.get("garment", self._garment_param)
        if request is None:
            request = self._garment_param
        request = str(request)
        if request == "random":
            idx = int(self.np_random.integers(len(self._garment_pool)))
            spec = GARMENTS[self._garment_pool[idx]]
        elif request in GARMENTS:
            spec = GARMENTS[request]
        else:
            raise ValueError(
                f"unknown garment {request!r}; choices: {sorted(GARMENTS)} or 'random'"
            )

        domain_rand = bool(options.get("domain_randomization", self._domain_randomization))
        need_new_model = (
            spec.name != self._garment_name
            or domain_rand
            or self._model_randomized != domain_rand
        )
        if need_new_model:
            params, assets = self._sample_domain(spec, randomized=domain_rand, rng=self.np_random)
            self._load_model(spec, params, assets)

        mujoco.mj_resetDataKeyframe(self.model, self.data, max(self._ready_key, 0))
        self._reset_ctrl_to_ready()

        randomize = bool(options.get("randomize", self.randomize))
        if randomize:
            # Small ranges: the table front edge is at x=0.17 and the hem at x ~ 0.38
            # is close to the arms' top-down reach limit.
            dx = float(self.np_random.uniform(-0.0035, 0.0015))
            dy = float(self.np_random.uniform(-0.020, 0.020))
            yaw = float(self.np_random.uniform(-0.030, 0.030))
        else:
            dx = float(options.get("dx", 0.0))
            dy = float(options.get("dy", 0.0))
            yaw = float(options.get("yaw", 0.0))

        self._set_cloth_pose(dx, dy, yaw)
        mujoco.mj_forward(self.model, self.data)

        # Short settle so the cloth rests on the table and the accepted ready pose settles.
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self._steps = 0
        metrics = self._compute_metrics()
        self._prev_progress = metrics["progress"]
        obs = self._get_obs()
        info = self._make_info(metrics)
        info["reset"] = True
        info["cloth_pose"] = {"dx": dx, "dy": dy, "yaw": yaw}
        if self.render_mode == "human":
            self._sync_viewer()
        return obs, info

    def step(self, action: np.ndarray):
        self._apply_action(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._steps += 1

        metrics = self._compute_metrics()
        progress = metrics["progress"]
        unstable = not bool(np.isfinite(self.data.qpos).all())

        act = np.asarray(action, dtype=np.float64).reshape(-1)
        act_pen = self.action_penalty * float(np.mean(np.clip(act, -1.0, 1.0) ** 2))
        reward = self.progress_scale * (progress - self._prev_progress) - act_pen - self.time_penalty
        self._prev_progress = progress

        success = metrics["success"] and not unstable
        if success:
            reward += self.success_bonus
        terminated = bool(success or unstable)
        truncated = bool(self._steps >= self.max_episode_steps and not terminated)

        obs = self._get_obs()
        info = self._make_info(metrics)
        info["is_success"] = bool(success)
        info["unstable"] = bool(unstable)
        info["steps"] = self._steps
        info["action_penalty"] = act_pen

        if self.render_mode == "human":
            self._sync_viewer()
        return obs, float(reward), terminated, truncated, info

    def _make_info(self, metrics: dict[str, Any]) -> dict[str, Any]:
        return {
            "success": metrics["success"],
            "fold_progress": metrics["progress"],
            "kp_score": metrics["kp_score"],
            "flat_score": metrics["flat_score"],
            "group_errors": {k: float(v) for k, v in metrics["group_errors"].items()},
            "cloth_centroid": metrics["cloth_centroid"].copy(),
            "cloth_z_min": metrics["cloth_z_min"],
            "cloth_z_max": metrics["cloth_z_max"],
            "sim_time": float(self.data.time),
            "ncon": int(self.data.ncon),
            "garment": self._garment_name,
            "domain": {
                "randomized": bool(self._domain_params.get("randomized", False)),
                "pattern": self._domain_params.get("pattern"),
                "cloth_rgb": self._domain_params.get("cloth_rgb"),
                "young": self._domain_params.get("young"),
                "poisson": self._domain_params.get("poisson"),
                "thickness": self._domain_params.get("thickness"),
                "damping": self._domain_params.get("damping"),
                "mass": self._domain_params.get("mass"),
                "radius": self._domain_params.get("radius"),
                "friction": self._domain_params.get("friction"),
                "table_friction": self._domain_params.get("table_friction"),
                "table_rgb": self._domain_params.get("table_rgb"),
                "light_scale": self._domain_params.get("light_scale"),
            },
        }

    # --------------------------------------------------------------- rendering
    def _sync_viewer(self) -> None:
        if self._viewer is not None and self._viewer_model is not self.model:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
            self._viewer_model = None
        if self._viewer is None:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer_model = self.model
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "scene_camera")
            if cid >= 0:
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                self._viewer.cam.fixedcamid = cid
        if self._viewer.is_running():
            self._viewer.sync()

    def _ensure_renderer(self, size: Optional[tuple[int, int]] = None):
        size = tuple(int(v) for v in (size if size is not None else self.render_size))
        renderer = self._renderers.get(size)
        if renderer is None:
            renderer = mujoco.Renderer(self.model, height=size[0], width=size[1])
            self._renderers[size] = renderer
        return renderer

    def render(self):
        if self.render_mode is None:
            return None
        if self.render_mode == "human":
            self._sync_viewer()
            return None
        if self.render_mode == "rgb_array":
            size = self.extra_camera_sizes.get(self.render_camera, self.render_size)
            renderer = self._ensure_renderer(size)
            renderer.update_scene(self.data, camera=self._cam_id, scene_option=self._render_option)
            return renderer.render()
        return None

    def render_all(self) -> dict[str, np.ndarray]:
        """Render every configured camera (primary first, then extras)."""
        if self.render_mode != "rgb_array":
            return {}
        images: dict[str, np.ndarray] = {}
        for name in self.render_cameras:
            size = self.extra_camera_sizes.get(name, self.render_size)
            renderer = self._ensure_renderer(size)
            renderer.update_scene(
                self.data, camera=self._cam_ids[name], scene_option=self._render_option
            )
            images[name] = renderer.render()
        return images

    def close(self) -> None:
        for renderer in list(self._renderers.values()):
            try:
                renderer.close()
            except Exception:
                pass
        self._renderers.clear()
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None


# Register with Gymnasium so gym.make("FoldingEnv-v0") works after
# `import folding_env`.
try:
    if "FoldingEnv-v0" not in gym.envs.registry:
        gym.register(
            id="FoldingEnv-v0",
            entry_point="folding_env:FoldingEnv",
        )
except Exception:
    pass


if __name__ == "__main__":
    env = gym.make("FoldingEnv-v0")
    obs, info = env.reset(seed=0)
    print("obs shape:", obs.shape, "action shape:", env.action_space.shape)
    print("reset progress:", round(info["fold_progress"], 3), "cloth_pose:", info["cloth_pose"])
    total = 0.0
    for t in range(50):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total += reward
        if terminated or truncated:
            break
    print("random rollout: steps", t + 1, "return", round(total, 3),
          "progress", round(info["fold_progress"], 3), "terminated", terminated,
          "truncated", truncated)
    env.close()
