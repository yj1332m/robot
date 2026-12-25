"""Gymnasium environment for dual-arm rigid-block carrying (MuJoCo 4).

This is an easier manipulation task than cloth folding: two rigid blocks sit on
the table (one in front of each arm) and must be picked up and placed inside
their matching coloured target zones.  It reuses the exact same RM65 dual-arm
robot, table, head/wrist cameras and 14-dim action / 64-dim observation shapes
as ``FoldingEnv`` so the existing teleoperation, recording and policy pipeline
works unchanged.

Action space (Box, shape (14,), float32, normalized [-1, 1]):
    [right_arm_joint_1..6, left_arm_joint_1..6, right_gripper, left_gripper]
    * arm joints: -1 -> lower joint limit, +1 -> upper joint limit (position target, rad)
    * gripper:    -1 -> fully open (ctrl 0), +1 -> fully closed (ctrl 0.034)

Observation space (Box, shape (64,), float32) -- same layout prefix as FoldingEnv:
    arm_qpos            12  (right 6, left 6)
    arm_qvel            12
    gripper_opening      2  (mean finger slide / 0.034; 0 open, 1 closed; right, left)
    gripper_vel          2
    tcp_pos              6  (right then left grasp site xyz)
    tcp_zaxis            6  (right then left gripper approach axis xyz)
    task_points         24  (8 xyz points; replaces cloth keypoints):
        0 right object centre xyz
        1 right object linear velocity xyz
        2 right object target centre xyz
        3 right object local x-axis in world (orientation)
        4 left object centre xyz
        5 left object linear velocity xyz
        6 left object target centre xyz
        7 left object local x-axis in world (orientation)

Task / reward:
    Move both blocks into their target zones, resting on the table and released
    by the grippers.  Progress is potential-based: each block scores by xy
    closeness to its target (Gaussian) times a placement factor that is full
    on the table and reduced while lifted.  Success requires both blocks in
    their zones, resting on the table with low velocity and both grippers open.
    Episode terminates on success or numerical instability, truncates at
    max_episode_steps.

Domain randomization (data-collection mode):
    randomize=True randomizes start positions, target positions and small
    yaws on every reset.  domain_randomization=True adds randomized block
    colours, target colours, table/floor colours, lighting/head-camera jitter,
    block mass & friction and table friction; the model is rebuilt from
    robot.xml (cloth flexcomp removed, rigid blocks + target markers injected).

Usage:
    import gymnasium as gym
    import carry_env  # registers "CarryEnv-v0"
    env = gym.make("CarryEnv-v0")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Sequence

import gymnasium as gym
from gymnasium import spaces
import numpy as np

try:
    import mujoco
except ImportError as exc:  # pragma: no cover
    raise ImportError("CarryEnv requires MuJoCo 4 (pip install mujoco==4.2.0)") from exc

from folding_env import (
    ARM_JOINTS,
    GRIPPER_JOINTS,
    GRIPPER_MAX,
    READY_KEYFRAME,
    TABLE_Z,
)


MODEL_PATH = str(Path(__file__).resolve().with_name("robot.xml"))

# Rigid block geometry (half extents in metres): 4.4 x 4.4 x 5.0 cm.
# Fully open gripper gap is ~6.9 cm, so the block fits comfortably and can be
# gripped from above by the parallel-jaw fingers.
OBJECT_HALF_EXTENTS = np.array([0.022, 0.022, 0.025], dtype=np.float64)
OBJECT_REST_Z = TABLE_Z + float(OBJECT_HALF_EXTENTS[2])

# Default task layout (table coordinates, x forward / y left).
# Blocks start in outer lanes (clearly visible in the head camera, away from
# the ready-pose grippers) and are carried to target zones closer to the centre.
DEFAULT_STARTS = {
    "right": np.array([0.295, -0.36], dtype=np.float64),
    "left": np.array([0.295, 0.36], dtype=np.float64),
}
DEFAULT_TARGETS = {
    "right": np.array([0.390, -0.20], dtype=np.float64),
    "left": np.array([0.390, 0.20], dtype=np.float64),
}

# Target zone marker / success region (metres).
TARGET_ZONE_HALF = 0.055
TARGET_BORDER_WIDTH = 0.006
TARGET_SUCCESS_RADIUS = 0.035
TARGET_REST_Z_TOL = 0.015
TARGET_VEL_MAX = 0.08
TARGET_ANGVEL_MAX = 0.8
RELEASE_CLOSURE_MAX = 0.25  # gripper closure fraction; below this = released

TASK_NAME = "carry the blocks to the target zones"

OBJECT_BODY_NAMES = {
    "right": "carry_object_right",
    "left": "carry_object_left",
}
OBJECT_JOINT_NAMES = {
    "right": "carry_object_right_free",
    "left": "carry_object_left_free",
}
OBJECT_GEOM_NAMES = {
    "right": "carry_object_right_geom",
    "left": "carry_object_left_geom",
}


def _quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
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


def _yaw_quat_wxyz(yaw: float) -> np.ndarray:
    half = 0.5 * float(yaw)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _sample_color(rng: np.random.Generator, hue: float) -> np.ndarray:
    """HSV -> RGB with fixed hue, randomized saturation/value (bright colours)."""
    s = float(rng.uniform(0.55, 0.9))
    v = float(rng.uniform(0.65, 0.95))
    h = float(hue) % 1.0
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    return np.array(
        [
            [v, t, p],
            [q, v, p],
            [p, v, t],
            [p, q, v],
            [t, p, v],
            [v, p, q],
        ][i % 6],
        dtype=np.float64,
    )


class CarryEnv(gym.Env):
    """Dual-arm pick/carry rigid blocks into marked target zones."""

    metadata = {
        "render_modes": ["rgb_array"],
        "render_fps": 50,
    }

    def __init__(
        self,
        render_mode: Optional[str] = None,
        model_path: str = MODEL_PATH,
        frame_skip: int = 10,
        max_episode_steps: int = 800,
        obs_mode: str = "state",
        randomize: bool = True,
        domain_randomization: bool = False,
        render_camera: str = "head_camera",
        extra_render_cameras: Optional[Sequence[str]] = None,
        extra_camera_sizes: Optional[dict[str, tuple[int, int]]] = None,
        render_size: tuple[int, int] = (480, 640),
        progress_scale: float = 15.0,
        success_bonus: float = 15.0,
        action_penalty: float = 1e-3,
        time_penalty: float = 0.0,
        **legacy_kwargs: Any,
    ):
        super().__init__()
        # ``obs_mode`` accepts "state" for parity with FoldingEnv; "full" is not
        # defined for the rigid-block task.
        if obs_mode != "state":
            raise ValueError("CarryEnv only supports obs_mode='state' (64-dim)")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("CarryEnv render_mode must be None or 'rgb_array'")

        self.model_path = str(model_path)
        self._base_xml = self._load_template(self.model_path)
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.obs_mode = obs_mode
        self.randomize = bool(randomize)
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
        self._render_option = mujoco.MjvOption()
        self._render_option.sitegroup[:] = 0
        self._viewer = None
        self._steps = 0
        self._prev_progress = 0.0
        self._domain_params: dict[str, Any] = {}
        self._model_randomized = False
        self._target_pos: dict[str, np.ndarray] = {
            side: DEFAULT_TARGETS[side].copy() for side in ("right", "left")
        }
        # Kept for sim_worker / logs expecting the folding-env attributes.
        self._garment_name: Optional[str] = None
        self._task_name = TASK_NAME
        self._env_type = "carry"

        params = self._sample_domain(randomized=False, rng=self.np_random)
        self._load_model(params)
        self.metadata = dict(self.metadata)
        self.metadata["render_fps"] = int(round(1.0 / self._dt))

    # ----------------------------------------------------------- XML template
    def _load_template(self, model_path: str) -> str:
        raw = Path(model_path).read_text(encoding="utf-8")
        for marker in ("<!-- FOLDING_ENV_FLEXCOMP_START -->", "<!-- FOLDING_ENV_FLEXCOMP_END -->"):
            if marker not in raw:
                raise ValueError(f"{model_path} is missing required marker {marker}")
        mesh_dir = (Path(model_path).resolve().parent / "meshes").as_posix()
        if 'meshdir="meshes"' in raw:
            raw = raw.replace('meshdir="meshes"', f'meshdir="{mesh_dir}" texturedir=""')
        # Remove the deformable garment flexcomp block; CarryEnv injects rigid
        # blocks + target-zone markers in its place.
        start = raw.index("<!-- FOLDING_ENV_FLEXCOMP_START -->")
        end = raw.index("<!-- FOLDING_ENV_FLEXCOMP_END -->") + len(
            "<!-- FOLDING_ENV_FLEXCOMP_END -->"
        )
        raw = raw[:start] + "<!-- CARRY_ENV_OBJECTS -->" + raw[end:]
        return raw

    def _build_xml(self, params: dict[str, Any]) -> str:
        xml = self._base_xml
        hx, hy, hz = [float(v) for v in OBJECT_HALF_EXTENTS]
        rz = TABLE_Z + hz

        # Materials for the two blocks + their target-zone outlines. Colours are
        # overwritten through model.mat_rgba in _apply_post_randomization too,
        # but defining them here keeps the XML valid on first compile.
        mat_xml = """<material name="carry_object_right_mat" rgba="0.90 0.35 0.08 1" />
    <material name="carry_object_left_mat" rgba="0.10 0.45 0.85 1" />
    <material name="target_right_mat" rgba="0.98 0.70 0.30 1" />
    <material name="target_left_mat" rgba="0.35 0.72 0.98 1" />"""
        if "</asset>" not in xml:
            raise RuntimeError("robot.xml template has no </asset> closing tag")
        xml = xml.replace("</asset>", mat_xml + "\n  </asset>", 1)

        def block_xml(side: str) -> str:
            sx, sy = DEFAULT_STARTS[side]
            mass = float(params["mass"][side])
            fr = params["object_friction"][side]
            return (
                f'    <body name="{OBJECT_BODY_NAMES[side]}" pos="{sx:.4f} {sy:.4f} {rz:.4f}">\n'
                f'      <freejoint name="{OBJECT_JOINT_NAMES[side]}" />\n'
                f'      <geom name="{OBJECT_GEOM_NAMES[side]}" type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}"\n'
                f'            mass="{mass:.5f}" material="carry_object_{side}_mat"\n'
                f'            contype="1" conaffinity="1" condim="4" priority="1"\n'
                f'            friction="{fr[0]:.4f} {fr[1]:.4f} {fr[2]:.5f}"\n'
                f'            solref="0.005 1" solimp="0.99 0.999 1e-05" />\n'
                f'    </body>\n'
            )

        def zone_xml(side: str) -> str:
            tx, ty = DEFAULT_TARGETS[side]
            S = TARGET_ZONE_HALF
            W = TARGET_BORDER_WIDTH
            z = TABLE_Z + 0.0008
            hz_marker = 0.0008
            geoms = [
                ("n", (tx, ty + S - W / 2), (S, W / 2, hz_marker)),
                ("s", (tx, ty - S + W / 2), (S, W / 2, hz_marker)),
                ("e", (tx + S - W / 2, ty), (W / 2, S - W, hz_marker)),
                ("w", (tx - S + W / 2, ty), (W / 2, S - W, hz_marker)),
            ]
            out = []
            for suffix, pos, size in geoms:
                out.append(
                    f'    <geom name="target_{side}_{suffix}" type="box" '
                    f'pos="{pos[0]:.4f} {pos[1]:.4f} {z:.4f}" '
                    f'size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" '
                    f'material="target_{side}_mat" contype="0" conaffinity="0" group="2" />'
                )
            return "\n".join(out) + "\n"

        objects_xml = (
            "    <!-- CARRY_ENV rigid blocks and target-zone markers -->\n"
            + block_xml("right")
            + block_xml("left")
            + zone_xml("right")
            + zone_xml("left")
        )
        marker = "<!-- CARRY_ENV_OBJECTS -->"
        if marker not in xml:
            raise RuntimeError("carry_env XML marker missing")
        xml = xml.replace(marker, objects_xml, 1)
        return xml

    def _apply_post_randomization(self, model: mujoco.MjModel, params: dict[str, Any]) -> None:
        # Materials.
        mat_colors = {
            "carry_object_right_mat": params["object_rgb"]["right"],
            "carry_object_left_mat": params["object_rgb"]["left"],
            "target_right_mat": params["target_rgb"]["right"],
            "target_left_mat": params["target_rgb"]["left"],
            "table_top": params["table_rgb"],
            "floor_gray": params["floor_rgb"],
        }
        for mat_name, rgb in mat_colors.items():
            mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_name)
            if mid >= 0:
                model.mat_rgba[mid, :3] = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
                model.mat_rgba[mid, 3] = 1.0

        # Frictions.
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        if gid >= 0:
            model.geom_friction[gid] = np.asarray(params["table_friction"], dtype=np.float64)
        for side in ("right", "left"):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, OBJECT_GEOM_NAMES[side])
            if gid >= 0:
                model.geom_friction[gid] = np.asarray(
                    params["object_friction"][side], dtype=np.float64
                )

        # Lighting.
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

    def _sample_domain(self, randomized: bool, rng: np.random.Generator) -> dict[str, Any]:
        if randomized:
            r_right = _sample_color(rng, rng.uniform(0.02, 0.12))   # orange/red hues
            r_left = _sample_color(rng, rng.uniform(0.52, 0.68))    # blue/cyan hues
            target_right = np.clip(0.55 * r_right + 0.45 * np.array([1.0, 0.95, 0.80]), 0.0, 1.0)
            target_left = np.clip(0.55 * r_left + 0.45 * np.array([0.85, 0.98, 1.0]), 0.0, 1.0)
            table_g = float(rng.uniform(0.68, 0.84))
            table_rgb = np.array(
                [table_g * rng.uniform(0.95, 1.03), table_g * rng.uniform(0.93, 1.0), table_g * 0.90]
            )
            floor_g = float(rng.uniform(0.24, 0.40))
            floor_rgb = np.array([floor_g, floor_g * 1.02, floor_g * 1.06])
            params = {
                "randomized": True,
                "pattern": "solid",
                "object_rgb": {"right": [float(v) for v in r_right], "left": [float(v) for v in r_left]},
                "target_rgb": {
                    "right": [float(v) for v in target_right],
                    "left": [float(v) for v in target_left],
                },
                "mass": {
                    "right": float(rng.uniform(0.10, 0.24)),
                    "left": float(rng.uniform(0.10, 0.24)),
                },
                "object_friction": {
                    side: [
                        float(rng.uniform(0.8, 1.5)),
                        float(rng.uniform(0.02, 0.08)),
                        float(rng.uniform(0.002, 0.008)),
                    ]
                    for side in ("right", "left")
                },
                "table_friction": [
                    float(rng.uniform(0.55, 1.1)),
                    float(rng.uniform(0.01, 0.04)),
                    float(rng.uniform(0.001, 0.005)),
                ],
                "table_rgb": [float(v) for v in np.clip(table_rgb, 0.0, 1.0)],
                "floor_rgb": [float(v) for v in np.clip(floor_rgb, 0.0, 1.0)],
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
        else:
            params = {
                "randomized": False,
                "pattern": "solid",
                "object_rgb": {"right": [0.90, 0.35, 0.08], "left": [0.10, 0.45, 0.85]},
                "target_rgb": {"right": [0.98, 0.70, 0.30], "left": [0.35, 0.72, 0.98]},
                "mass": {"right": 0.18, "left": 0.18},
                "object_friction": {
                    "right": [1.2, 0.05, 0.005],
                    "left": [1.2, 0.05, 0.005],
                },
                "table_friction": [0.9, 0.02, 0.002],
                "table_rgb": [0.78, 0.74, 0.68],
                "floor_rgb": [0.32, 0.33, 0.35],
                "light_scale": [1.0, 1.0, 1.0, 1.0],
                "light_dir_jitter": [[0.0, 0.0, 0.0]] * 4,
                "headlight_scale": 1.0,
                "camera_jitter": [0.0, 0.0, 0.0, 0.0],
            }
        return params

    def _load_model(self, params: dict[str, Any]) -> None:
        xml = self._build_xml(params)
        model = mujoco.MjModel.from_xml_string(xml)
        self._apply_post_randomization(model, params)
        self.model = model
        self.data = mujoco.MjData(model)
        self._domain_params = dict(params)
        self._model_randomized = bool(params.get("randomized", False))
        for renderer in list(self._renderers.values()):
            try:
                renderer.close()
            except Exception:
                pass
        self._renderers.clear()
        self._setup_indices()
        self._setup_spaces()
        self._dt = float(self.model.opt.timestep) * self.frame_skip

    # ---------------------------------------------------------------- setup
    def _setup_indices(self) -> None:
        m = self.model
        self._jnt_qadr: dict[str, int] = {}
        self._jnt_vadr: dict[str, int] = {}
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

        self._grip_act: dict[str, np.ndarray] = {}
        self._grip_ctrl_low: dict[str, np.ndarray] = {}
        self._grip_ctrl_high: dict[str, np.ndarray] = {}
        for arm, names in GRIPPER_JOINTS.items():
            ids, lows, highs = [], [], []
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
            self._grip_ctrl_low[arm] = np.array(lows, dtype=np.float64)
            self._grip_ctrl_high[arm] = np.array(highs, dtype=np.float64)

        self._sites = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_grasp_site"),
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_grasp_site"),
        ]
        if any(sid < 0 for sid in self._sites):
            raise ValueError("grasp sites right_grasp_site / left_grasp_site not found")

        # Free joints of the two rigid blocks.
        self._object_qadr: dict[str, int] = {}
        self._object_vadr: dict[str, int] = {}
        self._object_body: dict[str, int] = {}
        self._object_geom: dict[str, int] = {}
        for side in ("right", "left"):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, OBJECT_JOINT_NAMES[side])
            if jid < 0:
                raise ValueError(f"object joint {OBJECT_JOINT_NAMES[side]!r} not found")
            self._object_qadr[side] = int(m.jnt_qposadr[jid])
            self._object_vadr[side] = int(m.jnt_dofadr[jid])
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY_NAMES[side])
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, OBJECT_GEOM_NAMES[side])
            if bid < 0 or gid < 0:
                raise ValueError(f"object body/geom for {side} not found")
            self._object_body[side] = int(bid)
            self._object_geom[side] = int(gid)

        self._target_gids: dict[str, dict[str, int]] = {}
        for side in ("right", "left"):
            self._target_gids[side] = {}
            for suffix in ("n", "s", "e", "w"):
                gid = mujoco.mj_name2id(
                    m, mujoco.mjtObj.mjOBJ_GEOM, f"target_{side}_{suffix}"
                )
                if gid < 0:
                    raise ValueError(f"target marker geom target_{side}_{suffix} not found")
                self._target_gids[side][suffix] = int(gid)

        self._ready_key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, READY_KEYFRAME)
        if self._ready_key < 0:
            self._ready_key = -1

        self._cam_ids: dict[str, int] = {}
        for name in self.render_cameras:
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                avail = [
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i)
                    for i in range(m.ncam)
                ]
                raise ValueError(f"camera {name!r} not found in model; available: {avail}")
            self._cam_ids[name] = int(cid)
        self._cam_id = self._cam_ids[self.render_camera]

    def _setup_spaces(self) -> None:
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(14,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-1000.0, high=1000.0, shape=(64,), dtype=np.float32
        )

    # --------------------------------------------------------------- helpers
    def _reset_ctrl_to_ready(self) -> None:
        if self._ready_key >= 0:
            ctrl = np.array(self.model.key_ctrl[self._ready_key], dtype=np.float64)
            self.data.ctrl[:] = ctrl[: self.model.nu]
        else:
            self.data.ctrl[:] = 0.0

    def _set_object_pose(self, side: str, xy: np.ndarray, yaw: float) -> None:
        qadr = self._object_qadr[side]
        self.data.qpos[qadr : qadr + 3] = [
            float(xy[0]),
            float(xy[1]),
            OBJECT_REST_Z,
        ]
        q = _yaw_quat_wxyz(yaw)
        self.data.qpos[qadr + 3 : qadr + 7] = q
        vadr = self._object_vadr[side]
        self.data.qvel[vadr : vadr + 6] = 0.0

    def _update_target_markers(self) -> None:
        m = self.model
        S = TARGET_ZONE_HALF
        W = TARGET_BORDER_WIDTH
        z = TABLE_Z + 0.0008
        hz = 0.0008
        for side in ("right", "left"):
            tx, ty = [float(v) for v in self._target_pos[side]]
            specs = {
                "n": ((tx, ty + S - W / 2, z), (S, W / 2, hz)),
                "s": ((tx, ty - S + W / 2, z), (S, W / 2, hz)),
                "e": ((tx + S - W / 2, ty, z), (W / 2, S - W, hz)),
                "w": ((tx - S + W / 2, ty, z), (W / 2, S - W, hz)),
            }
            for suffix, (pos, _size) in specs.items():
                gid = self._target_gids[side][suffix]
                m.geom_pos[gid] = np.asarray(pos, dtype=np.float64)

    def _get_arm_qpos_qvel(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[self._arm_qadr], self.data.qvel[self._arm_vadr]

    def _get_gripper_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (closure_fraction, velocity); 0 = fully open, 1 = fully closed."""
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

    def _get_object_state(self, side: str) -> dict[str, Any]:
        qadr = self._object_qadr[side]
        vadr = self._object_vadr[side]
        pos = np.array(self.data.qpos[qadr : qadr + 3], dtype=np.float64)
        quat_wxyz = np.array(self.data.qpos[qadr + 3 : qadr + 7], dtype=np.float64)
        vel = np.array(self.data.qvel[vadr : vadr + 3], dtype=np.float64)
        angvel = np.array(self.data.qvel[vadr + 3 : vadr + 6], dtype=np.float64)
        R = _quat_wxyz_to_matrix(quat_wxyz)
        return {
            "pos": pos,
            "vel": vel,
            "angvel": angvel,
            "quat_wxyz": quat_wxyz,
            "R": R,
        }

    def _objects_metrics(self) -> dict[str, Any]:
        closures, _ = self._get_gripper_state()
        metrics: dict[str, Any] = {}
        objects_info = []
        for k, side in enumerate(("right", "left")):
            st = self._get_object_state(side)
            target = self._target_pos[side].copy()
            d_xy = float(np.linalg.norm(st["pos"][:2] - target))
            dz = float(st["pos"][2] - OBJECT_REST_Z)
            xy_score = float(math.exp(-0.5 * (d_xy / 0.09) ** 2))
            rest_score = float(math.exp(-0.5 * (dz / 0.035) ** 2))
            score = xy_score * (0.75 + 0.25 * rest_score)
            vel_n = float(np.linalg.norm(st["vel"]))
            ang_n = float(np.linalg.norm(st["angvel"]))
            in_zone = bool(
                d_xy <= TARGET_SUCCESS_RADIUS
                and abs(dz) <= TARGET_REST_Z_TOL
                and vel_n <= TARGET_VEL_MAX
                and ang_n <= TARGET_ANGVEL_MAX
            )
            released = bool(closures[k] <= RELEASE_CLOSURE_MAX)
            metrics[side] = {
                "pos": st["pos"],
                "vel": st["vel"],
                "angvel": st["angvel"],
                "axis_x": st["R"][:, 0],
                "target": target,
                "distance": d_xy,
                "dz": dz,
                "xy_score": xy_score,
                "rest_score": rest_score,
                "score": score,
                "in_zone": in_zone,
                "released": released,
                "vel_norm": vel_n,
                "angvel_norm": ang_n,
            }
            objects_info.append(
                {
                    "name": f"{side}_object",
                    "side": side,
                    "pos": [float(v) for v in st["pos"]],
                    "vel": [float(v) for v in st["vel"]],
                    "target": [float(v) for v in target],
                    "distance": float(d_xy),
                    "dz": float(dz),
                    "in_zone": in_zone,
                    "released": released,
                    "gripper_closure": float(closures[k]),
                    "score": float(score),
                }
            )
        progress = 0.5 * (metrics["right"]["score"] + metrics["left"]["score"])
        success = bool(
            metrics["right"]["in_zone"]
            and metrics["left"]["in_zone"]
            and metrics["right"]["released"]
            and metrics["left"]["released"]
        )
        metrics["progress"] = progress
        metrics["success"] = success
        metrics["objects_info"] = objects_info
        metrics["closures"] = closures
        return metrics

    def _get_task_points(self) -> np.ndarray:
        pts = np.zeros((8, 3), dtype=np.float64)
        for k, side in enumerate(("right", "left")):
            st = self._get_object_state(side)
            base = k * 4
            pts[base + 0] = st["pos"]
            pts[base + 1] = st["vel"]
            pts[base + 2] = [self._target_pos[side][0], self._target_pos[side][1], OBJECT_REST_Z]
            pts[base + 3] = st["R"][:, 0]
        return pts

    def _get_keypoints_world(self) -> np.ndarray:
        """Sim-worker compatibility hook: 8 xyz task points (see module docstring)."""
        return self._get_task_points()

    def _get_obs(self) -> np.ndarray:
        arm_q, arm_v = self._get_arm_qpos_qvel()
        grip_o, grip_v = self._get_gripper_state()
        tcp_p, tcp_z = self._get_tcp_state()
        task_pts = self._get_task_points().reshape(-1)
        parts = [arm_q, arm_v, grip_o, grip_v, tcp_p.reshape(-1), tcp_z.reshape(-1), task_pts]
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

    def _sample_task_layout(
        self, randomize: bool, options: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
        starts: dict[str, np.ndarray] = {}
        targets: dict[str, np.ndarray] = {}
        yaws: dict[str, float] = {}
        if not randomize:
            for side in ("right", "left"):
                starts[side] = DEFAULT_STARTS[side].copy()
                targets[side] = DEFAULT_TARGETS[side].copy()
                yaws[side] = 0.0
            # Optional explicit overrides for deterministic tests/debugging.
            for side in ("right", "left"):
                if f"{side}_start" in options:
                    starts[side] = np.asarray(options[f"{side}_start"], dtype=np.float64)[:2]
                if f"{side}_target" in options:
                    targets[side] = np.asarray(options[f"{side}_target"], dtype=np.float64)[:2]
            return starts, targets, yaws

        for side, sign in (("right", -1.0), ("left", 1.0)):
            s_xy = np.array(
                [
                    float(self.np_random.uniform(0.255, 0.315)),
                    sign * float(self.np_random.uniform(0.30, 0.40)),
                ],
                dtype=np.float64,
            )
            for _attempt in range(30):
                t_xy = np.array(
                    [
                        float(self.np_random.uniform(0.365, 0.405)),
                        sign * float(self.np_random.uniform(0.16, 0.28)),
                    ],
                    dtype=np.float64,
                )
                if np.linalg.norm(t_xy - s_xy) >= 0.10:
                    break
            starts[side] = s_xy
            targets[side] = t_xy
            yaws[side] = float(self.np_random.uniform(-0.25, 0.25))
        return starts, targets, yaws

    # --------------------------------------------------------------- gym API
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ):
        super().reset(seed=seed)
        options = options or {}

        domain_rand = bool(options.get("domain_randomization", self._domain_randomization))
        need_new_model = domain_rand or self._model_randomized != domain_rand
        if need_new_model:
            params = self._sample_domain(randomized=domain_rand, rng=self.np_random)
            self._load_model(params)

        starts, targets, yaws = self._sample_task_layout(
            bool(options.get("randomize", self.randomize)), options
        )
        self._target_pos = {side: targets[side].copy() for side in ("right", "left")}

        mujoco.mj_resetDataKeyframe(self.model, self.data, max(self._ready_key, 0))
        self._reset_ctrl_to_ready()
        for side in ("right", "left"):
            self._set_object_pose(side, starts[side], yaws[side])
        self._update_target_markers()
        mujoco.mj_forward(self.model, self.data)

        # Short settle so blocks rest on the table and the ready pose settles.
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self._steps = 0
        metrics = self._objects_metrics()
        self._prev_progress = metrics["progress"]
        obs = self._get_obs()
        info = self._make_info(metrics)
        info["reset"] = True
        info["object_pose"] = {
            side: {"xy": [float(v) for v in starts[side]], "yaw": float(yaws[side])}
            for side in ("right", "left")
        }
        info["targets"] = {
            side: [float(targets[side][0]), float(targets[side][1])]
            for side in ("right", "left")
        }
        return obs, info

    def step(self, action: np.ndarray):
        self._apply_action(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._steps += 1

        metrics = self._objects_metrics()
        progress = metrics["progress"]
        unstable = not bool(np.isfinite(self.data.qpos).all())

        act = np.asarray(action, dtype=np.float64).reshape(-1)
        act_pen = self.action_penalty * float(np.mean(np.clip(act, -1.0, 1.0) ** 2))
        reward = (
            self.progress_scale * (progress - self._prev_progress)
            - act_pen
            - self.time_penalty
        )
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
        return obs, float(reward), terminated, truncated, info

    def _make_info(self, metrics: dict[str, Any]) -> dict[str, Any]:
        pos_r = metrics["right"]["pos"]
        pos_l = metrics["left"]["pos"]
        all_pos = np.stack([pos_r, pos_l], axis=0)
        return {
            "success": metrics["success"],
            # Kept under the folding-env key names so existing monitors/recorder
            # summaries continue to work; progress is the carry-task progress.
            "fold_progress": metrics["progress"],
            "progress": metrics["progress"],
            "kp_score": metrics["progress"],
            "flat_score": 0.5
            * (metrics["right"]["rest_score"] + metrics["left"]["rest_score"]),
            "group_errors": {
                "right_object": metrics["right"]["distance"],
                "left_object": metrics["left"]["distance"],
            },
            "cloth_centroid": all_pos.mean(axis=0),
            "cloth_z_min": float(np.min(all_pos[:, 2])),
            "cloth_z_max": float(np.max(all_pos[:, 2])),
            "objects": metrics["objects_info"],
            "env_type": "carry",
            "task": TASK_NAME,
            "garment": None,
            "sim_time": float(self.data.time),
            "ncon": int(self.data.ncon),
            "domain": {
                "randomized": bool(self._domain_params.get("randomized", False)),
                "pattern": self._domain_params.get("pattern"),
                "object_rgb": self._domain_params.get("object_rgb"),
                "target_rgb": self._domain_params.get("target_rgb"),
                "mass": self._domain_params.get("mass"),
                "object_friction": self._domain_params.get("object_friction"),
                "table_friction": self._domain_params.get("table_friction"),
                "table_rgb": self._domain_params.get("table_rgb"),
                "floor_rgb": self._domain_params.get("floor_rgb"),
                "light_scale": self._domain_params.get("light_scale"),
            },
        }

    # ------------------------------------------------------------- rendering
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


try:
    if "CarryEnv-v0" not in gym.envs.registry:
        gym.register(id="CarryEnv-v0", entry_point="carry_env:CarryEnv")
except Exception:
    pass


if __name__ == "__main__":
    env = gym.make("CarryEnv-v0")
    obs, info = env.reset(seed=0)
    print("obs shape:", obs.shape, "action shape:", env.action_space.shape)
    print("reset progress:", round(info["progress"], 3), "targets:", info["targets"])
    total = 0.0
    for t in range(50):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total += reward
        if terminated or truncated:
            break
    print(
        "random rollout: steps", t + 1, "return", round(total, 3),
        "progress", round(info["progress"], 3), "terminated", terminated,
        "truncated", truncated,
    )
    env.close()
