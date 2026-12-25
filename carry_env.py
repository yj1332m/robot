"""Gymnasium environment for dual-arm cooperative tote-bag carrying (MuJoCo 4).

One rigid tote bag with two raised side loop handles sits on the table.  The
two handle holes open outward along +-y (left ring opens to +y, right ring to
-y), so the two grippers approach horizontally from the left and right sides
inward (left arm points -y, right arm points +y, jaws opening vertically).
Each lower finger passes through the side handle hole under the top grip bar
and closes against the upper finger to clamp the bar vertically.  Both arms
lift together, carry the bag to the target zone, lower it, release and
retract.  Reuses the same RM65 dual-arm robot, table, head/wrist cameras and
the 14-dim action / 64-dim observation shapes as ``FoldingEnv``.

The environment resets to ``carry_ready``: the standard vertical
``ready`` pose with both grippers pointing down, raised ~10 cm so the fingers
clear the tall tote bag (the folding env's lower ready pose would hover only
a few mm above the bag top).  To grasp the bag from the sides, rotate the
grippers horizontal pointing inward (VR controllers or equivalent orientation
input), then slide them in from left/right.

Gripper / handle geometry:
    With the gripper pointing inward (local z -> -y for left / +y for right,
    local y -> +z), the parallel jaws open vertically (~6.9 cm gap in z).
    Each handle loop is a vertical rectangular ring in the x-z plane on the
    outer side face of the bag at y=+-0.18 m: top grip bar 9 cm (x) x 2 cm (y)
    x 2.5 cm (z) at z=1.20 m, two posts 1.2 cm thick leave a 6.6 cm wide (x),
    4.75 cm tall (z) hole, large enough for the 3.2 cm wide finger pad to pass
    through.  The lower jaw goes under the bar through the hole and directly
    carries the bag's weight; the upper jaw clamps from above.  The handle
    y offset (0.18 m) keeps the side loops clear of the vertical-ready
    grippers hovering above at y=+-0.14 m.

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
        0 bag centre xyz
        1 bag linear velocity xyz
        2 target centre xyz (resting height)
        3 bag local x-axis in world (orientation)
        4 bag local y-axis in world (orientation)
        5 bag angular velocity xyz
        6 left handle grip-bar centre xyz
        7 right handle grip-bar centre xyz

Task / reward / success:
    Insert both horizontal grippers through the handle holes, clamp both grip
    bars, lift together, carry to the target outline, set down, release and
    retract.  Progress is potential-based: Gaussian xy closeness to the target
    times a height/orientation placement factor.  Success requires:
      * both grippers gripped the handles and the bag was lifted >= 4.5 cm
        while level (tracks genuine two-arm lifting),
      * bag centre inside target outline, resting on the table, low linear /
        angular velocity, tilt <= 0.20 rad, yaw <= 0.25 rad,
      * both grippers open (released) and retracted clear of the handles.
    Episode terminates on success or numerical instability, truncates at
    max_episode_steps.

Domain randomization (data-collection mode):
    randomize=True randomizes bag start/target x,y (small offsets) and small
    start yaw each reset.  domain_randomization=True adds randomized bag /
    target / table / floor colours, lighting / head-camera jitter, bag mass &
    friction and table friction; the model is rebuilt from robot.xml (cloth
    flexcomp removed, bag + handles + target outline injected).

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

# Tote bag body (half extents, metres): 9 x 34 x 12 cm, resting on table.
BAG_HALF_EXTENTS = np.array([0.045, 0.170, 0.060], dtype=np.float64)
BAG_REST_Z = TABLE_Z + float(BAG_HALF_EXTENTS[2])

# Loop handles: two vertical rings on the outer side faces at y = +-0.18, one on each
# side of the bag, whose holes face outward along +-y (left ring opens to +y,
# right ring opens to -y).  The grip bar runs along x (9 x 2 x 2.5 cm) at
# z=1.20; the grippers approach from the two sides inward (left arm points -y,
# right arm points +y).
HANDLE_Y_OFFSET = 0.180               # left +, right - (outer side faces of the bag)
HANDLE_BAR_Z = 1.200                  # world z of grip-bar centre
HANDLE_BAR_HALF_EXTENTS = np.array([0.045, 0.010, 0.0125], dtype=np.float64)
HANDLE_POST_HALF_EXTENTS = np.array([0.006, 0.010, 0.025], dtype=np.float64)
HANDLE_POST_X_OFFSET = float(HANDLE_BAR_HALF_EXTENTS[0] - HANDLE_POST_HALF_EXTENTS[0])
HANDLE_BAR_Z_REL = HANDLE_BAR_Z - BAG_REST_Z
HANDLE_POST_Z_REL = (
    float(BAG_HALF_EXTENTS[2]) + float(HANDLE_POST_HALF_EXTENTS[2])
)  # posts stand on bag top: z 1.14 .. 1.19

# Insertion site offset from the handle ring plane along the gripper approach
# axis (inward, -y for the left arm, +y for the right arm): TCP site is 4 mm
# behind the fingertips, finger pads span [site-0.080, site+0.004] along local
# +z, so the 2 cm thick grip bar sits well inside the pads at offset 0.026.
GRASP_SITE_SIDE_OFFSET = 0.026
GRASP_SITE_X_OFFSET = GRASP_SITE_SIDE_OFFSET  # backwards-compatible alias
GRASP_SITE_Z = HANDLE_BAR_Z

# CarryEnv uses a vertical raised version of the standard "ready" pose: the
# same downward-pointing grippers, lifted ~10 cm so the fingers (bottom ~1.245
# m) clear the 12 cm tall tote bag top (z=1.14) instead of hovering only a few
# mm above it (which looked like clipping/overlap with the bag).  Injected as
# the "carry_ready" keyframe; FoldingEnv keeps the original lower "ready".
CARRY_READY_KEYFRAME = "carry_ready"
CARRY_READY_DZ = 0.10
CARRY_READY_Q = {
    "right": [1.9528, 1.5146, 1.4055, 1.9443, -1.6528, -0.2061],
    "left": [-1.9527, 1.5146, 1.4054, -1.9443, -1.6528, 3.3476],
}

# Default task layout (table coordinates, x forward / y left).
DEFAULT_START_XY = np.array([0.350, 0.0], dtype=np.float64)
DEFAULT_TARGET_XY = np.array([0.420, 0.0], dtype=np.float64)

# Target zone outline / success tolerances.
ZONE_HALF_X = 0.050
ZONE_HALF_Y = 0.200
TARGET_BORDER_WIDTH = 0.006
TARGET_X_TOL = 0.025
TARGET_Y_TOL = 0.030
TARGET_REST_Z_TOL = 0.015
TARGET_TILT_MAX = 0.20       # rad (~11.5 deg) bag upright tolerance
TARGET_YAW_MAX = 0.25        # rad (~14 deg)
TARGET_VEL_MAX = 0.08
TARGET_ANGVEL_MAX = 0.8
RELEASE_CLOSURE_MAX = 0.25   # gripper closure fraction; below this = released

# Two-arm lifting milestone (prevents single-arm dragging exploits).
LIFT_MILESTONE_DZ = 0.045
LIFT_TILT_MAX = 0.30
LIFT_CLOSURE_MIN = 0.35

TASK_NAME = "carry the tote bag to the target zone"

BAG_BODY_NAME = "carry_bag"
BAG_JOINT_NAME = "carry_bag_free"
BAG_GEOM_NAME = "carry_bag_body_geom"
BAG_OPENING_GEOM_NAME = "carry_bag_opening_geom"
HANDLE_GEOM_NAMES = (
    "carry_bag_handle_left_bar_geom",
    "carry_bag_handle_left_post_a_geom",
    "carry_bag_handle_left_post_b_geom",
    "carry_bag_handle_right_bar_geom",
    "carry_bag_handle_right_post_a_geom",
    "carry_bag_handle_right_post_b_geom",
)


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
    """HSV -> RGB with fixed hue, randomized saturation/value."""
    s = float(rng.uniform(0.45, 0.85))
    v = float(rng.uniform(0.55, 0.90))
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


def _bag_inertia(mass: float) -> tuple[float, float, float]:
    lx = 2.0 * float(BAG_HALF_EXTENTS[0])
    ly = 2.0 * float(BAG_HALF_EXTENTS[1])
    lz = 2.0 * float(BAG_HALF_EXTENTS[2])
    m = float(mass)
    ixx = m / 12.0 * (ly * ly + lz * lz)
    iyy = m / 12.0 * (lx * lx + lz * lz)
    izz = m / 12.0 * (lx * lx + ly * ly)
    return ixx, iyy, izz


class CarryEnv(gym.Env):
    """Dual-arm cooperative carrying of a handled tote bag into a target zone."""

    metadata = {
        "render_modes": ["rgb_array"],
        "render_fps": 50,
    }

    def __init__(
        self,
        render_mode: Optional[str] = None,
        model_path: str = MODEL_PATH,
        frame_skip: int = 10,
        max_episode_steps: int = 1000,
        obs_mode: str = "state",
        randomize: bool = True,
        domain_randomization: bool = False,
        render_camera: str = "head_camera",
        extra_render_cameras: Optional[Sequence[str]] = None,
        extra_camera_sizes: Optional[dict[str, tuple[int, int]]] = None,
        render_size: tuple[int, int] = (480, 640),
        progress_scale: float = 15.0,
        success_bonus: float = 20.0,
        action_penalty: float = 1e-3,
        time_penalty: float = 0.0,
        **legacy_kwargs: Any,
    ):
        super().__init__()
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
        self._target_pos = DEFAULT_TARGET_XY.copy()
        self._lifted_with_both_arms = False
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
        start = raw.index("<!-- FOLDING_ENV_FLEXCOMP_START -->")
        end = raw.index("<!-- FOLDING_ENV_FLEXCOMP_END -->") + len(
            "<!-- FOLDING_ENV_FLEXCOMP_END -->"
        )
        raw = raw[:start] + "<!-- CARRY_ENV_OBJECTS -->" + raw[end:]
        return raw

    def _build_xml(self, params: dict[str, Any]) -> str:
        xml = self._base_xml
        hx, hy, hz = [float(v) for v in BAG_HALF_EXTENTS]
        bx, by, bz = [float(v) for v in HANDLE_BAR_HALF_EXTENTS]
        px, py, pz = [float(v) for v in HANDLE_POST_HALF_EXTENTS]
        rz = TABLE_Z + hz
        mass = float(params["mass"])
        ixx, iyy, izz = _bag_inertia(mass)
        fr = params["friction"]

        mat_xml = """<material name="carry_bag_mat" rgba="0.20 0.55 0.85 1" />
    <material name="carry_bag_opening_mat" rgba="0.025 0.025 0.03 1" />
    <material name="carry_bag_handle_mat" rgba="0.85 0.55 0.18 1" />
    <material name="target_bag_mat" rgba="0.55 0.78 0.96 1" />"""
        if "</asset>" not in xml:
            raise RuntimeError("robot.xml template has no </asset> closing tag")
        xml = xml.replace("</asset>", mat_xml + "\n  </asset>", 1)

        # Handle geometry relative to the bag body origin (bag centre).
        # Bar centre z relative = HANDLE_BAR_Z - BAG_REST_Z.
        bar_z_rel = HANDLE_BAR_Z_REL
        post_z_rel = HANDLE_POST_Z_REL
        y_l = HANDLE_Y_OFFSET
        y_r = -HANDLE_Y_OFFSET
        dx = HANDLE_POST_X_OFFSET

        geom_attr = (
            f'contype="1" conaffinity="1" condim="4" priority="1"\n'
            f'            friction="{fr[0]:.4f} {fr[1]:.4f} {fr[2]:.5f}"\n'
            f'            solref="0.001 1" solimp="0.995 0.999 1e-05"'
        )

        bag_xml = f"""    <!-- CARRY_ENV rigid tote bag with left/right side loop handles (holes face +-y) + target outline -->
    <body name="{BAG_BODY_NAME}" pos="{DEFAULT_START_XY[0]:.4f} {DEFAULT_START_XY[1]:.4f} {rz:.4f}">
      <freejoint name="{BAG_JOINT_NAME}" />
      <inertial pos="0 0 0" mass="{mass:.5f}" diaginertia="{ixx:.7f} {iyy:.7f} {izz:.7f}" />
      <geom name="{BAG_GEOM_NAME}" type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}"
            material="carry_bag_mat" {geom_attr} />
      <geom name="{BAG_OPENING_GEOM_NAME}" type="box" pos="0 0 {hz + 0.0015:.5f}"
            size="{hx * 0.82:.5f} {hy * 0.82:.5f} 0.0015"
            material="carry_bag_opening_mat" contype="0" conaffinity="0" group="2" />
      <!-- left side handle loop: bar along x + two posts at x=+-dx framing a hole opening to +y -->
      <geom name="carry_bag_handle_left_bar_geom" type="box" pos="0 {y_l:.5f} {bar_z_rel:.5f}"
            size="{bx:.5f} {by:.5f} {bz:.5f}" material="carry_bag_handle_mat" {geom_attr} />
      <geom name="carry_bag_handle_left_post_a_geom" type="box" pos="{dx:.5f} {y_l:.5f} {post_z_rel:.5f}"
            size="{px:.5f} {py:.5f} {pz:.5f}" material="carry_bag_handle_mat" {geom_attr} />
      <geom name="carry_bag_handle_left_post_b_geom" type="box" pos="{-dx:.5f} {y_l:.5f} {post_z_rel:.5f}"
            size="{px:.5f} {py:.5f} {pz:.5f}" material="carry_bag_handle_mat" {geom_attr} />
      <!-- right side handle loop (hole opens to -y) -->
      <geom name="carry_bag_handle_right_bar_geom" type="box" pos="0 {y_r:.5f} {bar_z_rel:.5f}"
            size="{bx:.5f} {by:.5f} {bz:.5f}" material="carry_bag_handle_mat" {geom_attr} />
      <geom name="carry_bag_handle_right_post_a_geom" type="box" pos="{dx:.5f} {y_r:.5f} {post_z_rel:.5f}"
            size="{px:.5f} {py:.5f} {pz:.5f}" material="carry_bag_handle_mat" {geom_attr} />
      <geom name="carry_bag_handle_right_post_b_geom" type="box" pos="{-dx:.5f} {y_r:.5f} {post_z_rel:.5f}"
            size="{px:.5f} {py:.5f} {pz:.5f}" material="carry_bag_handle_mat" {geom_attr} />
    </body>
"""

        def zone_xml() -> str:
            tx, ty = [float(v) for v in DEFAULT_TARGET_XY]
            SX, SY = ZONE_HALF_X, ZONE_HALF_Y
            W = TARGET_BORDER_WIDTH
            z = TABLE_Z + 0.0008
            hz_marker = 0.0008
            geoms = [
                ("n", (tx, ty + SY - W / 2), (SX, W / 2, hz_marker)),
                ("s", (tx, ty - SY + W / 2), (SX, W / 2, hz_marker)),
                ("e", (tx + SX - W / 2, ty), (W / 2, SY - W, hz_marker)),
                ("w", (tx - SX + W / 2, ty), (W / 2, SY - W, hz_marker)),
            ]
            out = []
            for suffix, pos, size in geoms:
                out.append(
                    f'    <geom name="target_bag_{suffix}" type="box" '
                    f'pos="{pos[0]:.4f} {pos[1]:.4f} {z:.4f}" '
                    f'size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" '
                    f'material="target_bag_mat" contype="0" conaffinity="0" group="2" />'
                )
            return "\n".join(out) + "\n"

        marker = "<!-- CARRY_ENV_OBJECTS -->"
        if marker not in xml:
            raise RuntimeError("carry_env XML marker missing")
        xml = xml.replace(marker, bag_xml + zone_xml(), 1)

        # Vertical raised ready keyframe (right arm 6, camera, grippers,
        # left arm 6, camera, grippers); grippers open, downward orientation.
        qr = CARRY_READY_Q["right"]
        ql = CARRY_READY_Q["left"]
        q_list = list(qr) + [0.8, 0.0, 0.0] + list(ql) + [0.8, 0.0, 0.0]
        q_str = " ".join(f"{float(v):.5f}" for v in q_list)
        carry_key = (
            f'    <key name="{CARRY_READY_KEYFRAME}" qpos="{q_str}" ctrl="{q_str}" />\n'
        )
        if "</keyframe>" not in xml:
            raise RuntimeError("robot.xml template has no </keyframe> closing tag")
        xml = xml.replace("</keyframe>", carry_key + "  </keyframe>", 1)
        return xml

    def _apply_post_randomization(self, model: mujoco.MjModel, params: dict[str, Any]) -> None:
        mat_colors = {
            "carry_bag_mat": params["bag_rgb"],
            "carry_bag_opening_mat": params.get("opening_rgb", [0.025, 0.025, 0.03]),
            "carry_bag_handle_mat": params["handle_rgb"],
            "target_bag_mat": params["target_rgb"],
            "table_top": params["table_rgb"],
            "floor_gray": params["floor_rgb"],
        }
        for mat_name, rgb in mat_colors.items():
            mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_name)
            if mid >= 0:
                model.mat_rgba[mid, :3] = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
                model.mat_rgba[mid, 3] = 1.0

        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        if gid >= 0:
            model.geom_friction[gid] = np.asarray(params["table_friction"], dtype=np.float64)
        for gname in (BAG_GEOM_NAME,) + HANDLE_GEOM_NAMES:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                model.geom_friction[gid] = np.asarray(params["friction"], dtype=np.float64)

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
            bag_hue = float(rng.uniform(0.0, 1.0))
            bag_rgb = _sample_color(rng, bag_hue)
            target_rgb = np.clip(0.55 * bag_rgb + 0.45 * np.array([1.0, 0.98, 0.88]), 0.0, 1.0)
            # Grips/handles are always a visible coloured material (never black,
            # unlike the dark bag interior) and use a hue away from the bag.
            handle_hue = (bag_hue + float(rng.uniform(0.30, 0.70))) % 1.0
            handle_rgb = [float(v) for v in _sample_color(rng, handle_hue)]
            table_g = float(rng.uniform(0.68, 0.84))
            table_rgb = np.array(
                [table_g * rng.uniform(0.95, 1.03), table_g * rng.uniform(0.93, 1.0), table_g * 0.90]
            )
            floor_g = float(rng.uniform(0.24, 0.40))
            floor_rgb = np.array([floor_g, floor_g * 1.02, floor_g * 1.06])
            params = {
                "randomized": True,
                "pattern": "solid",
                "bag_rgb": [float(v) for v in bag_rgb],
                "target_rgb": [float(v) for v in target_rgb],
                "handle_rgb": [float(v) for v in handle_rgb],
                "opening_rgb": [0.025, 0.025, 0.03],
                "mass": float(rng.uniform(0.15, 0.40)),
                "friction": [
                    float(rng.uniform(0.9, 1.6)),
                    float(rng.uniform(0.02, 0.08)),
                    float(rng.uniform(0.002, 0.008)),
                ],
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
                "bag_rgb": [0.20, 0.55, 0.85],
                "target_rgb": [0.55, 0.78, 0.96],
                "handle_rgb": [0.85, 0.55, 0.18],
                "opening_rgb": [0.025, 0.025, 0.03],
                "mass": 0.25,
                "friction": [1.4, 0.05, 0.005],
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

        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, BAG_JOINT_NAME)
        if jid < 0:
            raise ValueError(f"bag joint {BAG_JOINT_NAME!r} not found")
        self._bag_qadr = int(m.jnt_qposadr[jid])
        self._bag_vadr = int(m.jnt_dofadr[jid])
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, BAG_BODY_NAME)
        if bid < 0:
            raise ValueError(f"bag body {BAG_BODY_NAME!r} not found")
        self._bag_body = int(bid)
        self._bag_geoms = {}
        for gname in (BAG_GEOM_NAME,) + HANDLE_GEOM_NAMES:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid < 0:
                raise ValueError(f"bag geom {gname!r} not found")
            self._bag_geoms[gname] = int(gid)

        self._target_gids: dict[str, int] = {}
        for suffix in ("n", "s", "e", "w"):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"target_bag_{suffix}")
            if gid < 0:
                raise ValueError(f"target marker geom target_bag_{suffix} not found")
            self._target_gids[suffix] = int(gid)

        self._ready_key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, CARRY_READY_KEYFRAME)
        if self._ready_key < 0:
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

    def _set_bag_pose(self, xy: np.ndarray, yaw: float) -> None:
        qadr = self._bag_qadr
        self.data.qpos[qadr : qadr + 3] = [
            float(xy[0]),
            float(xy[1]),
            BAG_REST_Z,
        ]
        self.data.qpos[qadr + 3 : qadr + 7] = _yaw_quat_wxyz(yaw)
        vadr = self._bag_vadr
        self.data.qvel[vadr : vadr + 6] = 0.0

    def _update_target_markers(self) -> None:
        m = self.model
        tx, ty = [float(v) for v in self._target_pos]
        SX, SY = ZONE_HALF_X, ZONE_HALF_Y
        W = TARGET_BORDER_WIDTH
        z = TABLE_Z + 0.0008
        specs = {
            "n": (tx, ty + SY - W / 2, z),
            "s": (tx, ty - SY + W / 2, z),
            "e": (tx + SX - W / 2, ty, z),
            "w": (tx - SX + W / 2, ty, z),
        }
        for suffix, pos in specs.items():
            gid = self._target_gids[suffix]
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

    def _get_bag_state(self) -> dict[str, Any]:
        qadr = self._bag_qadr
        vadr = self._bag_vadr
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
            "left_handle": pos
            + R @ np.array([0.0, HANDLE_Y_OFFSET, HANDLE_BAR_Z_REL], dtype=np.float64),
            "right_handle": pos
            + R @ np.array([0.0, -HANDLE_Y_OFFSET, HANDLE_BAR_Z_REL], dtype=np.float64),
        }

    def _bag_metrics(self) -> dict[str, Any]:
        closures, _ = self._get_gripper_state()
        st = self._get_bag_state()
        target = self._target_pos.copy()
        dx = float(st["pos"][0] - target[0])
        dy = float(st["pos"][1] - target[1])
        d_xy = float(math.hypot(dx, dy))
        dz = float(st["pos"][2] - BAG_REST_Z)
        tilt = float(math.acos(float(np.clip(st["R"][2, 2], -1.0, 1.0))))
        yaw = float(math.atan2(st["R"][1, 0], st["R"][0, 0]))
        xy_score = float(math.exp(-0.5 * (d_xy / 0.07) ** 2))
        rest_score = float(math.exp(-0.5 * (dz / 0.035) ** 2))
        upright_score = float(math.exp(-0.5 * (tilt / 0.25) ** 2))
        score = xy_score * (0.70 + 0.20 * rest_score + 0.10 * upright_score)
        vel_n = float(np.linalg.norm(st["vel"]))
        ang_n = float(np.linalg.norm(st["angvel"]))

        both_gripping = bool(
            closures[0] >= LIFT_CLOSURE_MIN and closures[1] >= LIFT_CLOSURE_MIN
        )
        lifted_now = bool(
            dz >= LIFT_MILESTONE_DZ and tilt <= LIFT_TILT_MAX and both_gripping
        )
        if lifted_now:
            self._lifted_with_both_arms = True

        in_zone = bool(
            abs(dx) <= TARGET_X_TOL
            and abs(dy) <= TARGET_Y_TOL
            and abs(dz) <= TARGET_REST_Z_TOL
            and vel_n <= TARGET_VEL_MAX
            and ang_n <= TARGET_ANGVEL_MAX
            and tilt <= TARGET_TILT_MAX
            and abs(yaw) <= TARGET_YAW_MAX
        )
        released = bool(
            closures[0] <= RELEASE_CLOSURE_MAX and closures[1] <= RELEASE_CLOSURE_MAX
        )
        success = bool(in_zone and released and self._lifted_with_both_arms)

        bag_info = {
            "name": "bag",
            "pos": [float(v) for v in st["pos"]],
            "vel": [float(v) for v in st["vel"]],
            "angvel": [float(v) for v in st["angvel"]],
            "target": [float(target[0]), float(target[1]), BAG_REST_Z],
            "distance": d_xy,
            "dx": dx,
            "dy": dy,
            "dz": dz,
            "tilt": tilt,
            "yaw": yaw,
            "in_zone": in_zone,
            "released": released,
            "gripper_closure": [float(closures[0]), float(closures[1])],
            "lifted_with_both_arms": bool(self._lifted_with_both_arms),
            "score": float(score),
        }
        return {
            "pos": st["pos"],
            "vel": st["vel"],
            "angvel": st["angvel"],
            "R": st["R"],
            "left_handle": st["left_handle"],
            "right_handle": st["right_handle"],
            "target": target,
            "dx": dx,
            "dy": dy,
            "d_xy": d_xy,
            "dz": dz,
            "tilt": tilt,
            "yaw": yaw,
            "xy_score": xy_score,
            "rest_score": rest_score,
            "upright_score": upright_score,
            "score": score,
            "in_zone": in_zone,
            "released": released,
            "closures": closures,
            "lifted_with_both_arms": bool(self._lifted_with_both_arms),
            "success": success,
            "progress": score,
            "bag_info": bag_info,
        }

    def _get_task_points(self) -> np.ndarray:
        m = self._bag_metrics()
        pts = np.zeros((8, 3), dtype=np.float64)
        pts[0] = m["pos"]
        pts[1] = m["vel"]
        pts[2] = [m["target"][0], m["target"][1], BAG_REST_Z]
        pts[3] = m["R"][:, 0]
        pts[4] = m["R"][:, 1]
        pts[5] = m["angvel"]
        pts[6] = m["left_handle"]
        pts[7] = m["right_handle"]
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
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if not randomize:
            start = DEFAULT_START_XY.copy()
            target = DEFAULT_TARGET_XY.copy()
            yaw = 0.0
            if "bag_start" in options:
                start = np.asarray(options["bag_start"], dtype=np.float64)[:2]
            if "bag_target" in options:
                target = np.asarray(options["bag_target"], dtype=np.float64)[:2]
            if "bag_yaw" in options:
                yaw = float(options["bag_yaw"])
            return start, target, yaw

        start = np.array(
            [
                float(self.np_random.uniform(0.340, 0.360)),
                float(self.np_random.uniform(-0.012, 0.012)),
            ],
            dtype=np.float64,
        )
        yaw = float(self.np_random.uniform(-0.015, 0.015))
        target = np.array(
            [
                float(self.np_random.uniform(0.410, 0.425)),
                float(self.np_random.uniform(-0.012, 0.012)),
            ],
            dtype=np.float64,
        )
        for _attempt in range(100):
            if np.linalg.norm(target - start) >= 0.060:
                break
            target = np.array(
                [
                    float(self.np_random.uniform(0.410, 0.425)),
                    float(self.np_random.uniform(-0.012, 0.012)),
                ],
                dtype=np.float64,
            )
        return start, target, yaw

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

        start, target, yaw = self._sample_task_layout(
            bool(options.get("randomize", self.randomize)), options
        )
        self._target_pos = target.copy()

        mujoco.mj_resetDataKeyframe(self.model, self.data, max(self._ready_key, 0))
        self._reset_ctrl_to_ready()
        self._set_bag_pose(start, yaw)
        self._update_target_markers()
        mujoco.mj_forward(self.model, self.data)

        for _ in range(25):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self._steps = 0
        self._lifted_with_both_arms = False
        metrics = self._bag_metrics()
        self._prev_progress = metrics["progress"]
        obs = self._get_obs()
        info = self._make_info(metrics)
        info["reset"] = True
        info["bag_pose"] = {"xy": [float(v) for v in start], "yaw": float(yaw)}
        info["targets"] = {"bag": [float(v) for v in target]}
        return obs, info

    def step(self, action: np.ndarray):
        self._apply_action(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._steps += 1

        metrics = self._bag_metrics()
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
        pos = metrics["pos"]
        return {
            "success": metrics["success"],
            # Kept under folding-env key names for existing monitors/recorder.
            "fold_progress": metrics["progress"],
            "progress": metrics["progress"],
            "kp_score": metrics["progress"],
            "flat_score": metrics["rest_score"],
            "upright_score": metrics["upright_score"],
            "group_errors": {
                "bag_dx": metrics["dx"],
                "bag_dy": metrics["dy"],
                "bag_dxy": metrics["d_xy"],
            },
            "cloth_centroid": pos.copy(),
            "cloth_z_min": float(pos[2]),
            "cloth_z_max": float(pos[2]),
            "bag": metrics["bag_info"],
            "env_type": "carry",
            "task": TASK_NAME,
            "garment": None,
            "sim_time": float(self.data.time),
            "ncon": int(self.data.ncon),
            "domain": {
                "randomized": bool(self._domain_params.get("randomized", False)),
                "pattern": self._domain_params.get("pattern"),
                "bag_rgb": self._domain_params.get("bag_rgb"),
                "target_rgb": self._domain_params.get("target_rgb"),
                "handle_rgb": self._domain_params.get("handle_rgb"),
                "opening_rgb": self._domain_params.get("opening_rgb"),
                "mass": self._domain_params.get("mass"),
                "friction": self._domain_params.get("friction"),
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
    print("bag:", info["bag"])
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
