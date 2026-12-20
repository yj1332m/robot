"""Gymnasium environment for the dual-arm cloth-folding MuJoCo 4 scene.

Scene: robot.xml (RealMan RM65-B-V dual arm + table + deformable T-shirt flexcomp).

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
        cloth_keypoints     24  (8 T-shirt keypoints xyz, world frame)
    obs_mode="full" appends all 180 cloth vertex world positions (540 dims -> 604 total).

Task / reward:
    Fold the T-shirt: both sleeves inward onto the body and the hem up over the body
    (about the garment mid-line).  Rewards are potential-based on the folding progress
    (keypoint alignment to folded targets * flatness), plus a success bonus.
    Episode terminates on success or numerical instability, truncates at max_episode_steps.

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

import os
from typing import Any, Optional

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
GARMENT_Z = 1.022

# 8 keypoints in garment-local (u, v) coordinates.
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

# Folded targets in garment-local coordinates:
#   sleeves folded inward about v = +-0.11  -> |v| = 0.03
#   hem folded up about u = 0 (mid-body)    -> u = -0.10 (lands on collar line)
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

# Groups used by the success test: keypoint indices and tolerances (metres, xy).
SUCCESS_GROUPS = {
    "collar": ([0, 1], 0.045),
    "hem": ([2, 3], 0.035),
    "sleeve_left": ([4, 5], 0.040),
    "sleeve_right": ([6, 7], 0.040),
}
FLAT_Z_MAX = TABLE_Z + 0.07
FLAT_Z_MIN = TABLE_Z - 0.01


def _rot2(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


class FoldingEnv(gym.Env):
    """Dual-arm T-shirt folding environment backed by MuJoCo 4 flex cloth."""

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
        render_camera: str = "overhead_camera",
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

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.obs_mode = obs_mode
        self.randomize = bool(randomize)
        self.render_camera = render_camera
        self.render_size = tuple(render_size)
        self.progress_scale = float(progress_scale)
        self.success_bonus = float(success_bonus)
        self.action_penalty = float(action_penalty)
        self.time_penalty = float(time_penalty)
        self._dt = self.model.opt.timestep * self.frame_skip
        self.metadata = dict(self.metadata)
        self.metadata["render_fps"] = int(round(1.0 / self._dt))

        self._setup_indices()
        self._setup_spaces()

        self._renderer = None
        self._viewer = None
        self._steps = 0
        self._garment_R = np.eye(2)
        self._garment_t = GARMENT_CENTER_XY.copy()
        self._prev_progress = 0.0
        self._viewer_keyframe = None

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
        flex_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "tshirt")
        if flex_id < 0 or m.nflex != 1:
            raise ValueError("expected a single flex named 'tshirt' in model")
        self._n_cloth_vert = int(m.nflexvert)
        self._vert_body = np.array(m.flex_vertbodyid[: self._n_cloth_vert], dtype=int)
        self._vert_qadr = np.zeros((self._n_cloth_vert, 3), dtype=int)
        self._vert_rest = np.array(m.body_pos[self._vert_body], dtype=np.float64)
        for v, bid in enumerate(self._vert_body):
            j0 = int(m.body_jntadr[bid])
            for k in range(3):
                self._vert_qadr[v, k] = int(m.jnt_qposadr[j0 + k])
        self._vert_rest_local = self._vert_rest[:, :2] - GARMENT_CENTER_XY[None, :]

        # Map the 8 keypoints to the nearest mesh vertices.
        self._keypoint_vert = np.zeros(len(KEYPOINTS_LOCAL), dtype=int)
        for i, uv in enumerate(KEYPOINTS_LOCAL):
            d2 = np.sum((self._vert_rest_local - uv[None, :]) ** 2, axis=1)
            self._keypoint_vert[i] = int(np.argmin(d2))
            if d2[self._keypoint_vert[i]] > 1e-8:
                raise ValueError("could not map garment keypoint to a mesh vertex")

        # Keyframe index for reset.
        self._ready_key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, READY_KEYFRAME)
        if self._ready_key < 0:
            self._ready_key = -1

        self._cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, self.render_camera)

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
            [world_xy, np.full(self._n_cloth_vert, GARMENT_Z, dtype=np.float64)]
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
        return FOLDED_TARGETS_LOCAL @ self._garment_R.T + self._garment_t[None, :]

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
        for gname, (idx, tol) in SUCCESS_GROUPS.items():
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

        mujoco.mj_resetDataKeyframe(self.model, self.data, max(self._ready_key, 0))
        self._reset_ctrl_to_ready()

        randomize = bool(options.get("randomize", self.randomize))
        if randomize:
            # Small ranges: the table front edge is at x=0.17 (cloth must stay on the table)
            # and the hem at x ~ 0.38 is close to the arms' top-down reach limit.
            dx = float(self.np_random.uniform(-0.0035, 0.0015))
            dy = float(self.np_random.uniform(-0.015, 0.015))
            yaw = float(self.np_random.uniform(-0.015, 0.015))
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
        }

    # --------------------------------------------------------------- rendering
    def _sync_viewer(self) -> None:
        if self._viewer is None:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "scene_camera")
            if cid >= 0:
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                self._viewer.cam.fixedcamid = cid
        if self._viewer.is_running():
            self._viewer.sync()

    def render(self):
        if self.render_mode is None:
            return None
        if self.render_mode == "human":
            self._sync_viewer()
            return None
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(
                    self.model, height=self.render_size[0], width=self.render_size[1]
                )
            self._renderer.update_scene(self.data, camera=self._cam_id)
            return self._renderer.render()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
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
