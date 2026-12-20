# 双机械臂叠衣服 MuJoCo 4 环境

## 文件
- `robot.xml`：完整场景（RM65-B-V 双臂 + 桌子 + MuJoCo 4 `flexcomp` 真实布料 T 恤 + 相机 + 关键帧 `home`/`ready`）
- `meshes/`：机器人/躯干 STL 网格 + `tshirt.obj` 布料网格
- `folding_env.py`：Gymnasium 环境 `FoldingEnv`（注册为 `FoldingEnv-v0`）
- `ros2_ws/`：ROS 2（Humble）工作区，`folding_sim` 包提供 `sim_robot_node` 仿真桥
- `.venv-mujoco4/`：Python 3.12 虚拟环境（`mujoco==4.2.0`, `gymnasium==1.4.0`, `numpy`）

## 快速开始
```bash
cd ~/桌面/robot
.venv-mujoco4/bin/python folding_env.py          # 快速自检
.venv-mujoco4/bin/python - <<'EOF'
import gymnasium as gym, folding_env
env = gym.make("FoldingEnv-v0")
obs, info = env.reset(seed=0)
for _ in range(100):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated: break
print(obs.shape, reward, info["fold_progress"], info["success"])
env.close()
EOF
```

## 接口
- **动作** `Box(-1, 1, (14,), float32)`：`[right_arm 6 关节, left_arm 6 关节, right_gripper, left_gripper]`；关节 -1/+1 映射到关节下限/上限（位置目标），夹爪 -1 全开、+1 全闭（ctrl 0 → 0.034）。
- **观测** 默认 `obs_mode="state"`（64 维）：左右臂 12 关节角度 + 12 关节速度 + 2 夹爪开度 + 2 夹爪速度 + 2 TCP 位置(6) + 2 TCP 接近轴(6) + 8 个 T 恤关键点 xyz(24)。`obs_mode="full"` 追加全部 180 个布料顶点 xyz（共 604 维）。
- **控制频率**：`frame_skip=10`，`dt=0.002` → 50 Hz / 步（每步 20 ms 仿真）。
- **重置**：回到 `ready` 关键帧，布料平铺并做小幅随机平移/旋转（`randomize=False` 可关闭）。
- **奖励**：基于折叠进度（8 个关键点到折叠目标位置的贴合度 × 布料贴桌平坦度）的势能变化 × 10，成功 +10，动作惩罚 1e-3；参数可在构造函数调整。
- **成功条件**：领口/下摆/左右袖关键点 xy 误差分别在容差内（4.5/3.5/4/4 cm），且所有布料顶点高度在桌面附近（< 1.09 m）。
- **终止/截断**：成功或数值发散终止；`max_episode_steps=500`（10 s）截断。
- **渲染**：`render_mode="rgb_array"`（默认 `overhead_camera`）或 `"human"`（`scene_camera` 实时窗口）。

> 折叠成功判定与奖励为基线设计，可按训练需求在 `SUCCESS_GROUPS` / 构造参数中修改。

---

## ROS 2 集成（Humble）

ROS 2 Humble 使用系统 Python 3.10，而 MuJoCo 4 需要 Python ≥3.11，因此采用**主从进程架构**：

```
sim_robot_node (Python 3.10, rclpy)  <-- framed JSON + 原始 RGB 管道 -->  sim_worker.py (Python 3.12, .venv-mujoco4, FoldingEnv + MuJoCo 4)
```

### 构建与启动
```bash
source /opt/ros/humble/setup.bash
cd ~/桌面/robot/ros2_ws
colcon build --symlink-install
source install/setup.bash

# 启动仿真桥（默认发布相机 640x480@5Hz）
ros2 launch folding_sim sim.launch.py
# 或关闭相机（约实时 1x，3 秒物理/秒）
ros2 launch folding_sim sim.launch.py publish_camera:=false
# 可用参数：publish_camera、randomize、control_rate（默认 30 Hz）
```
> worker 默认自动寻找 `~/桌面/robot/.venv-mujoco4/bin/python`；若移动目录可设 `FOLDING_HOME` 或节点参数 `worker_python`、`model`。
> 相机渲染默认使用 `MUJOCO_GL=egl`（无显示器也可用），可用环境变量覆盖。

### 话题接口

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 订阅 | `/right_arm/joint_trajectory`、`/left_arm/joint_trajectory` | `trajectory_msgs/JointTrajectory` | 关节轨迹（按 `time_from_start` 插值执行，结束后保持末端） |
| 订阅 | `/right_gripper/command`、`/left_gripper/command` | `std_msgs/Float32` | 夹爪开合：0 = 全闭，1 = 全开 |
| 订阅 | `/sim/reset` | `std_msgs/String` | 重置：空串/`reset`，或 JSON `{"seed":0,"randomize":true}` |
| 发布 | `/joint_states` | `sensor_msgs/JointState` | 18 个机器人关节（不含布料顶点）位置/速度 |
| 发布 | `/camera/color/image_raw` | `sensor_msgs/Image` | 俯视 RGB（`rgb8`，默认 640x480，5 Hz） |
| 发布 | `/sim/cloth_state` | `std_msgs/String` (JSON) | 折叠进度、成功标志、关键点误差、衣物质心/高度、8 关键点、TCP 位姿 |
| 发布 | `/sim/status` | `std_msgs/String` (JSON) | 仿真时间、步数、奖励、终止/截断、rtf、接触数、reset 计数等 |
| 发布 | `/sim/observation` | `std_msgs/Float32MultiArray` | 与 Gym 环境一致的 64 维观测向量 |

### 使用示例
```bash
# 重置（固定种子、关闭随机化）
ros2 topic pub --once /sim/reset std_msgs/msg/String "{data: '{\"seed\": 0, \"randomize\": false}'}"

# 右夹爪全闭 / 全开
ros2 topic pub --once /right_gripper/command std_msgs/msg/Float32 "{data: 0.0}"
ros2 topic pub --once /right_gripper/command std_msgs/msg/Float32 "{data: 1.0}"

# 查看状态与衣物状态
ros2 topic echo --once /sim/status
ros2 topic echo --once /sim/cloth_state
```
关节轨迹示例（Python / `ros2 topic pub`）：
```python
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
msg = JointTrajectory()
msg.joint_names = [f"right_arm_joint_{i}" for i in range(1, 7)]
pt = JointTrajectoryPoint()
pt.positions = [1.6, 1.5, 1.5, 1.6, -1.57, 0.0]
pt.time_from_start = Duration(sec=1, nanosec=0)
msg.points = [pt]
# publish to /right_arm/joint_trajectory
```
节点参数在 `ros2_ws/src/folding_sim/config/folding_sim.yaml`（`control_rate`、`randomize`、`auto_reset`、`max_episode_steps`、`camera_fps`、`image_width/height`、话题名、`worker_python`/`model` 等）。

### 模拟 VR 桥接节点（`folding_teleop/mock_vr_bridge_node`，无 VR 硬件测试用）

模拟 `vr_bridge_node`，按 30 Hz 发布 `/vr/right_controller/pose`、`/vr/left_controller/pose`、`/vr/inputs`、`/vr/status`，用终端键盘控制（必须在交互终端里运行）：

```bash
ros2 run folding_teleop mock_vr_bridge_node
```

| 按键 | 作用 |
|---|---|
| 右手柄：`W`/`S` 前/后(+x/-x)、`A`/`D` 左/右(+y/-y)、`Q`/`E` 上/下(+z/-z) | 移动右手柄（相对当前 clutch 参考） |
| 左手柄：`I`/`K` 前/后、`J`/`L` 左/右、`U`/`O` 上/下 | 移动左手柄 |
| `G` / `H` | 切换右 / 左 clutch（握持键，按下后才能跟随；再按一次松开） |
| `Z` / `X` | 切换右 / 左夹爪（闭 ↔ 开，对应 trigger 1/0） |
| `R` | 发布 `/sim/reset` 重置仿真并松开 clutch |
| `Ctrl+C`（或关闭 stdin） | 退出 |

参数：`publish_rate=30.0`、`move_speed=0.12`（m/s）、`key_hold_time=0.10`（s）、`vr_to_robot_matrix`（与 `vr_retarget_node` 保持一致）。

### 机械臂执行节点（`folding_control/arm_controller_node`）

每条臂一个实例（参数 `arm: left|right`，可用 launch 同时启动左右两个）：

```bash
ros2 launch folding_control arm_controllers.launch.py
# 或单独启动：
ros2 run folding_control arm_controller_node --ros-args --params-file \
  install/folding_control/share/folding_control/config/arm_controller.yaml \
  -p arm:=right
```

- **订阅**：`/<arm>_arm/target_pose`（`PoseStamped`，world 系 TCP 目标）、`/joint_states`（当前关节角）
- **发布**：
  - `/<arm>_arm/joint_trajectory`（`JointTrajectory`，6 关节位置目标，30 Hz 发给 `sim_robot_node`）
  - `/<arm>_arm/status`（`String` JSON：`status` = `idle|moving|reached|error`、`pos_error`、`rot_error`、`ik_converged`、`joints`、`target_pos`、`target_quat`）
- **算法**：内置与 `robot.xml` 一致的双臂正运动学与解析雅可比 + 阻尼最小二乘 IK（默认 20 次迭代、damping 0.05、姿态权重 0.8）；关节限位、单步限幅、`max_joint_velocity=1.5 rad/s` 速度限制；
  - IK 求解内部收敛阈值 `ik_pos_tolerance=0.0001` m、`ik_rot_tolerance=0.0001` rad（与状态判定容差分开），目标不变且已精确收敛时复用上次命令（消除指令-实测反馈抖动与亚厘米死区）；
  - 位置/姿态误差分别 <1 cm / 0.05 rad 判为 `reached`，偏差过大（>15 cm / 0.6 rad）标 `error`（仍输出限幅后的最优解）；
  - 订阅 `/sim/reset`，收到后清除缓存并等待 0.2 s 让新的 `/joint_states` 到达，再基于 ready 分支求解。
- **参数**：`ros2_ws/src/folding_control/config/arm_controller.yaml`（`control_rate`、`damping`、`orientation_weight`、`ik_iterations`、`ik_pos/rot_tolerance`、`joint_lower/upper_limits`、`max_joint_velocity`、状态容差、`sim_reset_topic`、话题名）。

完整 VR 遥操作链路：
```
/vr/*_controller/pose + /vr/inputs
  -> vr_retarget_node -> /<arm>_arm/target_pose + /<arm>_gripper/command
  -> arm_controller_node (IK) -> /<arm>_arm/joint_trajectory
  -> sim_robot_node (MuJoCo 4) -> /joint_states, /sim/cloth_state, /sim/status, /sim/observation, /camera/...
```

### VR 重定向节点（`folding_teleop/vr_retarget_node`）

`vr_bridge_node`（负责采集 VR 硬件输入）由另一人实现；本节点只订阅其标准话题并输出机器人目标：

**订阅**
- `/vr/right_controller/pose`、`/vr/left_controller/pose`：`geometry_msgs/PoseStamped`（VR 跟踪坐标系，默认 OpenXR：x 右、y 上、-z 前）
- `/vr/inputs`：`std_msgs/String` JSON，规范字段：
  `{"trigger_left": 0..1, "trigger_right": 0..1, "grip_left": true/false, "grip_right": true/false}`
  （也兼容 `trigger_l/r`、`clutch_*`、嵌套 `{"left": {"grip":..., "trigger":...}}` 等别名；可选 `"tracking": true/false`）
- `/vr/status`：`std_msgs/String` JSON（可选，`{"tracking": true}` 追踪丢失时暂停跟随）
- `/joint_states`：用于正运动学计算当前 TCP 位姿
- `/sim/reset`（可选）：仿真重置时自动松开 clutch

**发布**
- `/right_arm/target_pose`、`/left_arm/target_pose`：`geometry_msgs/PoseStamped`（机器人 world 系 TCP 目标位姿，30 Hz）
- `/right_gripper/command`、`/left_gripper/command`：`std_msgs/Float32`（1 开 0 闭；映射 `open = 1 - trigger`）
- `/teleop/state`：`std_msgs/String` JSON（每臂 engaged/grip/trigger/target_pos/target_quat/tracking 状态）

**行为**
- 握持键（grip/clutch）按下时记录手柄位姿及当前机器人 TCP 位姿作为参考；按住移动时：
  - 位置：`p_target = p_ref + scale * R_map @ (p_ctrl - p_ctrl0)`（默认缩放 1.0，限幅在工作空间盒内）
  - 姿态：`R_target = R_map @ (R_ctrl R_ctrl0ᵀ) @ R_mapᵀ @ R_ref`（`orientation_mode="clutch_ref"` 时锁定按下时姿态）
  - 默认轴映射 `vr_to_robot_matrix` 把 VR 前/上/右映射到机器人 +x/+z/-y
- 松开握持键后保持最后的 TCP 目标不变（机器人停住，不追实测位姿，避免伺服重力下垂造成漂移）；收到 `/sim/reset` 时目标回到 ready 姿态并松开 clutch；追踪丢失时保持目标并在恢复后重新锚定。
- 参数在 `ros2_ws/src/folding_teleop/config/vr_retarget.yaml`（`publish_rate`、`workspace_scale`、`orientation_mode`、`workspace_min/max`、`tracking_timeout`、各类话题名）。

```bash
source /opt/ros/humble/setup.bash
cd ~/桌面/robot/ros2_ws && source install/setup.bash
ros2 run folding_teleop vr_retarget_node --ros-args \
  --params-file install/folding_teleop/share/folding_teleop/config/vr_retarget.yaml
```

