# 双机械臂叠衣服 MuJoCo 4 环境

## 文件
- `robot.xml`：完整场景（RM65-B-V 双臂 + 桌子 + MuJoCo 4 `flexcomp` 真实布料 T 恤 + 相机：默认躯干上方加高支架上的仿真头部相机 `head_camera`（世界高度约 1.92 m、向下俯视约 72°），以及挂在模型原有左右腕部相机连杆上的 `left_wrist_camera` / `right_wrist_camera`（场景使用浅色天空盒背景，黑色夹爪/手指在腕部画面中对比清晰），另保留 `overhead_camera` 俯视相机 + 关键帧 `home`/`ready`）
- `meshes/`：机器人/躯干 STL 网格 + 6 套平铺 2D 布料衣服网格（`tshirt.obj`、`long_sleeve.obj`、`sweatshirt.obj`、`towel.obj`、`pants.obj`、`small_tshirt.obj`，含 UV；由 `tools/generate_garments.py` 生成）
- `folding_env.py`：Gymnasium 环境 `FoldingEnv`（注册为 `FoldingEnv-v0`；支持多款衣服、域随机化）
- `carry_env.py`：更简单的双臂协同搬运环境 `CarryEnv`（注册为 `CarryEnv-v0`；一只带左右环形提手（有洞）的刚性手提袋，机械臂把夹爪横过来从提手洞里伸进去夹住提手横杆，双臂一起抬起搬到目标框放下，和 FoldingEnv 共用同一套 14 维动作 / 64 维观测 / 相机 / ROS 录制与策略链路）
- `tools/generate_garments.py`：生成衣服 2D 网格（OBJ+UV）的脚本
- `ros2_ws/`：ROS 2（Humble）工作区，`folding_sim` 包提供 `sim_robot_node` 仿真桥
- `.venv-mujoco4/`：Python 3.12 虚拟环境（`mujoco==4.2.0`, `gymnasium==1.4.0`, `numpy`）
- `.venv-lerobot/`：Python 3.12 虚拟环境（`lerobot[dataset,training]`，录制/训练/推理都用它；已加入 `.gitignore`）
- `datasets/`：录制出的 LeRobot 数据集默认目录（已加入 `.gitignore`）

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
- **观测** 默认 `obs_mode="state"`（64 维）：左右臂 12 关节角度 + 12 关节速度 + 2 夹爪开度 + 2 夹爪速度 + 2 TCP 位置(6) + 2 TCP 接近轴(6) + 8 个当前衣服关键点 xyz(24)。`obs_mode="full"` 追加全部布料顶点 xyz（顶点数随衣服不同，只支持固定 `garment`；`tshirt` 为 180 顶点/604 维）。
- **控制频率**：`frame_skip=10`，`dt=0.002` → 50 Hz / 步（每步 20 ms 仿真）。
- **重置**：回到 `ready` 关键帧，布料平铺并做小幅随机平移/旋转（`randomize=False` 可关闭）。
- **多款衣服**：`garment` 可选 `tshirt` / `long_sleeve` / `sweatshirt` / `towel` / `pants` / `small_tshirt` 或 `random`（每次 reset 从 `garment_pool` 随机选）；每款有自己的 8 个关键点、折叠目标和成功判定组。
- **域随机化**：`domain_randomization=True` 时每次 reset 随机化衣服颜色和程序化纹理（纯色/条纹/格子/棋盘/圆点/斑点）、光照强度与方向、头部相机轻微抖动、布料刚度/泊松比/厚度/阻尼/半径/质量、布料与桌面摩擦系数、桌面/地面颜色；`reset(options={"garment": ..., "domain_randomization": ...})` 可按 episode 覆盖。
- **奖励**：基于折叠进度（8 个关键点到折叠目标位置的贴合度 × 布料贴桌平坦度）的势能变化 × 10，成功 +10，动作惩罚 1e-3；参数可在构造函数调整。
- **成功条件**：领口/下摆/左右袖关键点 xy 误差分别在容差内（4.5/3.5/4/4 cm），且所有布料顶点高度在桌面附近（< 1.09 m）。
- **终止/截断**：成功或数值发散终止；`max_episode_steps=500`（10 s）截断。
- **渲染**：`render_mode="rgb_array"`（默认 `head_camera` 仿真头部相机，可传 `render_camera="overhead_camera"` 用俯视相机；`extra_render_cameras=["left_wrist_camera", "right_wrist_camera"]` 可一次渲染多路，用 `env.render_all()` 返回 `{cam_name: image}`）或 `"human"`（`scene_camera` 实时窗口）。

> 折叠成功判定与奖励为基线设计，可按训练需求在 `SUCCESS_GROUPS` / 构造参数中修改。


## 双臂搬东西环境（`CarryEnv`，双臂协同搬手提袋）

叠衣服布料自由度太高、操作难度大；`CarryEnv` 是同一台 RM65 双臂机器人上的更简单任务，并且真正需要**双臂协同**：桌上有一只刚性手提袋（约 9×34×12 cm，`carry_bag`），袋子**左右两侧**各有一个竖直环形提手（`carry_bag_handle_left/right_*_geom`），提手环在 x-z 平面内、**洞朝左右外侧**（左提手洞朝 +y，右提手洞朝 -y；袋口内部为深黑色 `carry_bag_opening_mat`，提手/横杆用独立彩色材质 `carry_bag_handle_mat`，默认橙色，域随机化时随机与袋体色相错开的非黑彩色）：提手顶部是沿 x 方向的 9×2×2.5 cm 横杆（中心在袋子外侧 y=±0.18 m、z=1.20 m），两根立柱沿 x 方向相距 6.6 cm（厚 1.2 cm），形成宽 6.6 cm、高 4.75 cm 的洞。两只夹爪从**左右两边往里**（左臂夹爪指向 -y，右臂夹爪指向 +y，两指上下张开）水平伸进提手洞：下指从横杆下方穿过洞、上指在横杆上方，然后竖直闭合夹住横杆；下指直接托住袋子重量，双臂一起把袋子抬离桌面，搬到目标框内放下、张开双爪并退开。

- **模型/重置**：复用 `robot.xml` 的双臂、桌子、三路相机；CarryEnv 复用移除布料 `flexcomp`，注入袋体（`carry_bag`，带 `freejoint`，默认质量 0.25 kg）+ 左右侧提手环（各 1 根横杆 + 2 根立柱）+ 袋口深色开口视觉 geom + 目标框边框 `target_bag_*`（纯视觉无碰撞），并注入 **`carry_ready`** 关键帧作为重置姿态：仍是竖直朝下的 ready 姿态（两夹爪张开在袋子上方），但整体抬高约 10 cm（TCP z≈1.25，指底 z≈1.245），因为 12 cm 高的手提袋顶面在 z=1.14，原 ready 高度（TCP z≈1.15）几乎贴着袋顶、看起来像穿模；抬高后与袋子间隙约 10 cm。提手中心在袋子外侧 y=±0.18 m，与夹爪（y=±0.14）互不接触。`vr_retarget_node` 和 `arm_controller_node` 在启动及 `/sim/reset` 后把目标位姿同步到实测机器人位姿（`arm_controller_node` 等到收到真实 `/joint_states` 后才做 IK），因此重置稳定。
- **夹爪/提手配合**：需要先用 VR 手柄把两只夹爪转到**水平朝内**（左臂本地 z→-y、右臂本地 z→+y，本地 y→+z），两指沿 z 上下张开约 6.9 cm，指垫宽 3.2 cm（沿 x）、长 8.4 cm（沿 y）；可穿过提手洞（x 宽 6.6 cm、z 高 4.75 cm）；夹住 2.5 cm 高的横杆时闭合度约 0.65。提手/袋体 contact 用 `solref="0.001 1"`，下指从下方支撑，搬起和移动时夹持很稳。
- **动作**：与 `FoldingEnv` 完全一致：`Box(-1, 1, (14,))` = 右臂 6 关节 + 左臂 6 关节（按限位归一化位置目标）+ 右/左夹爪（-1 全开、+1 全闭）。
- **观测**：与 `FoldingEnv` 同为 64 维（前 40 维一致）；后 24 维（8×3）为任务点：
  - 0 袋子中心位置 xyz
  - 1 袋子线速度 xyz
  - 2 目标框中心 xyz
  - 3 袋子本地 x 轴（世界系）
  - 4 袋子本地 y 轴（世界系）
  - 5 袋子角速度 xyz
  - 6 左提手横杆中心 xyz
  - 7 右提手横杆中心 xyz
- **默认布局**：袋子中心 (0.35, 0)，目标框中心 (0.42, 0)；抓取时 TCP 在横杆中心外侧沿夹爪轴线内缩 0.026 m（左 y≈+0.154、右 y≈-0.154，z=1.20，x=袋子 x），让指垫完全包住横杆；已用脚本化 IK/仿真验证完整路径：侧向预备位置 (0.35, ±0.24, 1.20) 沿 y 向内滑入提手洞（袋子不被碰动）→ 夹紧 → 抬高 6 cm → 前移到 x≈0.405 → 下降放桌 → 张开双爪 → 后退，全部成功（`success=True`）。目标 x=0.42 是因为侧向抓取时臂展在桌面高度的最远可达 x≈0.41，放下后袋子中心 x≈0.405 在目标容差 (±0.025) 内。
- **成功条件**：袋子中心 `|dx|≤0.025, |dy|≤0.030`、高度在静止高度 ±0.015 m、线速度≤0.08 m/s、角速度≤0.8 rad/s、倾角≤0.20 rad、yaw≤0.25 rad、双夹爪松开（闭合度≤0.25），**且此前必须触发“双爪闭合且袋子被抬离桌面 ≥4.5 cm、倾角≤0.30 rad”的里程碑**（防止单臂拖拽）时 `success=True`。
- **奖励**：势能塑形。`xy_score = exp(-0.5*(dxy/0.07)^2)`；`progress = xy_score*(0.70 + 0.20*rest_score + 0.10*upright_score)`；成功额外 `success_bonus=20`；默认 `max_episode_steps=1000`。
- **随机化**：
  - `randomize=True`：袋子起点 x∈[0.340,0.360]、y∈[-0.012,0.012]、yaw∈[-0.015,0.015]；目标框 x∈[0.410,0.425]、y∈[-0.012,0.012]（起终点距离 ≥6 cm）。
  - `domain_randomization=True`：随机袋子/目标框/提手/桌面/地面颜色、灯光方向与强度、头部相机轻微抖动、袋子质量（0.15–0.40 kg）与摩擦、桌面摩擦；每次 reset 重建模型（约 50–100 ms）。
- **重置选项**：`env.reset(options={"randomize": bool, "domain_randomization": bool, "bag_start": [x, y], "bag_target": [x, y], "bag_yaw": float})`（显式位置只在 `randomize=False` 时生效）。

自检：
```bash
.venv-mujoco4/bin/python carry_env.py
```

### 在 ROS 仿真/遥操作/录制中运行搬手提袋环境
```bash
# 仿真桥使用手提袋环境（env_type=carry、max_episode_steps=1000）
ros2 launch folding_sim carry_sim.launch.py publish_camera:=true show_viewer:=true
# 或 ros2 launch folding_sim sim.launch.py env_type:=carry max_episode_steps:=1000
```
重置后两臂是竖直朝下的 `carry_ready` 姿态（夹爪张开悬在袋子上方，整体比标准 `ready` 抬高约 10 cm 避免碰到袋顶），所以先用 VR 手柄转向再抓取：
1. 终端 4 用 `backend:=openvr`（或其它 VR 手柄后端）启动；双手握持手柄（clutch 握持）后，把手柄转到**夹爪水平朝内**（左臂指向 -y、右臂指向 +y，两指上下张开），并移动到提手外侧的侧向预备位置：左右 TCP 约 (0.35, ±0.24, 1.20)；
2. 按住 clutch 向中间平移约 8.6 cm 到 TCP (0.35, ±0.154, 1.20)：下指穿进侧面提手洞、横杆位于上下两指之间，袋子不会被碰动；
3. 按扳机（trigger）闭合双爪夹紧横杆（闭合度约 0.64–0.65）；
4. 两手一起抬起约 6 cm、向前约 5.5 cm 到目标框上方，再下降约 6 cm 放回桌面；
5. 松开扳机张开双爪，后退离开；`/sim/status` 的 `success` 变 true（`/sim/cloth_state` 的 `bag` 字段显示位置/目标偏差/倾角/是否在框内/是否松开/`lifted_with_both_arms`）。`R` 重置（松开 clutch、回到竖直 `carry_ready` 姿态）。
键盘 mock（左手 `WASD/QE` 左臂、右手 `IJKL/UO` 右臂；`G`/`H` 左/右 clutch；`Z`/`X` 左/右夹爪；`T/V` 左腕俯仰、`Y/N` 右腕俯仰）目前只有俯仰键能绕世界 y 轴把夹爪前后倾斜，不能直接转向左右两侧；侧向抓取请用 VR 转向（后续也可扩展 mock 的左右偏航键）。

录制搬运数据请用独立数据集目录（不要与叠衣服混用）：
```bash
ros2 launch folding_teleop data_recorder.launch.py \
  dataset_root:=datasets/dual_arm_carry repo_id:=local/dual_arm_carry
# 任务字符串自动从 /sim/cloth_state 的 task 字段读取：
# "carry the tote bag to the target zone"
```
数据集 `observation.state` 的后 24 维名字会按 `state_layout=carry` 记录为 `bag_pos_*`、`bag_vel_*`、`bag_target_*`、`bag_axis_x_*`、`bag_axis_y_*`、`bag_angvel_*`、`left_handle_pos_*`、`right_handle_pos_*`；录制 worker 会自动校验不同任务布局不能 resume 到同一数据集目录。训练时把 `--dataset.root` 换成 `datasets/dual_arm_carry`、`--dataset.repo_id=local/dual_arm_carry` 即可（其余命令同下方训练一节）；策略推理同样直接 `policy.launch.py checkpoint:=...` 即可。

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

# 启动仿真桥（默认发布头部 640x480 + 左右腕部 320x240 三路相机@10Hz；show_viewer:=true 时窗口默认显示头部相机视角，viewer_camera:=free 为自由相机）
ros2 launch folding_sim sim.launch.py
# 或关闭相机（约实时 1x，3 秒物理/秒）
ros2 launch folding_sim sim.launch.py publish_camera:=false
# 可用参数：publish_camera、randomize、garment、domain_randomization、env_type（folding|carry）、control_rate（默认 30 Hz）
# 搬运任务：ros2 launch folding_sim carry_sim.launch.py show_viewer:=true publish_camera:=true
```
> worker 默认自动寻找 `~/桌面/robot/.venv-mujoco4/bin/python`；若移动目录可设 `FOLDING_HOME` 或节点参数 `worker_python`、`model`。
> 相机渲染默认使用 `MUJOCO_GL=egl`（无显示器也可用），可用环境变量覆盖。

### 话题接口

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 订阅 | `/right_arm/joint_trajectory`、`/left_arm/joint_trajectory` | `trajectory_msgs/JointTrajectory` | 关节轨迹（按 `time_from_start` 插值执行，结束后保持末端） |
| 订阅 | `/right_gripper/command`、`/left_gripper/command` | `std_msgs/Float32` | 夹爪开合：0 = 全闭，1 = 全开 |
| 订阅 | `/sim/reset` | `std_msgs/String` | 重置：空串/`reset`，或 JSON `{"seed":0,"randomize":true,"garment":"random","domain_randomization":true}` |
| 发布 | `/joint_states` | `sensor_msgs/JointState` | 18 个机器人关节（不含布料顶点）位置/速度 |
| 发布 | `/camera/color/image_raw` | `sensor_msgs/Image` | 头部仿真相机 `head_camera` RGB（`rgb8`，默认 640x480@10Hz；相机在躯干加高支架上、俯视约 72°，画面覆盖整个抓取/放置区域；可用 `camera_name:=overhead_camera` 切回俯视相机） |
| 发布 | `/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw` | `sensor_msgs/Image` | 左右腕部相机（模型原有 `left_camera_link`/`right_camera_link`，关节 `*_camera_joint` 在 ready 关键帧设为 0.8；`wrist_cameras:=false` 可关闭）RGB `rgb8`，默认 320x240@10Hz（`wrist_image_width/height` 可配，降低带宽和 rqt 延迟） |
| 发布 | `/sim/cloth_state` | `std_msgs/String` (JSON) | 折叠进度、成功标志、关键点误差、衣物质心/高度、8 关键点、TCP 位姿、当前 `garment` 及 `domain` 随机化参数 |
| 发布 | `/sim/status` | `std_msgs/String` (JSON) | 仿真时间、步数、奖励、终止/截断、rtf、接触数、reset 计数等 |
| 发布 | `/sim/observation` | `std_msgs/Float32MultiArray` | 与 Gym 环境一致的 64 维观测向量 |

### 使用示例
```bash
# 重置（固定种子、关闭随机化；可加 "garment":"tshirt", "domain_randomization":false）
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
节点参数在 `ros2_ws/src/folding_sim/config/folding_sim.yaml`（`control_rate`、`randomize`、`garment`（默认 `random`）、`domain_randomization`（默认 `true`）、`auto_reset`、`max_episode_steps`、`camera_fps`、`image_width/height`、`wrist_image_width/height`、`wrist_cameras`、`left/right_wrist_camera_topic`、话题名、`worker_python`/`model` 等）。相机按控制步数固定节拍渲染（例如 30 Hz 控制 / 3 = 10 Hz），帧间隔均匀；帧通过 `array.array('B')` 直接赋值发布，避免 rclpy 逐字节转换拖慢仿真。

### VR 桥接节点（`folding_teleop/vr_bridge_node`，多后端可插拔）

负责从 VR 头显/手柄或游戏手柄采集数据，按 30 Hz 发布 `/vr/right_controller/pose`、`/vr/left_controller/pose`、`/vr/inputs`、`/vr/status`。不同品牌设备获取数据的方式不同，节点用 `backend` 参数选择后端（实现位于 `folding_teleop/backends/`，均继承 `VrBackend` 接口，便于继续扩展新设备）：

| `backend` | 适用设备 | 说明 |
|---|---|---|
| `mock` | 无硬件测试 | 默认后端，终端键盘控制（见下表） |
| `openvr` | HTC Vive、Valve Index 等 SteamVR 手柄；Quest/Pico 经 SteamVR 串流 | 需要 `pip install openvr` 和运行中的 SteamVR；读取 standing universe 位姿、扳机、握持键 |
| `gamepad` | Xbox / PlayStation / Switch Pro 等 Linux 手柄 | 读取 `/dev/input/js*`（无常驻 Python 依赖）；左右摇杆移左右臂、十字键上下移 z、LT/RT 夹爪、LB/RB 作为 clutch（轴号/按键号可在 yaml 中改） |
| `udp` | 自研 App / WebXR / 手机 / 其他数据源 | 监听 UDP 端口（默认 8765），接收 JSON 数据报（格式见 `NODE.md` 第 2 节） |

```bash
ros2 launch folding_teleop vr_bridge.launch.py backend:=mock     # 或 openvr / gamepad / udp
# 等价于：
ros2 run folding_teleop vr_bridge_node --ros-args \
  --params-file install/folding_teleop/share/folding_teleop/config/vr_bridge.yaml \
  -p backend:=openvr
```

参数文件：`ros2_ws/src/folding_teleop/config/vr_bridge.yaml`（包含所有后端参数；`backend` 切换后端，`publish_rate`/`frame_id`/话题名，以及各后端专用 `move_speed`、`openvr_app_type`、`gamepad_*`、`udp_*`）。

`mock` 后端按键（旧的 `ros2 run folding_teleop mock_vr_bridge_node` 仍可用，等价于 `backend:=mock`）。在带 DISPLAY 的交互终端里默认通过 X11 读取物理按键状态（可同时按住多个键、松手即停、无键盘连发延迟；`keyboard_source:=stdin` 可强制回退到终端字符输入）：

| 按键 | 作用 |
|---|---|
| 左手柄：`W`/`S` 前/后(+x/-x)、`A`/`D` 左/右(+y/-y)、`Q`/`E` 上/下(+z/-z) | 移动左手柄（相对当前 clutch 参考） |
| 右手柄：`I`/`K` 前/后、`J`/`L` 左/右、`U`/`O` 上/下 | 移动右手柄 |
| `G` / `H` | 切换左 / 右 clutch（握持键，按下后才能跟随；再按一次松开） |
| `Z` / `X` | 切换左 / 右夹爪（闭 ↔ 开，对应 trigger 1/0） |
| `T` / `V` | 左腕俯仰：`T` 前倾（从朝下转为水平朝前），`V` 后仰回正（1.5 rad/s，按住生效） |
| `Y` / `N` | 右腕俯仰：`Y` 前倾，`N` 后仰回正 |
| `R` | 发布 `/sim/reset` 重置仿真、松开 clutch 并把手腕俯仰归零 |
| `Ctrl+C`（或关闭 stdin） | 退出 |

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
VR 手柄/头显或游戏手柄 -> vr_bridge_node（backend=mock|openvr|gamepad|udp）
  -> /vr/*_controller/pose + /vr/inputs
  -> vr_retarget_node -> /<arm>_arm/target_pose + /<arm>_gripper/command
  -> arm_controller_node (IK) -> /<arm>_arm/joint_trajectory
  -> sim_robot_node (MuJoCo 4) -> /joint_states, /sim/cloth_state, /sim/status, /sim/observation, /camera/...
```

### VR 重定向节点（`folding_teleop/vr_retarget_node`）

本节点订阅 `vr_bridge_node` 发布的标准话题并输出机器人目标：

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

### 数据录制节点（`folding_teleop/data_recorder_node`，LeRobot 数据集格式）

录制遥操作示教 episode 并写成 **LeRobot 数据集**（lerobot 0.7.x / codebase v3.x：`meta/info.json`、`meta/episodes/*.parquet`、`meta/tasks.parquet`、`data/*.parquet`、`videos/*.mp4`，可直接用 `LeRobotDataset(repo_id, root=...)` 读取/训练）。实际写盘由 `lerobot_worker.py` 子进程用官方 `lerobot` 库的 `LeRobotDataset` 完成（LeRobot 需要 Python ≥ 3.12 / numpy 2，而 ROS Humble 的 rclpy 是 Python 3.10，因此和 `sim_robot_node` 一样采用主从进程架构）。

**安装 lerobot（已完成；重建环境时执行）**
```bash
cd ~/桌面/robot
uv venv --python 3.12 .venv-lerobot
uv pip install --python .venv-lerobot/bin/python "lerobot[dataset,training]"
```
> 节点默认自动寻找 `~/桌面/robot/.venv-lerobot/bin/python`；换路径可设环境变量 `FOLDING_LEROBOT_PYTHON` 或参数 `worker_python`。

**启动**
```bash
ros2 launch folding_teleop data_recorder.launch.py
# 指定数据集目录 / 任务描述：
ros2 launch folding_teleop data_recorder.launch.py \
  dataset_root:=/home/user/data/folding task:="fold the t-shirt"
# 或 ros2 run：
ros2 run folding_teleop data_recorder_node --ros-args \
  --params-file install/folding_teleop/share/folding_teleop/config/data_recorder.yaml
```
> 录制需要仿真发布相机：启动 `sim_robot_node` 时 `publish_camera:=true`（默认），并建议把 `camera_fps` 设为不小于 `record_rate`（默认 10 Hz），例如 `-p camera_fps:=10.0`。

**数据集每帧特征（与 `FoldingEnv` 对齐）**
| 特征 | 类型/形状 | 来源 |
|---|---|---|
| `observation.state` | `float32[64]` | `/sim/observation`（与 `FoldingEnv` 64 维观测一致） |
| `observation.images.head`（由 `image_key` 参数决定，默认 `head`） | video `(480, 640, 3)` | `/camera/color/image_raw`（默认 `head_camera` 仿真头部相机） |
| `observation.images.left_wrist` / `observation.images.right_wrist`（`wrist_cameras=true` 时默认录制） | video `(240, 320, 3)`（默认；`wrist_image_width/height` 可配） | `/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`（左右腕部相机） |
| `action` | `float32[14]` | 12 臂关节目标（按关节限位归一化到 [-1,1]）+ 2 夹爪（`1 - 2*open`），与 `FoldingEnv` 14 维动作空间一致 |

**订阅**：`/sim/observation`、`/sim/cloth_state`（读取当前 `garment` 自动生成 task）、`/camera/color/image_raw`、`/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`、`/joint_states`、`/right_arm/joint_trajectory`、`/left_arm/joint_trajectory`、`/right_gripper/command`、`/left_gripper/command`、`/sim/reset`、`/data_recorder/command`
**发布**：`/data_recorder/status`（1 Hz JSON：录制状态、缓冲帧数、总 episode/帧数、数据集路径等）

**episode 控制**
- 每次 `/sim/reset` 自动保存当前 episode 并开始新 episode（`save_on_reset=true`）；短于 `min_episode_frames` 的 episode 自动丢弃。
- `/data_recorder/command`（`std_msgs/String`）支持：`save`、`discard`、`pause`、`resume`、`stop`（保存并暂停）；也接受 JSON `{"cmd": "save"}`。
- `task` 字段：默认 `use_garment_task=true` 时按 `/sim/cloth_state` 里的 `garment` 自动设为 `fold the t-shirt` / `fold the towel` / `fold the pants` / `fold the sweatshirt` / `fold the long-sleeve shirt` / `fold the small t-shirt`，这样不同衣服的 episode 带不同语言任务描述（同一数据集可含多个 task）；找不到时回退到参数 `task`。
  ```bash
  ros2 topic pub --once /data_recorder/command std_msgs/msg/String "{data: save}"
  ros2 topic pub --once /data_recorder/command std_msgs/msg/String "{data: discard}"
  ```
- 交互终端按键：`S` 保存当前 episode、`D` 丢弃、`P` 暂停/继续、`Q` 保存并退出（`Ctrl+C` 也会先保存当前 episode）。
- 每次保存同时写出视频/parquet（默认用 h264/ultrafast 编码，比默认 AV1 快很多）；退出时调用 `finalize()` 写元数据统计。数据集目录已有 `meta/info.json` 时会自动 `resume` 追加 episode。

**参数**：`ros2_ws/src/folding_teleop/config/data_recorder.yaml`（`record_rate=10.0`、`min_episode_frames=10`、`max_episode_frames=300`（超过自动保存当前episode，防止忘记按 R 导致几千帧长时间编码卡顿；0 关闭）、`save_on_reset`、`recording_enabled`、`task`（回退任务描述）、`use_garment_task`（默认 true，按当前衣服自动生成 task）、`repo_id="local/dual_arm_folding"`、`dataset_root`（默认 `~/桌面/robot/datasets/dual_arm_folding_3cam`）、`robot_type`、`use_videos`、`image_key`（头部特征名，默认 `head` → `observation.images.head`）、`wrist_cameras=true`、`left_wrist_image_key=left_wrist`、`right_wrist_image_key=right_wrist`、`worker_python`、关节限位、话题名等）。旧单相机数据集（`dual_arm_folding_dr`/`dual_arm_folding_keyboard`）特征不含腕部相机，不能直接 resume，请使用新的 `dataset_root`。

**读取验证示例**
```bash
.venv-lerobot/bin/python - <<'EOF'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/dual_arm_folding", root="datasets/dual_arm_folding_3cam")
print(ds)
print(ds[0]["observation.state"].shape, ds[0]["action"].shape, ds[0]["task"])
for k in ("observation.images.head", "observation.images.left_wrist", "observation.images.right_wrist"):
    print(k, ds[0][k].shape)
EOF
```



---

### 训练（LeRobot CLI，`lerobot-train`）

数据录到 `datasets/dual_arm_folding_3cam` 后可以直接用 LeRobot 自带命令行训练（不需要写训练代码）。`.venv-lerobot` 已安装 `lerobot[dataset,training]`（含 accelerate 等训练依赖）。

```bash
cd ~/桌面/robot
source .venv-lerobot/bin/activate

lerobot-train \
  --dataset.repo_id=local/dual_arm_folding \
  --dataset.root=$HOME/桌面/robot/datasets/dual_arm_folding_3cam \
  --dataset.video_backend=pyav \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=$HOME/桌面/robot/outputs/act_folding \
  --job_name=act_folding \
  --batch_size=8 \
  --steps=20000 \
  --save_freq=5000 \
  --log_freq=100 \
  --num_workers=4 \
  --trackio.enable=false
```
- 数据集特征自动识别：`observation.state`(64) + `observation.images.head` + `observation.images.left_wrist` + `observation.images.right_wrist`(各一个 video) + `action`(14)，策略模型会自动为每路相机建视觉编码器；归一化统计自动用数据集/checkpoint 里的。
- `--policy.type=act` 或 `diffusion`；8GB 显存 OOM 时把 `--batch_size` 降到 4（可加 `--policy.use_vae=false` 省显存）。
- 首次运行会联网下载 ResNet18 预训练权重；TorchCodec 的 FFmpeg 警告可忽略（用 `--dataset.video_backend=pyav`）。
- 训练产物：`outputs/act_folding/checkpoints/<step>/pretrained_model/`，同时会写 `config.json`、`model.safetensors`、`policy_preprocessor.json`、`policy_postprocessor.json`。

### 策略推理节点（`folding_teleop/policy_node`，闭环推理桥）

加载 LeRobot 训练好的 checkpoint 在仿真/真机里闭环执行：`policy_node`（Python 3.10，rclpy）订阅观测/图像，通过管道把每帧发给 `.venv-lerobot` 里的 `lerobot_policy_worker.py`（Python 3.12，torch/LeRobot），worker 用官方 `PreTrainedConfig` / `make_pre_post_processors` / `policy.select_action` 推理并返回 14 维 action；节点反归一化后发布 `/right_arm/joint_trajectory`、`/left_arm/joint_trajectory`、`/right_gripper/command`、`/left_gripper/command`。

**注意**：策略模式下**不要**同时运行 `vr_bridge_node` / `vr_retarget_node` / `arm_controller_node`，它们和策略节点发布相同话题；只运行 `sim_robot_node`（或真机驱动）+ `policy_node` 即可。

```bash
# 终端 1：仿真（需开相机）
ros2 run folding_sim sim_robot_node --ros-args \
  --params-file install/folding_sim/share/folding_sim/config/folding_sim.yaml \
  -p publish_camera:=true -p camera_fps:=10.0

# 终端 2：策略推理节点（checkpoint 可指向 pretrained_model 目录或训练输出目录）
ros2 launch folding_teleop policy.launch.py \
  checkpoint:=outputs/act_folding/checkpoints/last/pretrained_model \
  device:=cuda control_rate:=10.0
```

- **订阅**：`/sim/observation`、`/camera/color/image_raw`、`/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`（节点按 checkpoint 的 `image_features` 自动只订阅需要的相机）、`/sim/cloth_state`（取 garment 生成 task）、`/joint_states`（安全限速参考）、`/sim/reset`、`/policy/command`
- **发布**：左右臂 `joint_trajectory`（单点关节目标，rad）、左右 `gripper/command`（1 开 0 闭）、`/policy/state`（1 Hz JSON：policy 类型/设备、action 数、推理耗时、队列长度、最近 action、错误数等）
- **命令**：`/policy/command` 支持 `pause` / `resume` / `reset` / `stop`；交互终端按键 `P` 暂停/继续、`R` 重置策略状态、`Q` 退出。每次 `/sim/reset` 会自动清空策略动作队列并等待新观测/图像（`reset_grace`）。
- **动作换算**：与录制数据集完全一致：`action[0:6]`/`action[6:12]` 用关节限位映射到弧度目标，`action[12]`/`action[13]` 夹爪 `open=(1-a)/2`；每帧关节变化量受 `max_joint_velocity`（默认 1.5 rad/s）限制。
- **参数**：`ros2_ws/src/folding_teleop/config/policy_node.yaml`（`checkpoint`、`device`、`control_rate=10.0`（应与数据 fps 一致）、`image_key="head"`、`wrist_cameras=true`、`left/right_wrist_image_key`、`use_garment_task`、`max_joint_velocity`、关节限位、话题名、`worker_python` 等）。单相机 checkpoint 仍可用（只订阅头部），三相机 checkpoint 需要 `wrist_cameras=true` 或对应腕部话题配置。
