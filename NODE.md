# 节点与话题说明（NODE.md）

本文档说明双机械臂叠衣服项目中各个 ROS 2 节点（Node）、订阅/发布的话题（Topic）及它们的逻辑关系。
每个节点名和话题名后面括号里是中文含义，方便对照。

> 当前仓库已实现的节点：
> - `vr_retarget_node`（VR 重定向节点）
> - `arm_controller_node`（机械臂执行节点，左右臂各一个实例）
> - `sim_robot_node`（MuJoCo 仿真桥节点）
> - `mock_vr_bridge_node`（模拟 VR 桥接节点，无 VR 硬件时用键盘/字节输入假扮 `vr_bridge_node`）
>
> 由另一人实现/后续实现的节点在文末“外部与后续节点”中说明。

---

## 1. 节点逻辑关系总览

```
VR 手柄/头显（VR 硬件）
   │  手柄位姿、扳机、握持键、按键
   ▼
vr_bridge_node（VR 桥接节点，对方实现，不在本仓库）
   │  /vr/left_controller/pose（左手柄位姿）
   │  /vr/right_controller/pose（右手柄位姿）
   │  /vr/inputs（VR 按键/扳机 JSON）、/vr/status（VR 追踪状态）
   ▼
vr_retarget_node（VR 重定向节点）
   │  /left_arm/target_pose（左臂 TCP 目标位姿）
   │  /right_arm/target_pose（右臂 TCP 目标位姿）
   │  /left_gripper/command（左夹爪开合）、/right_gripper/command（右夹爪开合）
   │  /teleop/state（遥操作状态）
   ├───────────────► 夹爪命令直接发给 sim_robot_node（仿真桥节点）
   ▼
arm_controller_node（机械臂执行节点，left_arm_controller / right_arm_controller）
   │  订阅 target_pose（目标位姿）+ /joint_states（关节状态），做 IK（逆运动学）
   │  /left_arm/joint_trajectory（左臂关节轨迹）
   │  /right_arm/joint_trajectory（右臂关节轨迹）
   │  /left_arm/status（左臂执行状态）、/right_arm/status（右臂执行状态）
   ▼
sim_robot_node（MuJoCo 仿真桥节点）
   │  执行关节轨迹 / 夹爪命令 / 重置，推进 MuJoCo 4 仿真
   ▼
观测话题（发给 vr_retarget / arm_controller / 后续 policy / data_recorder）
   ├─ /joint_states（机器人关节状态） ──────► vr_retarget_node（算当前 TCP）、arm_controller_node（IK 当前关节）
   ├─ /sim/cloth_state（衣物状态 JSON）
   ├─ /sim/status（仿真状态 JSON）
   ├─ /sim/observation（64 维观测向量）
   └─ /camera/color/image_raw（俯视相机图像）

/sim/reset（仿真重置）──► sim_robot_node（重置仿真） 且 ──► vr_retarget_node（松开 clutch、目标回 ready）
```

要点：
- **`sim_robot_node` 只接受关节轨迹、夹爪命令和重置**，不直接订阅 `target_pose`，也不做 IK。
- **`arm_controller_node` 只负责 IK**：把 `target_pose`（笛卡尔位姿）转成 `joint_trajectory`（关节轨迹）。
- **夹爪命令由 `vr_retarget_node` 直接发到 `sim_robot_node`**，不经过 `arm_controller_node`。
- **`/joint_states` 同时被 `vr_retarget_node` 和 `arm_controller_node` 订阅**：前者用它做正运动学得到当前 TCP，后者用它作为 IK 初值。
- 左右臂各有一个 `arm_controller_node` 实例（节点名 `left_arm_controller` / `right_arm_controller`），话题按 `left_arm` / `right_arm` 区分。

---

## 2. vr_retarget_node（VR 重定向节点）

**作用**：把手柄位姿和按键重定向为机器人末端的 TCP 目标位姿和夹爪开合指令。使用 clutch（握持键）相对映射：按住握持键才开始跟随手柄移动，松开则保持目标不动；支持坐标轴映射、工作空间缩放和限幅、追踪丢失保护。

**实现文件**：`ros2_ws/src/folding_teleop/folding_teleop/vr_retarget_node.py`
**启动命令**：`ros2 run folding_teleop vr_retarget_node --ros-args --params-file .../vr_retarget.yaml`

### 订阅话题

| 话题（中文含义） | 消息类型 | 来自 | 说明 |
|---|---|---|---|
| `/vr/left_controller/pose`（左手柄位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | `vr_bridge_node`（VR 桥接节点） | VR 跟踪坐标系下的位置 + 四元数朝向 |
| `/vr/right_controller/pose`（右手柄位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | `vr_bridge_node`（VR 桥接节点） | 同上，右手柄 |
| `/vr/inputs`（VR 输入 JSON） | `std_msgs/String`（字符串消息） | `vr_bridge_node`（VR 桥接节点） | JSON：`trigger_left/right`（扳机 0~1）、`grip_left/right`（握持/离合键，布尔）、可选 `tracking`（追踪是否有效） |
| `/vr/status`（VR 追踪状态，可选） | `std_msgs/String`（字符串消息） | `vr_bridge_node`（VR 桥接节点） | JSON `{"tracking": true/false}`，追踪丢失时暂停跟随 |
| `/joint_states`（机器人关节状态） | `sensor_msgs/JointState`（关节状态消息） | `sim_robot_node`（仿真桥节点） | 用于正运动学计算当前 TCP 位姿（状态显示/参考） |
| `/sim/reset`（仿真重置） | `std_msgs/String`（字符串消息） | 外部/重置脚本 | 收到后松开 clutch（离合），目标位姿回到 ready（准备）姿态 |

### 发布话题

| 话题（中文含义） | 消息类型 | 频率 | 说明 |
|---|---|---|---|
| `/right_arm/target_pose`（右臂 TCP 目标位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | 30 Hz | 机器人世界坐标系下的夹爪 TCP 目标位置 + 姿态 |
| `/left_arm/target_pose`（左臂 TCP 目标位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | 30 Hz | 同上，左臂 |
| `/right_gripper/command`（右夹爪开合命令） | `std_msgs/Float32`（浮点数消息） | 30 Hz | 1 = 全开，0 = 全闭，映射 `open = 1 - trigger`（扳机） |
| `/left_gripper/command`（左夹爪开合命令） | `std_msgs/Float32`（浮点数消息） | 30 Hz | 同上，左夹爪 |
| `/teleop/state`（遥操作状态） | `std_msgs/String`（字符串消息，JSON） | 30 Hz | 每臂 engaged（是否按住 clutch）、grip（握持）、trigger（扳机）、target_pos（目标位置）、target_quat（目标四元数）、tracking 状态等 |

---

## 3. arm_controller_node（机械臂执行节点）

**作用**：机械臂低层执行。订阅末端 TCP 目标位姿和当前关节状态，用阻尼最小二乘 IK（逆运动学）求解 6 个关节目标角，做关节限位、单步限幅和速度限制后，发布关节轨迹给仿真桥/真机驱动。左右臂各启动一个实例：`left_arm_controller`（左臂控制器）和 `right_arm_controller`（右臂控制器）。

**实现文件**：`ros2_ws/src/folding_control/folding_control/arm_controller_node.py`
**启动命令**：`ros2 launch folding_control arm_controllers.launch.py`（同时启动左右两个），或 `ros2 run folding_control arm_controller_node --ros-args -p arm:=right`

### 订阅话题

| 话题（中文含义） | 消息类型 | 来自 | 说明 |
|---|---|---|---|
| `/right_arm/target_pose`（右臂 TCP 目标位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | `vr_retarget_node`（VR 重定向节点） | 右臂 IK 的目标位姿（仅 `right_arm_controller` 订阅） |
| `/left_arm/target_pose`（左臂 TCP 目标位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | `vr_retarget_node`（VR 重定向节点） | 左臂 IK 的目标位姿（仅 `left_arm_controller` 订阅） |
| `/joint_states`（机器人关节状态） | `sensor_msgs/JointState`（关节状态消息） | `sim_robot_node`（仿真桥节点） | 当前 6 个臂关节角，作为 IK 初值 |

### 发布话题

| 话题（中文含义） | 消息类型 | 频率 | 说明 |
|---|---|---|---|
| `/right_arm/joint_trajectory`（右臂关节轨迹） | `trajectory_msgs/JointTrajectory`（关节轨迹消息） | 30 Hz | 右臂 6 个关节位置目标（单点轨迹，仿真桥逐周期保持/插值） |
| `/left_arm/joint_trajectory`（左臂关节轨迹） | `trajectory_msgs/JointTrajectory`（关节轨迹消息） | 30 Hz | 左臂 6 个关节位置目标 |
| `/right_arm/status`（右臂执行状态） | `std_msgs/String`（字符串消息，JSON） | 30 Hz | `status`（idle 空闲 / moving 移动中 / reached 已到达 / error 不可达或出错）、`pos_error`（位置误差）、`rot_error`（姿态误差）、`joints`（关节角）、`target_pos`（目标位置）、`target_quat`（目标四元数） |
| `/left_arm/status`（左臂执行状态） | `std_msgs/String`（字符串消息，JSON） | 30 Hz | 同上，左臂 |

---

## 4. sim_robot_node（MuJoCo 仿真桥节点）

**作用**：拥有 MuJoCo 4 布料折叠仿真（通过子进程 `sim_worker.py` 在 `.venv-mujoco4` 的 Python 3.12 里运行 `FoldingEnv`）。按控制频率推进物理，执行关节轨迹（按时间线性插值）、夹爪开合和重置，发布关节状态、衣物状态、观测向量和相机图像。

**实现文件**：`ros2_ws/src/folding_sim/folding_sim/sim_robot_node.py`（+ `sim_worker.py` + `folding_env.py`）
**启动命令**：`ros2 launch folding_sim sim.launch.py` 或 `ros2 run folding_sim sim_robot_node --ros-args --params-file .../folding_sim.yaml`

### 订阅话题

| 话题（中文含义） | 消息类型 | 来自 | 说明 |
|---|---|---|---|
| `/right_arm/joint_trajectory`（右臂关节轨迹） | `trajectory_msgs/JointTrajectory`（关节轨迹消息） | `arm_controller_node`（机械臂执行节点） | 右臂 6 关节位置目标，按 `time_from_start`（起始时间）线性插值，结束后保持 |
| `/left_arm/joint_trajectory`（左臂关节轨迹） | `trajectory_msgs/JointTrajectory`（关节轨迹消息） | `arm_controller_node`（机械臂执行节点） | 左臂 6 关节位置目标 |
| `/right_gripper/command`（右夹爪开合命令） | `std_msgs/Float32`（浮点数消息） | `vr_retarget_node`（VR 重定向节点） | 1 = 全开，0 = 全闭（映射到两指滑轨 0~0.034 m） |
| `/left_gripper/command`（左夹爪开合命令） | `std_msgs/Float32`（浮点数消息） | `vr_retarget_node`（VR 重定向节点） | 同上，左夹爪 |
| `/sim/reset`（仿真重置） | `std_msgs/String`（字符串消息） | 外部/重置脚本 | 空串/`reset` 或 JSON `{"seed":0,"randomize":true}`，回到 ready（准备）姿态并重新摆放衣服 |

### 发布话题

| 话题（中文含义） | 消息类型 | 频率 | 说明 |
|---|---|---|---|
| `/joint_states`（机器人关节状态） | `sensor_msgs/JointState`（关节状态消息） | 30 Hz | 18 个机器人关节的位置和速度（不含布料顶点） |
| `/sim/cloth_state`（衣物状态） | `std_msgs/String`（字符串消息，JSON） | 30 Hz | `fold_progress`（折叠进度 0~1）、`success`（是否折好）、`kp_score`（关键点贴合度）、`flat_score`（贴桌平整度）、`group_errors`（各部位关键点误差）、`cloth_centroid`（衣物质心）、`cloth_z_min/max`（布料最低/最高高度）、`keypoints`（8 个关键点坐标）、`tcp_pos`（两臂 TCP 位置）、`tcp_zaxis`（夹爪朝向轴） |
| `/sim/status`（仿真状态） | `std_msgs/String`（字符串消息，JSON） | 30 Hz | `sim_time`（仿真时间）、`steps`（步数）、`ncon`（接触数）、`reward`（奖励）、`terminated/truncated`（终止/截断）、`success`（成功）、`rtf`（实时倍率）、`reset_count`（重置次数）等 |
| `/sim/observation`（仿真观测向量） | `std_msgs/Float32MultiArray`（浮点数组消息） | 30 Hz | 与 Gym 环境一致的 64 维观测（12 臂关节角 + 12 臂关节速度 + 2 夹爪开度 + 2 夹爪速度 + 6 TCP 位置 + 6 TCP 朝向轴 + 24 衣物关键点坐标） |
| `/camera/color/image_raw`（相机彩色图像） | `sensor_msgs/Image`（图像消息） | 5 Hz（可配） | 俯视相机 RGB 图像（`rgb8`，默认 640×480） |

---

## 5. 话题总览表

| 话题（中文含义） | 类型 | 发布者（中文） | 订阅者（中文） |
|---|---|---|---|
| `/vr/left_controller/pose`（左手柄位姿） | `geometry_msgs/PoseStamped` | vr_bridge_node（VR 桥接节点，对方实现） | vr_retarget_node（VR 重定向节点） |
| `/vr/right_controller/pose`（右手柄位姿） | `geometry_msgs/PoseStamped` | vr_bridge_node（VR 桥接节点，对方实现） | vr_retarget_node（VR 重定向节点） |
| `/vr/inputs`（VR 输入 JSON） | `std_msgs/String` | vr_bridge_node（VR 桥接节点，对方实现） | vr_retarget_node（VR 重定向节点） |
| `/vr/status`（VR 追踪状态） | `std_msgs/String` | vr_bridge_node（VR 桥接节点，对方实现） | vr_retarget_node（VR 重定向节点） |
| `/right_arm/target_pose`（右臂 TCP 目标位姿） | `geometry_msgs/PoseStamped` | vr_retarget_node（VR 重定向节点） | right_arm_controller（右臂控制器） |
| `/left_arm/target_pose`（左臂 TCP 目标位姿） | `geometry_msgs/PoseStamped` | vr_retarget_node（VR 重定向节点） | left_arm_controller（左臂控制器） |
| `/right_arm/joint_trajectory`（右臂关节轨迹） | `trajectory_msgs/JointTrajectory` | right_arm_controller（右臂控制器） | sim_robot_node（仿真桥节点） |
| `/left_arm/joint_trajectory`（左臂关节轨迹） | `trajectory_msgs/JointTrajectory` | left_arm_controller（左臂控制器） | sim_robot_node（仿真桥节点） |
| `/right_arm/status`（右臂执行状态） | `std_msgs/String` | right_arm_controller（右臂控制器） | 外部监控/调试 |
| `/left_arm/status`（左臂执行状态） | `std_msgs/String` | left_arm_controller（左臂控制器） | 外部监控/调试 |
| `/right_gripper/command`（右夹爪开合命令） | `std_msgs/Float32` | vr_retarget_node（VR 重定向节点） | sim_robot_node（仿真桥节点） |
| `/left_gripper/command`（左夹爪开合命令） | `std_msgs/Float32` | vr_retarget_node（VR 重定向节点） | sim_robot_node（仿真桥节点） |
| `/joint_states`（机器人关节状态） | `sensor_msgs/JointState` | sim_robot_node（仿真桥节点） | vr_retarget_node（VR 重定向节点）、arm_controller_node（机械臂执行节点） |
| `/sim/cloth_state`（衣物状态） | `std_msgs/String` | sim_robot_node（仿真桥节点） | 外部监控 / 后续 policy_node（策略推理节点）、data_recorder_node（数据录制节点） |
| `/sim/status`（仿真状态） | `std_msgs/String` | sim_robot_node（仿真桥节点） | 外部监控 |
| `/sim/observation`（仿真观测向量） | `std_msgs/Float32MultiArray` | sim_robot_node（仿真桥节点） | 后续 policy_node（策略推理节点）、data_recorder_node（数据录制节点） |
| `/camera/color/image_raw`（相机彩色图像） | `sensor_msgs/Image` | sim_robot_node（仿真桥节点） | 后续 policy_node（策略推理节点）、data_recorder_node（数据录制节点） |
| `/sim/reset`（仿真重置） | `std_msgs/String` | 外部/重置脚本 | sim_robot_node（仿真桥节点）、vr_retarget_node（VR 重定向节点） |
| `/teleop/state`（遥操作状态） | `std_msgs/String` | vr_retarget_node（VR 重定向节点） | 外部监控 / data_recorder_node（数据录制节点） |

---

## 6. 外部与后续节点（当前未在本仓库实现）

| 节点（中文含义） | 状态 | 订阅（中文） | 发布（中文） | 作用 |
|---|---|---|---|---|
| `vr_bridge_node`（VR 桥接节点） | 对方实现，不在本仓库；无硬件时可用本仓库的 `mock_vr_bridge_node`（模拟 VR 桥接节点）代替 | VR 硬件 SDK/OpenXR 数据 | `/vr/left_controller/pose`（左手柄位姿）、`/vr/right_controller/pose`（右手柄位姿）、`/vr/inputs`（VR 输入 JSON）、`/vr/status`（VR 追踪状态） | 采集 VR 手柄位姿和按键并标准化为 ROS 话题 |
| `policy_node`（策略推理节点） | 规划/未实现 | `/sim/observation`（仿真观测向量）、`/sim/cloth_state`（衣物状态）、`/camera/color/image_raw`（相机图像） | `/right_arm/joint_trajectory`（右臂关节轨迹）/`/left_arm/joint_trajectory`（左臂关节轨迹）或 `/sim/action`（14 维动作，待加） | 加载训练好的策略，闭环输出动作控制仿真/真机 |
| `data_recorder_node`（数据录制节点） | 规划/未实现 | `/joint_states`（关节状态）、`/sim/cloth_state`（衣物状态）、`/sim/observation`（观测向量）、相机图像、动作话题 | 数据集文件（HDF5 等） | 录制 VR 遥操作示教 episode（回合）用于模仿学习/离线 RL |
| `data_replay_node`（数据回放节点） | 规划/未实现 | 数据集文件（离线读取） | 动作/重置话题 | 回放已录制 episode 验证数据 |
| `mock_vr_bridge_node`（模拟 VR 桥接节点） | 已实现（`folding_teleop`） | 终端键盘/标准输入字节 | `/vr/left_controller/pose`（左手柄位姿）、`/vr/right_controller/pose`（右手柄位姿）、`/vr/inputs`（VR 输入 JSON）、`/vr/status`（VR 追踪状态）、`/sim/reset`（仿真重置，按 R 键） | 假扮 `vr_bridge_node` 发布相同话题，方便没有 VR 设备时测试整条控制链；按键：WASD/QE 移右手柄、IJKL/UO 移左手柄、G/H 切换左右 clutch、Z/X 切换左右夹爪、R 重置 |

---

## 7. 启动与运行顺序（参考）

```bash
source /opt/ros/humble/setup.bash
cd ~/桌面/robot/ros2_ws
colcon build --symlink-install
source install/setup.bash

# 1. 仿真桥（MuJoCo 4 仿真，启动时自动 reset）
ros2 launch folding_sim sim.launch.py             # 关相机可加 publish_camera:=false（约实时）
# 2. VR 重定向节点
ros2 run folding_teleop vr_retarget_node --ros-args \
  --params-file install/folding_teleop/share/folding_teleop/config/vr_retarget.yaml
# 3. 左右臂执行节点（IK）
ros2 launch folding_control arm_controllers.launch.py
# 4. （对方）VR 桥接节点 vr_bridge_node —— 发布 /vr/* 话题
```
