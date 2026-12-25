# 节点与话题说明（NODE.md）

本文档说明双机械臂叠衣服项目中各个 ROS 2 节点（Node）、订阅/发布的话题（Topic）及它们的逻辑关系。
每个节点名和话题名后面括号里是中文含义，方便对照。

> 当前仓库已实现的节点：
> - `vr_bridge_node`（VR 桥接节点，多后端可插拔：mock / openvr / gamepad / udp）
> - `vr_retarget_node`（VR 重定向节点）
> - `arm_controller_node`（机械臂执行节点，左右臂各一个实例）
> - `sim_robot_node`（MuJoCo 仿真桥节点）
> - `data_recorder_node`（数据录制节点，录制为 LeRobot 数据集格式）
> - `policy_node`（策略推理节点，加载 LeRobot checkpoint 闭环输出关节目标）
> - `mock_vr_bridge_node`（模拟 VR 桥接节点，等价于 `vr_bridge_node` 的 mock 后端，兼容旧启动命令）
>
> 由另一人实现/后续实现的节点在文末“外部与后续节点”中说明。

---

## 1. 节点逻辑关系总览

```
VR 手柄/头显或游戏手柄（VR/手柄硬件）
   │  手柄位姿、扳机、握持键、按键
   ▼
vr_bridge_node（VR 桥接节点，按 backend 参数选择后端）
   │  后端 backend：mock（键盘）/ openvr（SteamVR）/ gamepad（Linux 手柄）/ udp（通用网络 JSON）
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
观测话题（发给 vr_retarget / arm_controller / data_recorder / 后续 policy）
   ├─ /joint_states（机器人关节状态） ──────► vr_retarget_node（算当前 TCP）、arm_controller_node（IK 当前关节）、data_recorder_node
   ├─ /sim/cloth_state（衣物状态 JSON）
   ├─ /sim/status（仿真状态 JSON）
   ├─ /sim/observation（64 维观测向量） ──────► data_recorder_node（observation.state）
   ├─ /camera/color/image_raw（头部仿真相机图像） ──► data_recorder_node（observation.images.head）、policy_node
   ├─ /camera/left_wrist/image_raw（左腕相机图像） ──► data_recorder_node（observation.images.left_wrist）、policy_node
   └─ /camera/right_wrist/image_raw（右腕相机图像） ──► data_recorder_node（observation.images.right_wrist）、policy_node
       ▲
       │ 同时订阅臂关节轨迹/夹爪命令（拼 action）、/data_recorder/command、/sim/reset（分段）
       ▼
data_recorder_node（数据录制节点）──► LeRobot 数据集（meta/info.json + parquet + mp4）

/sim/reset（仿真重置）──► sim_robot_node（重置仿真） 且 ──► vr_retarget_node（松开 clutch、等待重置后的关节状态并同步目标到实测位姿）
                                                      且 ──► data_recorder_node（保存当前 episode、开新 episode）
                                                      且 ──► policy_node（清空动作队列，等待新观测）

策略推理模式（不启动 vr_bridge / vr_retarget / arm_controller）：
policy_node（策略推理节点）──► /right_arm/joint_trajectory + /left_arm/joint_trajectory + /<arm>_gripper/command ──► sim_robot_node
```

要点：
- **`sim_robot_node` 只接受关节轨迹、夹爪命令和重置**，不直接订阅 `target_pose`，也不做 IK。
- **`arm_controller_node` 只负责 IK**：把 `target_pose`（笛卡尔位姿）转成 `joint_trajectory`（关节轨迹）。
- **夹爪命令由 `vr_retarget_node` 直接发到 `sim_robot_node`**，不经过 `arm_controller_node`。
- **`/joint_states` 同时被 `vr_retarget_node` 和 `arm_controller_node` 订阅**：前者用它做正运动学得到当前 TCP，后者用它作为 IK 初值。
- 左右臂各有一个 `arm_controller_node` 实例（节点名 `left_arm_controller` / `right_arm_controller`），话题按 `left_arm` / `right_arm` 区分。
- **`data_recorder_node` 只读话题、不改控制链**：把观测（接口与 `FoldingEnv` 64 维观测一致）、图像、动作（与 `FoldingEnv` 14 维动作空间一致）按 episode 写成 LeRobot 数据集；实际写盘由 `.venv-lerobot` 里的 `lerobot_worker.py` 子进程用官方 `LeRobotDataset` 完成。

---

## 2. vr_bridge_node（VR 桥接节点，多后端）

**作用**：从 VR 头显/手柄或游戏手柄采集手柄位姿和按键，统一转换成 `/vr/*` 标准话题发布给 `vr_retarget_node`。不同品牌设备的数据获取方式不同，因此节点采用**可插拔后端**架构：用参数 `backend` 选择后端，每个后端实现独立模块，负责把各自 SDK/设备的原始数据归一化为统一的位姿 + 扳机/握持状态。

**实现文件**：`ros2_ws/src/folding_teleop/folding_teleop/vr_bridge_node.py`
**后端目录**：`ros2_ws/src/folding_teleop/folding_teleop/backends/`（`base.py` 定义 `VrBackend` 接口与 `ControllerState`/`VrState` 数据类型；`mock.py`、`openvr.py`、`gamepad.py`、`udp.py` 为各后端实现）
**启动命令**：`ros2 launch folding_teleop vr_bridge.launch.py backend:=<后端名>`，或 `ros2 run folding_teleop vr_bridge_node --ros-args --params-file .../vr_bridge.yaml -p backend:=<后端名>`

### 后端列表（`backend` 参数）

| 后端名 | 适用设备 | 数据来源方式 | 说明 |
|---|---|---|---|
| `mock` | 无硬件测试 | X11 物理按键状态（交互终端）/ 标准输入字节回退 | 默认后端；支持多键同时按住（X11 模式）、松手即停、无连发延迟；按键：WASD/QE 移左手柄、IJKL/UO 移右手柄、G/H 切换左/右 clutch、Z/X 切换左/右夹爪、T/V 左腕俯仰（前倾/后仰）、Y/N 右腕俯仰、R 重置仿真（发布 `/sim/reset` 并把俯仰归零） |
| `openvr` | HTC Vive、Valve Index 等 SteamVR 手柄；Quest/Pico 通过 SteamVR 串流（ALVR / Virtual Desktop / Steam Link / WiVRn） | OpenVR Python 绑定（需 `pip install openvr` + 运行中的 SteamVR） | 读取左右手 `TrackedDeviceClass_Controller` 的 standing universe 位姿、扳机（axis 0）、握持键（`k_EButton_Grip`）；支持别名 `steamvr`/`vive`/`index` |
| `gamepad` | Xbox / PlayStation / Switch Pro 等 Linux 游戏手柄 | `/dev/input/js*` 内核 joystick API（纯标准库，无额外依赖） | 左右摇杆控制左右臂水平移动（积分成虚拟手柄位姿，与 mock 同样的 clutch 相对映射），十字键上下控制 z，LT/RT 控制夹爪，LB/RB 作为 clutch；支持别名 `joystick`/`evdev`/`js` |
| `udp` | 自研 App、Quest/Pico 浏览器 WebXR、手机、其他通用数据源 | UDP JSON 数据报（纯标准库） | 默认监听 `0.0.0.0:8765`；发包格式见下文“UDP 协议”；支持别名 `network` |

> 选哪个后端：SteamVR 生态（需要 PC 运行 SteamVR）选 `openvr`；直接插 USB/蓝牙的游戏手柄选 `gamepad`；自己写发送端/WebXR 选 `udp`；没有硬件测试整条链路选 `mock`。

### 节点参数（`ros2_ws/src/folding_teleop/config/vr_bridge.yaml`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `backend` | `"mock"` | 后端名：`mock` / `openvr` / `gamepad` / `udp`（及别名） |
| `publish_rate` | `30.0` | 发布频率 Hz |
| `frame_id` | `"vr_world"` | 位姿消息 `header.frame_id` |
| `left_pose_topic` / `right_pose_topic` | `/vr/left_controller/pose` / `/vr/right_controller/pose` | 手柄位姿话题 |
| `inputs_topic` | `/vr/inputs` | 按键 JSON 话题 |
| `status_topic` | `/vr/status` | 状态 JSON 话题 |
| `sim_reset_topic` | `/sim/reset` | 后端请求重置时转发的话题 |
| `move_speed` / `key_hold_time` / `vr_to_robot_matrix` | `0.12` / `0.10` / 默认映射矩阵 | mock 后端专用（与旧版 `mock_vr_bridge_node` 参数兼容） |
| `openvr_app_type` | `"background"` | openvr 后端：`background` / `other` / `overlay` |
| `gamepad_*` | 见 yaml | gamepad 后端：设备路径 `gamepad_device`、速度、死区、摇杆/扳机/握持键映射轴号、`gamepad_vr_to_robot_matrix` |
| `udp_host` / `udp_port` / `udp_timeout` | `0.0.0.0` / `8765` / `1.0` | udp 后端监听地址、端口、超时（秒） |

> 节点启动时会声明所有后端的参数，因此一份 YAML 可以同时配置所有后端，切换设备只需改 `backend`（或 launch 参数 `backend:=...`）。

### 发布话题

| 话题（中文含义） | 消息类型 | 频率 | 说明 |
|---|---|---|---|
| `/vr/left_controller/pose`（左手柄位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | 30 Hz（仅追踪有效时发布） | VR 跟踪坐标系下的位置 + 四元数朝向 |
| `/vr/right_controller/pose`（右手柄位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | 30 Hz（仅追踪有效时发布） | 同上，右手柄 |
| `/vr/inputs`（VR 输入 JSON） | `std_msgs/String`（字符串消息） | 30 Hz | JSON：`trigger_left/right`（0~1）、`grip_left/right`（布尔）、`tracking`（追踪是否有效） |
| `/vr/status`（VR 状态 JSON） | `std_msgs/String`（字符串消息） | 30 Hz | JSON：`tracking`、`connected`、`backend`、`frame_id`、`left_valid/right_valid`，以及后端附加信息（设备号、按键、收包统计等） |
| `/sim/reset`（仿真重置） | `std_msgs/String`（字符串消息） | 事件触发 | 后端请求重置时转发（目前 mock 按 R 键触发） |

### UDP 协议（`udp` 后端）

每个 UDP 数据报是一个 UTF-8 JSON 对象（发送到本机 `udp_port`）：

```json
{
  "left":  {"pose": [x, y, z, qx, qy, qz, qw], "trigger": 0.0, "grip": false},
  "right": {"pose": [x, y, z, qx, qy, qz, qw], "trigger": 0.0, "grip": false},
  "tracking": true
}
```

- 位姿使用 VR 跟踪坐标系（x 右、y 上、-z 前，与 OpenXR/OpenVR 一致），四元数顺序 `x, y, z, w`。
- `pose` 也可写成 `{"position": [x,y,z], "orientation": [qx,qy,qz,qw]}`；`left`/`right` 也可省略 `pose` 只用 `position`/`orientation`。
- 支持扁平别名：`left_pos`/`right_pos`、`left_quat`/`right_quat`、`trigger_left`/`trigger_right`、`grip_left`/`grip_right`。
- 未提供的字段保持上一次的值；某个手柄在收到过位姿后才会发布位姿；超过 `udp_timeout` 未收到数据包视为追踪丢失（`tracking=false`）。

### 新增后端的方法

1. 在 `folding_teleop/backends/` 新建模块，继承 `VrBackend`（实现 `poll(now, dt) -> VrState`、可选 `close()`）。
2. 设置类属性 `name`、`description`、`PARAMS`（`{参数名: (默认值, 说明)}`，节点会自动声明）。
3. 在 `backends/__init__.py` 的 `BACKENDS` 中注册（可选在 `ALIASES` 加别名）。
4. 在 `config/vr_bridge.yaml` 中补充该后端参数即可。

---

## 3. vr_retarget_node（VR 重定向节点）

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
| `/sim/reset`（仿真重置） | `std_msgs/String`（字符串消息） | 外部/重置脚本 | 收到后松开 clutch（离合），等待重置后的 `/joint_states`，再把目标位姿同步到实测机器人位姿（CarryEnv 回到抬高的竖直 `carry_ready`，FoldingEnv 回到竖直 `ready`） |

### 发布话题

| 话题（中文含义） | 消息类型 | 频率 | 说明 |
|---|---|---|---|
| `/right_arm/target_pose`（右臂 TCP 目标位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | 30 Hz | 机器人世界坐标系下的夹爪 TCP 目标位置 + 姿态 |
| `/left_arm/target_pose`（左臂 TCP 目标位姿） | `geometry_msgs/PoseStamped`（带时间戳的位姿消息） | 30 Hz | 同上，左臂 |
| `/right_gripper/command`（右夹爪开合命令） | `std_msgs/Float32`（浮点数消息） | 30 Hz | 1 = 全开，0 = 全闭，映射 `open = 1 - trigger`（扳机） |
| `/left_gripper/command`（左夹爪开合命令） | `std_msgs/Float32`（浮点数消息） | 30 Hz | 同上，左夹爪 |
| `/teleop/state`（遥操作状态） | `std_msgs/String`（字符串消息，JSON） | 30 Hz | 每臂 engaged（是否按住 clutch）、grip（握持）、trigger（扳机）、target_pos（目标位置）、target_quat（目标四元数）、tracking 状态等 |

---

## 4. arm_controller_node（机械臂执行节点）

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

## 5. sim_robot_node（MuJoCo 仿真桥节点）

**作用**：拥有 MuJoCo 4 布料折叠仿真（通过子进程 `sim_worker.py` 在 `.venv-mujoco4` 的 Python 3.12 里运行 `FoldingEnv`）。按控制频率推进物理，执行关节轨迹（按时间线性插值）、夹爪开合和重置，发布关节状态、衣物状态、观测向量和相机图像。

**实现文件**：`ros2_ws/src/folding_sim/folding_sim/sim_robot_node.py`（+ `sim_worker.py` + `folding_env.py`）

**窗口视角**：`show_viewer:=true` 时 MuJoCo 窗口默认固定显示 `viewer_camera` 参数指定的相机（默认 `head_camera`，与录制数据一致）；设为 `viewer_camera:=free` 恢复自由旋转/缩放相机。

**多款衣服与域随机化**：`FoldingEnv` 支持 6 套平铺 2D 薄壳衣服（`tshirt`、`long_sleeve`、`sweatshirt`、`towel`、`pants`、`small_tshirt`，网格由 `tools/generate_garments.py` 生成，各自有 8 个关键点/折叠目标/成功组）。仿真参数 `garment`（默认配置为 `random`，每次 reset 随机换衣服）和 `domain_randomization`（默认配置为 `true`，随机化衣服颜色/程序化纹理、光照、头部相机轻微抖动、布料刚度/厚度/阻尼/质量/半径、布料与桌面摩擦、桌面/地面颜色）控制数据多样性；可在 `/sim/reset` JSON 中按 episode 覆盖，例如 `{"garment":"tshirt","domain_randomization":false}` 固定衣服并关闭随机化。`obs_mode="full"` 因衣服顶点数不同只支持固定 `garment`。
**启动命令**：`ros2 launch folding_sim sim.launch.py` 或 `ros2 run folding_sim sim_robot_node --ros-args --params-file .../folding_sim.yaml`

### 订阅话题

| 话题（中文含义） | 消息类型 | 来自 | 说明 |
|---|---|---|---|
| `/right_arm/joint_trajectory`（右臂关节轨迹） | `trajectory_msgs/JointTrajectory`（关节轨迹消息） | `arm_controller_node`（机械臂执行节点） | 右臂 6 关节位置目标，按 `time_from_start`（起始时间）线性插值，结束后保持 |
| `/left_arm/joint_trajectory`（左臂关节轨迹） | `trajectory_msgs/JointTrajectory`（关节轨迹消息） | `arm_controller_node`（机械臂执行节点） | 左臂 6 关节位置目标 |
| `/right_gripper/command`（右夹爪开合命令） | `std_msgs/Float32`（浮点数消息） | `vr_retarget_node`（VR 重定向节点） | 1 = 全开，0 = 全闭（映射到两指滑轨 0~0.034 m） |
| `/left_gripper/command`（左夹爪开合命令） | `std_msgs/Float32`（浮点数消息） | `vr_retarget_node`（VR 重定向节点） | 同上，左夹爪 |
| `/sim/reset`（仿真重置） | `std_msgs/String`（字符串消息） | 外部/重置脚本 | 空串/`reset` 或 JSON `{"seed":0,"randomize":true,"garment":"random","domain_randomization":true}`，回到 ready（准备）姿态并重新摆放衣服/换衣服/重采样域随机化参数 |

### 发布话题

| 话题（中文含义） | 消息类型 | 频率 | 说明 |
|---|---|---|---|
| `/joint_states`（机器人关节状态） | `sensor_msgs/JointState`（关节状态消息） | 30 Hz | 18 个机器人关节的位置和速度（不含布料顶点） |
| `/sim/cloth_state`（衣物状态） | `std_msgs/String`（字符串消息，JSON） | 30 Hz | `fold_progress`（折叠进度 0~1）、`success`（是否折好）、`kp_score`（关键点贴合度）、`flat_score`（贴桌平整度）、`group_errors`（各部位关键点误差）、`cloth_centroid`（衣物质心）、`cloth_z_min/max`（布料最低/最高高度）、`keypoints`（8 个关键点坐标）、`tcp_pos`（两臂 TCP 位置）、`tcp_zaxis`（夹爪朝向轴）、`garment`（当前衣服名）、`domain`（本次域随机化参数） |
| `/sim/status`（仿真状态） | `std_msgs/String`（字符串消息，JSON） | 30 Hz | `sim_time`（仿真时间）、`steps`（步数）、`ncon`（接触数）、`reward`（奖励）、`terminated/truncated`（终止/截断）、`success`（成功）、`rtf`（实时倍率）、`reset_count`（重置次数）、`garment`、`domain` 等 |
| `/sim/observation`（仿真观测向量） | `std_msgs/Float32MultiArray`（浮点数组消息） | 30 Hz | 与 Gym 环境一致的 64 维观测（12 臂关节角 + 12 臂关节速度 + 2 夹爪开度 + 2 夹爪速度 + 6 TCP 位置 + 6 TCP 朝向轴 + 24 衣物关键点坐标） |
| `/camera/color/image_raw`（相机彩色图像） | `sensor_msgs/Image`（图像消息） | 10 Hz（按控制步数固定节拍） | 头部仿真相机 `head_camera` RGB 图像（`rgb8`，默认 640×480）；装于躯干上方加高支架（世界高度约 1.92 m），向下俯视约 72°，画面完整覆盖抓取和放置区域；可用 `camera_name:=overhead_camera` 切回俯视相机 |
| `/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`（左右腕部相机图像） | `sensor_msgs/Image`（图像消息） | 同相机帧率 | 挂在模型原有 `left_camera_link`/`right_camera_link` 上的 `left_wrist_camera`/`right_wrist_camera`，`rgb8`，默认 320×240（`wrist_image_width/height`）；场景使用浅色天空盒背景（`robot.xml` 的 `skybox` texture），黑色夹爪/手指在腕部画面中对比清晰；`wrist_cameras:=false` 可关闭；帧 `frame_id` 为相机名 |

---

## 6. data_recorder_node（数据录制节点，LeRobot 格式）

**作用**：录制遥操作示教 episode，按 LeRobot 数据集格式（lerobot 0.7 / codebase v3.x：`meta/info.json` + `meta/episodes/*.parquet` + `meta/tasks.parquet` + `data/*.parquet` + `videos/*.mp4`）保存到本地。每帧数据与 MuJoCo `FoldingEnv` 对齐：

| 特征 | dtype / 形状 | 来源 |
|---|---|---|
| `observation.state` | `float32[64]` | `/sim/observation`（与 `FoldingEnv` 64 维观测完全一致） |
| `observation.images.head`（`image_key` 可配，默认 `head`） | video (480, 640, 3) | `/camera/color/image_raw`（默认 `head_camera` 仿真头部相机 RGB） |
| `observation.images.left_wrist`、`observation.images.right_wrist`（`wrist_cameras=true` 时默认） | video (240, 320, 3)（默认；可由 `wrist_image_width/height` 配置） | `/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`（左右腕部相机 RGB） |
| `action` | `float32[14]` | `[right_arm_joint_1..6, left_arm_joint_1..6, right_gripper, left_gripper]`，关节用关节限位归一化到 [-1, 1]，夹爪 `1 - 2*open`（-1 全开、+1 全闭），与 `FoldingEnv` 动作空间一致 |

**实现文件**：`ros2_ws/src/folding_teleop/folding_teleop/data_recorder_node.py`（ROS 节点，Python 3.10）+ `lerobot_worker.py`（写盘子进程，运行在 `~/桌面/robot/.venv-lerobot` 的 Python 3.12 中，使用官方 `lerobot` 的 `LeRobotDataset`）
**启动命令**：`ros2 launch folding_teleop data_recorder.launch.py` 或 `ros2 run folding_teleop data_recorder_node --ros-args --params-file .../data_recorder.yaml`

### 订阅话题

| 话题（中文含义） | 消息类型 | 来自 | 说明 |
|---|---|---|---|
| `/sim/observation`（仿真观测向量） | `std_msgs/Float32MultiArray` | `sim_robot_node` | 作为 `observation.state`（64 维） |
| `/camera/color/image_raw`（相机图像） | `sensor_msgs/Image` | `sim_robot_node` | 头部 RGB 图像；仿真需开启相机（`publish_camera:=true`） |
| `/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`（腕部相机图像） | `sensor_msgs/Image` | `sim_robot_node` | 左右腕部 RGB 图像（`wrist_cameras:=true`，默认开启）；录制/推理要求所有启用的相机都收到帧后才写一帧 |
| `/sim/cloth_state`（衣物状态 JSON） | `std_msgs/String` | `sim_robot_node` | 读取 `garment` 字段，配合 `use_garment_task` 自动生成每条 episode 的 LeRobot `task` 描述 |
| `/joint_states`（关节状态） | `sensor_msgs/JointState` | `sim_robot_node` | 无轨迹命令时作为臂目标回退值 |
| `/right_arm/joint_trajectory`、`/left_arm/joint_trajectory`（关节轨迹） | `trajectory_msgs/JointTrajectory` | `arm_controller_node` | 取位置目标（并归一化）作为 `action` 的 12 个臂关节分量 |
| `/right_gripper/command`、`/left_gripper/command`（夹爪命令） | `std_msgs/Float32` | `vr_retarget_node` | 1 开 0 闭 → `action` 的夹爪分量 `1 - 2*open` |
| `/sim/reset`（仿真重置） | `std_msgs/String` | 外部/模拟 VR 桥 | episode 分界：保存当前 episode（`save_on_reset`）并开始新 episode，清掉旧缓存避开重置前数据 |
| `/data_recorder/command`（录制命令） | `std_msgs/String` | 外部脚本/终端 | 纯文本或 JSON `{"cmd": ...}`：`save`、`discard`、`pause`、`resume`、`stop`（保存并暂停） |

> 录制节点还支持在交互终端里按键：`S` 保存当前 episode、`D` 丢弃、`P` 暂停/继续、`Q` 保存并退出（`Ctrl+C` 也会先保存当前 episode）。

### 发布话题

| 话题（中文含义） | 消息类型 | 频率 | 说明 |
|---|---|---|---|
| `/data_recorder/status`（录制状态 JSON） | `std_msgs/String` | 1 Hz | `recording`、`buffered_frames`、`total_episodes`、`total_frames`、`dataset_root`、`repo_id`、`task`、`has_observation`、`has_image`、`last_message` 等 |

### 主要参数（`ros2_ws/src/folding_teleop/config/data_recorder.yaml`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `record_rate` | `10.0` | 帧率 Hz（LeRobot fps 取整；建议 ≤ 仿真 `camera_fps` 以保证每帧图像新鲜） |
| `min_episode_frames` | `10` | 短于此帧数的 episode 自动丢弃 |
| `max_episode_frames` | `300` | 缓冲帧数达到此值自动保存当前 episode（防止长时间忘记按 R 导致超大 episode 编码卡顿；0 = 不限制） |
| `save_on_reset` | `true` | 收到 `/sim/reset` 时自动保存当前 episode |
| `recording_enabled` | `true` | 启动后是否立即录制 |
| `reset_grace` | `0.15` | 重置后忽略旧消息的秒数 |
| `task` | `"fold the t-shirt"` | 写入 LeRobot `tasks` 的默认/回退任务描述 |
| `use_garment_task` | `true` | true 时按 `/sim/cloth_state` 的当前衣服自动选择 task（`fold the towel`、`fold the pants` 等），同一数据集可含多个 task |
| `repo_id` | `"local/dual_arm_folding"` | LeRobot `repo_id`（写入元数据） |
| `dataset_root` | `"datasets/dual_arm_folding_3cam"` | 数据集目录（相对路径基于项目根目录；空则 `~/桌面/robot/datasets/<repo_id 名称>`）；旧单相机数据集不能直接 resume 到三相机 schema |
| `robot_type` | `"rm65_dual_arm"` | 写入元数据 |
| `use_videos` | `true` | true 存 MP4 视频；false 存 PNG 图像序列 |
| `image_key` | `"head"` | 头部 LeRobot 图像特征名：`observation.images.<image_key>` |
| `wrist_cameras` | `true` | 同时录制左右腕部相机（两个额外视频特征） |
| `left_wrist_image_key` / `right_wrist_image_key` | `"left_wrist"` / `"right_wrist"` | 腕部图像特征名：`observation.images.<key>` |
| `worker_python` | `""` | 空则自动查找 `.venv-lerobot/bin/python` |
| `joint_lower_limits` / `joint_upper_limits` | 见 yaml | 臂关节动作归一化用的限位（与 `arm_controller.yaml` 一致） |

数据集目录已存在且含 `meta/info.json` 时会自动 `resume` 继续追加 episode；目录非空但不是 LeRobot 数据集会报错，避免误覆盖。

---

## 7. policy_node（策略推理节点，LeRobot 推理桥）

**作用**：加载 LeRobot 训练好的 checkpoint，在仿真/真机里闭环运行策略。和 `sim_robot_node` / `data_recorder_node` 一样采用主从进程架构：ROS 节点（Python 3.10）负责话题和动作换算，`lerobot_policy_worker.py` 子进程（`.venv-lerobot` Python 3.12 + torch/LeRobot）负责加载 checkpoint、运行训练时保存的 pre/post processor（归一化、反归一化等）和 `policy.select_action`；对于 ACT/Diffusion 这类 chunk 策略，动作队列由 policy 内部维护，节点每个控制周期取一个动作（默认 10 Hz，与数据集 fps 一致）。

**实现文件**：`ros2_ws/src/folding_teleop/folding_teleop/policy_node.py`（+ `lerobot_policy_worker.py` + `garment_tasks.py`）
**启动命令**：`ros2 launch folding_teleop policy.launch.py checkpoint:=<输出目录或 pretrained_model 目录> device:=cuda`

> **注意**：策略模式不要同时运行 `vr_bridge_node`、`vr_retarget_node`、`arm_controller_node`（它们会发布同一组关节/夹爪话题）。只启动 `sim_robot_node`（或真机驱动）+ `policy_node`。

### 订阅话题

| 话题（中文含义） | 消息类型 | 来自 | 说明 |
|---|---|---|---|
| `/sim/observation`（仿真观测向量） | `std_msgs/Float32MultiArray` | `sim_robot_node` | 64 维观测 → `observation.state` |
| `/camera/color/image_raw`（相机图像） | `sensor_msgs/Image` | `sim_robot_node` | 头部相机 RGB → `observation.images.head`（`image_key` 可配） |
| `/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`（腕部相机图像） | `sensor_msgs/Image` | `sim_robot_node` | 腕部相机 RGB → `observation.images.left_wrist` / `right_wrist`；节点只订阅 checkpoint 实际要求的相机特征 |
| `/sim/cloth_state`（衣物状态 JSON） | `std_msgs/String` | `sim_robot_node` | 取 `garment` 生成 task（VLA 用；ACT/Diffusion 忽略） |
| `/joint_states`（关节状态） | `sensor_msgs/JointState` | `sim_robot_node` | 首帧/限速参考用的当前臂关节角 |
| `/sim/reset`（仿真重置） | `std_msgs/String` | 外部/模拟 VR 桥 | 清空策略动作队列、丢弃旧缓存，等待重置后的新观测/图像 |
| `/policy/command`（策略命令） | `std_msgs/String` | 外部/终端 | `pause` / `resume` / `reset` / `stop`（或 JSON `{"cmd": ...}`）；交互终端 `P` 暂停/继续、`R` 重置、`Q` 退出 |

### 发布话题

| 话题（中文含义） | 消息类型 | 频率 | 说明 |
|---|---|---|---|
| `/right_arm/joint_trajectory`（右臂关节轨迹） | `trajectory_msgs/JointTrajectory` | 10 Hz（= `control_rate`） | 单点关节位置目标（rad），由 policy action 反归一化 + 限速得到 |
| `/left_arm/joint_trajectory`（左臂关节轨迹） | `trajectory_msgs/JointTrajectory` | 10 Hz | 同上，左臂 |
| `/right_gripper/command`（右夹爪开合命令） | `std_msgs/Float32` | 10 Hz | `open = (1 - action) / 2`，1 开 0 闭 |
| `/left_gripper/command`（左夹爪开合命令） | `std_msgs/Float32` | 10 Hz | 同上，左夹爪 |
| `/policy/state`（策略推理状态 JSON） | `std_msgs/String` | 1 Hz | `loaded`、`policy_type`、`device`、`has_observation`/`has_image`、`action_count`、`infer_errors`、`last_infer_ms`、`queued_actions`、`last_action`、`task`、`garment`、`last_message` 等 |

### 动作换算（与录制数据/FoldingEnv 动作空间一致）

- `action[0:6]` 右臂、`action[6:12]` 左臂：`q = lower + (action + 1) / 2 * (upper - lower)`
- `action[12]` 右夹爪、`action[13]` 左夹爪：`open = (1 - action) / 2`
- 每帧相对上一目标（或实测 `/joint_states`）的变化量限制为 `max_joint_velocity / control_rate`（默认 1.5 rad/s / 10 Hz = 0.15 rad/帧），并裁剪到关节限位。

### 主要参数（`ros2_ws/src/folding_teleop/config/policy_node.yaml`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `checkpoint` | `outputs/act_folding/checkpoints/last/pretrained_model` | LeRobot checkpoint（相对路径基于项目根目录；也支持指向训练输出目录，自动找最新 step） |
| `device` | `"auto"` | `auto`（有 CUDA 用 CUDA）/ `cuda` / `cpu` |
| `control_rate` | `10.0` | 动作发布频率 Hz；应与录制数据集 fps 一致（chunk 动作时间步按此节奏消费） |
| `robot_type` | `"rm65_dual_arm"` | 传给 LeRobot 推理 pipeline |
| `enabled` | `true` | 启动后是否立即发布动作（false 以暂停状态启动） |
| `task` / `use_garment_task` | `"fold the t-shirt"` / `true` | VLA 任务描述 / 按 `/sim/cloth_state` 的 `garment` 自动生成 |
| `image_key` | `"head"` | 头部图像特征名 `observation.images.<image_key>`（必须与训练数据集一致） |
| `wrist_cameras` | `true` | 允许使用左右腕部相机话题（checkpoint 要求腕部特征时需要为 true） |
| `left_wrist_image_key` / `right_wrist_image_key` | `"left_wrist"` / `"right_wrist"` | 腕部图像特征名（与训练数据集一致） |
| `reset_grace` | `0.15` | `/sim/reset` 后等待新观测/图像的秒数 |
| `max_joint_velocity` | `1.5` | 关节目标变化限速 rad/s（0 关闭） |
| `joint_lower_limits` / `joint_upper_limits` | 见 yaml | 动作反归一化用限位（与录制/`FoldingEnv` 一致） |
| `worker_python` | `""` | 空则自动找 `.venv-lerobot/bin/python` |
| 话题名 | 见 yaml | observation/camera/cloth_state/joint_states/reset/command/status 及左右臂输出话题 |

---

## 8. 话题总览表

| 话题（中文含义） | 类型 | 发布者（中文） | 订阅者（中文） |
|---|---|---|---|
| `/vr/left_controller/pose`（左手柄位姿） | `geometry_msgs/PoseStamped` | vr_bridge_node（VR 桥接节点，多后端） | vr_retarget_node（VR 重定向节点） |
| `/vr/right_controller/pose`（右手柄位姿） | `geometry_msgs/PoseStamped` | vr_bridge_node（VR 桥接节点，多后端） | vr_retarget_node（VR 重定向节点） |
| `/vr/inputs`（VR 输入 JSON） | `std_msgs/String` | vr_bridge_node（VR 桥接节点，多后端） | vr_retarget_node（VR 重定向节点） |
| `/vr/status`（VR 追踪状态） | `std_msgs/String` | vr_bridge_node（VR 桥接节点，多后端） | vr_retarget_node（VR 重定向节点） |
| `/right_arm/target_pose`（右臂 TCP 目标位姿） | `geometry_msgs/PoseStamped` | vr_retarget_node（VR 重定向节点） | right_arm_controller（右臂控制器） |
| `/left_arm/target_pose`（左臂 TCP 目标位姿） | `geometry_msgs/PoseStamped` | vr_retarget_node（VR 重定向节点） | left_arm_controller（左臂控制器） |
| `/right_arm/joint_trajectory`（右臂关节轨迹） | `trajectory_msgs/JointTrajectory` | right_arm_controller（右臂控制器）或 policy_node（策略推理节点） | sim_robot_node（仿真桥节点） |
| `/left_arm/joint_trajectory`（左臂关节轨迹） | `trajectory_msgs/JointTrajectory` | left_arm_controller（左臂控制器）或 policy_node（策略推理节点） | sim_robot_node（仿真桥节点） |
| `/right_arm/status`（右臂执行状态） | `std_msgs/String` | right_arm_controller（右臂控制器） | 外部监控/调试 |
| `/left_arm/status`（左臂执行状态） | `std_msgs/String` | left_arm_controller（左臂控制器） | 外部监控/调试 |
| `/right_gripper/command`（右夹爪开合命令） | `std_msgs/Float32` | vr_retarget_node（VR 重定向节点）或 policy_node（策略推理节点） | sim_robot_node（仿真桥节点） |
| `/left_gripper/command`（左夹爪开合命令） | `std_msgs/Float32` | vr_retarget_node（VR 重定向节点）或 policy_node（策略推理节点） | sim_robot_node（仿真桥节点） |
| `/joint_states`（机器人关节状态） | `sensor_msgs/JointState` | sim_robot_node（仿真桥节点） | vr_retarget_node（VR 重定向节点）、arm_controller_node（机械臂执行节点）、data_recorder_node（数据录制节点） |
| `/sim/cloth_state`（衣物状态） | `std_msgs/String` | sim_robot_node（仿真桥节点） | 外部监控 / 后续 policy_node（策略推理节点） |
| `/sim/status`（仿真状态） | `std_msgs/String` | sim_robot_node（仿真桥节点） | 外部监控 |
| `/sim/observation`（仿真观测向量） | `std_msgs/Float32MultiArray` | sim_robot_node（仿真桥节点） | 后续 policy_node（策略推理节点）、data_recorder_node（数据录制节点） |
| `/camera/color/image_raw`（相机彩色图像） | `sensor_msgs/Image` | sim_robot_node（仿真桥节点） | policy_node（策略推理节点）、data_recorder_node（数据录制节点） |
| `/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`（腕部相机图像） | `sensor_msgs/Image` | sim_robot_node（仿真桥节点） | policy_node（策略推理节点）、data_recorder_node（数据录制节点） |
| `/sim/reset`（仿真重置） | `std_msgs/String` | 外部/重置脚本 | sim_robot_node（仿真桥节点）、vr_retarget_node（VR 重定向节点）、data_recorder_node（数据录制节点）、policy_node（策略推理节点） |
| `/teleop/state`（遥操作状态） | `std_msgs/String` | vr_retarget_node（VR 重定向节点） | 外部监控 |
| `/data_recorder/command`（录制命令） | `std_msgs/String` | 外部脚本/终端 | data_recorder_node（数据录制节点） |
| `/data_recorder/status`（录制状态 JSON） | `std_msgs/String` | data_recorder_node（数据录制节点） | 外部监控 |
| `/policy/command`（策略命令） | `std_msgs/String` | 外部脚本/终端 | policy_node（策略推理节点） |
| `/policy/state`（策略推理状态 JSON） | `std_msgs/String` | policy_node（策略推理节点） | 外部监控 |

---

## 9. 外部与后续节点

| 节点（中文含义） | 状态 | 订阅（中文） | 发布（中文） | 作用 |
|---|---|---|---|---|
| `data_replay_node`（数据回放节点） | 规划/未实现 | 数据集文件（离线读取） | 动作/重置话题 | 回放已录制 episode 验证数据 |
| `real_robot_node`（真机驱动节点） | 规划/未实现 | `/right_arm/joint_trajectory`、`/left_arm/joint_trajectory`、`/right_gripper/command`、`/left_gripper/command`、重置话题 | `/joint_states`（`right_arm_joint_1..6`、`left_arm_joint_1..6` 等） | 通过 RealMan SDK/通信接口控制真机 RM65-B-V 双臂和夹爪，接口与 `sim_robot_node` 对齐；含安全限位/使能/急停/看门狗 |
| 真机相机节点（驱动/相机发布） | 规划/未实现 | 真机相机驱动 | `/camera/color/image_raw`、`/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw` | 发布真机头部/左右腕部相机 RGB 图像；也可直接使用相机厂商 ROS 驱动（按需改话题名） |
| `mock_vr_bridge_node`（模拟 VR 桥接节点） | 已实现（`folding_teleop`，`vr_bridge_node` 的 mock 后端兼容入口） | 终端键盘/标准输入字节 | 与 `vr_bridge_node`（mock 后端）相同：`/vr/left_controller/pose`、`/vr/right_controller/pose`、`/vr/inputs`、`/vr/status`、`/sim/reset`（按 R 键） | 等价于 `vr_bridge_node` + `backend:=mock`，保留旧启动命令；按键：WASD/QE 移左手柄、IJKL/UO 移右手柄、G/H 切换左/右 clutch、Z/X 切换左/右夹爪、T/V 左腕俯仰、Y/N 右腕俯仰、R 重置 |

---

## 10. 启动与运行顺序（参考）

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
# 4. VR 桥接节点（按设备选择后端，发布 /vr/* 话题）
#    无硬件键盘测试：
ros2 launch folding_teleop vr_bridge.launch.py backend:=mock
#    真实设备示例：SteamVR 手柄 / Linux 游戏手柄 / 通用 UDP
ros2 launch folding_teleop vr_bridge.launch.py backend:=openvr
ros2 launch folding_teleop vr_bridge.launch.py backend:=gamepad
ros2 launch folding_teleop vr_bridge.launch.py backend:=udp
#    也可直接用 ros2 run（参数见 vr_bridge.yaml）：
#    ros2 run folding_teleop vr_bridge_node --ros-args \
#      --params-file install/folding_teleop/share/folding_teleop/config/vr_bridge.yaml \
#      -p backend:=openvr
# 5. 数据录制节点（LeRobot 格式；仿真需开相机）
ros2 launch folding_teleop data_recorder.launch.py
# 6. 策略推理模式（训练后评估；不要同时启动 vr_bridge/vr_retarget/arm_controller）
ros2 launch folding_teleop policy.launch.py \
  checkpoint:=outputs/act_folding/checkpoints/last/pretrained_model
```

---

## 11. 关于摄像头（三路相机：头部 + 左右腕部）

当前仿真提供三路相机：头部相机已加高并更向下俯视（解决搬运测试时画面太低、桌面目标区域被夹爪/桌面边缘挡住的问题），左右腕部相机挂在模型已有的相机连杆上：

1. **`robot.xml`**：
   - 头部 `head_camera` 改为装在躯干上方加高支架上：躯干局部 `pos="0.12 0 0.80"`（世界约 x=0.12, z=1.92），俯仰约 72° 向下（`xyaxes="0 -1 0 0.951057 0 0.309017"`），`fovy=48`；同步移动了 `head_camera_post`/`head_camera_body` 视觉 geom。
   - 模型原有 `right_camera_link` / `left_camera_link`（属于 `*_camera_rolink`，带 `*_camera_joint` 转动关节）内新增 `<camera name="right_wrist_camera" ...>`、`<camera name="left_wrist_camera" ...>`（局部 `pos="0 0 0.021" quat="0 0 1 0" fovy="70"`）。
   - `ready` 关键帧把两个 `*_camera_joint` 设为 `0.8` rad（约 46°），腕部相机在 ready 姿态下能同时看到夹爪指尖与桌面/衣物；`home` 关键帧保持 0。
   - 渲染时隐藏 debug `grasp_site`（红色球标记），避免遮挡腕部画面。
2. **`folding_env.py`**：`FoldingEnv(..., render_camera="head_camera", extra_render_cameras=[...])` 支持多相机，`render()` 仍返回主相机，`render_all()` 返回 `{camera_name: HxWx3 rgb}`；`robot.xml` 中若相机名不存在会报错。
3. **`folding_sim`（`sim_worker.py` + `sim_robot_node.py` + `folding_sim.yaml`）**：
   - `wrist_cameras: true`（默认）：worker 一次渲染三路，返回 `images` 列表 + 拼接的 RGB payload（仍保留首路 `image` 字段兼容）；节点发布 `/camera/color/image_raw`（头部）、`/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`（`frame_id` 为相机名）；`wrist_cameras:=false` 仅发头部。
   - 头部用 `image_width/height`（默认 640×480），腕部用 `wrist_image_width/height`（默认 320×240，降低带宽和 rqt 显示延迟）；相机按控制步数固定节拍渲染（30 Hz 控制 / 3 = 10 Hz），帧间隔均匀，避免 wall-clock 调度导致的忽快忽慢。
   - MuJoCo 渲染支持按相机不同分辨率（`extra_camera_sizes`）；worker/节点仍把多路图像放在同一次响应中发布。
   - 仿真发布 `Image.data` 使用 `array.array('B')` 赋值（避免 rclpy 逐字节转换导致 3 路图像发布拖慢仿真，实测三路相机 + viewer 下 RTF ≈ 1.0）。
4. **`data_recorder_node` / `lerobot_worker.py`**：
   - 录制头部 `image_key`（默认 `head`）及 `wrist_cameras=true` 时的 `left_wrist` / `right_wrist`，LeRobot 数据集特征为 `observation.images.head`、`observation.images.left_wrist`、`observation.images.right_wrist`（每条相机一段 mp4），每帧需要三路图像都属于最新才记录。
   - 新 schema 与旧单相机数据集不兼容；默认 `dataset_root` 改为 `datasets/dual_arm_folding_3cam`，旧目录保留但不要混用。注意：头部相机视角和默认腕部分辨率（320×240）已更新，旧的三相机数据集（头部旧视角或腕部 640×480）不能直接 resume 到新数据集；需要新目录重新录制（或在 yaml 里把 `wrist_image_width/height` 设为 640/480 以匹配旧腕部尺寸，但头部视角仍不同）。
5. **`policy_node` / `lerobot_policy_worker.py`**：
   - 启动时读取 checkpoint 的 `image_features`，自动订阅所需相机话题（单相机 checkpoint 只订阅头部；三相机 checkpoint 订阅三路），worker 一次接收所有图像并一起送入 LeRobot preprocessor/policy；若 checkpoint 需要腕部但 `wrist_cameras=false` 或话题缺失会启动报错并提示。
   - 训练数据集有三路视频时，ACT/Diffusion 会为每路相机建视觉编码器；推理分辨率可与训练不同（LeRobot preprocessor 自动处理/缩放到模型输入尺寸）。
6. **查看画面**：MuJoCo 窗口显示头部相机；左右腕部可用 rqt 查看：
   ```bash
   ros2 run rqt_image_view rqt_image_view /camera/left_wrist/image_raw
   ros2 run rqt_image_view rqt_image_view /camera/right_wrist/image_raw
   ```

以后接**真机摄像头**时：在真机相机驱动中发布到上述三个话题（或修改 yaml 里 `camera_topic` / `left_wrist_camera_topic` / `right_wrist_camera_topic` 与对应 `image_key`）；若真机只装部分相机，可在录制/推理 yaml 把 `wrist_cameras` 设为 `false`，并用只含对应图像特征的数据集重新训练。

---

## 12. 真机控制缺失说明（当前尚未实现的部分）

目前仓库里只有 `folding_sim`（仿真）、`folding_control`（IK）和 `folding_teleop`（VR 桥、重定向、数据录制、策略推理）。**链路的末端一直是 `sim_robot_node`**：`arm_controller_node` 和 `policy_node` 只是发布抽象的 `/right_arm/joint_trajectory`、`/left_arm/joint_trajectory`、`/<arm>_gripper/command`，真正消费这些话题、控制机械臂的只有仿真桥，**还没有任何 RealMan RM65-B-V 真机驱动/控制节点**。

要接真机还需要补：

1. **`real_robot_node`（真机驱动节点）**：和 `sim_robot_node` 保持同一套接口，订阅左右臂 `joint_trajectory`、左右夹爪命令、重置；通过 RealMan SDK/通信接口（网口/CAN，看实际方式）控制 RM65-B-V 和夹爪；发布 `/joint_states`（关节名与 `right_arm_joint_1..6`、`left_arm_joint_1..6` 对齐，给 `arm_controller_node`、`vr_retarget_node` 和策略节点用）。可按后端/适配层设计，方便接不同驱动库。
2. **真机相机节点**（或接已有相机驱动）：发布头部与左右腕部相机话题（默认 `/camera/color/image_raw`、`/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`），给录制和策略推理用；只装部分相机时需调整 `wrist_cameras` 并重录数据集。
3. **安全部分**：急停、关节限位/速度限制、通信看门狗（命令超时就保持/停止）、上电回零/使能流程；真机首次测试要低速低力矩。
4. **观测空间对不上（关键差异）**：目前 `FoldingEnv` 的 64 维 `observation.state` 里包含 8 个布料关键点（仿真真值），真机上没有这些；`/sim/reset`、`/sim/observation`、`/sim/cloth_state` 也都是仿真特有话题。若要把策略直接搬到真机：
   - 真机只能提供相机图像 + 关节/夹爪状态；
   - 要么真机侧增加一个视觉估计节点补出布料关键点，要么训练时改用“只有相机 + 机器人自身状态”的观测（与真机一致的 schema）另录数据集/重训策略；
   - 真机数据录制也要用真机版的观测话题，不能直接复用只认 `/sim/observation` 的录制配置（除非做适配）。
5. **真机数据采集**：VR 遥操作链路本身（`vr_bridge_node` → `vr_retarget_node` → `arm_controller_node` → `real_robot_node`）可以复用，`data_recorder_node` 的真机观测源需要适配。

建议顺序：当前仿真采集 + 训练 + 策略推理闭环已经就绪；接真机时先加 `real_robot_node`（以及相机节点/安全逻辑），再做真机观测适配和少量真机微调。

---

## 13. 双臂搬东西环境（CarryEnv / `carry_env.py`，双臂协同搬手提袋，左右侧向抓取）

`CarryEnv` 是比叠衣服简单的刚性物体搬运环境，并且需要**双臂协同**：一只带左右侧环形提手（有洞）的手提袋，两只夹爪**从左右两边往里**水平伸进提手洞夹住横杆，双臂一起抬起、搬到目标框放下。复用 `robot.xml` 的 RM65 双臂、桌子、三路相机；重置使用 `carry_ready` 关键帧：与 `ready` 同为竖直朝下的夹爪姿态，但整体抬高约 10 cm（TCP z≈1.25，指底 z≈1.245）以避开 12 cm 高的袋顶（z=1.14），避免初始夹爪与手提袋重叠/穿模；VR 手柄负责把夹爪转向左右内侧。

- **场景**：加载模板时删除布料 `flexcomp` 块，注入一只刚性手提袋 `carry_bag`（带 `freejoint`，约 9×34×12 cm；`carry_bag_body_geom`，默认质量 0.25 kg，随机 0.15–0.40 kg；顶部有深色袋口视觉 geom），**袋子外侧左右两面**各一个竖直环形提手（每侧 1 根横杆 `carry_bag_handle_*_bar_geom` + 2 根立柱 `carry_bag_handle_*_post_a/b_geom`；提手环在 x-z 平面、洞沿 y 朝外侧：左洞朝 +y、右洞朝 -y；袋口内部用深黑色 `carry_bag_opening_mat`，提手/横杆用独立彩色 `carry_bag_handle_mat`，默认橙色 `[0.85,0.55,0.18]`，域随机化时按与袋体错开的色相随机明快彩色，不会变黑）。横杆沿 x 方向 9×2×2.5 cm，中心 y=±0.18 m、z=1.20 m；两根立柱在 x=±0.039 m、厚 1.2 cm，形成宽 6.6 cm（x）、高 4.75 cm（z）的洞。提手 y=±0.18 位于袋子外侧表面（袋子半宽 0.17），同时避开竖直 `ready` 夹爪（y=±0.14）的扫掠范围，重置/静止时接触为 0。另有目标框边框 `target_bag_n/s/e/w`（纯视觉无碰撞）。默认袋子中心 (0.35, 0)，目标框中心 (0.42, 0)；`_update_target_markers()` 每次 reset 更新目标框。
- **重置与同步**：CarryEnv 在 XML 中注入 `<key name="carry_ready">`（两夹爪竖直朝下、张开，TCP 抬高到 z≈1.25），`_ready_key` 优先使用它；`vr_retarget_node` 启动后和每次 `/sim/reset` 后丢弃旧关节状态、等待重置后的 `/joint_states`，把目标位姿/R 同步到**实测机器人位姿**；`arm_controller_node` 重置时清空目标并等到真实 `/joint_states` 后才用实测关节做 IK 种子。无 `/joint_states` 时 retarget 2 s 后回退到竖直 `ready` 常量。
- **动作/观测**：动作 14 维与 `FoldingEnv` 一致；观测 64 维前 40 维相同，后 24 维为 8 个任务点：
  - 0 袋子中心 pos xyz；1 袋子 vel xyz；2 目标框中心 xyz；3 袋子本地 x 轴；4 袋子本地 y 轴；5 袋子 angvel xyz；6 左提手横杆中心 xyz；7 右提手横杆中心 xyz
- **夹爪姿态与插入**：用 VR 把夹爪转到水平朝内（左臂本地 z→世界 -y，右臂本地 z→世界 +y，本地 y→世界 +z），开放间隙 6.9 cm（z）、指垫宽 3.2 cm（x）、长 8.4 cm（沿夹爪轴）。先移到侧向预备位置左 (0.35,+0.24,1.20) / 右 (0.35,-0.24,1.20)，再沿 y 向内平移 8.6 cm 到 TCP 左 (0.35,+0.154,1.20) / 右 (0.35,-0.154,1.20)（横杆中心 + 0.026 m × 夹爪朝向），下指（z≈1.16）穿过侧面提手洞、上指（z≈1.24）在横杆上方，竖直闭合后闭合度约 0.65，下指直接托住袋子重量。横杆/袋体 contact 用 `solref="0.001 1"`。侧抓时从竖直 `ready` 转水平朝内需要同时改变指向和两指开合轴方向，建议在袋子上方外侧（y≈±0.30、z≈1.20–1.30）用 VR 自由转向并适当移动手腕中心，避免关节限位。
- **工作路径（已脚本化仿真验证）**：侧向预备位置 (0.35, ±0.24, 1.20) → 沿 y 向内 8.6 cm 插入 → 夹紧 → 抬高 6 cm → 前移到 x≈0.405（目标框中心 0.42，放下后 dx≈-0.020）→ 下降放桌 → 张开双爪 → 后退；`success=True`，插入过程袋子保持不动。侧向抓取时桌面高度臂展最远约 x≈0.41，因此目标框中心设为 0.42。
- **成功/奖励**：袋子中心 `|dx|≤0.025, |dy|≤0.030`、高度在静止高度 ±0.015 m、线速度≤0.08 m/s、角速度≤0.8 rad/s、倾角≤0.20 rad、yaw≤0.25 rad、双夹爪松开（闭合度≤0.25），且此前触发“双爪闭合 + 袋子抬离桌面 ≥4.5 cm、倾角≤0.30 rad”的里程碑；奖励 `progress = exp(-0.5*(dxy/0.07)^2)*(0.70+0.20*rest_score+0.10*upright_score)`，`success_bonus=20`，默认 `max_episode_steps=1000`。
- **随机化**：`randomize` 起点 x∈[0.340,0.360]、y∈[-0.012,0.012]、yaw∈[-0.015,0.015]，目标 x∈[0.410,0.425]、y∈[-0.012,0.012]（距离 ≥6 cm）；`domain_randomization` 随机袋子/目标/提手/桌面/地面颜色、光照、头部相机抖动、质量/摩擦、桌面摩擦（每次 reset 重建模型）。
- **键盘控制**：左手 `WASD/QE` 控左臂、右手 `IJKL/UO` 控右臂，`G/Z` 左 clutch/夹爪、`H/X` 右 clutch/夹爪；mock 的 `T/V`（左腕俯仰）、`Y/N`（右腕俯仰）可把夹爪绕世界 y 轴前后倾斜（`pitch_speed=1.5 rad/s`），但当前没有左右偏航键，无法用键盘直接转到 ±y 侧向；侧向抓取转向请用 VR 后端。`R` 重置时俯仰归零并回到竖直 `carry_ready`。
- **ROS 桥**：`sim_worker.py --env-type carry` / `sim_robot_node` 参数 `env_type: "carry"`；`carry_sim.yaml` 与 `carry_sim.launch.py`（`max_episode_steps=1000`、三路相机 10 Hz）。`/sim/cloth_state` 与 `/sim/status` 提供 `env_type`、`task`、`progress`、`bag`（`pos/vel/target/distance/dx/dy/dz/tilt/yaw/in_zone/released/gripper_closure/lifted_with_both_arms/score`）。
- **录制**：`data_recorder_node` 自动写 `task="carry the tote bag to the target zone"`；`lerobot_worker.py` 的 `state_layout=carry` 后 24 维名称为 `bag_pos_*`、`bag_vel_*`、`bag_target_*`、`bag_axis_x_*`、`bag_axis_y_*`、`bag_angvel_*`、`left_handle_pos_*`、`right_handle_pos_*`；校验 shape/names，不允许 folding/carry 混写到同一 `dataset_root`（建议 `datasets/dual_arm_carry`、`repo_id=local/dual_arm_carry`）。
- **策略**：`policy_node` 从 cloth_state 读取 `task`；64 维 state / 14 维 action 及多相机推理逻辑不变；记录/训练从竖直 `carry_ready` 初始姿态开始。
