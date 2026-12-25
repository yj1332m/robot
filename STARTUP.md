# 启动步骤（终端操作手册）

> 所有终端的工作目录都是 `~/桌面/robot/ros2_ws`。
> 如果之前已经开着旧节点，先在那些终端里全部 `Ctrl+C` 停掉。

---

## 第 0 步：编译（任意终端执行一次）

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

可选：让终端长按按键响应更快（降低按键重复延迟；键盘模拟 VR 时强烈建议执行）：

```bash
xset r rate 150 50
```

---

## 终端 1：仿真节点（`sim_robot_node`，带 MuJoCo 实时窗口）

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run folding_sim sim_robot_node --ros-args \
  --params-file install/folding_sim/share/folding_sim/config/folding_sim.yaml \
  -p publish_camera:=false -p show_viewer:=true
```

- 正常输出：
  ```
  [sim_robot_node]: sim_robot_node ready: MuJoCo 4.2.0 ...
  [sim_robot_node]: reset (startup): episode=1 ...
  ```
- 会弹出 `MuJoCo : dual_arm_folding_env` 窗口，默认显示**头部相机 `head_camera` 视角**（与录制进数据集的画面一致）；想用自由观察相机（左键旋转、右键平移、滚轮缩放）加 `-p viewer_camera:=free`。同时开窗口和相机渲染会自动用 GLFW 渲染。
- 仿真同时发布三路相机：头部 `/camera/color/image_raw`（640×480，相机已抬高俯视，完整看到抓取/放置区域）和左右腕部 `/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`（320×240，降低带宽和延迟；挂在模型原有 `left_camera_link`/`right_camera_link` 上，`ready` 姿态下相机关节 0.8 rad；加 `-p wrist_cameras:=false` 可只发头部；可用 `wrist_image_width`/`wrist_image_height` 调整）。三路相机按 10 Hz 固定节拍同步发布。
- 默认每次重置会随机换衣服（t恤/长袖/卫衣/毛巾/裤子/小t恤）并随机化颜色纹理、光照、摩擦/刚度等（`garment:=random`、`domain_randomization:=true`）；想固定单一衣服可加 `-p garment:=tshirt -p domain_randomization:=false`。
- 不需要窗口就把 `-p show_viewer:=true` 去掉；相机图像默认来自仿真头部相机 `head_camera`（`publish_camera` 默认 true，关掉可加快仿真实时率；想切回俯视相机加 `-p camera_name:=overhead_camera`；窗口视角可用 `-p viewer_camera:=free` 切回自由相机）。

---

## 终端 2：VR 重定向节点（`vr_retarget_node`）

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run folding_teleop vr_retarget_node --ros-args \
  --params-file install/folding_teleop/share/folding_teleop/config/vr_retarget.yaml
```

- 正常输出：
  ```
  [vr_retarget_node]: vr_retarget_node ready: rate=30.0 Hz, scale=1.00, ...
  ```

---

## 终端 3：左右臂 IK 执行节点（`arm_controller_node`）

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch folding_control arm_controllers.launch.py
```

- 正常输出包含左右两个控制器：
  ```
  [right_arm_controller]: arm_controller_node ready: arm=right ...
  [left_arm_controller]: arm_controller_node ready: arm=left ...
  ```
- 随后会打印 `reached`，表示双臂保持 ready 姿态。

---

## 终端 4：VR 桥接节点（`vr_bridge_node`，按设备选择后端）

所有后端都发布相同的 `/vr/*` 话题，用 `backend:=...` 选择设备对应的后端：

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

# 无硬件：键盘模拟（默认 mock 后端，也可继续用 ros2 run folding_teleop mock_vr_bridge_node）
ros2 launch folding_teleop vr_bridge.launch.py backend:=mock

# SteamVR / OpenVR 手柄（HTC Vive、Valve Index；Quest/Pico 先用 SteamVR 串流）
#   需要：pip install openvr，并先启动 SteamVR
ros2 launch folding_teleop vr_bridge.launch.py backend:=openvr

# Linux 游戏手柄（Xbox / PlayStation / Switch Pro，设备 /dev/input/js0）
ros2 launch folding_teleop vr_bridge.launch.py backend:=gamepad

# 通用 UDP JSON 数据源（自研 App / WebXR / 手机，默认监听 0.0.0.0:8765）
ros2 launch folding_teleop vr_bridge.launch.py backend:=udp
```

- 参数文件：`install/folding_teleop/share/folding_teleop/config/vr_bridge.yaml`（包含所有后端参数，如 `gamepad_device`、`gamepad_*` 轴映射、`udp_port` 等）。
- 也可用 `ros2 run` 覆盖单个参数，例如：
  ```bash
  ros2 run folding_teleop vr_bridge_node --ros-args \
    --params-file install/folding_teleop/share/folding_teleop/config/vr_bridge.yaml \
    -p backend:=gamepad -p gamepad_device:=/dev/input/js0
  ```
- `mock` 后端必须在这个**交互终端**里直接按键（先鼠标点一下窗口让它获得焦点），启动会打印按键说明。

### mock 后端按键说明

| 按键 | 作用 |
|---|---|
| `G` | 切换左 clutch（握持键：按下才跟随，再按一次松开） |
| `H` | 切换右 clutch |
| `T` / `V` | 左腕俯仰：`T` 前倾（从朝下转到水平朝前），`V` 后仰回正（按住 1.5 rad/s） |
| `Y` / `N` | 右腕俯仰：`Y` 前倾，`N` 后仰回正 |
| `W` / `S` | 左手柄 前 / 后（机器人 +x / -x） |
| `A` / `D` | 左手柄 左 / 右（+y / -y） |
| `Q` / `E` | 左手柄 上 / 下（+z / -z） |
| `I` / `K` | 右手柄 前 / 后 |
| `J` / `L` | 右手柄 左 / 右 |
| `U` / `O` | 右手柄 上 / 下 |
| `Z` | 切换左夹爪（闭合 ↔ 张开） |
| `X` | 切换右夹爪 |
| `R` | 重置仿真（`/sim/reset`）、松开 clutch 并把手腕俯仰归零 |
| `Ctrl+C` | 退出 |

### gamepad 后端默认按键说明

| 输入 | 作用 |
|---|---|
| 左摇杆 | 移动左臂（水平面） |
| 右摇杆 | 移动右臂（水平面） |
| 十字键 上 / 下 | 两臂向上 / 向下（z） |
| LB / RB（按键 4 / 5） | 左 / 右 clutch |
| LT / RT（轴 4 / 5） | 左 / 右夹爪 |

> 其它手柄若轴/按键编号不同，可在 `vr_bridge.yaml` 里改 `gamepad_*` 参数（或命令行 `-p gamepad_grip_buttons:="[4, 5]"` 等）。
> mock 后端可选参数：`-p move_speed:=0.2` 调快移动速度（默认 0.12 m/s），`-p publish_rate:=30.0` 发布频率。

---

## 终端 5（可选）：观察状态

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 topic echo /right_arm/status
```

其他可选观测话题：

```bash
# 仿真整体状态（sim_time / rtf / 接触数 / 成功标志）
ros2 topic echo /sim/status

# 衣物状态（折叠进度 / 关键点 / TCP 位置）
ros2 topic echo /sim/cloth_state

# 遥操作状态（clutch / trigger / 目标位姿）
ros2 topic echo /teleop/state

# 64 维观测向量
ros2 topic echo /sim/observation
```

看相机画面（仿真头部 + 左右腕部相机；需要终端 1 把 `publish_camera` 设为 `true`）：

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run rqt_image_view rqt_image_view /camera/color/image_raw
# 另开窗口看左右腕部相机：
ros2 run rqt_image_view rqt_image_view /camera/left_wrist/image_raw
ros2 run rqt_image_view rqt_image_view /camera/right_wrist/image_raw
```
> 注意：头部相机已加高并更向下俯视，MuJoCo 仿真窗口仍显示头部视角；腕部相机默认 320×240 以降低延迟，适合确认夹爪指尖与物体的精确相对位置。

---

## 终端 6（录制数据时）：数据录制节点（`data_recorder_node`，LeRobot 格式）

录制前确认：
- 终端 1 的仿真**开启相机**：启动命令里 `publish_camera:=true`（默认就是 true），并把 `camera_fps` 设成不小于 `record_rate`（默认 10 Hz），例如：
  ```bash
  ros2 run folding_sim sim_robot_node --ros-args \
    --params-file install/folding_sim/share/folding_sim/config/folding_sim.yaml \
    -p publish_camera:=true -p camera_fps:=10.0 -p show_viewer:=true
  ```
- 已安装 `.venv-lerobot`（仓库目录下已有；若没有，按 README “数据录制节点”一节用 `uv` 安装 `lerobot[dataset]`）。

启动录制节点（独立交互终端，方便按键）：

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch folding_teleop data_recorder.launch.py
# 可选：指定数据集目录（默认 ~/桌面/robot/datasets/dual_arm_folding_3cam）
# 注意：旧单相机数据集（dual_arm_folding_dr / dual_arm_folding_keyboard）不含腕部相机特征，不能直接 resume，请用新目录
# ros2 launch folding_teleop data_recorder.launch.py dataset_root:=/home/user/data/folding
```

- 正常输出会显示 `data_recorder_node ready: rate=10.0 Hz, repo_id=local/dual_arm_folding, root=...`。
- 录制流程：每次在终端 4 按 `R`（发布 `/sim/reset`）时，录制节点会先把上一段 episode 编码保存进 LeRobot 数据集，然后清空缓存开始新 episode；太短的（<10 帧）自动丢弃。
- 录制节点终端按键：

| 按键 | 作用 |
|---|---|
| `S` | 保存当前 episode（不等 reset） |
| `D` | 丢弃当前 episode |
| `P` | 暂停 / 继续录制 |
| `Q` / `Ctrl+C` | 保存当前 episode 并退出（退出时会 `finalize()` 写完整元数据） |

- 也可以用话题控制：
  ```bash
  ros2 topic pub --once /data_recorder/command std_msgs/msg/String "{data: save}"
  ros2 topic pub --once /data_recorder/command std_msgs/msg/String "{data: discard}"
  ros2 topic pub --once /data_recorder/command std_msgs/msg/String "{data: pause}"
  ros2 topic pub --once /data_recorder/command std_msgs/msg/String "{data: resume}"
  ```
- 查看录制状态：`ros2 topic echo /data_recorder/status`（`buffered_frames`、`total_episodes`、`total_frames`、`dataset_root` 等）。
- 数据集特征：`observation.state`（64 维，与 `FoldingEnv` 观测一致）、`observation.images.head`（头部仿真相机 480×640 视频）、`observation.images.left_wrist` / `observation.images.right_wrist`（左右腕部相机 240×320 视频，`wrist_cameras` 默认 true）、`action`（14 维，与 `FoldingEnv` 动作空间一致）。每条 episode 会写三路 mp4 视频。旧三相机数据集如果腕部是 640×480 或头部是旧视角，不能直接 resume 到新数据集，请用新目录。
- 录制时仿真默认会随机衣服与域随机化（颜色/纹理/光照/物理参数），所以每条 episode 的图像和任务多样性更丰富；LeRobot 的 `task` 字段会自动跟随当前衣服（如 `fold the towel`、`fold the pants`）。查看当前衣服可用 `ros2 topic echo --once /sim/cloth_state` 看 `garment`/`domain` 字段。

---

## 双臂协同搬手提袋（CarryEnv，替代叠衣服；终端 1 换启动命令即可）

叠衣服任务太难时可以先跑双臂协同搬手提袋：桌上有一只左右两侧带环形提手（有洞）的手提袋，重置到竖直朝下的 `carry_ready` 姿态（两夹爪张开悬在袋子上方，比叠衣服的 `ready` 抬高约 10 cm，避免碰到 12 cm 高的袋顶），之后用 VR 手柄把两只夹爪转到**水平朝内、上下张开**，从左右两边往中间伸进提手洞夹住横杆，一起把袋子抬起来搬到前方目标框内放下。动作/观测仍是 14 维 / 64 维，终端 2（VR/键盘桥）、3（retarget）、4/5（机械臂控制器）和终端 6（录制）/策略节点都不用改。

1. **终端 1 换成手提袋环境**：
   ```bash
   cd ~/桌面/robot/ros2_ws
   source /opt/ros/humble/setup.bash
   source install/setup.bash
   ros2 launch folding_sim carry_sim.launch.py \
     publish_camera:=true show_viewer:=true
   ```
   （等价于 `sim.launch.py env_type:=carry max_episode_steps:=1000`；窗口显示头部相机，左右腕部 rqt 窗口照旧。）
2. **操作步骤（初始姿态为竖直 `carry_ready`，侧向抓取需用 VR 转向）**：
   - 重置后两臂为竖直朝下的 `carry_ready` 姿态：两只夹爪张开悬在袋子上方（TCP 约 (0.28, ±0.14, 1.25)），袋子顶面 z=1.14，间隙约 10 cm 不重叠；袋子位于 (0.35, 0)，提手环在袋子外侧左右两面（y=±0.18，洞朝左右外侧）；
   - 终端 4 用 `ros2 launch folding_teleop vr_bridge.launch.py backend:=openvr`（或其它 VR 后端），握住双手 clutch 后，在袋子外侧上方把两只夹爪转到**水平朝内**（左臂指向 -y、右臂指向 +y，两指上下张开），并移到侧向预备位置：TCP 约 (0.35, ±0.24, 1.20)（可从袋子外侧 y≈±0.30、z≈1.20–1.30 的空旷位置边移动边转，避免关节限位）；
   - 按住 clutch 向中间平移约 8.6 cm，到 TCP (0.35, ±0.154, 1.20)：下指穿进左右两侧的提手洞、横杆位于上下两指之间（袋子不会被碰动）；
   - 按扳机（trigger）闭合双爪夹紧提手横杆；两手一起抬起约 6 cm、向前约 5.5 cm 到目标框上方，再下降约 6 cm 放回桌面；
   - 松开扳机张开双爪，后退离开；`/sim/status` 的 `success` 变 true（`/sim/cloth_state` 的 `bag` 字段显示位置/目标偏差/倾角/是否在框内/是否松开/`lifted_with_both_arms`）。按 `R` 重置仿真回到竖直 `carry_ready` 并松开 clutch。
   - 键盘 mock 目前只有俯仰键（`T/V` 左腕、`Y/N` 右腕，绕世界 y 轴倾斜），没有左右偏航键，不能直接转到 ±y 侧向；侧向抓取请用 VR 转向。
3. **录制搬运数据**：终端 6 用独立数据集目录（不要与叠衣服混用）：
   ```bash
   ros2 launch folding_teleop data_recorder.launch.py \
     dataset_root:=datasets/dual_arm_carry repo_id:=local/dual_arm_carry
   ```
   任务字符串自动为 `carry the tote bag to the target zone`；特征仍是三路相机 `observation.images.head/left_wrist/right_wrist` + `observation.state`(64, 后 24 维为袋子位置/速度/目标/朝向轴/角速度/左右提手位置) + `action`(14)。
4. **训练/推理**：训练把 `--dataset.root` 指向 `datasets/dual_arm_carry`、`--dataset.repo_id=local/dual_arm_carry`；推理时确保终端 1 是 carry 仿真 + `policy.launch.py checkpoint:=...` 即可（`task` 自动从仿真读取）。

---

## 策略推理模式（训练好模型后评估，替代终端 2/3/4）

> 策略模式下**只启动终端 1（仿真）+ 本节点**；不要启动 `vr_bridge_node`、`vr_retarget_node`、`arm_controller_node`（它们和策略节点发布相同的关节/夹爪话题，会冲突）。

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

# terminal 1 的仿真需要开相机（publish_camera:=true, camera_fps:=10.0 或更高）
# 启动策略推理节点（checkpoint 可指定 pretrained_model 目录或训练输出目录）：
ros2 launch folding_teleop policy.launch.py \
  checkpoint:=outputs/act_folding/checkpoints/last/pretrained_model \
  device:=cuda control_rate:=10.0
```

- 正常输出：`[policy_node]: policy_node ready: type=act device=cuda rate=10.0 Hz ...`
- 节点会订阅 `/sim/observation`、`/sim/cloth_state`、`/joint_states`、`/sim/reset`，并按 checkpoint 所需自动订阅 `/camera/color/image_raw` 和/或 `/camera/left_wrist/image_raw`、`/camera/right_wrist/image_raw`；按 10 Hz 发布 `/right_arm/joint_trajectory`、`/left_arm/joint_trajectory`、左右夹爪命令。若训练数据是三路相机，checkpoint 会要求三路图像（`wrist_cameras=true`，默认开启）；若报缺腕部话题，确认终端 1 的仿真 `wrist_cameras` 为 true 且 `publish_camera:=true`。
- 观察：`ros2 topic echo /policy/state`（`action_count`、`last_infer_ms`、`queued_actions`、`infer_errors`、`last_action` 等）。
- 控制：`ros2 topic pub --once /policy/command std_msgs/msg/String "{data: pause}"`（也支持 `resume` / `reset` / `stop`）；或在该终端按键 `P` 暂停/继续、`R` 重置策略状态、`Q` 退出。
- 每次发布 `/sim/reset`（或按 `R`）会清空策略动作队列并等待新观测/图像（`reset_grace`），开始新 episode。
- 训练命令见 `README.md` 的“训练（LeRobot CLI）”一节（需要 `.venv-lerobot` 里的 `lerobot[dataset,training]`）。

---

## 测试顺序建议

1. 依次启动终端 1、2、3、4（终端 4 按设备选 `backend`；无硬件就选 `mock`），等 1~2 秒。
2. 在终端 4 先按一次 **`R`** 重置仿真（双臂回 ready、布料重新摆放）。
3. 按 **`G`** 抓住左 clutch → 按 `W/A/S/D/Q/E` 移动左手柄，看窗口里左臂跟随；终端 5 的 `/left_arm/status` 应在 `moving` 和 `reached` 之间切换。
4. 按 **`Z`** 测试左夹爪闭合/张开。
5. 按 **`H`** 抓住右 clutch → `I/J/K/L/U/O` 测试右臂；**`X`** 测试右夹爪。
6. 再按 `G`/`H` 松开 clutch，机器人停止跟随并保持当前位置。
7. 录制数据时启动终端 6；按一次 `R` 开始新 episode，操作完成后按 `R`（自动保存并开始下一段），或按 `S` 保存；最后在终端 6 按 `Q` 保存退出。

---

## 关闭

在每个终端里按 `Ctrl+C`（录制时先关终端 6 让它保存当前 episode；策略模式关终端 2 策略节点；再关终端 4、2/3、1）。

如果终端 4 键盘模式异常（比如异常退出后按键无回显），在终端里执行：

```bash
reset
```

---

## 常见问题

- **没有仿真窗口**：确认终端 1 启动命令里有 `-p show_viewer:=true`（或 `ros2 launch folding_sim sim.launch.py publish_camera:=false show_viewer:=true`）。
- **窗口视角不能动**：已改为自由相机；需要重启终端 1 加载新代码。
- **按键没反应**：确认终端 4 是交互终端且有焦点；`clutch` 没按（`G`/`H`）时移动手柄不会驱动机械臂。
- **改了代码或拉了仓库后行为不对**：先在 `~/桌面/robot/ros2_ws` 执行 `colcon build --symlink-install`，并重启所有终端节点。
- **相机开启后仿真变慢**：三路相机默认 10 Hz（头部 640×480、腕部 320×240），可用 `-p camera_fps:=5`、`-p wrist_cameras:=false` 或 `-p publish_camera:=false` 降低负载。
