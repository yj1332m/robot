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

可选：让终端长按按键响应更快（降低按键重复延迟）：

```bash
xset r rate 200 30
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
- 会弹出 `MuJoCo : dual_arm_folding_env` 窗口（自由相机：左键旋转、右键平移、滚轮缩放）。
- 不需要窗口就把 `-p show_viewer:=true` 去掉；想看俯视相机可把 `-p publish_camera:=false` 改成 `true`（会略慢）。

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

## 终端 4：模拟 VR 桥（`mock_vr_bridge_node`，键盘控制）

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run folding_teleop mock_vr_bridge_node
```

- 必须在这个**交互终端**里直接按键（先鼠标点一下窗口让它获得焦点）。
- 启动会打印按键说明。

### 按键说明

| 按键 | 作用 |
|---|---|
| `G` | 切换右 clutch（握持键：按下才跟随，再按一次松开） |
| `H` | 切换左 clutch |
| `W` / `S` | 右手柄 前 / 后（机器人 +x / -x） |
| `A` / `D` | 右手柄 左 / 右（+y / -y） |
| `Q` / `E` | 右手柄 上 / 下（+z / -z） |
| `I` / `K` | 左手柄 前 / 后 |
| `J` / `L` | 左手柄 左 / 右 |
| `U` / `O` | 左手柄 上 / 下 |
| `Z` | 切换右夹爪（闭合 ↔ 张开） |
| `X` | 切换左夹爪 |
| `R` | 重置仿真（`/sim/reset`）并松开 clutch |
| `Ctrl+C` | 退出 |

> 可选参数：`-p move_speed:=0.2` 调快移动速度（默认 0.12 m/s），`-p publish_rate:=30.0` 发布频率。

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

看俯视相机画面（需要终端 1 把 `publish_camera` 设为 `true`）：

```bash
cd ~/桌面/robot/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run rqt_image_view rqt_image_view /camera/color/image_raw
```

---

## 测试顺序建议

1. 依次启动终端 1、2、3、4，等 1~2 秒。
2. 在终端 4 先按一次 **`R`** 重置仿真（双臂回 ready、布料重新摆放）。
3. 按 **`G`** 抓住右 clutch → 按 `W/A/S/D/Q/E` 移动右手柄，看窗口里右臂跟随；终端 5 的 `/right_arm/status` 应在 `moving` 和 `reached` 之间切换。
4. 按 **`Z`** 测试右夹爪闭合/张开。
5. 按 **`H`** 抓住左 clutch → `I/J/K/L/U/O` 测试左臂；**`X`** 测试左夹爪。
6. 再按 `G`/`H` 松开 clutch，机器人停止跟随并保持当前位置。

---

## 关闭

在每个终端里按 `Ctrl+C`（先关终端 4，再关终端 2/3/1）。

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
- **相机开启后仿真变慢**：相机默认 5 Hz，可用 `-p publish_camera:=false` 关闭。
