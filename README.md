<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="APS Calibration Suite · 四雷达动态联合标定与整车外参验收">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Ubuntu-22.04-c44518" alt="Ubuntu 22.04">
  <img src="https://img.shields.io/badge/ROS_2-Humble-245a99" alt="ROS 2 Humble">
  <img src="https://img.shields.io/badge/Python-3.10%2B-237296" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Tests-238-057969" alt="238 Tests">
  <img src="https://img.shields.io/badge/Dynamic-18--DoF_%2B_base__link-1553aa" alt="Dynamic 18-DoF + base_link">
</p>

<p align="center">
  <a href="#record">录包指令</a> · <a href="#setup">安装</a> · <a href="#collect">8 字采集</a> · <a href="#pipeline">架构</a> · <a href="#start">快速上手</a> · <a href="#rviz">RViz2 验收</a> · <a href="#delivery">交付</a> · <a href="https://github.com/libpet-co/aps_calibration_suite/tree/extrinsics"><strong>全车外参汇总 (<code>extrinsics</code>)</strong></a> · <a href="#gates">质量门禁</a> · <a href="#tree">目录</a>
</p>

**APS Calibration Suite** 为 APS 无人车提供「一包两标 + 四停复验」。用一个三面体靶标，录制一段 **60–120 秒的 8 字路线**，在起点、两次过靶和终点各停稳一次。动态段联合标定四雷达、IMU、`base_link` 和轮速内参，四段静止数据用于地面检查、传感器体检和靶标复验。

<a id="record"></a>

### 现场采集包指令（先 `source /opt/ros/humble/setup.bash`）

```bash
ros2 bag record -s mcap --max-cache-size 1073741824 \
  -o "base2sensorkit_$(date +%Y%m%d_%H%M%S)" \
  /sensing/lidar/front/pointcloud_raw_ex \
  /sensing/lidar/left/pointcloud_raw_ex \
  /sensing/lidar/right/pointcloud_raw_ex \
  /sensing/lidar/top/pointcloud_raw_ex \
  /vehicle/status/velocity_status \
  /sensors/imu/data \
  /tf_static \
  /tf
```

> [!TIP]
> - `--max-cache-size 1073741824` 将写盘内存缓存设为 **1 GiB**，防止四路高吞吐原始点云在磁盘写入抖动时发生丢帧或时间戳异常。
> - `-s mcap` 输出 MCAP 录包（支持时间索引快速跳转），`-o` 按当前时间自动创建 `base2sensorkit_YYYYMMDD_HHMMSS` 目录（建议先进入 `~/calib_bags/<车号>`）。
> - 必录 8 个话题：4 路原始点云、轮速、IMU、`/tf_static` 与 `/tf`；路线与四停要求见 [8 字采集与靶标布置](#collect)。
> - 第一次录包可先看 [现场实拍视频教程](#video)，对照两张机位图确认车头朝向和停车距离。

| 现场任务 | 从这里开始 |
|---|---|
| 首次标定 | [安装依赖](#setup) → [按图采集](#collect) → [启动 GUI 或 CLI](#start) |
| 复核外参 | [实车远程观察](#live) · [静止帧 A/B](#static) · [动态回放](#play) |
| 准备交付 | [核对门禁](#gates) → [检查整车 YAML 与报告](#delivery) |
| 获取全车外参 | [独立外参分支 `extrinsics`](https://github.com/libpet-co/aps_calibration_suite/tree/extrinsics)（与主代码物理隔离，改代码推送绝不覆盖） |

<details>
<summary>与静态六包标定工具 V05 的差异</summary>

历史版本见 [lidar_cube_viewer · V05master](https://github.com/libpet-co/lidar_cube_viewer/tree/V05master)。

| 维度 | 静态靶标标定（`lidar_cube_viewer V05master`） | 统一动态标定套件（`aps_calibration_suite`） |
|---|---|---|
| **标定对象** | 仅 4 颗雷达相对 `sensor_kit_base_link` 外参 | **整车联合标定**：4 雷达 18 维外参 + IMU roll/pitch + `base_link ← sensor_kit_base_link` 6-DoF + 轮速内参（`s_omega, b_v, s_v, lag`） |
| **现场采集方式** | 1 台车采 6 个静态摆位包（前左顶/前右顶各 3 摆位），需量距与人工核对 6 格 ROI | **一包两标 + 四停复验**：1 个 8 字动态 MCAP 包（60–120 s，可选第 2 包跨包盲测），无需量距 |
| **四雷达求解** | 六包自由三面联合求解 + 5 档多尺度 SE(3) 共识 | 动态全场景 18 维闭环联合优化（`front` 锚点）+ **`top` 参考起止平地共面软约束**（`λ = 0.6`，信息矩阵迹 15% 封顶） |
| **靶标复验与去锯齿** | 独立静态六包求解流程；落盘或单包地面 `mod4` 补偿 | 内嵌 V05 引擎：自动离地 ROI 定位、**MCAP 内存级 Airy Mod-4 去锯齿**、十种子投票 + `ortho3` 正交精修、手动 ROI 持久化与双口径对比 |
| **质量门禁与硬件体检** | 单面 / 面面匹配 V05 评级 | **9 项底层门禁 + 一线 5(+1) 行验收表**：自动捕获 Airy 96 通道俯仰偏差与地面碗状弯曲、分雷达异常比值、跨包分方向退化、静止分对超限与靶标 5/5 覆盖度 |
| **可视化与实车验收** | 靶标 3D 点云与柱状图 | 5 页一线验收 GUI（含交付防呆、60 FPS `base_link` 3D 轨迹复验）+ **跨机 RViz2 实车验收** + **离线 A/B 外参秒切与 `--play` 整段动态播放** |
| **上车交付文件** | `suggested_extrinsics.yaml`（仅四雷达） | 一键合并导出整车 Autoware 格式 **`<vehicle_id>_calibrated_tf_static.yaml`**（自动保留原厂非标定边与 IMU 拓扑）+ `sensor_kit_calibration.yaml` + 离线 HTML/JSON 报告 |
| **运行性能** | 静态六包离线拟合 | **零精度损失全流程加速**：双精度 C 协方差内核（`-ffp-contract=off`）、双包并发、阶段重叠、MCAP 时间索引与 LIO/轮速指纹缓存 |

</details>

<a id="setup"></a>

## 安装与环境配置

### 1. 系统与 ROS 2 基础依赖

推荐运行环境：**Ubuntu 22.04（含 WSL2 + WSLg）**、**ROS 2 Humble**、系统 Python 3（3.10+）。

```bash
sudo apt update
sudo apt install -y \
  git gcc python3-pip openssh-client \
  python3-numpy python3-scipy python3-yaml python3-tk python3-matplotlib \
  fonts-noto-cjk \
  ros-humble-rclpy ros-humble-sensor-msgs ros-humble-tf2-msgs ros-humble-tf2-ros \
  ros-humble-geometry-msgs ros-humble-visualization-msgs \
  ros-humble-rmw-cyclonedds-cpp ros-humble-rviz2 \
  ros-humble-ros2bag ros-humble-rosbag2-storage-mcap
```

> [!TIP]
> `gcc` 用于首次提取点云面片时自动编译双精度 C 协方差加速内核；若未安装，程序会自动无感回退至纯 NumPy 实现。`fonts-noto-cjk` 用于 GUI 中文 3D 渲染加速（避免 WSL 跨盘访问 Windows 字体导致卡顿）。

### 2. 获取仓库与 Python 第三方依赖

```bash
git clone https://github.com/libpet-co/aps_calibration_suite.git
cd aps_calibration_suite
```

安装 MCAP 读取及压缩解码库：

```bash
pip3 install --user mcap lz4 zstandard
```

> [!IMPORTANT]
> **关于 `base_link` 标定的附加依赖**：
> 1. **`autoware_vehicle_msgs`（读取车端轮速话题 `/vehicle/status/velocity_status`）**：请将包含已编译 `autoware_vehicle_msgs` 的 ROS 2 工作空间路径配置为环境变量 `APS_ROS_OVERLAY`（例如 `export APS_ROS_OVERLAY=/path/to/ws/install/local_setup.bash`）。若本仓库位于标准 colcon 工作空间的 `tools/aps_calibration_suite` 下，启动时会自动探测 `../../install`。
> 2. **`excalibur` 与 `motion3d`（`base_link` 平面手眼参考求解器）**：若运行完整 `base_link` 标定（未传 `--skip-base-link`），需安装 [uulm-mrm/motion3d](https://github.com/uulm-mrm/motion3d)、[uulm-mrm/excalibur](https://github.com/uulm-mrm/excalibur) 及 `cvxpy`/`scs`/`osqp`/`pandas`（或将打包好的 `.deps` 目录置于仓库根目录下并通过 `APS_PYTHON_DEPS` 指定）。仅标定四雷达（`--skip-base-link`）或仅做 RViz2 验收无需此依赖。

### 3. 加载环境与运行自检

```bash
source scripts/env.sh
python3 -m unittest discover -s tests -v
```

> **零 `source` 自动引导**：`scripts/launch_gui.py` 与 `scripts/run_calibration.py` 内置 `bootstrap_runtime_paths()` 与 `ensure_ros_library_path()`，在常规配置好 `APS_ROS_OVERLAY` / `.deps` 的终端中，即使忘记先 `source scripts/env.sh` 也可直接启动。

---

<a id="collect"></a>

## 8 字采集与靶标布置

![8 字路线，四次停车与左右前共视扇区，靶标架高约 1.5 m](docs/assets/figure8_collection.svg)

### 1. 场地与靶标要求

- **场地**：开阔、地面尽量平整、周围有**多方向建筑立面或墙体**（为动态四雷达 18 维提供充足 6-DoF 约束；避免纯空旷无立面场地）。
- **靶标**：1 个约 40 cm 边长的正交三面体角反靶标，用支架架高至约 **1.5 m**（默认自动搜索离地高度带 `1.0–2.0 m`），三面交点朝向车辆过靶停顿方向。

| 停顿 | 操作 · 每次静止 3–5 s | 用途 |
|---|---|---|
| ① 开头 | 在平地停稳再开始录包 | 全场景点面残差、共地面 `z_span`、Airy 健康度与 Mod-4 基线 |
| ② 去程 | 平稳直行、转向，靶标在左前时停稳 | `front / left / top` 共视 |
| ③ 回程 | 反向绕回，靶标在右前时停稳 | `front / right / top` 共视，两次合计覆盖 5 对 |
| ④ 结尾 | 回到平地，停稳后再结束录包 | 复核静止重合度，提供起止平地约束 |

停车时建议靶标位于车体前方 `1.5–3.5 m`、侧向 `2.0–3.8 m`。去回程可交换左右顺序。正式交付建议再录一个独立包用于盲测。

> [!IMPORTANT]
> 程序自动识别静止段，从动态训练查询帧及 `±4 s` 局部训练地图中剔除这些数据。隔离通过时 `leak_count = 0`，`zero_leakage = true`。

### 2. 录包命令与自检

在车端或能收到车辆 ROS 2 话题的终端中录制 MCAP 包：

```bash
source /opt/ros/humble/setup.bash
mkdir -p ~/calib_bags/aps003 && cd ~/calib_bags/aps003

ros2 bag record -s mcap --max-cache-size 1073741824 \
  -o "base2sensorkit_$(date +%Y%m%d_%H%M%S)" \
  /sensing/lidar/front/pointcloud_raw_ex \
  /sensing/lidar/left/pointcloud_raw_ex \
  /sensing/lidar/right/pointcloud_raw_ex \
  /sensing/lidar/top/pointcloud_raw_ex \
  /vehicle/status/velocity_status \
  /sensors/imu/data \
  /tf_static \
  /tf
```

录包完成后用 `ros2 bag info <bag_dir>` 核查：
- 四路 `sensor_msgs/msg/PointCloud2`、`/sensors/imu/data`、`/vehicle/status/velocity_status`、`/tf_static` 与 `/tf` 的消息数均大于 0；
- 四路点云的 `frame_id` 对应 `rslidar_airy_front`、`rslidar_airy_left`、`rslidar_airy_right`、`rslidar`，且 `/tf_static` 能连通 `base_link → sensor_kit_base_link → 各雷达 / IMU`（支持 `rslidar_airy_front_imu` 等多跳挂载）。

<a id="video"></a>

### 3. 现场录包实拍教程与过靶机位参考

<p align="center">
  <a href="docs/assets/field_recording_tutorial.mp4"><img src="docs/assets/field_recording_poster.jpg" width="800" alt="现场录包实拍视频教程"></a>
</p>
<p align="center">
  <a href="docs/assets/field_recording_tutorial.mp4">观看或下载 MP4</a> · 01:49 · 480p · 4.97 MB · 现场原声与双行中文字幕 · <a href="docs/assets/field_recording_tutorial.srt">下载 SRT 字幕</a>
</p>

**精剪视频章节时间轴速查表**

时间按成片取整到所在秒。加速段和机位图静音，实际录包时四次停车都要静止 **3–5 秒**。

| 时间 | 章节 | 操作要点 |
|:---:|---|---|
| 00:00 | 片头 | 一包两标与四停复验 |
| 00:02 | 基准对齐 | 车身平行地砖缝，记下主动轮、标记线与柱脚的位置 |
| 00:19 | ① 开头静止 | 启动录包，保持静止 |
| 00:27 | 平稳起步 | 缓慢匀速推行，00:33 起以 1.6× 播放 |
| 00:38 | ② 去程过靶 | 靶标在右前方时停车，00:50 查看前、顶、右雷达共视机位 |
| 00:52 | 8 字绕柱 | 充分左转、右转和直行，01:07 起以 2.5× 播放 |
| 01:14 | ③ 回程过靶 | 靶标在左前方时停车，01:23 查看前、左、顶雷达共视机位 |
| 01:25 | 完成回环 | 以 2.6× 播放另一侧转弯和返回平地的过程 |
| 01:36 | ④ 结尾静止 | 停稳 3–5 秒后，按 `Ctrl+C` 结束录包 |
| 01:46 | 录后核查 | 用 `ros2 bag info` 确认 8 路话题的消息数均大于 0 |

**两次过靶静止实拍参考图**

以车头朝向判断左右。实拍先右后左，上方路线图先左后右。两种顺序都可以，关键是两次停车分别让左右两侧雷达看清靶标，合计覆盖 **5 对共视雷达**。

| ② 去程 · 靶标在右前方 | ③ 回程 · 靶标在左前方 |
|:---:|:---:|
| [![去程右前方停车，前、顶、右雷达共视](docs/assets/stop_front_right_top.jpg)](docs/assets/stop_front_right_top.jpg) | [![回程左前方停车，前、左、顶雷达共视](docs/assets/stop_front_left_top.jpg)](docs/assets/stop_front_left_top.jpg) |
| 前 / 顶 / 右 · 距靶标 2–3 m | 前 / 左 / 顶 · 距靶标 2–3 m |

---

<a id="pipeline"></a>

## 系统架构与处理流水线

![动态录包分段、四雷达联合优化、三路复核与整车交付](docs/assets/pipeline_architecture.svg)

以 `front` 为锚点，联合优化其余三颗雷达的 18 个自由度。求解后检查 Airy 与静止段，联动 `base_link` 两阶段标定和 V05 靶标复验。可并行时，`base_link` 与靶标复验重叠执行。最终合并整车静态 TF，保留未标定的原厂边。

---

<a id="start"></a>

## 快速上手

### 方式一：一线桌面 GUI（推荐日常标定与验收）

```bash
source scripts/env.sh
python3 scripts/launch_gui.py
# 可选：启动时预填录包目录，或直接加载已有报告离线复验
python3 scripts/launch_gui.py --bag data/aps003/base2sensorkit_20261217_142125
python3 scripts/launch_gui.py --report outputs/aps003/calibration_report.json
```

先看「总览与门禁」的交付建议。单击异常行读诊断，双击跳转到专项页；点击顶栏或总览页的 **「RViz 点云对比…」** 可免命令行一键唤起离线 RViz2 A/B 动态播放与书签跳转浮窗。

<details>
<summary>展开 5 个 GUI 页面与内置 RViz2 浮窗操作</summary>

1. **总览与门禁**：
   - 顶部紧凑展示**交付建议徽章**（`建议交付` / `需人工复核` / `不建议交付`）、验证范围（`单包自检` / `双包盲测`）以及 **「RViz 点云对比…」**、「完整诊断」与「导出标定交付包…」按钮。
   - **标定验收检查表**固定按业务顺序展示 **5 行（双包 6 行）**：`各雷达健康度` → `地面高度与贴地` → `base_link 质量` → `静止点云重合度` → `静态靶标复验` →（`跨包盲测`）。异常行自动置顶；开发诊断项正常时自动隐藏、异常时置顶冒泡。
   - **单击任意行**在底部详情栏查看完整中文诊断与排查建议；**双击对应行**直接跳转到专项页。
   - **交付防呆**：点击「导出标定交付包…」时，`WARN` 弹窗列出异常摘要需人工确认；`FAIL` 阻止误导出普通交付包（仅允许导出诊断报告）。
2. **静态靶标 3D 复验**：
   - 左右 7:3 布局，支持在各静止靶标段之间切换，一键切换外参方案（**动态标定解** vs **原厂 `/tf_static`** vs 可选对照 YAML）与评价口径（**锁定原生面** vs **自由重提面**）。
   - 支持勾选/取消「Airy 四通道去锯齿（Mod-4）」即时重算对比；支持手动微调 6 个 ROI 边界并持久化保存（`roi_overrides.json`，下次重跑自动复用），也可一键「恢复自动 ROI」。
3. **四雷达标定**：查看 18×18 条件数/秩、平地约束诊断、相对 `/tf_static` 六轴修正量、起止/全部静止自检对比表，以及右下角「关键指标解读」弹窗。
4. **`base_link` 指标可视化**：60 FPS 帧步调 3D 轨迹视口（雷达蓝线 vs 轮速橙线、起终点锚定重合、三轴姿态标记、地平面网格、高度放大 `1×/自动/5×/10×/50×`、拖动自动轻量 LOD），支持切换原厂/标定外参及自检/盲测范围。
5. **`base_link` 标定**：展示 6-DoF 外参、轮速内参（`s_omega, b_v, s_v, lag`）、关键帧直/左/右转分布及运动/地面残差表。
6. **内置离线 RViz2 点云对比浮窗（「RViz 点云对比…」）**：
   - 自动预填当前报告的训练包 / 盲测包与标定整车 YAML，自动探测并分配空闲本机 `ROS_DOMAIN_ID`（`50–100`，纯 `lo` 隔离），关闭窗口时自动回收全部子进程。
   - 支持一键切换「训练包 / 盲测包」、勾选「动态播放」与「总在最前」（WSLg 下同步输入层级防点击穿透并支持非激活标题栏拖动）、拖动时间轴、点击静止段书签精确跳转、切换 `0.25× / 0.5× / 1× / 2×` 倍速、切换「原厂 OLD」「标定 NEW」与「2s 自动闪烁」。
   - 浮窗快捷键：`Space` 播放/暂停 · `← / →` 退/进一秒 · `, / .` 退/进一帧 · `1` 原厂 · `2` 标定 · `a / A` 2s 自动闪烁。

</details>

### 方式二：命令行一键端到端标定（适合批量自动化）

```bash
source scripts/env.sh

# 1. 单包标准标定（默认开启平地共面约束 λ=0.6 与 Airy Mod-4 去锯齿）
python3 scripts/run_calibration.py data/aps003/base2sensorkit_bag_1

# 2. 双包跨包盲测 + 指定车号与独立输出目录（推荐正式交付）
python3 scripts/run_calibration.py \
  data/aps003/base2sensorkit_bag_1 \
  --holdout-bag data/aps003/base2sensorkit_bag_2 \
  --vehicle-id aps003 \
  --output-dir outputs/aps003_delivery

# 3. 仅标定四雷达（跳过 base_link）
python3 scripts/run_calibration.py data/aps003/base2sensorkit_bag_1 --skip-base-link
```

完整 CLI 参数与底层分阶段脚本见 [docs/SCRIPTS.md](docs/SCRIPTS.md)。

---

<a id="rviz"></a>

## RViz2 实车远程验收与离线 A/B 对比使用说明

![RViz2 实车 Wi-Fi 单播与离线回环两条验收路径](docs/assets/rviz_workflow.svg)

| 你要核对什么 | 选择 | 需要准备 |
|---|---|---|
| 车上当前生效的外参，四路点云是否贴地 | [实车远程](#live) | 同一 Wi-Fi、车端 SSH 密钥登录、正在发布的传感器话题 |
| 同一帧换用新外参后，地面阶差是否减小 | [静止帧 A/B](#static) | 录包或静态快照、同车整车 YAML |
| 转弯和直行时，墙面重影是否持续出现 | [动态播放](#play) | 原始录包、同车整车 YAML |

> [!TIP]
> **免命令行快捷入口**：如果你已经打开了桌面验收 GUI（`scripts/launch_gui.py`），直接点击界面上的 **「RViz 点云对比…」** 即可自动预填录包与整车 YAML，以独立空闲 `ROS_DOMAIN_ID` 启动本机离线 RViz2，并通过可置顶浮窗完成时间轴拖动、静止段书签直达与 OLD/NEW 切换。

从**仓库根目录**执行下列 Bash 命令。开发机需安装 ROS 2 Humble、RViz2、`rmw_cyclonedds_cpp` 和项目 Python 依赖。WSL2 还需可用的图形环境。示例 IP 和数据路径请换成现场值。

<a id="live"></a>

### 1 · 实车远程验收

> [!WARNING]
> 启动脚本会临时替换车端 `cyclonedds.xml`，加载和恢复配置都可能重启定位等服务。请先停车，确认允许中断服务，且车端账号目录中已有正确的原始 XML。实车模式只显示当前 TF，脚本不会部署新 YAML。

**首次使用 WSL2** 时，先确认开发机与车端能双向通信。在 Windows 管理员 PowerShell 中放行车端出口 IP 到 WSL 的入站 UDP。原生 Ubuntu 可直接进入启动步骤。

```powershell
$car = "192.168.2.123"
$name = "WSL-Allow-APS-Car"
if (Get-NetFirewallHyperVRule -Name $name -ErrorAction SilentlyContinue) {
    Set-NetFirewallHyperVRule -Name $name -RemoteAddresses $car
} else {
    New-NetFirewallHyperVRule -Name $name -DisplayName "APS car to WSL" `
        -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' `
        -Direction Inbound -Protocol UDP -RemoteAddresses $car -Action Allow
}
```

该规则只需配置一次。双网卡车辆的回程源地址可能与 SSH 地址不同，按启动日志中的「车端出口网卡」核对 `$car`。换车后可重新运行以上命令更新来源。

**一键启动**。在 WSL 或 Ubuntu 交互终端执行。车端需要 ROS 2 Humble、CycloneDDS、Python 消息依赖和 NumPy，无需安装 RViz2。

```bash
./scripts/rviz/remote_rviz.sh 192.168.2.123
```

1. 脚本探测双端路由，备份车端 `/home/<CAR_USER>/cyclonedds.xml` 为同目录的 `cyclonedds.xml.orig`，保留已有备份。临时配置启用 Wi-Fi UDP 单播和本机 `lo`。
2. 提示时按 `r` 通过 SSH 重启服务，按需输入车端 sudo 密码。若已手动重启 Autoware / prelaunch，按 Enter 继续。
3. SSH 在车端运行 `vehicle_bbox_publisher.py`。节点订阅四路 `pointcloud_raw_ex` 和 `/tf_static`，以 3 cm 体素、每路最高 5 Hz 发布点云，另发车体框及右雷达外侧半径 40 cm 内的原始点（俯视为半圆，按三维距离取右半球，零滤波）。本机加载 `aps_calib_check.rviz`。
4. 检查四路地面与 `z = 0` 网格的相对高度，再看墙面是否重合、右侧近场是否有异常点。关闭 RViz2 或按 `Ctrl+C`，等待脚本停止辅助节点、自动还原 XML 并尝试重启服务。

**可选参数与异常恢复**。以下命令按需单独执行。默认 `CAR_USER=libpet-aps`，`SSH_KEY=$HOME/.ssh/id_ed25519_libpet_aps`。若自定义账号或密钥，恢复时也要沿用。

```bash
# 自定义 SSH 用户与私钥，在当前终端持续生效
export CAR_USER=myuser SSH_KEY="$HOME/.ssh/my_key"
./scripts/rviz/remote_rviz.sh 192.168.2.123

# 已安排手动加载临时配置时，跳过启动重启提示
./scripts/rviz/remote_rviz.sh 192.168.2.123 --no-restart-prompt

# 断网或异常退出后，恢复 SSH 连接再单独还原
./scripts/rviz/remote_rviz.sh 192.168.2.123 --restore-only
```

> [!IMPORTANT]
> `RESTORED` 表示备份已移回原位。`NO_BACKUP` 表示没有可用的 `.orig`，此次未替换文件。请核对车端 XML 和服务状态后再结束验收。`--no-restart-prompt` 仅跳过启动提示，退出仍会执行清理。

<details>
<summary>单独运行车端辅助节点</summary>

仅在排查发布端时使用。将脚本放在可收到四路原始点云与静态 TF 的 ROS 2 环境，确保已安装 Python 消息依赖和 NumPy。若远程脚本已启动该节点，请避免重复发布。

```bash
source /opt/ros/humble/setup.bash
python3 scripts/rviz/vehicle_bbox_publisher.py --best-effort --max-hz 5
```

`--best-effort` 设置点云发布 QoS，`--max-hz` 限制每路发布频率。此命令只运行节点，不改写 DDS 配置或启动 RViz2。

</details>

<a id="static"></a>

### 2 · 离线静止帧 A/B 秒切

`offline_ab_rviz.sh` 加载 `cyclonedds_local.xml` 和 `aps_offline_ab.rviz`，只用 `lo` 回环与 Reliable QoS，无需连接实车。**OLD** 默认取包或快照中的 `/tf_static`，**NEW** 使用第二个参数指定的整车 YAML，启动时默认显示 NEW。

```bash
source scripts/env.sh
BAG=data/aps003/base2sensorkit_bag_1
NEW=outputs/aps003_delivery/aps003_calibrated_tf_static.yaml

# 默认从第一条点云时间戳后 1.0 s 取样，每颗雷达取 1 帧
./scripts/rviz/offline_ab_rviz.sh "$BAG" "$NEW"

# 选定静止区间、每路累计 3 帧，改用指定的旧 YAML
./scripts/rviz/offline_ab_rviz.sh "$BAG" "$NEW" \
  --time 1.5 --frames 3 --old-yaml outputs/old_tf_static.yaml --initial old
```

**导出与复用快照**。先确认取样区间全程静止。`.npz` 保存四路点云、帧名和原始静态 TF。省略 `--new-yaml` 时，导出后直接退出。复核时只需快照与新 YAML。

```bash
source scripts/env.sh
mkdir -p outputs/static_samples
python3 scripts/rviz/offline_ab_rviz.py \
  --bag data/aps003/base2sensorkit_bag_1 --time 1.0 --frames 2 \
  --save-snapshot outputs/static_samples/aps003_static.npz

./scripts/rviz/offline_ab_rviz.sh \
  outputs/static_samples/aps003_static.npz \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml
```

<a id="play"></a>

### 3 · 离线整段动态播放

传入 ROS 2 录包目录、单个 `.mcap` 或 `.db3` 文件。`--play` 从头播放，`--time` 可指定起点（动态模式下 `1.0` 也按从头播放处理），`--rate` 设置初始倍速。静态 `.npz` 不含时间轴。

```bash
NEW=outputs/aps003_delivery/aps003_calibrated_tf_static.yaml
./scripts/rviz/offline_ab_rviz.sh data/aps003/base2sensorkit_bag_1 "$NEW" --play

# 文件输入示例，任选其一
./scripts/rviz/offline_ab_rviz.sh data/aps003/run_0.mcap "$NEW" --play --rate 0.5
./scripts/rviz/offline_ab_rviz.sh data/aps003/run_0.db3 "$NEW" --play --time 10 --rate 1
```

> [!TIP]
> 勾选 `Concatenated_Z_Height`，在转弯或过靶处暂停，保持视角不变。在**启动脚本的终端**按 `1`、`2`，工具会实时重拼四路融合高度图。比较地面色带是否连续、同一墙边是否分叉。图像用于辅助复核，交付还需检查质量门禁。

| 终端快捷键 | 静止帧 / 快照 | `--play` 动态播放 |
|---|---|---|
| `1` / `2` | OLD 橙框 / NEW 青框 | 播放或暂停时切换外参 |
| `Space` | 在 OLD 和 NEW 间切换 | 暂停 / 继续 |
| `t` · `a` | 切换一次 · 开关 2 秒自动交替 | 同左 |
| `←` / `→` 或 `j` / `l` | — | 后退 / 前进 1 s |
| `[` / `]` | — | 后退 / 前进 5 s |
| `,` / `.` | — | 暂停并后退 / 前进 0.1 s |
| `-` / `=` 或 `+` | — | 减速 / 加速，档位为 0.25、0.5、1、2 倍 |
| `r` | — | 回到起点重新播放 |
| `q` | 退出并关闭 RViz2 | 退出并关闭 RViz2 |

<details>
<summary><strong>RViz2 图层速查</strong> · 默认开启 9 路，另可勾选融合高度图</summary>

两套预设都以 `base_link` 为固定坐标系。四路分色点云使用 3 cm 体素。

| 默认开启的显示项 | 话题或来源 | 查看重点 |
|---|---|---|
| `Ground_Grid_Z0` | RViz2 网格 | `z = 0`，间距 1 m |
| `TF` | `/tf_static` | 车体到各雷达的坐标链 |
| `Vehicle_BBox_Translucent` | `/aps_calib_check/vehicle_bbox` | 车体框、车头 +X 箭头、方案标注 |
| `Right_Raw_40cm_SemiBox` | `/aps_calib_check/right_raw_40cm/marker` | 黄色半圆柱和实时点数 |
| `Right_Raw_40cm_Points` | `/aps_calib_check/right_raw_40cm/pointcloud` | 右侧半径 40 cm 内的原始点 |
| `LiDAR_Top_White` | `/aps_calib_check/raw_voxel/top/pointcloud` | 顶雷达 · 白色 |
| `LiDAR_Front_Red` | `/aps_calib_check/raw_voxel/front/pointcloud` | 前雷达 · 红色 |
| `LiDAR_Left_Green` | `/aps_calib_check/raw_voxel/left/pointcloud` | 左雷达 · 绿色 |
| `LiDAR_Right_Cyan` | `/aps_calib_check/raw_voxel/right/pointcloud` | 右雷达 · 青色 |

**可选图层** `Concatenated_Z_Height` 默认关闭，订阅 `/sensing/lidar/concatenated/pointcloud`。离线工具按当前外参重拼，色标范围 ±0.05 m。实车预设范围 ±0.15 m，需要车端另有融合点云发布者。

</details>

---

<a id="delivery"></a>

## 交付产物与缓存目录说明

默认输出到 `<bag>/lidar_calib_artifacts/delivery/`（可通过 `--output-dir` 重定向；只读源录包会自动将全部缓存重定向至外部输出目录）：

| 文件 / 目录 | 说明 |
|---|---|
| `<vehicle_id>_calibrated_tf_static.yaml` | **整车 Autoware 静态外参树**（可直接部署上车）。包含标定后的四雷达、IMU 与 `base_link ← sensor_kit_base_link`，自动合并并保留原厂相机、`map → viewer` 等未标定边，写盘前校验唯一父节点、无环与有限值。同时自动抄送一份到可写训练录包根目录。 |
| `sensor_kit_calibration.yaml` | 精简标定结果 YAML（四雷达 + 保留原厂父节点的 IMU + `base_link`，单位 m / rad）。 |
| `calibration_report.json` | 完整结构化验收报告（`schema_version: 1`，含 9 项门禁明细、各阶段指标、外参修正量、耗时与产物路径）。 |
| `calibration_report.html` | 通过 GUI「导出标定交付包…」生成的单文件离线中文验收报告（可直接发给项目/产线留档）。 |
| `target_eval/scenes/<seg_id>/{clouds.npz, scene_meta.json}` | 离线 3D 靶标复验场景缓存，连同交付目录拷贝即可在无原 MCAP 包环境下打开 GUI 查看 3D 重合与重算 ROI。 |
| `<bag>/lidar_calib_artifacts/` | 包内可复用缓存（`tracks/`、`patches/`、`segments.json`、`channel_bias_mod4.json`、`wheel_signal_cache.npz`、`base_link/{train_lo,corrected_lio}.npz`），支持断点续跑与热跑复用。 |

> [!TIP]
> **全车已验收外参汇总**统一归档于独立分支 **[`extrinsics`](https://github.com/libpet-co/aps_calibration_suite/tree/extrinsics)**（`extrinsics/` 目录）。日常在 `main` 分支修改代码并推送不会触碰或覆盖外参文件；需要新增/更新车辆外参时，使用专用脚本 `./scripts/update_extrinsics_branch.sh <外参文件或目录> --push` 单独更新该分支。

---

<a id="gates"></a>

## 验收门禁与核心指标速查

| 一线验收项（GUI 主表） | 对应底层门禁 / 维度 | 正常参考 / 告警阈值 |
|---|---|---|
| **各雷达健康度** | `sensor_health` + `per_lidar_consistency` | Airy 96 通道俯仰中位偏差 `≤ 0.40°`、近远地面弯曲差 `≤ 0.70°`；各雷达异常比值 `≤ 1.5 倍`（`> 1.8 倍` 置顶高亮） |
| **地面高度与贴地** | `static_self_check (z_span)` + `base_link` 地面 | 四雷达共地面 `z_span` 不劣于原厂；`base_link` 四雷达地面高度中位数的最大绝对值 `≤ 2 cm` 正常（`> 2 cm` 关注，`> 5 cm` 警告） |
| **base_link 质量** | `base_link_keyframes` + 运动残差 | 直行/左转/右转三方向齐全；滑窗平移 RMS `≤ 2 cm` 正常（`> 5 cm` 警告）、横向速度残差 `≤ 1 cm/s` 正常（`> 3 cm/s` 警告） |
| **静止点云重合度** | `static_self_check`（全局 + 分对） | 至少 5 对共视且连通 4 雷达；总体点面 RMS 与 `z_span` 不劣于原厂；单对 RMS `≤ 65 mm` 且相对原厂无 `> 10% 且 > 5 mm` 退化 |
| **静态靶标复验** | `target_eval`（V05 + 角点 + 单向 RMS） | 5/5 可共视雷达对覆盖；逐面法向 `≤ 15°`、双向 RMS `≤ 5 cm`、P95 `≤ 10 cm`；角点 3D 距离 `≤ 5 cm`（`> 8 cm` FAIL）；最差单向 RMS `≤ 5 cm` |
| **跨包盲测** *(双包可见)* | `holdout_regression` | 12 有向雷达对 × 3 表面（总体/立面/地面）相对原厂无 `> 10% 且 > 5 mm` 退化 |

> [!NOTE]
> 开发诊断门禁（`零泄漏`、`四雷达收敛`、`四雷达 18×18 条件数`）通过时自动收纳于「四雷达标定」页与「完整诊断」弹窗，一旦异常即刻置顶主表。详细计算公式与完整阈值见 [docs/METRICS_AND_GATES.md](docs/METRICS_AND_GATES.md)。

---

## 性能加速与并发策略

- **双精度 C 协方差内核（`calib/_covariance.c`）**：首次提取面片时自动调用 `gcc`/`cc` 以 `-O3 -ffp-contract=off -shared -fPIC` 编译并按平台+源码 SHA-256 缓存在 `$XDG_CACHE_HOME/aps_calibration_suite`（默认 `~/.cache/aps_calibration_suite`），逐字节严格一致。无法编译或数值自检失败时自动回退至 NumPy；设置 `APS_DISABLE_COVARIANCE_KERNEL=1` 可强制禁用。
- **并发与缓存**：
  - 统一流水线默认 `workers = min(8, cpu_count)`，自动调度双包轨迹合并并发、双包纯 LO 2 进程并发、`base_link` 与 `target_eval` 阶段重叠，并将单进程 LIO/纯 LO 线程池上限控制在 4 线程以内防止超订；
  - 传入 `--workers 1` 可完全关闭并行查询以便排查；
  - 包内自动维护轨迹、面片、轮速、Mod-4 与 LIO 指纹缓存，重复调参/复验热跑可提速 **2.8× 以上**。

---

<a id="tree"></a>

<details>
<summary><strong>完整目录树与主要文件职责</strong></summary>

```text
aps_calibration_suite/
├── .gitignore
├── CHANGELOG.md                              # 核心改动、版本演进与全部新功能清单
├── README.md                                 # 项目总览、采集规范与快速上手
├── calib/                                    # 核心动态标定与验收引擎
│   ├── __init__.py
│   ├── _calibration_runtime.py               # 运行环境自动引导、只读源保护与协作取消
│   ├── _covariance.c                         # 双精度协方差内核
│   ├── _covariance.py                        # 自动编译、校验与 NumPy 回退
│   ├── adaptive_wheel_calibration.py         # 轮速内参与 6-DoF base_link 联合拟合
│   ├── align_relative_3d.py
│   ├── base_link.py                          # 纯 LO → IMU → w² LIO → 两阶段自适应关键帧编排
│   ├── calibrate_base.py
│   ├── calibrate_flat_ground.py
│   ├── calibrate_four_lidars_joint.py        # 18 维闭环优化器与 top 参考平地共面约束
│   ├── calibrate_imu.py                      # 单包/双包 IMU 内参与 roll/pitch 标定
│   ├── channel_bias.py                       # MCAP 内存级 Airy Mod-4 锯齿估计与补偿
│   ├── check_cross_lidar_map.py
│   ├── check_excalibur.py
│   ├── check_lidar_extrinsics.py
│   ├── extract_motion.py                     # 轨迹/地面/轮速/IMU 提取、多跳 TF 解析与微乱序容错
│   ├── four_lidars.py                        # 四雷达 18 维联合标定封装、双包盲测与静止自检
│   ├── heading_gain.py
│   ├── iterated_lio.py                       # 迭代误差状态 EKF (w² LIO) 与线程池精确查询
│   ├── keyframe_selection.py                 # 稳态关键帧门禁与直/左/右转均衡贪心筛选
│   ├── pipeline.py                           # 端到端单包/双包编排、9 项门禁与整车 /tf_static 导出
│   ├── segmentation.py                       # 自动 4 停识别、零泄漏掩码与轮速指纹缓存
│   ├── sensor_health.py                      # Airy 96 通道 1/r 俯仰偏差与近远地面弯曲诊断
│   └── target_eval.py                        # 自动离地 ROI、V05 十种子+ortho3 复验与手动 ROI 持久化
├── docs/
│   ├── METRICS_AND_GATES.md                  # 全指标计算口径、门禁阈值与验收判定细则
│   ├── SCRIPTS.md                            # 全套脚本、CLI 参数、环境变量与 FAQ 手册
│   └── assets/                               # 矢量图、现场教程与机位参考图
│       ├── banner.svg
│       ├── field_recording_poster.jpg
│       ├── field_recording_tutorial.mp4
│       ├── field_recording_tutorial.srt
│       ├── figure8_collection.svg
│       ├── pipeline_architecture.svg
│       ├── rviz_workflow.svg
│       ├── stop_front_left_top.jpg
│       └── stop_front_right_top.jpg
├── gui/                                      # 面向一线人员的统一桌面 GUI（Tkinter + Matplotlib）
│   ├── __init__.py
│   ├── app.py                                # 主窗口、后台任务进度、5 页总览与交付防呆
│   ├── base_link_panel.py                    # 60 FPS 3D 轨迹复验与贴地分析
│   ├── base_link_tracks.py                   # 60 FPS 3D 轨迹复验与贴地分析
│   ├── dynamic_view.py                       # 主窗口、后台任务进度、5 页总览与交付防呆
│   ├── jobs.py                               # 异步任务管理与自适应状态表格组件
│   ├── rviz_launcher.py                      # 独立空闲 ROS_DOMAIN_ID 离线 RViz2 托管与进程组回收
│   ├── rviz_panel.py                         # 离线 RViz2 A/B 对比、时间轴、书签与快捷键浮窗
│   ├── rviz_topmost.py                       # WSLg 浮窗置顶、输入层级防穿透与标题栏拖动
│   ├── state.py                              # 5(+1) 行一线验收表、门禁中文化与离线 HTML 生成
│   ├── target_3d_panel.py                    # 静态靶标 7:3 3D 复验、ROI 微调保存与 Mod-4 即时重算
│   └── widgets.py                            # 异步任务管理与自适应状态表格组件
├── requirements.txt                          # Python 第三方依赖清单
├── scripts/
│   ├── env.sh                                # ROS 2 Humble / Autoware overlay / .deps 环境脚本
│   ├── launch_gui.py                         # 桌面 GUI 启动入口
│   ├── run_calibration.py                    # 一键端到端标定 CLI 入口
│   ├── update_extrinsics_branch.sh           # 单独同步并推送独立外参分支 extrinsics（不影响 main）
│   └── rviz/                                 # RViz2 实车远程验收与离线 A/B 外参对比工具链
│       ├── README.md                         # 实车与离线操作手册
│       ├── aps_calib_check.rviz
│       ├── aps_offline_ab.rviz
│       ├── cyclonedds_local.xml
│       ├── offline_ab_rviz.py
│       ├── offline_ab_rviz.sh
│       ├── remote_rviz.sh
│       └── vehicle_bbox_publisher.py
├── tests/                                    # 238 项自动化单元测试与真实 Tk GUI 交互回归测试
│   ├── __init__.py
│   ├── test_adaptive_wheel_calibration.py
│   ├── test_base_link_pipeline.py
│   ├── test_calibrate_four_lidars_joint.py
│   ├── test_calibration_runtime.py
│   ├── test_channel_bias.py
│   ├── test_check_lidar_extrinsics.py
│   ├── test_cross_lidar_map.py
│   ├── test_dual.py
│   ├── test_external_evaluation.py
│   ├── test_extract_motion.py
│   ├── test_gui.py
│   ├── test_keyframe_selection.py
│   ├── test_lio_speed.py
│   ├── test_phase10.py
│   ├── test_phase13.py
│   ├── test_phase92.py
│   ├── test_phase93.py
│   ├── test_pipeline.py
│   ├── test_rviz_gui.py
│   ├── test_segmentation.py
│   ├── test_target_eval.py
│   └── test_v05_channel_bias.py
└── v05/                                      # 内嵌 V05 三面体提面、ortho3 精修、指标与场景序列化底座
    ├── __init__.py
    ├── aps_templates.npz
    ├── experimental_oneface/
    │   ├── __init__.py
    │   ├── channel.py
    │   └── votes.py
    ├── lidar_cube_core.py
    ├── lidar_cube_joint.py
    ├── lidar_cube_processing.py
    ├── lidar_cube_viewer.py
    ├── v02_batch.py
    ├── v02_charts.py
    ├── v02_parameters.py
    ├── v02_results.py
    ├── v02_scene.py
    ├── v02_scene_panel.py
    ├── v02_ui.py
    ├── v03_axis_planes.py
    ├── v03_consensus.py
    ├── v03_guidance.py
    ├── v03_planes.py
    ├── v03_regions.py
    ├── v03_selection.py
    ├── v03_solver.py
    ├── v03_weighted_replay.py
    ├── v04_count_markers.py
    ├── v04_effective_replay.py
    ├── v04_face_selection.py
    ├── v04_front_metrics.py
    ├── v04_peer_confirmation.py
    ├── v04_weights.py
    ├── v05_advanced_filter.py
    ├── v05_channel_bias.py
    ├── v05_corner_constraints.py
    └── v05_free_target.py
```

</details>

## 更多文档

- **[脚本与 CLI 完整使用手册 (`docs/SCRIPTS.md`)](docs/SCRIPTS.md)**：全部入口脚本、参数说明、环境变量、底层分阶段工具与常见问题排查。
- **[新改动与功能演进清单 (`CHANGELOG.md`)](CHANGELOG.md)**：从 `lidar_cube_viewer V05` 演进至今的 11 个阶段与 RViz2 工具链完整新功能与实测数据汇总。
- **[指标口径与门禁标准 (`docs/METRICS_AND_GATES.md`)](docs/METRICS_AND_GATES.md)**：全部指标计算公式、阈值表、弱面保护与交付判定规则。
- **[RViz2 实车与离线对比手册 (`scripts/rviz/README.md`)](scripts/rviz/README.md)**：跨机免装包实车 RViz2 与离线 A/B 对比操作指南。
