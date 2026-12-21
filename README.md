# APS Calibration Suite

> 面向 APS 无人车的统一动态联合标定、静态靶标 3D 复验与 RViz2 实车验收套件。  
> 历史纯静态六包四雷达标定工具见：[lidar_cube_viewer (V05master)](https://github.com/libpet-co/lidar_cube_viewer/tree/V05master)。

**APS Calibration Suite** 将「四雷达 18 维闭环联合标定」、「IMU + `base_link` 两阶段自适应关键帧手眼标定」、「V05 三面体靶标自动定位与 3D 复验」、「Airy 雷达硬件健康体检」、「一线桌面验收 GUI」以及「跨机/离线 RViz2 实车外参对比工具链」整合为一个自包含工程仓库。

现场作业只需围绕 1 个三面体角反靶标走一次 **8 字动态录包（约 60–120 秒，含 4 段短停）**，即可**一包同步完成四雷达外参 + IMU roll/pitch + `base_link` 6-DoF 外参 + 轮速内参标定**，自动完成零泄漏静止复验与靶标重合评估，并直接导出可部署上车的整车 Autoware `/tf_static` 外参 YAML。

[相对 V05 静态标定的升级](#相对-lidar_cube_viewer-v05-的核心升级) · [安装与环境配置](#安装与环境配置) · [场地布置与录包规范](#标准场地布置与单包采集规范一包两标--四停复验) · [桌面 GUI 与 CLI 快速上手](#快速上手) · [脚本手册](docs/SCRIPTS.md) · [改动与新功能](CHANGELOG.md) · [指标与门禁口径](docs/METRICS_AND_GATES.md) · [RViz2 实车与离线对比](scripts/rviz/README.md)

---

## 相对 `lidar_cube_viewer V05` 的核心升级

| 维度 | 静态靶标标定（`lidar_cube_viewer V05master`） | 统一动态标定套件（`aps_calibration_suite`） |
|---|---|---|
| **标定对象** | 仅 4 颗雷达相对 `sensor_kit_base_link` 外参 | **整车联合标定**：4 雷达 18 维外参 + IMU roll/pitch + `base_link ← sensor_kit_base_link` 6-DoF + 轮速内参（`s_omega, b_v, s_v, lag`） |
| **现场采集方式** | 1 台车采 6 个静态摆位包（前左顶/前右顶各 3 摆位），需量距与人工核对 6 格 ROI | **一包两标 + 四停复验**：1 个 8 字动态 MCAP 包（60–120 s，可选第 2 包跨包盲测），无需量距 |
| **四雷达求解** | 六包自由三面联合求解 + 5 档多尺度 SE(3) 共识 | 动态全场景 18 维闭环联合优化（`front` 锚点）+ **`top` 参考起止平地共面软约束**（`λ = 0.6`，信息矩阵迹 15% 封顶） |
| **靶标复验与去锯齿** | 独立静态六包求解流程；落盘或单包地面 `mod4` 补偿 | 内嵌 V05 引擎：自动离地 ROI 定位、**MCAP 内存级 Airy Mod-4 去锯齿**、十种子投票 + `ortho3` 正交精修、手动 ROI 持久化与双口径对比 |
| **质量门禁与硬件体检** | 单面 / 面面匹配 V05 评级 | **9 项底层门禁 + 一线 5(+1) 行验收表**：自动捕获 Airy 96 通道俯仰偏差与地面碗状弯曲、分雷达异常比值、跨包分方向退化、静止分对超限与靶标 5/5 覆盖度 |
| **可视化与实车验收** | 靶标 3D 点云与柱状图 | 5 页一线验收 GUI（含交付防呆、60 FPS `base_link` 3D 轨迹复验）+ **跨机零装包 RViz2 实车验收** + **离线 A/B 外参秒切与 `--play` 整段动态播放** |
| **上车交付文件** | `suggested_extrinsics.yaml`（仅四雷达） | 一键合并导出整车 Autoware 格式 **`<vehicle_id>_calibrated_tf_static.yaml`**（自动保留原厂非标定边与 IMU 拓扑）+ `sensor_kit_calibration.yaml` + 离线 HTML/JSON 报告 |
| **运行性能** | 静态六包离线拟合 | **零精度损失全流程加速**：双精度 C 协方差内核（`-ffp-contract=off`）、双包并发、阶段重叠、MCAP 时间索引与 LIO/轮速指纹缓存 |

---

## 系统架构与处理流水线

```mermaid
flowchart LR
    Bag["动态 MCAP 录包<br/>(可选第 2 包盲测)"] --> Seg["自动 4 停分段<br/>calib/segmentation.py<br/>零泄漏隔离"]
    Seg --> Four["四雷达 18 维闭环联合标定<br/>calib/four_lidars.py<br/>+ top 参考起止平地约束"]
    Four --> Health["Airy 传感器健康度<br/>& 起止静止全尺度自检"]
    Four --> Base["base_link 两阶段标定<br/>calib/base_link.py<br/>纯 LO → IMU → w² LIO → 关键帧"]
    Four --> Target["V05 静态靶标复验<br/>calib/target_eval.py<br/>Mod-4 + 自动 ROI + vote10/ortho3"]
    Health --> Gate["9 项通用门禁 & 交付合并<br/>calib/pipeline.py"]
    Base --> Gate
    Target --> Gate
    Gate --> Out["交付产物<br/>*_calibrated_tf_static.yaml<br/>sensor_kit_calibration.yaml<br/>calibration_report.{json,html}"]
    Out --> GUI["一线验收桌面 GUI<br/>scripts/launch_gui.py"]
    Out --> RViz["RViz2 实车验收 / 离线 A/B<br/>scripts/rviz/"]
```

### 仓库目录结构

```text
aps_calibration_suite/
├── README.md                  # 项目总览、采集规范与快速上手（本文）
├── CHANGELOG.md               # 核心改动、版本演进与全部新功能清单
├── requirements.txt           # Python 第三方依赖清单
├── calib/                     # 核心动态标定与验收引擎
│   ├── pipeline.py            # 端到端单包/双包编排、9 项门禁与整车 /tf_static 导出
│   ├── segmentation.py        # 自动 4 停识别、零泄漏掩码与轮速指纹缓存
│   ├── four_lidars.py         # 四雷达 18 维联合标定封装、双包盲测与静止自检
│   ├── calibrate_four_lidars_joint.py  # 18 维闭环优化器与 top 参考平地共面约束
│   ├── base_link.py           # 纯 LO → IMU → w² LIO → 两阶段自适应关键帧编排
│   ├── extract_motion.py      # 轨迹/地面/轮速/IMU 提取、多跳 TF 解析与微乱序容错
│   ├── calibrate_imu.py       # 单包/双包 IMU 内参与 roll/pitch 标定
│   ├── iterated_lio.py        # 迭代误差状态 EKF (w² LIO) 与线程池精确查询
│   ├── adaptive_wheel_calibration.py   # 轮速内参与 6-DoF base_link 联合拟合
│   ├── keyframe_selection.py  # 稳态关键帧门禁与直/左/右转均衡贪心筛选
│   ├── target_eval.py         # 自动离地 ROI、V05 十种子+ortho3 复验与手动 ROI 持久化
│   ├── channel_bias.py        # MCAP 内存级 Airy Mod-4 锯齿估计与补偿
│   ├── sensor_health.py       # Airy 96 通道 1/r 俯仰偏差与近远地面弯曲诊断
│   ├── _covariance.{c,py}     # 双精度 C 协方差内核（零依赖自动编译 + NumPy 回退）
│   └── _calibration_runtime.py # 运行环境自动引导、只读源保护与协作取消
├── gui/                       # 面向一线人员的统一桌面 GUI（Tkinter + Matplotlib）
│   ├── app.py / dynamic_view.py # 主窗口、后台任务进度、5 页总览与交付防呆
│   ├── state.py               # 5(+1) 行一线验收表、门禁中文化与离线 HTML 生成
│   ├── target_3d_panel.py     # 静态靶标 7:3 3D 复验、ROI 微调保存与 Mod-4 即时重算
│   ├── base_link_panel.py / base_link_tracks.py # 60 FPS 3D 轨迹复验与贴地分析
│   └── jobs.py / widgets.py   # 异步任务管理与自适应状态表格组件
├── v05/                       # 内嵌 V05 三面体提面、ortho3 精修、指标与场景序列化底座
├── scripts/
│   ├── env.sh                 # ROS 2 Humble / Autoware overlay / .deps 环境脚本
│   ├── launch_gui.py          # 桌面 GUI 启动入口
│   ├── run_calibration.py     # 一键端到端标定 CLI 入口
│   └── rviz/                  # RViz2 实车远程验收与离线 A/B 外参对比工具链
├── docs/
│   ├── SCRIPTS.md             # 全套脚本、CLI 参数、环境变量与 FAQ 手册
│   └── METRICS_AND_GATES.md   # 全指标计算口径、门禁阈值与验收判定细则
└── tests/                     # 189 项自动化单元测试与真实 Tk GUI 交互回归测试
```

---

## 安装与环境配置

### 1. 系统与 ROS 2 基础依赖

推荐运行环境：**Ubuntu 22.04（含 WSL2 + WSLg）**、**ROS 2 Humble**、系统 Python 3（3.10+）。

```bash
sudo apt update
sudo apt install -y \
  git gcc \
  python3-numpy python3-scipy python3-yaml python3-tk python3-matplotlib \
  fonts-noto-cjk \
  ros-humble-rclpy ros-humble-sensor-msgs ros-humble-tf2-msgs ros-humble-tf2-ros \
  ros-humble-geometry-msgs ros-humble-visualization-msgs \
  ros-humble-rmw-cyclonedds-cpp ros-humble-rviz2 \
  ros-humble-ros2bag ros-humble-rosbag2-storage-mcap
```

> **提示**：`gcc` 用于首次提取点云面片时自动编译双精度 C 协方差加速内核；若未安装，程序会自动无感回退至纯 NumPy 实现。`fonts-noto-cjk` 用于 GUI 中文 3D 渲染加速（避免 WSL 跨盘访问 Windows 字体导致卡顿）。

### 2. 获取仓库与 Python 第三方依赖

```bash
git clone https://github.com/Libpet-Siyuan-Owen/aps_calibration_suite.git
cd aps_calibration_suite
```

安装 MCAP 读取及压缩解码库：

```bash
pip3 install --user mcap lz4 zstandard
```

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

## 标准场地布置与单包采集规范（“一包两标 + 四停复验”）

### 1. 场地与靶标要求

- **场地**：开阔、地面尽量平整、周围有**多方向建筑立面或墙体**（为动态四雷达 18 维提供充足 6-DoF 约束；避免纯空旷无立面场地）。
- **靶标**：1 个约 40 cm 边长的正交三面体角反靶标，用支架架高至约 **1.5 m**（默认自动搜索离地高度带 `1.0–2.0 m`），三面交点朝向车辆过靶停顿方向。
- **路线与 4 次静止停顿**（单包总时长推荐 **60–120 秒**，建议另采 1 个独立包作为跨包盲测）：

```text
          ┌───────────────┐
          │   左转闭环     │         ▲ 建筑立面（多方向）
          └──────┐ ┌──────┘
                 ▼ │
  [停顿1: 开头静止]─┼─► [停顿2: 去程过靶静止] ──┐   △ 三面体靶标（架高 ~1.5 m）
    (全场景自检)   │      (如左前/右前 2~3.5 m)  │   停顿2覆盖: front + left/right + top
                 │ ▲                           │   停顿3(反向)覆盖另一侧3雷达
  [停顿4: 结尾静止]◄─┼─  [停顿3: 回程过靶静止] ◄──┘   两停合计覆盖全部 5 对可共视雷达
    (全场景自检)   │ │
          ┌──────┘ └──────┐
          │   右转闭环     │
          └───────────────┘
```

1. **停顿 1（开头静止，3–5 s）**：原地完全静止，用于全场景跨雷达点面残差、共地面 `z_span`、Airy 96 通道健康度与 Mod-4 锯齿基线估计。
2. **8 字前半圈 + 停顿 2（去程过靶静止，3–5 s）**：平稳行驶并包含直行与转向，在靶标位于车体**左前或右前**（推荐 `x ∈ [+1.5, +3.5] m, |y| ∈ [2.0, 3.8] m`）时完全停稳。
3. **8 字后半圈 + 停顿 3（回程过靶静止，3–5 s）**：完成另一方向转向环路，回程使靶标位于车体**另一侧前向**并完全停稳，使去程+回程合计覆盖 `front-top`、`front-left`、`front-right`、`left-top`、`right-top` 全部 5 对可共视雷达。
4. **停顿 4（结尾静止，3–5 s）**：回到平整地面完全停稳，用于全场景静止复验与起止平地共面约束。

> 全部静止停顿段均由程序自动检出，并从动态训练查询帧及 `±4 s` 局部训练地图中严格剔除（`zero_leakage = 0`）。

### 2. 录包命令与自检

在车端或能收到车辆 ROS 2 话题的终端中录制 MCAP 包：

```bash
source /opt/ros/humble/setup.bash
mkdir -p ~/calib_bags/aps003 && cd ~/calib_bags/aps003

ros2 bag record -s mcap -o "base2sensorkit_$(date +%Y%m%d_%H%M%S)" \
  /sensing/lidar/front/pointcloud_raw_ex \
  /sensing/lidar/left/pointcloud_raw_ex \
  /sensing/lidar/right/pointcloud_raw_ex \
  /sensing/lidar/top/pointcloud_raw_ex \
  /sensors/imu/data \
  /vehicle/status/velocity_status \
  /tf /tf_static
```

录包完成后用 `ros2 bag info <bag_dir>` 核查：
- 四路 `sensor_msgs/msg/PointCloud2`、`/sensors/imu/data`、`/vehicle/status/velocity_status` 与 `/tf_static` 消息数均大于 0；
- 四路点云的 `frame_id` 对应 `rslidar_airy_front`、`rslidar_airy_left`、`rslidar_airy_right`、`rslidar`，且 `/tf_static` 能连通 `base_link → sensor_kit_base_link → 各雷达 / IMU`（支持 `rslidar_airy_front_imu` 等多跳挂载）。

---

## 快速上手

### 方式一：一线桌面 GUI（推荐日常标定与验收）

```bash
python3 scripts/launch_gui.py
# 可选：启动时预填录包目录，或直接加载已有报告离线复验
python3 scripts/launch_gui.py --bag data/aps003/base2sensorkit_20261217_142125
python3 scripts/launch_gui.py --report outputs/aps003/calibration_report.json
```

桌面界面包含 5 个核心标签页，按一线标定验收流程编排：

1. **总览与门禁**：
   - 顶部紧凑展示**交付建议徽章**（`建议交付` / `需人工复核` / `不建议交付`）、验证范围（`单包自检` / `双包盲测`）及「完整诊断」弹窗入口。
   - **标定验收检查表**固定按业务顺序展示 **5 行（双包 6 行）**：`各雷达健康度` → `地面高度与贴地` → `base_link 质量` → `静止点云重合度` → `静态靶标复验` →（`跨包盲测`）。异常行自动置顶；开发诊断项正常时自动隐藏、异常时置顶冒泡。
   - **单击任意行**在底部详情栏查看完整中文诊断与排查建议；**双击对应行**直接跳转到专项页。
   - **交付防呆**：点击「导出标定交付包…」时，`WARN` 弹窗列出异常摘要需人工确认；`FAIL` 阻止误导出普通交付包（仅允许导出诊断报告）。
2. **静态靶标 3D 复验**：
   - 左右 7:3 布局，支持在各静止靶标段之间切换，一键切换外参方案（**动态标定解** vs **原厂 `/tf_static`** vs 可选对照 YAML）与评价口径（**锁定原生面** vs **自由重提面**）。
   - 支持勾选/取消「Airy 四通道去锯齿（Mod-4）」即时重算对比；支持手动微调 6 个 ROI 边界并持久化保存（`roi_overrides.json`，下次重跑自动复用），也可一键「恢复自动 ROI」。
3. **四雷达标定**：查看 18×18 条件数/秩、平地约束诊断、相对 `/tf_static` 六轴修正量、起止/全部静止自检对比表，以及右下角「关键指标解读」弹窗。
4. **`base_link` 指标可视化**：60 FPS 帧步调 3D 轨迹视口（雷达蓝线 vs 轮速橙线、起终点锚定重合、三轴姿态标记、地平面网格、高度放大 `1×/自动/5×/10×/50×`、拖动自动轻量 LOD），支持切换原厂/标定外参及自检/盲测范围。
5. **`base_link` 标定**：展示 6-DoF 外参、轮速内参（`s_omega, b_v, s_v, lag`）、关键帧直/左/右转分布及运动/地面残差表。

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

### 方式三：RViz2 实车验收与离线 A/B 外参对比

```bash
# 1. 跨 Wi-Fi 实车实时验收（无需车端装 rviz2，车端 SSH 降采样 5Hz，退出自动还原车端 cyclonedds.xml）
./scripts/rviz/remote_rviz.sh 192.168.2.123

# 2. 离线 A/B 外参秒切对比（零车端依赖，按 1/2/Space/a 在原厂橙框与新标定青框之间秒切）
./scripts/rviz/offline_ab_rviz.sh \
  data/aps003/base2sensorkit_bag_1 \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml

# 3. 离线整段动态播放（支持 .mcap / .db3，Space 暂停、←/→ 跳转、,/. 逐帧、1/2 实时切外参）
./scripts/rviz/offline_ab_rviz.sh \
  data/aps003/base2sensorkit_bag_1 \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml --play
```

详细配置（含 Windows Hyper-V 防火墙放行、快捷键清单、`.npz` 快照制作与异常断网还原）见 [scripts/rviz/README.md](scripts/rviz/README.md) 与 [docs/SCRIPTS.md](docs/SCRIPTS.md)。

---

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

---

## 验收门禁与核心指标速查

| 一线验收项（GUI 主表） | 对应底层门禁 / 维度 | 正常参考 / 告警阈值 |
|---|---|---|
| **各雷达健康度** | `sensor_health` + `per_lidar_consistency` | Airy 96 通道俯仰中位偏差 `≤ 0.40°`、近远地面弯曲差 `≤ 0.70°`；各雷达异常比值 `≤ 1.5 倍`（`> 1.8 倍` 置顶高亮） |
| **地面高度与贴地** | `static_self_check (z_span)` + `base_link` 地面 | 四雷达共地面 `z_span` 不劣于原厂；`base_link` 四雷达地面 `|z|` 中位数最大偏差 `≤ 2 cm` 正常（`> 2 cm` 关注，`> 5 cm` 警告） |
| **base_link 质量** | `base_link_keyframes` + 运动残差 | 直行/左转/右转三方向齐全；滑窗平移 RMS `≤ 2 cm` 正常（`> 5 cm` 警告）、横向速度残差 `≤ 1 cm/s` 正常（`> 3 cm/s` 警告） |
| **静止点云重合度** | `static_self_check`（全局 + 分对） | 至少 5 对共视且连通 4 雷达；总体点面 RMS 与 `z_span` 优于原厂；单对 RMS `≤ 65 mm` 且相对原厂无 `> 10% 且 > 5 mm` 退化 |
| **静态靶标复验** | `target_eval`（V05 + 角点 + 单向 RMS） | 5/5 可共视雷达对覆盖；逐面法向 `≤ 15°`、双向 RMS `≤ 5 cm`、P95 `≤ 10 cm`；角点 3D 距离 `≤ 5 cm`（`> 8 cm` FAIL）；最差单向 RMS `≤ 5 cm` |
| **跨包盲测** *(双包可见)* | `holdout_regression` | 12 有向雷达对 × 3 表面（总体/立面/地面）相对原厂无 `> 10% 且 > 5 mm` 退化 |

> 开发诊断门禁（`零泄漏`、`四雷达收敛`、`四雷达 18×18 条件数`）通过时自动收纳于「四雷达标定」页与「完整诊断」弹窗，一旦异常即刻置顶主表。详细计算公式与完整阈值见 [docs/METRICS_AND_GATES.md](docs/METRICS_AND_GATES.md)。

---

## 性能加速与并发策略

- **双精度 C 协方差内核（`calib/_covariance.c`）**：首次提取面片时自动调用 `gcc`/`cc` 以 `-O3 -ffp-contract=off -shared -fPIC` 编译并按平台+源码 SHA-256 缓存在 `$XDG_CACHE_HOME/aps_calibration_suite`（默认 `~/.cache/aps_calibration_suite`），逐字节严格一致。无法编译或数值自检失败时自动回退至 NumPy；设置 `APS_DISABLE_COVARIANCE_KERNEL=1` 可强制禁用。
- **并发与缓存**：
  - 统一流水线默认 `workers = min(8, cpu_count)`，自动调度双包轨迹合并并发、双包纯 LO 2 进程并发、`base_link` 与 `target_eval` 阶段重叠，并将单进程 LIO/纯 LO 线程池上限控制在 4 线程以内防止超订；
  - 传入 `--workers 1` 可完全关闭并行查询以便排查；
  - 包内自动维护轨迹、面片、轮速、Mod-4 与 LIO 指纹缓存，重复调参/复验热跑可提速 **2.8× 以上**。

---

## 更多文档

- **[脚本与 CLI 完整使用手册 (`docs/SCRIPTS.md`)](docs/SCRIPTS.md)**：全部入口脚本、参数说明、环境变量、底层分阶段工具与常见问题排查。
- **[新改动与功能演进清单 (`CHANGELOG.md`)](CHANGELOG.md)**：从 `lidar_cube_viewer V05` 演进至今的 11 个阶段与 RViz2 工具链完整新功能与实测数据汇总。
- **[指标口径与门禁标准 (`docs/METRICS_AND_GATES.md`)](docs/METRICS_AND_GATES.md)**：全部指标计算公式、阈值表、弱面保护与交付判定规则。
- **[RViz2 实车与离线对比手册 (`scripts/rviz/README.md`)](scripts/rviz/README.md)**：跨机免装包实车 RViz2 与离线 A/B 对比操作指南。
