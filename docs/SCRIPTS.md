<h1 align="center">脚本与命令行手册</h1>

<p align="center"><a href="../README.md">项目首页</a> &nbsp; · &nbsp; <strong>脚本手册</strong> &nbsp; · &nbsp; <a href="../docs/METRICS_AND_GATES.md">质量门禁</a> &nbsp; · &nbsp; <a href="../scripts/rviz/README.md">RViz2 验收</a> &nbsp; · &nbsp; <a href="../CHANGELOG.md">更新日志</a></p>

从仓库根目录执行。首次使用请先完成[环境安装](../README.md#setup)。

| 任务 | 入口 | 适用场景 |
|---|---|---|
| [加载环境](#env) | `source scripts/env.sh` | 配置 ROS、消息包与第三方库 |
| [桌面验收](#gui) | `scripts/launch_gui.py` | 选择录包或打开已有报告 |
| [批量标定](#cli) | `scripts/run_calibration.py` | 单包自检、双包盲测与导出 |
| [实车远程](#remote) | `remote_rviz.sh` | 观察车上当前外参 |
| [离线对比](#offline) | `offline_ab_rviz.sh` | 同帧切换外参、动态播放 |
| [更新外参分支](#extrinsics-sync) | `scripts/update_extrinsics_branch.sh` | 单独同步全车外参到 `extrinsics` 分支（不影响 `main`） |
| [分阶段诊断](#debug) · [FAQ](#faq) | `calib/` | 定位依赖、数据与门禁异常 |

<a id="env"></a>

## 1. 环境加载与环境变量 (`scripts/env.sh`)

从仓库根目录使用 `source` 加载环境（请勿直接 `./scripts/env.sh` 执行）：

```bash
source scripts/env.sh
```

脚本按顺序加载：
1. ROS 2 Humble 基础环境（`/opt/ros/humble/setup.bash`）
2. Autoware / 自定义消息 overlay（提供 `autoware_vehicle_msgs`）
3. 仓库根目录与第三方 Python 依赖路径（`.deps` 与 `.deps/refs/*`）

### 支持的环境变量

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `APS_ROS_SETUP` | `/opt/ros/humble/setup.bash` | ROS 2 基础安装脚本路径 |
| `APS_ROS_OVERLAY` | 自动探测 `../../install/local_setup.bash` | 包含 `autoware_vehicle_msgs` 的 ROS 2 工作空间 `install` 目录或 `local_setup.bash` 路径 |
| `APS_PYTHON_DEPS` | 自动探测 `<repo>/.deps` 及相邻兼容目录 | 第三方 Python 依赖目录（如离线打包的 `mcap`、`excalibur`、`motion3d` 等） |
| `APS_DISABLE_COVARIANCE_KERNEL` | 未设置（默认启用 C 内核） | 设为 `1` 时强制禁用双精度 C 协方差加速内核，改用纯 NumPy 实现 |
| `XDG_CACHE_HOME` | `~/.cache` | C 协方差内核共享库缓存目录（写入 `$XDG_CACHE_HOME/aps_calibration_suite`） |
| `CAR_USER` | `libpet-aps` | 仅 `remote_rviz.sh` 使用：车端 SSH 登录用户名 |
| `SSH_KEY` | `$HOME/.ssh/id_ed25519_libpet_aps` | 仅 `remote_rviz.sh` 使用：车端免密登录私钥路径 |

> [!TIP]
> `scripts/launch_gui.py`、`scripts/run_calibration.py` 与 `scripts/rviz/offline_ab_rviz.py` 在启动时均会自动调用 `bootstrap_runtime_paths()`（CLI/GUI 还会调用 `ensure_ros_library_path()`），未手动执行 `source scripts/env.sh` 时也能自动补齐 Python 与 ROS 动态库路径。

---

<a id="gui"></a>

## 2. 一线桌面 GUI (`scripts/launch_gui.py`)

启动统一的动态标定与 3D 复验桌面应用（需要 WSLg、X11 或 `xvfb-run` 图形会话）：

```bash
# 直接启动空界面
python3 scripts/launch_gui.py
# 或使用可执行权限直接运行
./scripts/launch_gui.py

# 启动时预填待标定的 MCAP 录包目录
./scripts/launch_gui.py --bag data/aps003/base2sensorkit_bag_1

# 启动时直接加载已有报告进行离线复验与交付导出
./scripts/launch_gui.py --report outputs/aps003_delivery/calibration_report.json
```

### 参数说明

| 参数 | 类型 | 说明 |
|---|---|---|
| `--bag BAG` | 目录路径 | 启动后自动填入「动态 MCAP 录包目录」输入框 |
| `--report REPORT` | 文件路径 | 启动后自动加载指定 `calibration_report.json` 及关联 3D 靶标/轨迹场景 |

### 界面常用交互速查

- **总览与门禁页**：单击任意验收行在底部查看完整诊断与建议；双击直接跳到对应的专项页；点击「完整诊断」查看 9 项底层门禁原文；点击「导出标定交付包…」导出 YAML/JSON/HTML（带 WARN 确认与 FAIL 拦截防呆）。
- **静态靶标 3D 复验页**：
  - 切换靶标静止段、外参方案（动态标定解 / 原厂 `/tf_static` / 对照 YAML）与口径（锁定原生面 / 自由重提面）；
  - 勾选/取消「Airy 四通道去锯齿（Mod-4）」后台即时重算 3D 与指标；
  - 修改 6 个 ROI 边界后点击「按当前 ROI 重算指标」，成功后自动持久化写入 `roi_overrides.json`（下次重跑标定或重载报告自动沿用）；点击「恢复自动 ROI」清除持久化覆盖。
- **`base_link` 指标可视化页**：
  - 左键拖动旋转、中键平移、右键上下拖动或滚轮缩放（60 FPS 轻量帧步调，松手/滚轮停歇 100 ms 自动恢复完整图层）；
  - 可切换外参、数据范围（自检/盲测）、运动方向、高度放大倍率（`1× / 自动 / 5× / 10× / 50×`）与 5 个显示图层。
- **RViz 点云对比浮窗（「RViz 点云对比…」）**：
  - 顶栏与总览页双入口单实例，自动预填当前报告的训练/盲测录包与整车 YAML，自动探测空闲本机 `ROS_DOMAIN_ID`（`50–100`）纯 `lo` 隔离并在关窗时回收进程组；
  - 支持时间轴拖动、静止段书签一键直达、倍速（`0.25× / 0.5× / 1× / 2×`）、OLD/NEW/2s 自动闪烁、WSLg「总在最前」（防点击穿透与标题栏拖动）；
  - 快捷键：`Space` 播放/暂停 · `← / →` 退/进一秒 · `, / .` 退/进一帧 · `1` 原厂 · `2` 标定 · `a / A` 2s 自动闪烁。

---

<a id="cli"></a>

## 3. 一键端到端标定 CLI (`scripts/run_calibration.py`)

`scripts/run_calibration.py` 是 `python3 -m calib.pipeline` 的便捷入口，适合服务器批量作业或脚本化集成。

### 完整参数表

<details>
<summary>展开 CLI 调用格式</summary>

```text
usage: run_calibration.py [-h] [--output-dir OUTPUT_DIR]
                          [--vehicle-id VEHICLE_ID]
                          [--holdout-bag HOLDOUT_BAG] [--suggested SUGGESTED]
                          [--artifacts-name ARTIFACTS_NAME]
                          [--workers WORKERS] [--rebuild-tracks]
                          [--rebuild-patches] [--rebuild-motion]
                          [--buffer-s BUFFER_S] [--skip-base-link]
                          [--skip-target-eval]
                          [--mod4-desawtooth | --no-mod4-desawtooth]
                          [--flat-ground-weight FLAT_GROUND_WEIGHT]
                          [--no-flat-ground-constraint]
                          bag
```

</details>

| 参数 | 默认值 | 说明 |
|---|---|---|
| `bag` | *(必填)* | 训练用 ROS 2 MCAP 录包目录 |
| `--output-dir DIR` | `<bag>/<artifacts-name>/delivery` | 交付输出目录（写入 `*_calibrated_tf_static.yaml`、`sensor_kit_calibration.yaml`、`calibration_report.json` 及 `target_eval/`） |
| `--vehicle-id ID` | 自动从录包父目录名推断 | 整车静态外参文件名前缀（生成 `<vehicle-id>_calibrated_tf_static.yaml`） |
| `--holdout-bag DIR` | 无 | 可选第 2 个独立录包目录，用于四雷达与 `base_link` 跨包盲测及分方向退化检测 |
| `--suggested YAML` | 无 | 可选第三方/静态对照外参 YAML，在静止自检与靶标复验中并列评分对比 |
| `--artifacts-name NAME` | `lidar_calib_artifacts` | 录包内缓存子目录名（必须为单级目录名） |
| `--workers N` | `min(8, cpu_count)` | 并发工作进程/线程预算；设为 `1` 可关闭并行查询 |
| `--rebuild-tracks` | `False` | 忽略已有缓存，强制重建四雷达单路 LO 轨迹与 `/tf_static` 缓存 |
| `--rebuild-patches` | `False` | 强制重建四雷达点云面片缓存 |
| `--rebuild-motion` | `False` | 强制重建 `base_link` 纯 LO 与校正 LIO 缓存 |
| `--buffer-s SEC` | `0.0` | 在每段静止区间前后额外隔离的缓冲秒数（进一步防止起停过渡帧混入动态训练） |
| `--skip-base-link` | `False` | 跳过 `base_link` 与 IMU 标定，交付文件中保留原厂 `/tf_static` 的 `base_link` 与 IMU 位姿 |
| `--skip-target-eval` | `False` | 跳过中间静止段的三面体靶标定位与 V05 复验 |
| `--mod4-desawtooth` / `--no-mod4-desawtooth` | 默认开启 | 是否在靶标复验中启用内存级 Airy 四通道周期（Mod-4）去锯齿补偿 |
| `--flat-ground-weight W` | `0.6` | 起止平地共面软约束权重 `λ`（以 `top` 为参考对齐高度与法向，信息矩阵迹封顶 15%） |
| `--no-flat-ground-constraint` | `False` | 关闭起止平地共面软约束（等价于 `--flat-ground-weight 0`） |

### 退出码

> [!IMPORTANT]
> 退出码 `0` 也可能对应 `WARN`。批处理请读取 `calibration_report.json` 的 `overall_status` 和 `gates`，再按[交付规则](METRICS_AND_GATES.md#decision)复核。

| 退出码 | 含义 |
|---:|---|
| `0` | 流水线完成且 `overall_status` 为 `PASS` 或 `WARN`（最终输出报告路径） |
| `1` | 流水线完成但存在 `FAIL` 门禁（例如不收敛、秩不足或靶标角点偏差 > 8 cm） |
| `130` | 被用户通过 `Ctrl+C` 或取消信号安全中断 |

### 典型命令示例

```bash
# 1. 标准单包全流程（使用全部默认推荐参数）
./scripts/run_calibration.py data/aps003/base2sensorkit_20261217_142125

# 2. 推荐生产交付：双包跨包盲测 + 指定车号 + 独立输出目录
./scripts/run_calibration.py \
  data/aps003/base2sensorkit_20261217_142125 \
  --holdout-bag data/aps003/base2sensorkit_20261217_142311 \
  --vehicle-id aps003 \
  --output-dir outputs/aps003_delivery \
  --workers 8

# 3. 与旧静态标定结果同屏对照（对比原厂 / 动态解 / V05 静态解）
./scripts/run_calibration.py \
  data/aps003/base2sensorkit_20261217_142125 \
  --suggested outputs/v05_static/suggested_extrinsics.yaml

# 4. 仅标定四雷达（跳过 base_link，无需 excalibur/motion3d）
./scripts/run_calibration.py data/aps003/base2sensorkit_20261217_142125 --skip-base-link

# 5. 从历史报告补生成整车 *_calibrated_tf_static.yaml
python3 -c '
from calib.pipeline import export_calibrated_tf_static_from_report
print(export_calibrated_tf_static_from_report("outputs/aps003_delivery/calibration_report.json", vehicle_id="aps003"))
'
```

---

<a id="remote"></a>

## 4. 实车远程 RViz2 验收 (`scripts/rviz/remote_rviz.sh`)

![RViz2 实车与离线工作流](assets/rviz_workflow.svg)

> [!WARNING]
> 在车辆停稳且允许重启服务时操作。确认车端已有原始 XML，并按[远程配置指南](../scripts/rviz/README.md#live)检查 WSL 防火墙。恢复时沿用启动时的 `CAR_USER` 和 `SSH_KEY`，若输出 `NO_BACKUP` 请手动核对 XML。

无需在车端安装 `rviz2`，在 WSL/Ubuntu 开发机通过 Wi-Fi 单播实时查看车端四路 3 cm 降采样原始点云、右雷达 40 cm 半圆零滤波原始点云、TF 坐标树及半透明车体包围盒。

```bash
# 常规启动（自动备份替换车端 cyclonedds.xml -> 提示重启车端服务 -> 启动 RViz2 -> 退出自动还原并重启）
./scripts/rviz/remote_rviz.sh 192.168.2.123

# 跳过交互式重启提示直接启动（适用于车端已重启就绪）
./scripts/rviz/remote_rviz.sh 192.168.2.123 --no-restart-prompt

# 若中途断网或异常退出未能自动还原，可一键恢复车端原始 cyclonedds.xml
./scripts/rviz/remote_rviz.sh 192.168.2.123 --restore-only

# 自定义车端用户名或 SSH 私钥
CAR_USER=myuser SSH_KEY=~/.ssh/my_key ./scripts/rviz/remote_rviz.sh 192.168.2.123
```

车端辅助节点 `scripts/rviz/vehicle_bbox_publisher.py` 由 `remote_rviz.sh` 自动通过 SSH 管道在车端运行，也可在车端或本机独立运行：

```bash
python3 scripts/rviz/vehicle_bbox_publisher.py --best-effort --max-hz 5
```

更多前置条件（如 Windows Hyper-V 防火墙放行）与显示项说明见 [scripts/rviz/README.md](../scripts/rviz/README.md)。

---

<a id="offline"></a>

## 5. 离线 A/B 外参对比与动态播放 (`scripts/rviz/offline_ab_rviz.sh`)

使用 `cyclonedds_local.xml` 锁定 `lo` 回环，点云采用 Reliable QoS，用于在同一帧静止点云或整段动态录包上瞬间切换对比 **OLD（原厂 `/tf_static` 或旧 YAML）** 与 **NEW（新标定 YAML）**。

### 快捷封装脚本 (`offline_ab_rviz.sh`)

```bash
# 1. 从录包静止帧启动 A/B 秒切对比（默认取 t=1.0s，提取包内 /tf_static 作为 OLD）
./scripts/rviz/offline_ab_rviz.sh \
  data/aps003/base2sensorkit_bag_1 \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml

# 2. 使用预提取的静态点云快照 .npz（仅静止模式）
./scripts/rviz/offline_ab_rviz.sh \
  outputs/static_samples/aps003_static.npz \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml

# 3. 整段动态播放模式（支持 .mcap / .db3 目录或单文件，播放中随时按 1/2 切 OLD/NEW）
./scripts/rviz/offline_ab_rviz.sh \
  data/aps003/base2sensorkit_bag_1 \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml --play
```

### 底层 Python 脚本 (`offline_ab_rviz.py`) 完整参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--bag PATH` | *(与 `--snapshot` 二选一)* | ROS 2 录包目录，或单个 `.mcap` / `.db3` 文件 |
| `--snapshot NPZ` | *(与 `--bag` 二选一)* | 预先导出的静态点云快照 `.npz` 文件 |
| `--new-yaml YAML` | 对比模式必填 | 新标定外参（如 `*_calibrated_tf_static.yaml`） |
| `--old-yaml YAML` | 自动提取包/快照内 `/tf_static` | 自定义旧/基线外参 YAML |
| `--time SEC` | `1.0`（`--play` 默认 `0.0`） | 静止取帧相对首条点云的秒数。动态模式指定起始偏移，`1.0` 会按 `0.0` 处理 |
| `--frames N` | `1` | 静止模式每颗雷达累计的帧数 |
| `--play` | `False` | 开启整段动态播放与时间轴随机跳转模式（含 40 帧 LRU 缓存） |
| `--rate MULT` | `1.0` | `--play` 模式初始播放倍速（支持 `0.25×`–`2.0×`） |
| `--save-snapshot PATH` | 无 | 将提取的静止四路点云与原厂 `/tf_static` 保存为独立 `.npz` 快照（省略 `--new-yaml` 时保存后即退出） |
| `--initial {old,new}` | `new` | 启动时默认展示的外参方案 |
| `--control-stdin` | `False` | 启用逐行 JSON 协议受控模式（供桌面 GUI「RViz 点云对比…」浮窗自动驱动，无需手动传入） |

制作轻量化离线静态快照示例：

```bash
python3 scripts/rviz/offline_ab_rviz.py \
  --bag data/aps003/base2sensorkit_bag_1 \
  --time 1.0 --frames 3 \
  --save-snapshot outputs/static_samples/aps003_static.npz
```

### 终端交互热键

在启动脚本的终端输入。切换外参时可勾选 `Concatenated_Z_Height` 检查融合地面。参见[图层与排查手册](../scripts/rviz/README.md)。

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

---

<a id="extrinsics-sync"></a>

## 6. 单独更新全车外参分支 (`scripts/update_extrinsics_branch.sh`)

仓库将各车验收外参统一存放在与 `main` 物理隔离的独立分支 **`extrinsics`**（`extrinsics/` 目录）中。平时修改代码并推送 `main` 绝不会覆盖外参；当需要新增或更新某台车的外参时，在仓库根目录运行本脚本即可通过临时 `git worktree` 单独提交并推送 `extrinsics` 分支：

```bash
# 1. 仅预览变更（不提交不推送）
./scripts/update_extrinsics_branch.sh /path/to/extrinsics_dir --dry-run

# 2. 单独更新某台车 YAML（以及外参汇总清单），自动刷新分支索引并单独推送 extrinsics
./scripts/update_extrinsics_branch.sh \
  /path/to/aps003_calibrated_tf_static.yaml \
  /path/to/外参汇总清单.md \
  -m "data: update aps003 extrinsics" --push
```

> [!NOTE]
> 默认仅增量新增或覆盖传入的文件（不会误删其他车辆外参）；如确需让 `extrinsics/` 与源目录完全镜像一致，可传入单个目录并附加 `--mirror`。仅允许 `.yaml`/`.yml`/`.md`/`.json`/`.txt` 文件同步，自动跳过其他文件。

---

<a id="debug"></a>

## 7. 底层分阶段标定与诊断 CLI（研发排查）

以下模块可单独调用以调试标定子阶段（执行前建议 `source scripts/env.sh`）：

| 命令 | 用途 |
|---|---|
| `python3 -m calib.calibrate_four_lidars_joint --bag <bag> [--bag <holdout>] [--output-dir <dir>]` | 单独运行四雷达 18 维闭环联合标定（独立接口默认平地约束关闭） |
| `python3 -m calib.extract_motion --pure [--relative <lidar.yaml>] <bag> <out.npz>` | 提取纯雷达局部地图里程计（LO）、原始 IMU、轮速与地面观测 |
| `python3 -m calib.calibrate_imu <train_lo.npz> [holdout_lo.npz] <out_dir>` | 单包或双包平面运动 IMU 偏置与 roll/pitch 标定 |
| `python3 -m calib.iterated_lio --imu <imu.json> <train_lo.npz> <corrected_lio.npz>` | 运行局部地图点面迭代误差状态 EKF（`w²` LIO，无轮速更新） |
| `python3 -m calib.adaptive_wheel_calibration --lio-dir <dir> --out <out_dir>` | 基于冻结 LO 与校正 LIO 轨迹执行两阶段自适应关键帧与轮速内参拟合 |
| `python3 -m calib.calibrate_base --train <a.npz> --holdout <b.npz> --out <out_dir>` | 传统双包 `base_link ← sensor_kit_base_link` 手眼标定对比工具 |
| `python3 -m calib.check_lidar_extrinsics --workers 8` | 四路独立雷达里程计与两套外参交叉比对工具 |
| `python3 -m v05.lidar_cube_viewer [静态六包机器目录]` | 保留兼容的 V05 六包静态靶标桌面查看器 |

---

<a id="faq"></a>

## 8. 常见问题排查 (FAQ)

<details>
<summary>Q1：运行 scripts/launch_gui.py 报错缺少 Tk 或无法打开窗口</summary>

- 安装系统 Tk：`sudo apt install python3-tk fonts-noto-cjk`；
- WSL2 需启用 WSLg（检查 `echo $DISPLAY` 应为 `:0`），无桌面服务器环境可通过 `xvfb-run -a python3 ...` 运行自动化脚本或仅使用 `scripts/run_calibration.py`。

</details>

<details>
<summary>Q2：读取动态录包时报 No module named 'autoware_vehicle_msgs' 或 No module named 'mcap'</summary>

- `mcap` 缺失：执行 `pip3 install --user mcap lz4 zstandard` 或设置 `export APS_PYTHON_DEPS=/path/to/.deps`；
- `autoware_vehicle_msgs` 缺失：配置包含该 ROS 2 消息包的工作空间 `export APS_ROS_OVERLAY=/path/to/autoware_ws/install/local_setup.bash`，再执行 `source scripts/env.sh`。

</details>

<details>
<summary>Q3：标定输入录包在只读目录中报错 Calibration output is inside a read-only source</summary>

- 传入外部可写输出目录即可：`./scripts/run_calibration.py <readonly_bag> --output-dir outputs/my_run`。流水线会自动将所有中间缓存与交付文件重定向至 `--output-dir`，不修改原录包目录。

</details>

<details>
<summary>Q4：GUI 验收表提示「各雷达健康度 警告」（某颗 Airy 俯仰偏差或弯曲超限）</summary>

- 这通常是雷达自身硬件/固件角度表异常（例如某颗 Airy 固件版本落后或 `cfg_v` 为全零导致 96 通道逐线仰角偏置），**并非单纯调参可修复**。请先核查该颗雷达的固件版本、出厂角度标定配置（DIFOP/Web 配置页）与机械安装，恢复正常后再重新录包标定。

</details>

<details>
<summary>Q5：静态靶标复验出现某对超限（如 5.05 cm WARN）或弱面警告</summary>

- 双击总览中的「静态靶标复验」进入 3D 视图，观察该段 ROI 框是否混入了支架立柱、地面或周边杂点；
- 在右侧适当收缩 6 个 ROI 边界后点击「按当前 ROI 重算指标」，满意后会自动保存至 `roi_overrides.json` 供后续复用；
- 若某面内点 `< 100`，说明停车位置偏远或部分遮挡，建议参考另一视角完整段或在更近位置（`x ∈ [1.5, 3.5] m`）重采。

</details>

<details>
<summary>Q6：remote_rviz.sh 启动后 RViz2 看不到车端点云</summary>

- 检查 Windows 管理员 PowerShell 是否已按 [scripts/rviz/README.md](../scripts/rviz/README.md) 放行了车端网段到 WSL 的入站 UDP 规则；
- 确认替换 `cyclonedds.xml` 后已重启车端 Autoware/prelaunch 服务；
- 确认车端运行正常且 `/sensing/lidar/{top,front,left,right}/pointcloud_raw_ex` 有数据输出。

</details>
