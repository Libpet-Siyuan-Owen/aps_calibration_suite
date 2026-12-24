<h1 align="center">更新日志</h1>

<p align="center"><a href="README.md">项目首页</a> &nbsp; · &nbsp; <a href="docs/SCRIPTS.md">脚本手册</a> &nbsp; · &nbsp; <a href="docs/METRICS_AND_GATES.md">质量门禁</a> &nbsp; · &nbsp; <a href="scripts/rviz/README.md">RViz2 验收</a> &nbsp; · &nbsp; <strong>更新日志</strong></p>

## v1.1.0 · GUI 离线 RViz2 联动、鲁棒性增强与独立外参分支

### 桌面 GUI 集成离线 RViz2 A/B 对比与动态播放浮窗（Phase 15）
- **双入口单实例浮窗（`gui/rviz_panel.py`、`gui/rviz_launcher.py`、`gui/dynamic_view.py`）**：在主工具栏与「总览与门禁」页新增「RViz 点云对比…」按钮，自动预填当前报告的训练/盲测包与整车标定 YAML，自动探测并分配空闲本机 `ROS_DOMAIN_ID`（`50–100`，纯 `lo` 隔离），并在关窗时按进程组彻底回收全部子进程。
- **书签直达、时间轴与快速响应（`scripts/rviz/offline_ab_rviz.py`）**：新增 `--control-stdin` 逐行 JSON 控制协议、静止段绝对纳秒书签一键跳转、50 ms 拖动节流、`0.25× / 0.5× / 1× / 2×` 倍速、OLD/NEW 与 `2s 自动闪烁`；优化单 MCAP 顺播窗口复用、最近非空帧解码与控制命令即时中断自动换帧，大幅降低暂停与切换延迟。
- **WSLg 置顶体验打磨（`gui/rviz_topmost.py`）**：支持「总在最前」同步 Win32 `RAIL_WINDOW` 与 XWayland 输入栈层级，杜绝浮窗重叠点击穿透至下层 RViz2，恢复非激活状态标题栏拖动，并提供 8 组窗口级快捷键（`Space`、`←/→`、`,/.`、`1`、`2`、`a/A`）。

### 标定鲁棒性增强（Phase 13–14）
- **激光雷达坏帧与非递增时间戳跳帧容错（`calib/check_lidar_extrinsics.py`、`calib/extract_motion.py`）**：自动跳过孤立零戳、非递增或解包坏帧并在下一有效帧置 `GAP` 重建局部地图，同时严格保留坏帧占比上限与 IMU/顶雷达连续性门禁。
- **自动靶标 ROI 抗动态拖尾粘连（`calib/target_eval.py`）**：仅对最大跨度 `> 2.2 m` 的超大连通团按 `75% / 85% / 92%` 体素命中分位逐级剥离低密度运动拖尾，避免静止段外缘动态点云粘连导致自动靶标定位偏离。

### 现场文档、视频教程与独立外参分支
- **可视化文档与视频教程（Phase 12 & 14）**：新增 4 张矢量 SVG 流程图（`banner.svg`、`figure8_collection.svg`、`pipeline_architecture.svg`、`rviz_workflow.svg`）、`480p` 精剪标注现场录包教程视频（`field_recording_tutorial.mp4` + `.srt` + 封面图）与两次过靶实拍机位参考图；首页置顶含 `1 GiB` 写缓冲的标准 `ros2 bag record -s mcap` 指令。
- **物理隔离外参分支与专用同步脚本**：建立独立 orphan 数据分支 **`extrinsics`** 归档全车交付 YAML 与汇总清单，新增 `scripts/update_extrinsics_branch.sh` 实现不触碰 `main` 的单独外参同步。
- **测试覆盖升级**：自动化单元测试由 189 项扩充至 **238 项**（新增 `tests/test_phase13.py` 与 `tests/test_rviz_gui.py`）。

---

## v1.0.0 · 动态联合标定与整车验收

以下记录从 [lidar_cube_viewer · V05master](https://github.com/libpet-co/lidar_cube_viewer/tree/V05master) 到统一套件的功能与测试结果。

[采集](#capture) · [算法](#model) · [质量](#quality) · [桌面验收](#desktop) · [交付](#export) · [性能](#speed) · [测试](#tests)

<a id="capture"></a>

### 采集与工作流（Phase 1–3）

- **“一包两标 + 四停复验”统一工作流**：
  - 将四雷达动态 18 维闭环联合标定、`base_link` 两阶段自适应关键帧手眼标定与 V05 三面体靶标 3D 评价引擎整合至统一仓库（`calib/`、`gui/`、`v05/`、`scripts/`、`tests/`）。
  - 现场只需录制 1 个 8 字动态 MCAP 包（含起止全场景静止 + 往返 2 次过靶静止），即可同步求解全部外参与轮速内参；支持传入第 2 个独立录包做跨包盲测。
- **自动 4 停分段与严格零泄漏隔离（`calib/segmentation.py`）**：
  - 基于四路单雷达运动学与可选轮速信号自动识别 `start_static`、`target_static[]`、`end_static` 与 `dynamic` 段；默认静止同步窗口适配 10 Hz 异步四雷达（`60 ms`）。
  - 所有静止段（含可选 `--buffer-s` 边界缓冲）从动态训练查询帧、`±4 s` 局部地图与插值端点中严格剔除，并输出 `zero_leakage` 门禁校验（实测 `leak_count = 0`）。
- **零 `source` 运行环境引导与多跳 IMU 自动识别**：
  - `calib/_calibration_runtime.py` 实现运行路径与 ROS 动态库自动引导；只读源目录自动将中间产物重定向至外部 `--output-dir`，避免误写源数据。
  - `calib/extract_motion.py` 与 `calib/pipeline.py` 自动识别实际 IMU `frame_id`（兼容传统 `imu_link` 与旋转安装的内置 `rslidar_airy_front_imu`），支持多跳 `/tf_static` 链式合成与水平车体 yaw 轴陀螺仪投影，并在交付 YAML 中严格保留原厂 IMU 直接父节点拓扑。

<a id="model"></a>

### 建模与异常数据处理（Phase 4–6 & 实车鲁棒性）

- **MCAP 内存级 Airy 四通道周期（Mod-4）锯齿补偿（Phase 4，`calib/channel_bias.py`）**：
  - 复用 V05 块内去均值算法，直接流式读取开头静止段（最多 4 帧、`0.4–6.0 m`），仅在 `ptp >= 6.0 mm` 时激活补偿（限幅 `±20.0 mm`），结果缓存至 `channel_bias_mod4.json`，全程纯内存执行、严禁改写原始录包。
  - 实测重锯齿车辆（`front/left/right = 19.28 / 11.22 / 11.97 mm`）靶标角点误差由 `5.45 cm` 降至 `3.30 cm (PASS)`。
- **默认启用 `top` 参考起止平地共面软约束（Phase 5，`calib/calibrate_four_lidars_joint.py`）**：
  - 针对 Airy 雷达普遍存在的远距地面碗状上翘现象，引入基于起止静止段同步原生地面的齐次平面约束（默认权重 `λ = 0.6`，每段至少 3 组四雷达同步平面，单次约束信息矩阵迹封顶于动态信息矩阵迹的 `15%`），以 `top` 雷达为参考统一对齐地面高度与法向，同步帧不足自动优雅退回纯动态求解。
  - 实测四雷达起止共地面 `z_span` 由 `1.62 cm` 压至 `0.60 cm`（多车压至 `0.26–1.45 cm`），条件数同步改善。
- **V05 靶标复验全面升级与手动 ROI 持久化（Phase 6，`calib/target_eval.py`）**：
  - 正式提面完整接入 V05 **十种子固定投票 + 1 cm 精细质心 + 2.5 cm 剥边 `ortho3` 正交精修**，同时在精细支持点上补算无正交约束的独立拟合对照指标；
  - 自动 ROI 单侧外扩由 `0.20 m` 收紧至 **`0.10 m`**（8 场景 16 对实测杂点剔除后平均角点、法向、双向 RMS 全面改善）；
  - 新增 `<100` 内点弱面与投票回退中文提示；
  - 支持在 GUI 3D 复验中按段保存手动 ROI 至 `roi_overrides.json`（原子写入 + 并发锁），下次重跑标定或重载报告自动复用，并支持一键「恢复自动 ROI」。
- **实车传感器异常数据受控容错**：
  - `calib/align_relative_3d.py::unpack_timed_pc2`：自动剔除雷达丢包恢复时混入的 `≤ 5%` 异常逐点时间戳跳变脏点（超过 5% 仍严格报错）；
  - `calib/extract_motion.py::motion_data`：自动受控排序去重 500 Hz IMU/轮速偶发 `≤ 0.5%` 且最大倒退 `≤ 20 ms` 的微小时间戳乱序（更严重乱序仍严格报错）。

<a id="quality"></a>

### 通用质量门禁与 Airy 硬件健康体检（Phase 10）

- **原始点云 Airy 传感器健康度检查（`calib/sensor_health.py`）**：
  - 只读读取开头静止段每颗 Airy（`front/left/right`）最多 4 帧，对 96 通道按 $\theta_c(r) = \theta_{c,\infty} + k_c / r$ 拟合消除近距光学原点偏置，计算相对三雷达逐通道中位数的俯仰偏差 $\Delta\theta_i$、相邻通道角间距 std，以及近圈（`0.55–1.5 m`）vs 远圈（`2.5–5.5 m`）地面法向弯曲差 $\theta_{\text{bend}}$（附方位覆盖角保护，避免窄弧误报）。
  - 任一雷达 $|\Delta\theta_i| > 0.40^\circ$ 或 $\theta_{\text{bend}} > 0.70^\circ$ 即触发 `sensor_health` `WARN`（精准捕获固件落后/配置表异常的异常雷达，正常车零误报）。
- **分雷达一致性 $S_i$、跨包分方向退化与静止分对护栏（`calib/pipeline.py`）**：
  - `per_lidar_consistency`：计算每颗雷达关联 3 对与其余 3 对中位残差比值 $S_i$（`> 1.5` 警告、`> 1.8` 标高危置顶）；
  - `holdout_regression`：逐 12 有向对 × 3 表面检查相对原厂是否退化（`> 10%` 且 `> 5 mm`）；
  - `static_self_check`：在全局 RMS/`z_span` 基础上新增分雷达对超限（`> 65 mm`）与退化护栏，防止单对异常被全局平均掩盖；
  - `target_eval`：在保留 V05 评级基础上补充角点 3D 距离（`> 5 cm` WARN / `> 8 cm` FAIL）与最差单向点面 RMS（`> 5 cm` WARN）校验，并明确区分观测通过次数与唯一可共视雷达对覆盖数。

<a id="desktop"></a>

### 一线桌面 GUI、3D 可视化与交付防呆（Phase 7 & 11）

- **面向一线人员的 5(+1) 行精简验收总览（Phase 11，`gui/state.py`、`gui/dynamic_view.py`）**：
  - 重构「总览与门禁」为四列自适应无横向滚动表格（`检查项目 ｜ 状态 ｜ 检查结果 ｜ 处理建议`），固定按业务顺序展示 5 行（双包 6 行）：`各雷达健康度`、`地面高度与贴地`、`base_link 质量`、`静止点云重合度`、`静态靶标复验`、`跨包盲测`，异常行自动置顶；
  - 开发诊断项（零泄漏、收敛性、18×18 条件数）正常时隐藏于「完整诊断」与「四雷达标定」页，异常时自动置顶冒泡；
  - 静态靶标覆盖度固定以物理可共视的 **5 对**为分母统计，异常统一给出「查看静态靶标 3D 复验，适当收缩ROI」操作指引；
  - 新增单击联动详情栏、双击跳转对应专项页、四雷达/`base_link` 页右下角「关键指标解读」弹窗，以及导出交付防呆（`WARN` 弹窗确认、`FAIL` 拦截普通交付包导出并仅允许导出诊断报告）。
- **60 FPS `base_link` 3D 轨迹复验面板（Phase 7 & 9.1，`gui/base_link_panel.py`、`gui/base_link_tracks.py`）**：
  - 7:3 布局，支持切换原厂/标定外参、自检/盲测范围、高度放大（默认 `1×`）与 5 个图层；
  - 轮速关键帧起点 XYZ 精确锚定至雷达起点并按航向水平积分，三轴姿态标记在 `1×` 模式下保持视觉各向同性等长；
  - 优先选用 WSL 本地 Noto CJK 字体 + `KeyframeLabel` 布局缓存 + 统一 60 FPS 帧步调交互控制器 + 拖动/滚轮轻量 LOD（停歇 100 ms 自动恢复），实测完整重绘 `413 → 94 ms`、拖动重绘 `12 ms (~83 FPS)`、高频连续拖动帧率由 `0 → 54.8 FPS`。

<a id="export"></a>

### 整车交付与 RViz2 实车/离线验收闭环（Phase 8 & `scripts/rviz/`）

- **整车 Autoware `/tf_static` 自动合并交付（Phase 8，`calib/pipeline.py`）**：
  - 自动读取训练包原厂 `/tf_static`，以标定外参替换对应边并保留相机、`map → viewer` 等全部未标定边，执行唯一父节点、无环与有限值校验后输出 `<vehicle_id>_calibrated_tf_static.yaml`（同步写入交付目录与可写录包根目录），支持从历史报告一键补生成。
- **跨机免装包 RViz2 实车验收与离线 A/B 外参对比工具链（`scripts/rviz/`）**：
  - `remote_rviz.sh` + `vehicle_bbox_publisher.py`：跨 Wi-Fi 单播车端无需安装 RViz2 的方案，自动识别双无线网卡路由、幂等备份/替换并在退出时自动还原车端 `cyclonedds.xml` 与重启服务；车端通过 SSH 对四路原始 `pointcloud_raw_ex` 做 3 cm 体素降采样（`5 Hz Best Effort`），并同步发布右雷达右侧 **40 cm 半圆零滤波原始点云与半透明柱框**及全车半透明长方体框。
  - `offline_ab_rviz.sh` + `offline_ab_rviz.py`：纯本机回环（`cyclonedds_local.xml` + `Reliable` QoS），支持 `.mcap`/`.db3` 目录或单文件及轻量化 `.npz` 静态快照秒开；支持静止帧 `1`/`2`/`Space`/`a`（2 秒自动闪烁）秒切，以及 `--play` 整段动态播放（时间轴随机跳转 + 40 帧 LRU 缓存 + 播放/暂停状态下实时切换 OLD/NEW 外参并重拼融合点云）。

<a id="speed"></a>

### 性能与数值一致性（Phase 9.2–9.4）

在严格保证全部交付 YAML、轨迹 NPZ 与上千项报告数值**逐字节零差异**的前提下：
- **双精度 C 协方差内核 + 线程池精确查询（Phase 9.4，`calib/_covariance.{c,py}`、`calib/iterated_lio.py`、`calib/align_relative_3d.py`）**：`-O3 -ffp-contract=off` 自动编译缓存 + 透明 NumPy 回退 + 非平衡 KD 树与等距回查，4 组实包 LIO 总耗时 `182.04 → 96.30 s`（**提速 1.89×**），纯 LO 提速 **1.44×**；
- **双包冷跑并发提速（Phase 9.3）**：双包轨迹合并单进程池并发构建 + 双包纯 LO 2 进程并发，实测双包全量冷跑 `558.48 → 441.83 s`（**-20.9%**）；
- **单包热跑与阶段重叠（Phase 9.2 + MCAP 索引 + LIO/轮速缓存）**：`base_link` 与 `target_eval` 并发重叠、MCAP 时间索引跳转（`target_eval` `94.35 → 18.82 s`）、ZIP level-1 无损场景压缩、轮速与 LIO 指纹缓存，单包热跑端到端墙钟 `218.84 → 76.91 s`（**提速 2.85×**）。

<a id="tests"></a>

### 质量保障与工程化整理

- 自动化单元测试由初期 37 项扩充至 **189 项**（覆盖分段零泄漏、四雷达 18 维与平地雅可比、C 内核与多进程 fork 安全、双包并发、Mod-4 去锯齿、V05 十种子+`ortho3`、手动 ROI 持久化、Airy 健康度与分对退化门禁、整车 TF 合并以及 30 项真实 Tk GUI 交互回归测试）。
- 清理仓库中来自历史静态/实验分支的 10 个未引用一次性研究脚本，规范可执行权限、`requirements.txt`、`.gitignore` 与全套使用文档。
