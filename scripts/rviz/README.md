# APS RViz2 实车验收与离线 A/B 外参对比工具 (`scripts/rviz/`)

本目录提供两套互补的 RViz2 外参验收工具，共享统一的可视化布局（四路分色点云、半透明车体长方体框、右雷达 40 cm 零滤波原始点云半圆框与融合高度图）：

1. **实车远程实时验收（`remote_rviz.sh`）**：无需在车端安装 `rviz2`，在 WSL/Ubuntu 开发机通过 Wi-Fi 单播实时查看实车四路点云与外参贴地/对齐效果，退出后自动还原车端网络配置；
2. **离线 A/B 外参秒切与动态播放（`offline_ab_rviz.sh`）**：完全离线、零车端依赖，在同一帧静止点云或整段 `.mcap`/`.db3` 动态录包上随时按 `1`/`2` 秒切对比「旧/原厂 `/tf_static`」与「新标定 YAML」。

---

## 一、实车远程实时验收 (`remote_rviz.sh`)

### 1. 首次使用前置条件（Windows 管理员 PowerShell 执行一次）

放行车端局域网（例如 `192.168.2.0/24`）到 WSL 的入站 UDP（CycloneDDS）：

```powershell
# 若已建过旧规则，直接更新网段：
Set-NetFirewallHyperVRule -Name "WSL-Allow-APS-Car" -RemoteAddresses "192.168.2.0/24"

# 若尚未建过规则，新建一条：
New-NetFirewallHyperVRule -Name "WSL-Allow-APS-Car" -DisplayName "Allow APS Cars to WSL" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol UDP -RemoteAddresses "192.168.2.0/24" -Action Allow
```

### 2. 一键启动（WSL / Ubuntu 终端）

```bash
./scripts/rviz/remote_rviz.sh 192.168.2.123
```

可通过环境变量自定义 SSH 账号与私钥：

```bash
CAR_USER=libpet-aps SSH_KEY=~/.ssh/id_ed25519_libpet_aps ./scripts/rviz/remote_rviz.sh 192.168.2.123
```

脚本会自动完成：
1. 自动检测本机出口网卡/IP 与车端回程无线网卡（兼容车端双同网段无线网卡）；
2. 幂等备份车端 `/home/<CAR_USER>/cyclonedds.xml` 为 `.orig`（永不覆盖原备份），写入兼容 Wi-Fi 单播与本地 `lo` 的临时配置；
3. 提示重启车端 Autoware / prelaunch 服务（按 `r` 自动通过 SSH 重启，或手动重启后按回车；传入 `--no-restart-prompt` 可跳过提示）；
4. 通过 SSH 在车端运行 `vehicle_bbox_publisher.py --best-effort --max-hz 5`（车端订阅 4 路最原始 `pointcloud_raw_ex` 做 3 cm 体素降采样至 5 Hz，大幅节省 Wi-Fi 带宽，同时无滤波发布右雷达右侧 40 cm 半圆区域原始点云与全车半透明长方体框），并在本机启动 `rviz2 -d aps_calib_check.rviz`；
5. **关闭 RViz2 窗口（或 `Ctrl+C`）后自动终止车端辅助节点、还原车端 `cyclonedds.xml` 并重启车端服务，立即恢复纯 `lo` 通信**。

若中途异常断网未能自动还原，可手动一键还原：

```bash
./scripts/rviz/remote_rviz.sh 192.168.2.123 --restore-only
```

---

## 二、离线 A/B 外参秒切与整段动态播放 (`offline_ab_rviz.sh`)

通过 `cyclonedds_local.xml` 锁定纯本机回环（`lo` + `Reliable` QoS），零车端依赖、绝不影响局域网实车。支持三种输入源：
- ROS 2 录包目录（`.mcap` 或 `.db3`）
- 单个 `.mcap` 或 `.db3` 文件
- 预先裁剪好的轻量化静态点云快照 `.npz`（约 2 MB，0.05 秒秒开）

### 1. 静止帧秒切模式

```bash
# 直接读取录包静止帧（默认取 t=1.0s，自动提取包内原厂 /tf_static 作为 OLD）
./scripts/rviz/offline_ab_rviz.sh \
  data/aps003/base2sensorkit_bag_1 \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml

# 指定取帧时刻、累计帧数或自定义旧外参 YAML
./scripts/rviz/offline_ab_rviz.sh \
  data/aps003/base2sensorkit_bag_1 \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml \
  --time 1.5 --frames 3 --old-yaml outputs/old_tf_static.yaml

# 使用预保存的 .npz 静态快照秒开
./scripts/rviz/offline_ab_rviz.sh \
  outputs/static_samples/aps003_static.npz \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml
```

导出独立 `.npz` 静态快照（便于归档或发给他人离线复核）：

```bash
python3 scripts/rviz/offline_ab_rviz.py \
  --bag data/aps003/base2sensorkit_bag_1 \
  --time 1.0 --frames 2 \
  --save-snapshot outputs/static_samples/aps003_static.npz
```

静止模式终端热键：
- `1`：切到 **OLD / 原厂外参**（橙色半透明车体框）
- `2`：切到 **NEW / 标定外参**（青色半透明车体框）
- `Space`：在 OLD ↔ NEW 之间一键秒切
- `a`：开启/关闭每 2 秒自动闪烁对比（Blink Comparator）
- `q`：退出并自动关闭 RViz2

### 2. 整段动态播放模式 (`--play`)

基于 `.mcap` summary 索引与 `.db3` SQLite 时间索引实现快速随机跳转（40 帧 LRU 缓存），播放或暂停期间随时可按 `1`/`2` 切换 OLD/NEW 外参并实时重拼 `Concatenated_Z_Height` 融合点云与车体框：

```bash
./scripts/rviz/offline_ab_rviz.sh \
  data/aps003/base2sensorkit_bag_1 \
  outputs/aps003_delivery/aps003_calibrated_tf_static.yaml --play
```

动态播放终端热键：
- `Space`：播放 / 暂停
- `←` / `→`：后退 / 前进 `1.0 s`
- `[` / `]`：后退 / 前进 `5.0 s`
- `,` / `.`：逐帧后退 / 前进 `0.1 s`
- `-` / `=`：减速 / 加速（`0.25×` ~ `2.0×`）
- `1` / `2`：瞬切 OLD（橙框）/ NEW（青框）
- `r`：回到起点重新播放
- `q`：退出并自动关闭 RViz2

---

## 三、RViz2 预设图层与话题说明

| RViz2 显示项 | 默认状态 | 话题 | 说明 |
|---|---|---|---|
| `Ground_Grid_Z0` | 开启 | — | `base_link` 地面 `z = 0` 网格（1 m 间距），用于直观检查四雷达贴地高度 |
| `TF` | 开启 | `/tf_static` | 整车静态坐标树（`base_link → sensor_kit_base_link → 各雷达/IMU/相机`） |
| `Vehicle_BBox_Translucent` | 开启 | `/aps_calib_check/vehicle_bbox` | 按实车四雷达+`base_link` 动态生成的半透明车体长方体框、12 棱线、车头 `+X` 箭头与尺寸/方案标注 |
| `Right_Raw_40cm_SemiBox` | 开启 | `/aps_calib_check/right_raw_40cm/marker` | 右雷达右侧 40 cm 半透明黄色半圆柱框与实时原始点数标注 |
| `Right_Raw_40cm_Points` | 开启 | `/aps_calib_check/right_raw_40cm/pointcloud` | 右雷达右侧 40 cm 半径内 **100% 零滤波原始点云**（近距盲区与噪点复核） |
| `LiDAR_Top_White` | 开启 | `/aps_calib_check/raw_voxel/top/pointcloud` | 顶雷达 `pointcloud_raw_ex` 3 cm 体素点云（白） |
| `LiDAR_Front_Red` | 开启 | `/aps_calib_check/raw_voxel/front/pointcloud` | 前雷达 `pointcloud_raw_ex` 3 cm 体素点云（红） |
| `LiDAR_Left_Green` | 开启 | `/aps_calib_check/raw_voxel/left/pointcloud` | 左雷达 `pointcloud_raw_ex` 3 cm 体素点云（绿） |
| `LiDAR_Right_Cyan` | 开启 | `/aps_calib_check/raw_voxel/right/pointcloud` | 右雷达 `pointcloud_raw_ex` 3 cm 体素点云（青） |
| `Concatenated_Z_Height` | 默认关闭（可勾选） | `/sensing/lidar/concatenated/pointcloud` | `base_link` 下四路融合点云按 Z 轴高度着色（离线模式量程 `±0.05 m`，专用于观察地面拼接阶差） |
