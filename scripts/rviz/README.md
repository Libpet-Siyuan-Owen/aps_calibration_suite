<h1 align="center">RViz2 实车验收与离线 A/B 对比</h1>

<p align="center"><a href="../../README.md">项目首页</a> &nbsp; · &nbsp; <a href="../../docs/SCRIPTS.md">脚本手册</a> &nbsp; · &nbsp; <a href="../../docs/METRICS_AND_GATES.md">质量门禁</a> &nbsp; · &nbsp; <strong>RViz2 验收</strong> &nbsp; · &nbsp; <a href="../../CHANGELOG.md">更新日志</a></p>

![RViz2 实车 Wi-Fi 单播与离线回环两条验收路径](../../docs/assets/rviz_workflow.svg)

| 你要核对什么 | 选择 | 需要准备 |
|---|---|---|
| 车上当前生效的外参，四路点云是否贴地 | [实车远程](#live) | 同一 Wi-Fi、车端 SSH 密钥登录、正在发布的传感器话题 |
| 同一帧换用新外参后，地面阶差是否减小 | [静止帧 A/B](#static) | 录包或静态快照、同车整车 YAML |
| 转弯和直行时，墙面重影是否持续出现 | [动态播放](#play) | 原始录包、同车整车 YAML |

> [!TIP]
> 离线 A/B 对比也可直接在桌面 GUI（`scripts/launch_gui.py`）点击 **「RViz 点云对比…」** 一键启停，免命令行自动预填录包、整车 YAML 与静止段书签，并支持 WSLg「总在最前」浮窗操控。

从**仓库根目录**执行下列 Bash 命令。开发机需安装 ROS 2 Humble、RViz2、`rmw_cyclonedds_cpp` 和[项目 Python 依赖](../../README.md#setup)。WSL2 还需可用的图形环境。示例 IP 和数据路径请换成现场值。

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

### 4 · 画面异常时先查什么

| 现象 | 核查顺序 |
|---|---|
| 实车能 SSH，但四路点云全空 | 查看启动日志的双端网卡和回程源 IP，检查 WSL 入站规则，再确认车端服务已加载临时 XML |
| 只有某一路缺失 | 检查相应 `/sensing/lidar/{top,front,left,right}/pointcloud_raw_ex` 的消息与 `frame_id`，沿 TF 回查 `base_link` |
| 离线视图有点云，切换不明显 | 将焦点切回脚本终端，核对橙框与青框、终端输出的外参差值，再打开融合高度图 |
| 动态播放跳转不便 | 在终端用 `j` 和 `l` 替代方向键，用 `,` 和 `.` 定格细看 |

[远程脚本](remote_rviz.sh) · [离线脚本](offline_ab_rviz.sh) · [车端节点](vehicle_bbox_publisher.py) · [实车预设](aps_calib_check.rviz) · [离线预设](aps_offline_ab.rviz) · [完整参数](../../docs/SCRIPTS.md#offline)
