<h1 align="center">APS 全车标定外参汇总（独立数据分支 <code>extrinsics</code>）</h1>

<p align="center">
  <a href="https://github.com/libpet-co/aps_calibration_suite/tree/main">← 返回主代码分支 <code>main</code></a>
  &nbsp; · &nbsp;
  <a href="extrinsics/">浏览 <code>extrinsics/</code> 目录</a>
  &nbsp; · &nbsp;
  <a href="extrinsics/%E5%A4%96%E5%8F%82%E6%B1%87%E6%80%BB%E6%B8%85%E5%8D%95.md">原始汇总清单</a>
</p>

> [!IMPORTANT]
> 本分支（`extrinsics`）为**物理独立的数据分支**，与主代码分支 `main` 完全解耦：
> - 日常修改算法/GUI/文档并推送 `main` 时，**绝不会触碰或覆盖本分支中的任何外参文件**；
> - 仅在需要新增或更新实车标定外参时，通过主分支中的 `scripts/update_extrinsics_branch.sh` 单独更新并推送 `extrinsics` 分支。

---

# APS 全车最佳标定外参汇总清单

更新时间：2026-12-23

| 交付文件名 | 训练包 | 盲测包 | SHA-256 (前10位) | 选用理由与关键指标 |
|---|---|---|---|---|
| [`aps001_calibrated_tf_static.yaml`](extrinsics/aps001_calibrated_tf_static.yaml) | `base2sensorkit_20261223_141207` | `-` | `626e67782a` | 12/23 新增单包标定交付（原命名 `aps000`） |
| [`aps002_calibrated_tf_static.yaml`](extrinsics/aps002_calibrated_tf_static.yaml) | `base2sensorkit_20261222_181441` | `base2sensorkit_20261222_181621` | `7d30841e83` | 优于181621：p2p 27.8mm、bl盲测 0.59cm/0.91cm/s、Phase14复验靶标6/6 PASS (mean 2.12cm) |
| [`aps003_calibrated_tf_static.yaml`](extrinsics/aps003_calibrated_tf_static.yaml) | `base2sensorkit_20261217_142311` | `base2sensorkit_20261217_142125` | `68511e043a` | overall=PASS：p2p 30.6mm、bl盲测 0.74cm、靶标9/9 PASS (max 3.2cm) |
| [`aps005_calibrated_tf_static.yaml`](extrinsics/aps005_calibrated_tf_static.yaml) | `base2sensorkit_20261217_174057` | `-` | `22d635e0ab` | overall=PASS：p2p 28.0mm、bl自检 0.52cm/0.94cm/s、靶标6/6 PASS (max 3.5cm) |
| [`aps006_calibrated_tf_static.yaml`](extrinsics/aps006_calibrated_tf_static.yaml) | `base2sensorkit_20261221_141326` | `base2sensorkit_20261221_141539` | `bfd282f770` | 优于141539：p2p 30.4mm、bl盲测 0.56cm/0.54cm/s、靶标6/6 PASS (mean 1.68cm)；注：左雷达存在硬件畸变特征 |
| [`aps008_calibrated_tf_static.yaml`](extrinsics/aps008_calibrated_tf_static.yaml) | `base2sensorkit_20261222_081047` | `base2sensorkit_20261222_081343` | `b4718b80cd` | 优于081343：p2p 29.6mm、bl盲测 0.57cm/0.87cm/s、靶标9/9 PASS (mean 2.15cm) |
| [`aps009_calibrated_tf_static.yaml`](extrinsics/aps009_calibrated_tf_static.yaml) | `base2sensorkit_20261222_175639` | `base2sensorkit_20261222_175821` | `eec3f82d18` | 优于175821：p2p 31.2mm、bl盲测 0.66cm/0.99cm/s、靶标5/6 PASS (mean 3.72cm)；注：左雷达存在pitch偏移特征 |
| [`aps010_calibrated_tf_static.yaml`](extrinsics/aps010_calibrated_tf_static.yaml) | `base2sensorkit_20261222_183257` | `base2sensorkit_20261222_183431` | `925c8667cc` | 12/22新批次最优（原命名 `aps019_nolabel`，优于183431）：p2p 29.3mm、bl盲测 0.61cm/0.97cm/s、靶标5/6 PASS (mean 2.64cm)、健康度全PASS |
| [`aps011_calibrated_tf_static.yaml`](extrinsics/aps011_calibrated_tf_static.yaml) | `base2sensorkit_20261224_104724` | `base2sensorkit_20261224_104549` | `52714df895` | 优于104549：bl盲测 0.82cm (vs 1.06cm)、四雷达盲测max 34.0mm (vs 37.0mm)、z_span 0.44cm、靶标6/6 PASS (mean 2.28cm) |
| [`aps012_calibrated_tf_static.yaml`](extrinsics/aps012_calibrated_tf_static.yaml) | `base2sensorkit_20261216_173920` | `base2sensorkit_20261216_174316` | `b822f36a88` | 优于174316：p2p 31.1mm、bl盲测 0.56cm、靶标5/6 PASS |
| [`aps015_calibrated_tf_static.yaml`](extrinsics/aps015_calibrated_tf_static.yaml) | `base2sensorkit_20261215_163951` | `base2sensorkit_20261215_164151` | `b11c194fa9` | 优于164151：p2p 29.9mm、bl盲测 0.64cm、靶标5/6 PASS (替换原桌面12/15旧版) |
| [`aps016_calibrated_tf_static.yaml`](extrinsics/aps016_calibrated_tf_static.yaml) | `base2sensorkit_20261215_152808` | `base2sensorkit_20261215_152607` | `c924454915` | overall=PASS，优于152607：p2p 31.4mm、bl盲测 0.51cm、靶标6/6 PASS (替换原桌面12/15旧版) |
| [`aps017_calibrated_tf_static.yaml`](extrinsics/aps017_calibrated_tf_static.yaml) | `base2sensorkit_20261215_170822` | `base2sensorkit_20261215_171013` | `8bb50e37f0` | 优于171013：p2p 31.5mm、bl盲测 0.50cm、靶标5/6 PASS (替换原桌面12/15旧版) |
| [`aps019_calibrated_tf_static.yaml`](extrinsics/aps019_calibrated_tf_static.yaml) | `base2sensorkit_20261215_143044` | `base2sensorkit_20261215_142616` | `d8cdf1a885` | 12/15批次最优（优于142616）：p2p 30.0mm、bl盲测 0.56cm（12/22新批次已更名为 `aps010`） |
| [`aps023_calibrated_tf_static.yaml`](extrinsics/aps023_calibrated_tf_static.yaml) | `base2sensorkit_20261215_175354` | `base2sensorkit_20261215_175531` | `f4288c3c74` | overall=PASS：p2p 31.4mm、bl盲测 0.47cm、靶标6/6 PASS (替换原桌面12/15旧版) |
| [`aps025_calibrated_tf_static.yaml`](extrinsics/aps025_calibrated_tf_static.yaml) | `base2sensorkit_20261223_141207` | `-` | `35cde05581` | 团队补充（源自原 `aps000`/`aps001` 同参，车辆编号 `APS025`） |

---

## 单独拉取或更新外参

### 仅下载 / 检出外参分支

```bash
git clone --branch extrinsics --single-branch https://github.com/libpet-co/aps_calibration_suite.git aps_extrinsics
```

### 单独更新外参（不影响 `main` 分支）

在主仓库根目录下运行专用同步脚本（默认预览变更，确认无误再加 `--push` 单独推送 `extrinsics` 分支）：

```bash
# 同步整个外参目录（先预览）
./scripts/update_extrinsics_branch.sh /path/to/extrinsics_dir --dry-run

# 仅更新单个或多个车辆 YAML，并单独推送到 extrinsics 分支
./scripts/update_extrinsics_branch.sh /path/to/aps003_calibrated_tf_static.yaml --push
```
