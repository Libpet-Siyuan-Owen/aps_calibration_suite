#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BRANCH="extrinsics"
REMOTE="origin"
DRY_RUN=0
DO_PUSH=0
MIRROR=0
COMMIT_MSG=""
SOURCES=()

usage() {
  cat << 'EOF'
用法:
  scripts/update_extrinsics_branch.sh [选项] <外参文件或目录>...

说明:
  通过临时 git worktree 单独更新独立数据分支 extrinsics 中的 extrinsics/ 目录，
  全程不切换也不修改 main 分支或当前工作区。

选项:
  --dry-run            仅预览差异，不提交也不推送
  --push               本地提交后单独推送 origin extrinsics（绝不推送 main）
  --mirror             传入单个目录时，删除分支中源目录不存在的旧文件（默认仅增量新增/覆盖）
  -m, --message MSG    自定义 Git 提交信息
  -h, --help           显示此帮助

示例:
  # 预览同步整个外参目录
  ./scripts/update_extrinsics_branch.sh /path/to/extrinsics_dir --dry-run

  # 仅更新单台车的外参并单独推送到 extrinsics 分支
  ./scripts/update_extrinsics_branch.sh /path/to/aps003_calibrated_tf_static.yaml --push

  # 同时更新某台车 YAML 与外参汇总清单并推送
  ./scripts/update_extrinsics_branch.sh \
    /path/to/aps003_calibrated_tf_static.yaml \
    /path/to/外参汇总清单.md \
    -m "data: update aps003 extrinsics" --push
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --push) DO_PUSH=1; shift ;;
    --mirror) MIRROR=1; shift ;;
    -m|--message)
      [[ $# -ge 2 ]] || { echo "错误: $1 需要参数" >&2; exit 2; }
      COMMIT_MSG="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*)
      echo "错误: 未知选项 $1" >&2; usage >&2; exit 2 ;;
    *)
      SOURCES+=("$1"); shift ;;
  esac
done

if [[ ${#SOURCES[@]} -eq 0 ]]; then
  echo "错误: 请至少指定一个外参文件或目录。" >&2
  usage >&2
  exit 2
fi

if [[ $MIRROR -eq 1 && ( ${#SOURCES[@]} -ne 1 || ! -d "${SOURCES[0]}" ) ]]; then
  echo "错误: --mirror 仅支持传入单个源目录。" >&2
  exit 2
fi

for src in "${SOURCES[@]}"; do
  if [[ ! -e "$src" ]]; then
    echo "错误: 路径不存在: $src" >&2
    exit 1
  fi
done

# 若远端存在同名分支，先尝试静默拉取最新引用（离线失败不阻塞本地预览）
if git -C "$REPO_ROOT" remote get-url "$REMOTE" >/dev/null 2>&1; then
  git -C "$REPO_ROOT" fetch "$REMOTE" "$BRANCH" >/dev/null 2>&1 || true
fi

WT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/aps_extrinsics_wt.XXXXXX")"
cleanup() {
  git -C "$REPO_ROOT" worktree remove --force "$WT_DIR" >/dev/null 2>&1 || true
  rm -rf "$WT_DIR"
}
trap cleanup EXIT

if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$BRANCH"; then
  git -C "$REPO_ROOT" worktree add --quiet "$WT_DIR" "$BRANCH"
  if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/remotes/$REMOTE/$BRANCH"; then
    git -C "$WT_DIR" merge --ff-only "$REMOTE/$BRANCH" >/dev/null 2>&1 || true
  fi
elif git -C "$REPO_ROOT" show-ref --verify --quiet "refs/remotes/$REMOTE/$BRANCH"; then
  git -C "$REPO_ROOT" worktree add --quiet -b "$BRANCH" "$WT_DIR" "$REMOTE/$BRANCH"
else
  git -C "$REPO_ROOT" worktree add --quiet --detach "$WT_DIR" HEAD
  git -C "$WT_DIR" checkout --quiet --orphan "$BRANCH"
  git -C "$WT_DIR" rm -rf --quiet .
fi

mkdir -p "$WT_DIR/extrinsics"

# 使用 Python 严格白名单复制并同步生成分支顶层 README.md
python3 - "$WT_DIR" "$MIRROR" "${SOURCES[@]}" << 'PYEOF'
import os, re, shutil, sys
from pathlib import Path

wt = Path(sys.argv[1])
mirror = sys.argv[2] == "1"
sources = [Path(p).resolve() for p in sys.argv[3:]]
ext_dir = wt / "extrinsics"
allowed_exts = {".yaml", ".yml", ".md", ".json", ".txt"}

copied = set()
for src in sources:
    items = sorted(p for p in src.iterdir() if p.is_file()) if src.is_dir() else [src]
    for p in items:
        if p.suffix.lower() not in allowed_exts:
            print(f"[skip] 跳过非外参/文档文件: {p.name}")
            continue
        dst = ext_dir / p.name
        shutil.copyfile(p, dst)
        os.chmod(dst, 0o644)
        copied.add(p.name)

if mirror:
    for existing in list(ext_dir.iterdir()):
        if existing.is_file() and existing.name not in copied:
            existing.unlink()

checklist_path = ext_dir / "外参汇总清单.md"
if checklist_path.is_file():
    checklist = checklist_path.read_text(encoding="utf-8").strip()
    linked = re.sub(
        r"`([a-zA-Z0-9_.-]+_calibrated_tf_static\.yaml)`",
        r"[`\1`](extrinsics/\1)",
        checklist,
    )
    readme = f"""<h1 align="center">APS 全车标定外参汇总（独立数据分支 <code>extrinsics</code>）</h1>

<p align="center">
  <a href="https://github.com/Libpet-Siyuan-Owen/aps_calibration_suite/tree/main">← 返回主代码分支 <code>main</code></a>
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

{linked}

---

## 单独拉取或更新外参

### 仅下载 / 检出外参分支

```bash
git clone --branch extrinsics --single-branch https://github.com/Libpet-Siyuan-Owen/aps_calibration_suite.git aps_extrinsics
```

### 单独更新外参（不影响 `main` 分支）

在主仓库根目录下运行专用同步脚本（默认预览变更，确认无误再加 `--push` 单独推送 `extrinsics` 分支）：

```bash
# 同步整个外参目录（先预览）
./scripts/update_extrinsics_branch.sh /path/to/extrinsics_dir --dry-run

# 仅更新单个或多个车辆 YAML，并单独推送到 extrinsics 分支
./scripts/update_extrinsics_branch.sh /path/to/aps003_calibrated_tf_static.yaml --push
```
"""
    (wt / "README.md").write_text(readme, encoding="utf-8")
    os.chmod(wt / "README.md", 0o644)
PYEOF

git -C "$WT_DIR" add -A
if git -C "$WT_DIR" diff --cached --quiet; then
  echo "[update_extrinsics] 无外参内容变更，无需提交。"
  exit 0
fi

echo "=== 待更新到 $BRANCH 分支的变更 ==="
git -C "$WT_DIR" diff --cached --stat

if [[ $DRY_RUN -eq 1 ]]; then
  echo "[update_extrinsics] --dry-run 预览结束，未做提交或推送。"
  exit 0
fi

if [[ -z "$COMMIT_MSG" ]]; then
  COMMIT_MSG="data: update extrinsics ($(date +%Y-%m-%d))"
fi

git -C "$WT_DIR" commit -m "$COMMIT_MSG"
echo "[update_extrinsics] 已提交到本地分支 $BRANCH。"

if [[ $DO_PUSH -eq 1 ]]; then
  git -C "$WT_DIR" push -u "$REMOTE" "$BRANCH"
  echo "[update_extrinsics] 已单独推送 $REMOTE/$BRANCH（main 分支未受任何影响）。"
else
  echo "[update_extrinsics] 尚未推送；确认后可运行: git push -u $REMOTE $BRANCH"
fi
