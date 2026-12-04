#!/usr/bin/env bash
# 获取 UNO 骨干权重（uno_baseline_epoch4.pth，1.2 GiB，超 GitHub 单文件 100 MB 上限）
# 2026-12-05 起本仓库目录内已随附全部权重；本脚本供从 Release / 网盘拉取的场景使用。
# 用法： bash checkpoints/download_weights.sh
set -euo pipefail
DEST="${CKPT_DIR:-./checkpoints/main}"
mkdir -p "$DEST"

echo "[CSEC-RA] 复现必需权重：uno_baseline_epoch4.pth (1.2 GiB)"
echo "[CSEC-RA] 论文主表 / Table 7 / Figure 4 由 frozen_results/ 复现，不需要本权重。"

if command -v git-lfs >/dev/null 2>&1; then
  echo "[CSEC-RA] 检测到 git-lfs，尝试 git lfs pull ..."
  git lfs pull || true
fi

if [ ! -f "$DEST/uno_baseline_epoch4.pth" ]; then
  echo "[CSEC-RA] 未找到权重。请从本仓库 Release 附件下载后放入： $DEST/"
  echo "[CSEC-RA] 或设置 CKPT_DIR 指向含权重的目录。"
  echo "[CSEC-RA] 提示：>100 MB 文件请发布到 GitHub Release（单附件上限 2 GiB），"
  echo "[CSEC-RA]       然后把下载地址补到本脚本。"
fi
