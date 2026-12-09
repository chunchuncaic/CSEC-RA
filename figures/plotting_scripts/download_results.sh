#!/bin/bash
# 从服务器下载全部消融结果 + 表1基线 json 到本目录各 结果/ 子目录
# 用法: bash download_results.sh
cd "$(dirname "$0")/../scripts33" || exit 1
ROOT="$(cd .. && pwd)/消融与可视化_20261124"
SRC=/root/autodl-tmp/UNO_Improved/outputs_stage1/ablation_v9_stage6
S5=/root/autodl-tmp/UNO_Improved/outputs_stage1/opt_v28_stage5
TMP=/tmp/abl_results; mkdir -p "$TMP"

echo "== 1. 打包远端结果 =="
expect ssh_mc.exp "cd $SRC && tar czf /root/t2/ablation/abl_results.tar.gz abl*.json && cd $S5 && tar czf /root/t2/ablation/baselines.tar.gz v6_a3f_seed*.json v6_a2f_seed*.json v6_fuse_seed*.json" 2>/dev/null | tail -1

echo "== 2. 下载 =="
expect download_mc.exp /root/t2/ablation/abl_results.tar.gz "$TMP/abl_results.tar.gz" >/dev/null 2>&1
expect download_mc.exp /root/t2/ablation/baselines.tar.gz "$TMP/baselines.tar.gz" >/dev/null 2>&1
tar xzf "$TMP/abl_results.tar.gz" -C "$TMP"
mkdir -p "$TMP/base" && tar xzf "$TMP/baselines.tar.gz" -C "$TMP/base"

echo "== 3. 按组分放 =="
for f in "$TMP"/ablA_*.json; do [ -e "$f" ] && cp "$f" "$ROOT/A_证据组件消融/结果/"; done
for f in "$TMP"/ablB_*.json; do [ -e "$f" ] && cp "$f" "$ROOT/B_门控机制消融/结果/"; done
for f in "$TMP"/ablC_*.json; do [ -e "$f" ] && cp "$f" "$ROOT/C_EV阈值敏感性/结果/"; done
for f in "$TMP"/ablW*.json; do [ -e "$f" ] && cp "$f" "$ROOT/D_窗口长度敏感性/结果/"; done
mkdir -p "$ROOT/结果"
cp "$TMP"/base/*.json "$ROOT/结果/"
echo "A: $(ls "$ROOT/A_证据组件消融/结果/" | wc -l | tr -d ' ')  B: $(ls "$ROOT/B_门控机制消融/结果/" | wc -l | tr -d ' ')  C: $(ls "$ROOT/C_EV阈值敏感性/结果/" | wc -l | tr -d ' ')  D: $(ls "$ROOT/D_窗口长度敏感性/结果/" | wc -l | tr -d ' ')  基线: $(ls "$ROOT/结果/" | wc -l | tr -d ' ')"
echo "== 4. 汇总 =="
/opt/anaconda3/bin/python3 "$ROOT/assemble_ablation.py" 2>&1 | tail -5 || /Users/sunxinxin/.workbuddy/binaries/python/versions/3.13.12/bin/python3 "$ROOT/assemble_ablation.py" 2>&1 | tail -5
