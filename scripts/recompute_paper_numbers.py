#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CSEC-RA 主结果 / Table 7 / Figure 4 复算（只用冻结预测，无需权重与数据集本体）。

论文定稿：Cross-Shot Entity Continuity with Residual Arbitration (CSEC-RA)
主结果 45.44% macro-AP 来自**冻结骨干配置 a3f**（frozen backbone），
不是旧 test 协议 JSON 里的 43.54%。

只读输入（frozen_results/ 下，均 <100 MB）：
  v6_{a3f,a2f}_seed{0,1,2}_valpV.npz
  每个文件：{vid}__pF = 骨干分 p_V（分桶依据）
            {vid}__pV = 仲裁后最终分 p_final
            {vid}__L  = 标签（1 = 场景边界）

复算三件事：
  1) 主结果 macro-AP：逐视频 AP → 80 个视频等权平均 → 3 seed 等权平均 = 45.44
  2) Table 7 reduction gap：按骨干分 5 个桶，每 seed 内 mean(FP red) − mean(TP red)，
     再 3 seed 等权平均（**per-seed**，勿用 pooled）
  3) Figure 4 曲线：每桶 mean Δ = p_final − p_V，per-seed 口径

依赖：仅 numpy。运行：python scripts/recompute_paper_numbers.py
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FR = ROOT / "frozen_results"
BINS = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0 + 1e-9)]
LAB = ["0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-1.0"]
SEEDS = (0, 1, 2)


def load(tag, seed):
    f = FR / f"v6_{tag}_seed{seed}_valpV.npz"
    if not f.exists():
        sys.exit(f"[缺失] {f}\n请先补齐 frozen_results/ 下的 6 个 valpV npz。")
    z = np.load(f, allow_pickle=True)
    vids = sorted({k.rsplit("__", 1)[0] for k in z.files if k.endswith("__pF")})
    pF = np.concatenate([z[f"{v}__pF"] for v in vids]).astype(float)   # 骨干 p_V
    pV = np.concatenate([z[f"{v}__pV"] for v in vids]).astype(float)   # 最终 p_final
    L = np.concatenate([z[f"{v}__L"] for v in vids]).astype(float)
    return vids, pF, pV, L


def video_ap(p, y):
    """单视频 AP（与 experiments/opt_v6_2_arbit.py 的 video_ap 同实现）。"""
    o = np.argsort(-p)
    y = y[o]
    npos = y.sum()
    if npos == 0:
        return None
    prec = np.cumsum(y) / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / npos)


def macro_ap(tag, seed):
    z = np.load(FR / f"v6_{tag}_seed{seed}_valpV.npz", allow_pickle=True)
    vids = sorted({k.rsplit("__", 1)[0] for k in z.files if k.endswith("__pF")})
    aps = []
    for v in vids:
        a = video_ap(z[f"{v}__pV"].astype(float), z[f"{v}__L"].astype(float))
        if a is not None:
            aps.append(a)
    return float(np.mean(aps)) * 100


def per_seed_bins(tag, seed):
    _, pF, pV, L = load(tag, seed)
    red = pF - pV            # reduction = visual − final
    delta = pV - pF          # Δ = p_final − p_V
    gaps, d_fp, d_tp = [], [], []
    for lo, hi in BINS:
        m = (pF >= lo) & (pF < hi)
        fp, tp = m & (L == 0), m & (L == 1)
        gaps.append(red[fp].mean() - red[tp].mean())
        d_fp.append(delta[fp].mean())
        d_tp.append(delta[tp].mean())
    return gaps, d_fp, d_tp


def main():
    print("CSEC-RA — Cross-Shot Entity Continuity with Residual Arbitration")
    print("=" * 68)
    print("数据源：frozen_results/v6_{a3f,a2f}_seed{0,1,2}_valpV.npz（冻结预测）\n")

    # 1) 主结果
    print("[1] 主结果 macro-AP（冻结骨干 a3f，逐视频 AP → 80 视频平均 → 3 seed 平均）")
    for tag in ("a3f", "a2f"):
        per = [macro_ap(tag, s) for s in SEEDS]
        print(f"    {tag}: " + " / ".join(f"seed{s}={per[s]:.2f}" for s in SEEDS)
              + f"   →  平均 = {np.mean(per):.2f}%")
    main45 = np.mean([macro_ap("a3f", s) for s in SEEDS])
    print(f"    论文主结果 a3f = 45.44%   →  复算 {main45:.2f}%  "
          + ("MATCH" if abs(main45 - 45.44) < 0.01 else "MISMATCH"))
    print("    注意：frozen_eval_v6.json 的 AP=0.4354 属旧 test 协议，不是论文主结果。\n")

    # 2) Table 7
    print("[2] Table 7 reduction gap（per-seed；每 seed 内 FP−TP，再 3 seed 平均）")
    print("    " + " " * 8 + "  ".join(f"{x:>8}" for x in LAB))
    for tag in ("a3f", "a2f"):
        G = np.mean([per_seed_bins(tag, s)[0] for s in SEEDS], axis=0)
        print(f"    {tag:>6}  " + "  ".join(f"{x:+.4f}" for x in G))
    print("    稿件 Table 7：a3f +0.010/+0.012/+0.019/+0.021/+0.014；"
          "a2f +0.006/−0.003/−0.001/−0.007/+0.007\n")

    # 3) Figure 4 曲线
    print("[3] Figure 4 曲线 Δ = p_final − p_V（per-seed mean over 3 seeds）")
    for tag in ("a3f", "a2f"):
        C = [per_seed_bins(tag, s) for s in SEEDS]
        fp = np.mean([c[1] for c in C], axis=0)
        tp = np.mean([c[2] for c in C], axis=0)
        print(f"    {tag}_fp: " + " ".join(f"{x:+.4f}" for x in fp))
        print(f"    {tag}_tp: " + " ".join(f"{x:+.4f}" for x in tp))
    print("\n    曲线间距 Δ_TP − Δ_FP 逐项等于上面 [2] 的 Table 7 gap。")
    print("    重渲染：python figures/plotting_scripts/画_Figure4b_右图独立_菱形marker.py")
    print("=" * 68)


if __name__ == "__main__":
    main()
