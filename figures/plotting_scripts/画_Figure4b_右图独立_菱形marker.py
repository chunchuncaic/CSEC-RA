#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 4 Panel (b) 独立版：置信度调制分桶图（单独出右图，蓝色两条线用菱形 marker）.

公开仓库推荐入口：**不依赖任何电影帧 / 服务器路径**，只读仓库内冻结预测：
  - frozen_results/v6_{a3f,a2f}_seed{0,1,2}_valpV.npz，按骨干分 p_V 分桶, Δ = p_final − p_V
  - ★ 口径 = per-seed（seed 内先算均值, 再 3 seed 等权平均）, 与 Table 7 / 正文 4.5 /
    docs/Table7_置信度调制数值表.md 同源。曲线间距 Δ_TP−Δ_FP 逐项等于 Table 7 gap。
  - ★ 数值现场从 npz 复算（与 scripts/recompute_paper_numbers.py 同源），不再硬编码。
  - ★ 2026-12-04 修正：旧版误用 pooled 口径, 与 Table 7 冲突 (a2f 中间桶符号相反), 已统一。
形状编码：红色 a3f = 圆形；蓝色 a2f = 菱形（灰度打印 / 色弱也易区分）
诚实口径：pV>0.8 翻转率仅 0.5%，增益为 FP/TP 排序分离与真阳性保护（与 4.5 一致）
运行：python figures/plotting_scripts/画_Figure4b_右图独立_菱形marker.py
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # 仓库根
FR = ROOT / 'frozen_results'                   # 冻结预测（无需权重/数据集/电影帧）
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

INK, SLATE, MUTE, LINE = '#152432', '#5C6E7E', '#8A99A7', '#DFE6EC'
RED, BLUE = '#B23A48', '#2C5F8A'
RED_L, BLUE_L = '#D29BA2', '#9BB8CF'
AMBER = '#B45309'

BINS_LAB = ['0.5-0.6', '0.6-0.7', '0.7-0.8', '0.8-0.9', '0.9-1.0']
X = np.array([0.55, 0.65, 0.75, 0.85, 0.95])
BINS = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0 + 1e-9)]
SEEDS = (0, 1, 2)


def load(tag, seed):
    """{vid}__pF = 骨干分 p_V（分桶依据）；__pV = 仲裁后 p_final；__L = 标签。"""
    f = FR / f'v6_{tag}_seed{seed}_valpV.npz'
    if not f.exists():
        raise SystemExit(f'[缺失] {f}\n请确认 frozen_results/ 下 6 个 valpV npz 已入库。')
    z = np.load(f, allow_pickle=True)
    vids = sorted({k.rsplit('__', 1)[0] for k in z.files if k.endswith('__pF')})
    pF = np.concatenate([z[f'{v}__pF'] for v in vids]).astype(float)
    pV = np.concatenate([z[f'{v}__pV'] for v in vids]).astype(float)
    L = np.concatenate([z[f'{v}__L'] for v in vids]).astype(float)
    return pF, pV, L


def per_seed_delta(tag):
    """per-seed：每个 seed 内分桶算 mean Δ，再对 3 seed 等权平均（与 Table 7 一致）。"""
    fp, tp = [], []
    for s in SEEDS:
        pF, pV, L = load(tag, s)
        d = pV - pF                            # Δ = p_final − p_V，负 = 被压低
        a, b = [], []
        for lo, hi in BINS:
            m = (pF >= lo) & (pF < hi)
            a.append(d[m & (L == 0)].mean())   # 假阳性
            b.append(d[m & (L == 1)].mean())   # 真阳性
        fp.append(a); tp.append(b)
    return np.mean(fp, axis=0), np.mean(tp, axis=0)


# 现场复算，不再硬编码；与 scripts/recompute_paper_numbers.py 同源
D = {}
for _t in ('a3f', 'a2f'):
    _fp, _tp = per_seed_delta(_t)
    D[f'{_t}_fp'], D[f'{_t}_tp'] = _fp, _tp
print('per-seed Δ (from frozen_results):')
for _k, _v in D.items():
    print(f'  {_k}: ' + ' '.join(f'{x:+.4f}' for x in _v))

fig = plt.figure(figsize=(7.0, 7.5), dpi=220)
# 圆角外框（独立图卡片感）
fig.patches.append(FancyBboxPatch(
    (0.022, 0.022), 0.956, 0.956, boxstyle='round,pad=0,rounding_size=0.02',
    transform=fig.transFigure, fc='white', ec='#D7DEE4', lw=1.2, zorder=-10))

ax = fig.add_axes([0.155, 0.115, 0.815, 0.815])
ax.axvspan(0.8, 1.0, color='#F7E9C9', alpha=0.45, zorder=0)
ax.axvline(0.8, color='#D9C48D', lw=1.0, ls=':', zorder=1)
ax.axvline(0.5, color='#98A6B2', ls='--', lw=1.2, zorder=1)
ax.text(0.507, 0.038, '$p_V{=}0.5$  (decision mid, $g\\to 0$)',
        fontsize=9.2, color=SLATE, va='center')

# 形状编码：红 = 圆形，蓝 = 菱形（'D'）
ax.plot(X, D['a3f_fp'], '-o', color=RED, lw=2.6, ms=8.2, mew=2.1,
        mfc='white', mec=RED, zorder=6, label='a3f (ours) — false positives')
ax.plot(X, D['a2f_fp'], '-D', color=BLUE, lw=2.6, ms=8.0, mew=2.1,
        mfc='white', mec=BLUE, zorder=6, label='a2f (control) — false positives')
ax.plot(X, D['a3f_tp'], '--o', color=RED_L, lw=2.0, ms=6.4, mew=1.7,
        mfc='white', mec=RED_L, zorder=4, label='a3f — true positives')
ax.plot(X, D['a2f_tp'], '--D', color=BLUE_L, lw=2.0, ms=6.6, mew=1.7,
        mfc='white', mec=BLUE_L, zorder=4, label='a2f — true positives')
ax.axhline(0, color='#8A99A7', lw=0.9, zorder=2)

ax.text(1.005, 0.063,
        'HIGH-CONFIDENCE REGION  ($p_V>0.8$)\n'
        'rank-level FP suppression; almost no decision flips (0.5%)',
        ha='right', va='top', fontsize=9.2, color=AMBER, linespacing=1.4)

ax.set_xticks(X); ax.set_xticklabels(BINS_LAB, fontsize=10.5, color=INK)
ax.set_xlim(0.48, 1.02)
ax.set_ylim(-0.21, 0.075)
ax.set_xlabel('backbone confidence  $p_V$  (bucket)', fontsize=11.5, color=INK, labelpad=6)
ax.set_ylabel('mean correction  $\\Delta = p_{final} - p_V$', fontsize=11.5, color=INK, labelpad=8)
ax.tick_params(axis='both', colors=SLATE, length=3.5, width=0.9, labelsize=10.5)
ax.grid(axis='y', color=LINE, lw=0.9, alpha=0.75)
ax.set_axisbelow(True)
leg = ax.legend(fontsize=9.2, loc='lower left', frameon=True,
                labelspacing=0.6, handlelength=2.4, borderpad=0.55,
                facecolor='white', edgecolor=LINE, framealpha=0.94, fancybox=True)
for t in leg.get_texts():
    t.set_color(SLATE)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
for s in ('bottom', 'left'):
    ax.spines[s].set_color(LINE); ax.spines[s].set_linewidth(1.1)

OUTDIR = ROOT / 'figures' / 'paper_figures'
OUTDIR.mkdir(parents=True, exist_ok=True)
out = OUTDIR / 'Figure4b_右图独立_菱形marker.png'
fig.savefig(out, facecolor='white')
fig.savefig(OUTDIR / 'Figure4b_右图独立_菱形marker.svg', facecolor='white')
print('saved', out, '| size', fig.get_size_inches() * 220)
