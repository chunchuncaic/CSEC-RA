#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 4 过程可视化：Panel (a) 实体连续性证据 + Panel (b) 置信度调制分桶曲线.

v2 修订（修正 cont_all 口径矛盾 + 视觉升级）
------------------------------------------------
问题：v1 图注写 "two matched pairs (>=m=0.5) => cont_all = 0.50"，但公式 5 为
      cont_all = |M_k| / n_L；若 n_L=2 且 |M|=2，应为 1.0，自相矛盾。
核查：outputs/stage6/track_evidence_reid_v2.npz，QWF-14 / cand=49 实测
        4_n_entL_c0.7 = 18,  4_n_entR_c0.7 = 27
        4_cont_all_c0.7_m0.5 = 0.500  -> |M| = 0.5 * 18 = 9
        4_cont_R_c0.7_m0.5   = 0.333  -> |M| = 0.333*27 = 9   (交叉验证一致)
        4_cont_conf_c0.7_m0.5 = 0.4955, 4_best_cos = 0.4544, 4_cont_subj_c0.7 = 0.0
      即 cont_all = 9/18 = 0.50，来自 W=4 镜头窗口（18 左 / 27 右代表实体，
      同类目 + cos>=m 的贪心一对一匹配），不是图中 2x2 矩阵。
口径：图中的 2x2 是「切口紧邻镜头内 2 个主体」的 illustrative zoom-in，用于直观
      展示 m=0.5 阈值如何判定匹配；证据向量的真实聚合在完整 W=4 窗口上完成。
      v2 显式区分两层，并在底部 readout 条给出 9/18 的真实代入。

全部数字实测、可溯源（无编造）：
  Panel (a): QWF-14 candidate #49（镜头切口 frame=7293，即 Figure 3 案例中 a3f 纠正的假阳性切口）
    - 4 张帧: oed/QWF-14/frames/{007200,007250,007325,007400}.jpg（服务器原始帧, 已下载 _抽帧核查/_picks/）
    - bbox:   oed/QWF-14/appearance/QWF-14.index.json 中对应记录的 bbox_xyxy_px（OED 真实输出）
    - 2x2 相似度: opt_v28_stage3_24/appearance_reid/QWF-14.npz 的 384 维 DINOv2 特征,
              同侧 c=0.7 贪心去重后取簇质心, 跨侧余弦 => M = [[0.485,0.680],[0.941,0.411]]
    - 窗口级证据: track_evidence_reid_v2.npz（见上，n_L=18 / n_R=27 / |M|=9 / cont_all=0.50）
    - 预测: v6_{a3f,a2f}_seed0_valpV.npz cand=49: pF=0.7287 -> a3f 0.6939 (seed 0), GT L=0
              (该候选的骨干假阳性出现在 seed 0; seed1/2 骨干分数本身很低)
  Panel (b): outputs/stage6/v6_{a3f,a2f}_seed{0,1,2}_valpV.npz, 按骨干 p_F 分桶,
             Delta = p_final - p_V (负 = 被压低).
             ★ 口径 = per-seed（每个 seed 内先算均值, 再对 3 seed 等权平均）, 与 Table 7 /
             补充实验_20261128_a2f_fair/分桶统计_数值表.md / 正文 4.4.4 完全一致.
             ★ 2026-12-04 修正: 旧版误用 pooled（3 seed 候选全合并）. 各 seed 桶内样本数
             差 2~3 倍且 a2f seed2 有整体分数平移, pooled 会把 a2f 中间桶 gap 的符号带反,
             与 Table 7 冲突. 现统一为 per-seed, 曲线间距 (Δ_TP - Δ_FP) 逐项等于 Table 7 gap.
诚实口径: 0.8~1.0 极自信区几乎无决策翻转 (0.5%), 增益主要体现为 FP/TP 排序分离与真阳性保护.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
PICKS = HERE / '_抽帧核查' / '_picks'
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.facecolor'] = 'none'
plt.rcParams['figure.facecolor'] = 'white'

# ---------------- 克制的学术配色 ----------------
INK    = '#152432'   # 主文字 / 深石板
SLATE  = '#5C6E7E'   # 次级文字
MUTE   = '#8A99A7'   # 标注
LINE   = '#DFE6EC'   # 分隔线
PANEL  = '#FAFCFD'   # 面板底色
TEAL   = '#0E6E83'
TEAL_D = '#0A4757'
RED    = '#B23A48'   # a3f
BLUE   = '#2C5F8A'   # a2f
RED_L  = '#D29BA2'
BLUE_L = '#9BB8CF'
GREEN  = '#12B886'   # OED bbox
AMBER  = '#B45309'   # 高置信区
M_THRESH = 0.5

# 低 -> 高：浅雾蓝 -> 深墨青（0.5 以上迅速转深，白字/白框清晰）
CMAP = LinearSegmentedColormap.from_list('ink', [
    (0.00, '#F2F6F8'), (0.35, '#D5E5EC'), (0.50, '#8FBACB'),
    (0.65, '#3E8398'), (1.00, '#083B4A')])

# ---------------- 实测数据 ----------------
M = np.array([[0.485, 0.680],
              [0.941, 0.411]])          # 行=左侧簇质心, 列=右侧簇质心（local 2x2 crop）
FRAMES = {                              # (帧文件, OED bbox px @1280x720, 胶囊标签)
    'L0': ('QWF-14__007200.jpg', (317.85, 130.68, 840.02, 636.53), 'L1  ·  f=7200'),
    'L1': ('QWF-14__007250.jpg', (182.10, 118.62, 824.02, 661.05), 'L2  ·  f=7250'),
    'R0': ('QWF-14__007325.jpg', (216.60, 116.90, 791.04, 645.52), "R1  ·  f=7325"),
    'R1': ('QWF-14__007400.jpg', (330.66, 132.09, 823.97, 628.02), "R2  ·  f=7400"),
}
BINS_LAB = ['0.5-0.6', '0.6-0.7', '0.7-0.8', '0.8-0.9', '0.9-1.0']
X = np.array([0.55, 0.65, 0.75, 0.85, 0.95])
# per-seed 口径: 每个 seed 内分别算 Δ 均值, 再对 3 seed 等权平均 (与 Table 7 gap 一致)
# 校验: Δ_TP - Δ_FP 逐项 = Table 7 的 gap  ±0.001 (四舍五入到 3 位)
D = {   # Delta = p_final - p_V（负 = 被压低）, per-seed mean over 3 seeds
    'a3f_fp': [-0.0340, -0.0739, -0.0922, -0.0740, -0.0213],
    'a2f_fp': [-0.0522, -0.1161, -0.1354, -0.0944, -0.0173],
    'a3f_tp': [-0.0244, -0.0622, -0.0730, -0.0530, -0.0074],
    'a2f_tp': [-0.0460, -0.1194, -0.1360, -0.1009, -0.0099],
}
N_FP = [324, 348, 419, 491, 994]   # candidate–seed 观测数 (与 Table 7 FP count 一致)

# ---------------- 画布与面板容器 ----------------
fig = plt.figure(figsize=(14.0, 6.25), dpi=220)
gs = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.0], wspace=0.16,
                      left=0.015, right=0.985, top=0.905, bottom=0.172)
for x, w in ((0.010, 0.578), (0.598, 0.389)):
    fig.patches.append(FancyBboxPatch(
        (x, 0.145), w, 0.761, boxstyle='round,pad=0,rounding_size=0.012',
        transform=fig.transFigure, fc=PANEL, ec=LINE, lw=0.9, zorder=-10))

# 面板标题（全大写小标题 + 细分隔线，期刊感）
def panel_head(xc, x0, x1, tag, title, subtitle):
    fig.text(xc, 0.972, f'({tag})   {title}', ha='center', va='center',
             fontsize=11.2, fontweight='bold', color=INK)
    fig.text(xc, 0.936, subtitle, ha='center', va='center',
             fontsize=8.4, color=SLATE)
    fig.add_artist(Line2D([x0, x1], [0.916, 0.916], transform=fig.transFigure,
                          color=LINE, lw=1.0, zorder=0))

panel_head(0.299, 0.018, 0.580, 'a',
           'ENTITY CONTINUITY EVIDENCE AT A CAMERA CUT',
           'QWF-14  ·  candidate #49  ·  cut frame 7293  ·  local 2×2 crop above, full $W{=}4$ window below')
panel_head(0.792, 0.606, 0.979, 'b',
           'CONFIDENCE-CONDITIONED CORRECTION',
           'val80  ·  per-seed mean over 3 seeds  ·  $\\Delta<0$: score suppressed')

# ================= Panel (a) =================
gsa = gs[0].subgridspec(3, 3, height_ratios=[1, 1, 0.66],
                        width_ratios=[1.0, 0.86, 1.0], wspace=0.17, hspace=0.20)

def draw_frame(ax, key):
    fn, bbox, lab = FRAMES[key]
    im = Image.open(PICKS / fn)
    ax.imshow(im)                       # imshow 默认像素坐标；bbox 亦为像素，直接使用
    bx0, by0, bx1, by1 = bbox
    ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0,
                           fill=False, edgecolor=GREEN, lw=1.5, alpha=0.95))
    # 四角 L 形角标（检测框画法，比整圈粗框更精致）
    c = 34
    for cx, cy, sx, sy in ((bx0, by0, 1, 1), (bx1, by0, -1, 1),
                           (bx0, by1, 1, -1), (bx1, by1, -1, -1)):
        ax.plot([cx, cx + sx * c], [cy, cy], color=GREEN, lw=3.0, solid_capstyle='butt')
        ax.plot([cx, cx], [cy, cy + sy * c], color=GREEN, lw=3.0, solid_capstyle='butt')
    ax.text(bx0, max(by0 - 20, 6), 'entity', color='white', fontsize=7.2,
            ha='left', va='bottom',
            bbox=dict(boxstyle='square,pad=0.18', fc=GREEN, ec='none', alpha=0.92))
    # 帧内左上角胶囊编号
    ax.text(0.018, 0.955, lab, transform=ax.transAxes, color='white',
            fontsize=8.0, fontweight='bold', ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.34', fc='#0E1B26', ec='none', alpha=0.82))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(LINE); s.set_linewidth(0.9)

axL0 = fig.add_subplot(gsa[0, 0]); draw_frame(axL0, 'L0')
axL1 = fig.add_subplot(gsa[1, 0]); draw_frame(axL1, 'L1')
axR0 = fig.add_subplot(gsa[0, 2]); draw_frame(axR0, 'R0')
axR1 = fig.add_subplot(gsa[1, 2]); draw_frame(axR1, 'R1')
axL0.set_title('LEFT OF CUT', fontsize=8.0, color=SLATE, fontweight='bold', pad=6)
axR0.set_title('RIGHT OF CUT', fontsize=8.0, color=SLATE, fontweight='bold', pad=6)

# --- 2×2 相似度矩阵 ---
axH = fig.add_subplot(gsa[0:2, 1])
axH.imshow(M, cmap=CMAP, vmin=0.0, vmax=1.0, aspect='equal')
for i in range(2):
    for j in range(2):
        v = M[i, j]
        matched = v >= M_THRESH
        txt_col = 'white' if v >= 0.62 else INK
        axH.text(j, i, f'{v:.2f}' + ('  *' if matched else ''),
                 ha='center', va='center', fontsize=13.5,
                 fontweight='bold' if matched else 'normal', color=txt_col)
        if matched:
            axH.add_patch(FancyBboxPatch(
                (j - 0.455, i - 0.455), 0.91, 0.91,
                boxstyle='round,pad=0,rounding_size=0.045',
                fill=False, ec='white', lw=2.0, alpha=0.95))
axH.set_xticks([0, 1]); axH.set_xticklabels(["e1'", "e2'"], fontsize=11, color=INK)
axH.set_yticks([0, 1]); axH.set_yticklabels(['e1', 'e2'], fontsize=11, color=INK)
axH.tick_params(length=0, pad=5)
axH.set_xlabel('* matched ($\\cos\\geq m{=}0.5$)',
               fontsize=8.8, color=SLATE, labelpad=7)
axH.set_title('local 2×2 crop  ·  rows L, cols R', fontsize=8.6,
              color=TEAL_D, fontweight='bold', pad=8)
for s in axH.spines.values():
    s.set_color(LINE); s.set_linewidth(1.0)

# --- readout 条：把「局部裁剪」与「W=4 窗口真实聚合」显式分层 ---
axBar = fig.add_subplot(gsa[2, :])
axBar.set_axis_off()
axBar.add_artist(Line2D([0.01, 0.99], [0.965, 0.965], transform=axBar.transAxes,
                        color=LINE, lw=1.0))
axBar.text(0.01, 0.985, 'EVIDENCE CONSTRUCTION   ·   from the local crop to the 6-D evidence vector',
           transform=axBar.transAxes, fontsize=7.3, fontweight='bold',
           color=MUTE, ha='left', va='bottom')

def card(x, w, title, main, sub, accent=False, big=False):
    fc = '#E7F2F5' if accent else '#F4F7F9'
    ec = '#B9D7DF' if accent else LINE
    axBar.add_patch(FancyBboxPatch(
        (x, 0.10), w, 0.76, boxstyle='round,pad=0,rounding_size=0.018',
        transform=axBar.transAxes, fc=fc, ec=ec, lw=1.0, clip_on=False))
    axBar.text(x + w / 2, 0.70, title, transform=axBar.transAxes,
               fontsize=7.1, fontweight='bold',
               color=TEAL_D if accent else SLATE, ha='center', va='center')
    axBar.text(x + w / 2, 0.43, main, transform=axBar.transAxes,
               fontsize=14.0 if big else 9.6, fontweight='bold',
               color=TEAL_D if accent else INK, ha='center', va='center')
    axBar.text(x + w / 2, 0.22, sub, transform=axBar.transAxes,
               fontsize=7.2, color=SLATE if accent else MUTE, ha='center', va='center')

CW, GAP, X0 = 0.205, 0.055, 0.012
card(X0 + 0 * (CW + GAP), CW, 'ILLUSTRATIVE CROP', '2 L  ×  2 R',
     'zoom-in for the $m{=}0.5$ rule')
card(X0 + 1 * (CW + GAP), CW, 'FULL  $W{=}4$  WINDOW', '$n_L{=}18$   $n_R{=}27$',
     '$c{=}0.7,\\ m{=}0.5$, same-category')
card(X0 + 2 * (CW + GAP), CW, 'GREEDY 1-TO-1 MATCH', '$|M|{=}9$  pairs',
     '$cont_R{=}9/27{=}0.33$')
card(X0 + 3 * (CW + GAP), CW, 'PRIMARY EVIDENCE', '0.50',
     '$cont_{all}{=}9/18$   $\\rightarrow$   6-D ev', accent=True, big=True)
for k in range(3):
    axBar.text(X0 + k * (CW + GAP) + CW + GAP / 2, 0.48, '$\\rightarrow$',
               transform=axBar.transAxes, fontsize=13, color=SLATE,
               ha='center', va='center')

# ================= Panel (b) =================
axB = fig.add_subplot(gs[1])
axB.axvspan(0.8, 1.0, color='#F7E9C9', alpha=0.45, zorder=0)
axB.axvline(0.8, color='#D9C48D', lw=1.0, ls=':', zorder=1)
axB.axvline(0.5, color='#98A6B2', ls='--', lw=1.2, zorder=1)
axB.text(0.507, 0.038, '$p_V{=}0.5$  (decision mid, $g\\to 0$)',
         fontsize=8, color=SLATE, va='center')

# 形状编码：红色 a3f = 圆形，蓝色 a2f = 三角形（灰度打印 / 色弱也易区分）
# 同色内 FP 实线 / TP 虚线由线型区分；蓝色两条再以上 / 下三角朝向区分
axB.plot(X, D['a3f_fp'], '-o', color=RED, lw=2.4, ms=7.2, mew=2.0,
         mfc='white', mec=RED, zorder=6, label='a3f (ours) — false positives')
axB.plot(X, D['a2f_fp'], '-^', color=BLUE, lw=2.4, ms=8.2, mew=2.0,
         mfc='white', mec=BLUE, zorder=6, label='a2f (control) — false positives')
axB.plot(X, D['a3f_tp'], '--o', color=RED_L, lw=1.8, ms=5.8, mew=1.6,
         mfc='white', mec=RED_L, zorder=4, label='a3f — true positives')
axB.plot(X, D['a2f_tp'], '--v', color=BLUE_L, lw=1.8, ms=6.6, mew=1.6,
         mfc='white', mec=BLUE_L, zorder=4, label='a2f — true positives')
axB.axhline(0, color='#8A99A7', lw=0.9, zorder=2)

# 极自信区诚实标注（右对齐贴右缘，避免出界）
axB.text(1.005, 0.063,
         'HIGH-CONFIDENCE REGION  ($p_V>0.8$)\n'
         'rank-level FP suppression; almost no decision flips (0.5%)',
         ha='right', va='top', fontsize=8, color=AMBER, linespacing=1.35)
axB.set_xticks(X); axB.set_xticklabels(BINS_LAB, fontsize=9.2, color=INK)
axB.set_xlim(0.48, 1.02)
axB.set_ylim(-0.21, 0.075)
axB.set_xlabel('backbone confidence  $p_V$  (bucket)', fontsize=10.0, color=INK, labelpad=4)
axB.set_ylabel('mean correction  $\\Delta = p_{final} - p_V$', fontsize=10.0, color=INK, labelpad=6)
axB.tick_params(axis='both', colors=SLATE, length=3, width=0.8)
axB.grid(axis='y', color=LINE, lw=0.8, alpha=0.75)
axB.set_axisbelow(True)
leg = axB.legend(fontsize=7.9, loc='lower left', frameon=False,
                 labelspacing=0.55, handlelength=2.2, borderpad=0.4)
for t in leg.get_texts():
    t.set_color(SLATE)
for s in ('top', 'right'):
    axB.spines[s].set_visible(False)
for s in ('bottom', 'left'):
    axB.spines[s].set_color(LINE); axB.spines[s].set_linewidth(1.0)

# ================= 底部图注 =================
fig.text(0.5, 0.058,
         'Frozen artifacts only: frames / boxes / embeddings from OED + DINOv2; the 2×2 crop is an illustrative zoom-in, '
         'while $cont_{all}$ is aggregated over the full $W{=}4$ window ($n_L{=}18$, $n_R{=}27$, $|M|{=}9$).',
         ha='center', fontsize=8.1, color=SLATE)
fig.text(0.5, 0.022,
         'Curves: per-seed means over 3 frozen seeds (v6_a3f / v6_a2f); FP$-$TP gap = Table 7 gap. '
         'Rarely flips high-confidence decisions (0.5% in $p_V>0.8$); gain = FP/TP ranking separation '
         'and true-positive protection, mainly at mid confidence.',
         ha='center', fontsize=7.9, color=SLATE)

out = HERE / 'Figure4_过程可视化.png'
fig.savefig(out, facecolor='white')
fig.savefig(HERE / 'Figure4_过程可视化.svg', facecolor='white')
print('saved', out, '| size', fig.get_size_inches() * 220)
