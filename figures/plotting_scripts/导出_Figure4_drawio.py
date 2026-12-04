#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Figure 4 的 draw.io 可编辑版本（与 matplotlib 版同源数据、同口径）.

数据（全部实测可溯源，详见 画_Figure4_过程可视化.py 头注释与工作日志）：
  - 2x2 相似度 M=[[0.485,0.680],[0.941,0.411]]（local 2x2 illustrative crop, DINOv2 簇质心余弦）
  - W=4 窗口证据: n_L=18, n_R=27, |M|=9, cont_all=9/18=0.50, cont_R=9/27=0.33
    (outputs/stage6/track_evidence_reid_v2.npz, QWF-14 cand=49)
  - 4 张真实帧 + OED bbox（_抽帧核查/_picks/*.jpg, index.json bbox_xyxy_px）
  - Panel (b) 分桶 Δ = p_final − p_V（★ per-seed 口径: seed 内先算均值, 再 3 seed 等权平均,
    v6_a3f/v6_a2f valpV）；与 Table 7 / 正文 4.4.4 / 分桶统计_数值表.md 同源,
    曲线间距 Δ_TP−Δ_FP 逐项等于 Table 7 的 reduction gap。
    ★ 2026-12-04 修正: 旧版误用 pooled 口径（3 seed 候选合并），与 Table 7 冲突，已统一。
draw.io 特性：全部为原生 mxCell（可拖拽改字），帧图 base64 内嵌（自包含），
曲线为带 waypoint 的折线 edge；数据点用形状编码：红色 a3f = 白心圆点，
蓝色 a2f = 白心三角（实线上三角 / 虚线下三角），灰度打印也易区分。
"""
import base64
import io
from pathlib import Path
from PIL import Image
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
PICKS = HERE / '_抽帧核查' / '_picks'

# ---------------- 调色板（与 matplotlib 版一致） ----------------
INK, SLATE, MUTE, LINE, PANEL = '#152432', '#5C6E7E', '#8A99A7', '#DFE6EC', '#FAFCFD'
TEAL, TEAL_D = '#0E6E83', '#0A4757'
RED, BLUE = '#B23A48', '#2C5F8A'
RED_L, BLUE_L = '#D29BA2', '#9BB8CF'
GREEN, AMBER = '#12B886', '#B45309'
CARD, CARD_ACC, EDGE_ACC = '#F4F7F9', '#E7F2F5', '#B9D7DF'
GRID = '#E8EDF1'

# ---------------- 实测数据 ----------------
M = [[0.485, 0.680], [0.941, 0.411]]
CELL_FILL = [['#94BFCE', '#3B8095'], ['#114757', '#B8D3DE']]   # 近似 matplotlib CMAP
FRAMES = {   # (文件, OED bbox px @1280x720, 胶囊标签)
    'L1': ('QWF-14__007200.jpg', (317.85, 130.68, 840.02, 636.53), 'L1 · f=7200'),
    'L2': ('QWF-14__007250.jpg', (182.10, 118.62, 824.02, 661.05), 'L2 · f=7250'),
    'R1': ('QWF-14__007325.jpg', (216.60, 116.90, 791.04, 645.52), 'R1 · f=7325'),
    'R2': ('QWF-14__007400.jpg', (330.66, 132.09, 823.97, 628.02), 'R2 · f=7400'),
}
BINS_LAB = ['0.5-0.6', '0.6-0.7', '0.7-0.8', '0.8-0.9', '0.9-1.0']
XS = [0.55, 0.65, 0.75, 0.85, 0.95]
SERIES = [
    ('a3f_fp', [-0.0340, -0.0739, -0.0922, -0.0740, -0.0213], RED,   False, 'a3f (ours) — false positives'),
    ('a2f_fp', [-0.0522, -0.1161, -0.1354, -0.0944, -0.0173], BLUE,  False, 'a2f (control) — false positives'),
    ('a3f_tp', [-0.0244, -0.0622, -0.0730, -0.0530, -0.0074], RED_L, True,  'a3f — true positives'),
    ('a2f_tp', [-0.0460, -0.1194, -0.1360, -0.1009, -0.0099], BLUE_L, True, 'a2f — true positives'),
]

# ---------------- Panel B 坐标映射 ----------------
PX0, PY0, PW, PH = 1030.0, 110.0, 500.0, 430.0       # 绘图区
V0, V1 = 0.48, 1.02                                   # x 数据范围
Y0, Y1 = -0.21, 0.075                                 # y 数据范围

def XM(v): return PX0 + (v - V0) / (V1 - V0) * PW

def YV(val):  # 数据值 -> 像素 y
    return PY0 + (Y1 - val) / (Y1 - Y0) * PH

cells = []
_n = [0]

def esc(s):
    return escape(s)

def vtx(cid, value, style, x, y, w, h):
    cells.append(
        f'<mxCell id="{cid}" value="{esc(value)}" style="{style}" vertex="1" parent="1">'
        f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')

def ln(cid, x1, y1, x2, y2, color, width=1, dashed=False, dash='6 4', arrow=False, pts=None):
    st = f'endArrow={"classic" if arrow else "none"};html=1;strokeColor={color};strokeWidth={width};'
    if dashed:
        st += f'dashed=1;dashPattern={dash};'
    mid = ''.join(f'<mxPoint x="{p[0]:.1f}" y="{p[1]:.1f}"/>' for p in (pts or []))
    cells.append(
        f'<mxCell id="{cid}" value="" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
        f'<mxPoint x="{x1:.1f}" y="{y1:.1f}" as="sourcePoint"/><mxPoint x="{x2:.1f}" y="{y2:.1f}" as="targetPoint"/>'
        f'<Array as="points">{mid}</Array></mxGeometry></mxCell>')

def txt(cid, value, x, y, w, h, size=11, color=INK, bold=False, align='center', valign='middle', vert=False):
    st = f'text;html=1;align={align};verticalAlign={valign};fontSize={size};fontColor={color};'
    if bold:
        st += 'fontStyle=1;'
    if vert:
        st += 'horizontal=0;'
    vtx(cid, value, st, x, y, w, h)

def dot(cid, x, y, color, r=4):
    vtx(cid, '', f'ellipse;html=1;fillColor=#FFFFFF;strokeColor={color};strokeWidth=1.6;',
        x - r, y - r, 2 * r, 2 * r)

def tri(cid, x, y, color, r=5, direction='north'):
    """白心三角 marker：direction=north 上三角 / south 下三角（draw.io 原生 triangle shape）。"""
    vtx(cid, '', f'triangle;html=1;direction={direction};fillColor=#FFFFFF;'
                 f'strokeColor={color};strokeWidth=1.6;',
        x - r, y - r, 2 * r, 2 * r)

def b64_frame(fn):
    im = Image.open(PICKS / fn).convert('RGB').resize((500, 282), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=80)
    return base64.b64encode(buf.getvalue()).decode()

# ================= 容器与标题 =================
vtx('panelA', '', f'rounded=1;arcSize=2;fillColor={PANEL};strokeColor={LINE};strokeWidth=1;html=1;', 20, 20, 910, 595)
vtx('panelB', '', f'rounded=1;arcSize=2;fillColor={PANEL};strokeColor={LINE};strokeWidth=1;html=1;', 950, 20, 630, 595)
txt('headA', '(a)   ENTITY CONTINUITY EVIDENCE AT A CAMERA CUT', 30, 32, 890, 22, 15, INK, True)
txt('subA', 'QWF-14  ·  candidate #49  ·  cut frame 7293  ·  local 2×2 crop above, full W=4 window below', 30, 58, 890, 18, 10.5, SLATE)
ln('ruleA', 40, 88, 910, 88, LINE, 1)
txt('headB', '(b)   CONFIDENCE-CONDITIONED CORRECTION', 960, 32, 610, 22, 15, INK, True)
txt('subB', 'val80  ·  per-seed mean over 3 seeds  ·  Δ < 0 : score suppressed', 960, 58, 610, 18, 10.5, SLATE)
ln('ruleB', 970, 88, 1560, 88, LINE, 1)

# ================= Panel (a)：四帧 + OED bbox =================
FW, FH = 250, 141
SX, SY = FW / 1280.0, FH / 720.0
txt('colL', 'LEFT OF CUT', 45, 94, 250, 16, 10.5, SLATE, True)
txt('colR', 'RIGHT OF CUT', 620, 94, 250, 16, 10.5, SLATE, True)
POS = {'L1': (45, 112), 'L2': (45, 270), 'R1': (620, 112), 'R2': (620, 270)}
for key, (fx, fy) in POS.items():
    fn, bbox, lab = FRAMES[key]
    vtx(f'img_{key}', '', f'shape=image;html=1;imageAspect=0;image=data:image/jpeg,{b64_frame(fn)};', fx, fy, FW, FH)
    bx0, by0, bx1, by1 = bbox
    x, y = fx + bx0 * SX, fy + by0 * SY
    w, h = (bx1 - bx0) * SX, (by1 - by0) * SY
    vtx(f'bbox_{key}', '', f'rounded=0;fillColor=none;strokeColor={GREEN};strokeWidth=1.6;html=1;', x, y, w, h)
    vtx(f'ent_{key}', 'entity', f'rounded=0;fillColor={GREEN};strokeColor=none;html=1;fontSize=9;fontColor=#FFFFFF;', x, y - 16, 46, 15)
    vtx(f'cap_{key}', lab, 'rounded=1;arcSize=30;fillColor=#0E1B26;strokeColor=none;html=1;fontSize=10;fontColor=#FFFFFF;fontStyle=1;', fx + 8, fy + 8, 88, 19)

# ================= Panel (a)：2×2 相似度矩阵 =================
HX, HY, CS = 348, 130, 110
txt('h_title', 'local 2×2 crop  ·  rows L, cols R', HX - 10, 96, 240, 18, 10.5, TEAL_D, True)
for i in range(2):
    for j in range(2):
        v = M[i][j]
        matched = v >= 0.5
        lab = f'{v:.2f}' + ('  *' if matched else '')
        col = '#FFFFFF' if v >= 0.62 else INK
        vtx(f'hc_{i}{j}', lab, f'rounded=0;fillColor={CELL_FILL[i][j]};strokeColor=#FFFFFF;strokeWidth=1;html=1;fontSize=17;fontColor={col};fontStyle={1 if matched else 0};', HX + j * CS, HY + i * CS, CS, CS)
        if matched:
            vtx(f'hm_{i}{j}', '', 'rounded=1;arcSize=7;fillColor=none;strokeColor=#FFFFFF;strokeWidth=2;html=1;', HX + j * CS + 7, HY + i * CS + 7, CS - 14, CS - 14)
txt('rowlab1', 'e1', HX - 42, HY + CS / 2 - 11, 32, 22, 13, INK)
txt('rowlab2', 'e2', HX - 42, HY + CS * 1.5 - 11, 32, 22, 13, INK)
txt('collab1', "e1′", HX + CS / 2 - 20, HY + 2 * CS + 6, 40, 20, 13, INK)
txt('collab2', "e2′", HX + CS * 1.5 - 20, HY + 2 * CS + 6, 40, 20, 13, INK)
txt('h_xlabel', '* matched (cos ≥ m = 0.5)', HX - 45, HY + 2 * CS + 32, 310, 18, 10.5, SLATE)

# ================= Panel (a)：证据构建 readout 条 =================
txt('ro_head', 'EVIDENCE CONSTRUCTION   ·   from the local crop to the 6-D evidence vector', 45, 422, 560, 16, 10, MUTE, True, 'left')
ln('ro_rule', 45, 443, 910, 443, LINE, 1)
CARDS = [
    ('c1', 'ILLUSTRATIVE CROP', '2 L  ×  2 R', 'zoom-in for the m=0.5 rule', False),
    ('c2', 'FULL  W = 4  WINDOW', 'n<sub>L</sub> = 18    n<sub>R</sub> = 27', 'c = 0.7,  m = 0.5,  same-category', False),
    ('c3', 'GREEDY 1-TO-1 MATCH', '|M| = 9  pairs', 'cont<sub>R</sub> = 9/27 = 0.33', False),
    ('c4', 'PRIMARY EVIDENCE', '0.50', 'cont<sub>all</sub> = 9/18   →   6-D ev', True),
]
CX, CY, CW, CH, GAP = 45, 456, 195, 92, 33
for k, (cid, t, m_, s, acc) in enumerate(CARDS):
    x = CX + k * (CW + GAP)
    vtx(f'{cid}_box', '', f'rounded=1;arcSize=10;fillColor={CARD_ACC if acc else CARD};strokeColor={EDGE_ACC if acc else LINE};strokeWidth=1;html=1;', x, CY, CW, CH)
    txt(f'{cid}_t', t, x, CY + 9, CW, 16, 9.5, TEAL_D if acc else SLATE, True)
    txt(f'{cid}_m', m_, x, CY + 30, CW, 32, 15 if not acc else 20, TEAL_D if acc else INK, True)
    txt(f'{cid}_s', s, x, CY + 64, CW, 20, 9.5, SLATE if acc else MUTE)
    if k < 3:
        ln(f'arr_{k}', x + CW + 5, CY + CH / 2, x + CW + GAP - 5, CY + CH / 2, SLATE, 1.6, arrow=True)

# ================= Panel (b)：坐标系 =================
# 高置信阴影 + 参考线
vtx('shade', '', f'rounded=0;fillColor=#F7E9C9;strokeColor=none;html=1;opacity=55;', XM(0.8), PY0, XM(1.02) - XM(0.8), PH)
ln('grid0', PX0, YV(0.0), PX0 + PW, YV(0.0), '#8A99A7', 1.0)
for g in (-0.05, -0.10, -0.15, -0.20):
    ln(f'grid_{g}', PX0, YV(g), PX0 + PW, YV(g), GRID, 1.0)
    txt(f'ytl_{g}', f'{g:.2f}', 972, YV(g) - 9, 50, 18, 10.5, SLATE, align='right')
txt('ytl_0', '0.00', 972, YV(0.0) - 9, 50, 18, 10.5, SLATE, align='right')
vtx('plotbox', '', f'rounded=0;fillColor=none;strokeColor={LINE};strokeWidth=1.2;html=1;', PX0, PY0, PW, PH)
ln('midline', XM(0.5), PY0, XM(0.5), PY0 + PH, '#98A6B2', 1.2, dashed=True, dash='5 4')
ln('hc_line', XM(0.8), PY0, XM(0.8), PY0 + PH, '#D9C48D', 1.0, dashed=True, dash='2 4')
for v in XS:
    ln(f'xt_{v}', XM(v), PY0 + PH, XM(v), PY0 + PH + 6, SLATE, 1.0)
    txt(f'xtl_{v}', BINS_LAB[XS.index(v)], XM(v) - 42, PY0 + PH + 8, 84, 16, 10, INK)
# 轴名
txt('xlabel_b', 'backbone confidence  p<sub>V</sub>  (bucket)', 1170, PY0 + PH + 30, 220, 18, 11, INK)
txt('ylabel_b', 'mean correction  Δ = p<sub>final</sub> − p<sub>V</sub>', 950, 250, 22, 250, 11, INK, vert=True)
# 标注
txt('mid_txt', 'p<sub>V</sub> = 0.5  (decision mid, g → 0)', 1056, 114, 210, 16, 9.5, SLATE, align='left')
txt('hc_txt1', 'HIGH-CONFIDENCE REGION  (p<sub>V</sub> &gt; 0.8)', 1310, 114, 216, 16, 9.5, AMBER, True, 'right')
txt('hc_txt2', 'rank-level FP suppression; almost no decision flips (0.5%)', 1228, 132, 298, 16, 9.5, AMBER, align='right')

# ---------------- 曲线（折线 edge + 形状编码数据点） ----------------
BLUE_SERIES = {'a2f_fp', 'a2f_tp'}          # 蓝色两条 = 三角形；红色两条 = 圆形
for sid, vals, color, dashed, _lab in SERIES:
    pts = [(XM(v), YV(d)) for v, d in zip(XS, vals)]
    ln(f'line_{sid}', pts[0][0], pts[0][1], pts[-1][0], pts[-1][1], color,
       1.8 if dashed else 2.2, dashed=dashed, dash='6 4', pts=pts[1:-1])
    for p in pts:
        cid = f'dot_{sid}_{p[0]:.0f}'
        if sid in BLUE_SERIES:
            tri(cid, p[0], p[1], color, direction='north' if not dashed else 'south')
        else:
            dot(cid, p[0], p[1], color)

# ---------------- 图例（plot 内左下，避开曲线） ----------------
vtx('legend_box', '', 'rounded=1;arcSize=8;fillColor=#FFFFFF;strokeColor=#DFE6EC;strokeWidth=1;html=1;opacity=88;', 1036, 452, 228, 88)
LY = 464
for sid, _vals, color, dashed, lab in SERIES:
    ln(f'lg_{sid}', 1044, LY + 8, 1074, LY + 8, color, 1.8 if dashed else 2.2, dashed=dashed, dash='6 4')
    if sid in BLUE_SERIES:
        tri(f'lgd_{sid}', 1059, LY + 8, color, r=4,
            direction='north' if not dashed else 'south')
    else:
        dot(f'lgd_{sid}', 1059, LY + 8, color, 3.4)
    txt(f'lgt_{sid}', lab, 1080, LY, 180, 17, 9.5, SLATE, align='left')
    LY += 19

# ================= 底部图注 =================
txt('cap1', 'Frozen artifacts only: frames / boxes / embeddings from OED + DINOv2; the 2×2 crop is an illustrative zoom-in, '
            'while cont<sub>all</sub> is aggregated over the full W=4 window (n<sub>L</sub> = 18, n<sub>R</sub> = 27, |M| = 9).',
    30, 645, 1540, 18, 11, SLATE)
txt('cap2', 'Curves: per-seed means over 3 frozen seeds (v6_a3f / v6_a2f); FP-TP gap = Table 7 gap. '
            'Rarely flips high-confidence decisions (0.5% in p<sub>V</sub> &gt; 0.8); gain = FP/TP ranking separation and true-positive protection, mainly at mid confidence.',
    30, 669, 1540, 18, 11, SLATE)

# ---------------- 组装 ----------------
body = '\n        '.join(cells)
xml = f'''<mxfile host="app.diagrams.net" agent="python-generator" version="24.7.8">
  <diagram id="figure4-process" name="Figure 4">
    <mxGraphModel dx="1400" dy="800" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1600" pageHeight="710" math="0" shadow="0" background="#FFFFFF">
      <root>
        <mxCell id="0" />
        <mxCell id="1" parent="0" />
        {body}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
'''
out = HERE / 'Figure4_过程可视化.drawio'
out.write_text(xml, encoding='utf-8')
import xml.etree.ElementTree as ET
ET.fromstring(xml)  # 校验
print('saved', out, f'{out.stat().st_size/1024:.0f} KB, {len(cells)} cells, XML valid')
