#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Panel (b) 独立版（菱形 marker）的 draw.io 可编辑文件.

与 Figure4b_右图独立_菱形marker.png 同源同口径：
  - 数据: outputs/stage6/v6_{a3f,a2f}_seed{0,1,2}_valpV.npz 分桶 Δ = p_final − p_V (per-seed: seed 内先算均值, 再 3 seed 等权平均; 与 Table 7 / 正文 4.4.4 同源, 曲线间距 = Table 7 gap)
  - 形状编码: 红色 a3f = 白心圆点(ellipse), 蓝色 a2f = 白心菱形(rhombus)
  - 坐标系沿用 导出_Figure4_drawio.py 的 Panel B 映射, 整体平移 -930 至独立画布
内容与 PNG 独立版一致: 无 (b) 标题/底部图注, 保留 pV=0.5 虚线、pV>0.8 阴影、图例。
"""
import xml.sax.saxutils as sx

HERE = __import__('pathlib').Path(__file__).resolve().parent
OUT = HERE / 'Figure4b_右图独立_菱形marker.drawio'

# ---------------- 调色板（与 matplotlib 版一致） ----------------
INK, SLATE, MUTE, LINE, PANEL = '#152432', '#5C6E7E', '#8A99A7', '#DFE6EC', '#FAFCFD'
RED, BLUE = '#B23A48', '#2C5F8A'
RED_L, BLUE_L = '#D29BA2', '#9BB8CF'
AMBER, GRID = '#B45309', '#E8EDF1'

BINS_LAB = ['0.5-0.6', '0.6-0.7', '0.7-0.8', '0.8-0.9', '0.9-1.0']
XS = [0.55, 0.65, 0.75, 0.85, 0.95]
SERIES = [
    ('a3f_fp', [-0.0340, -0.0739, -0.0922, -0.0740, -0.0213], RED,   False, 'a3f (ours) — false positives'),
    ('a2f_fp', [-0.0522, -0.1161, -0.1354, -0.0944, -0.0173], BLUE,  False, 'a2f (control) — false positives'),
    ('a3f_tp', [-0.0244, -0.0622, -0.0730, -0.0530, -0.0074], RED_L, True,  'a3f — true positives'),
    ('a2f_tp', [-0.0460, -0.1194, -0.1360, -0.1009, -0.0099], BLUE_L, True, 'a2f — true positives'),
]
BLUE_SERIES = {'a2f_fp', 'a2f_tp'}          # 蓝色两条 = 菱形；红色两条 = 圆形

# ---------------- Panel B 坐标映射（原 Panel B 平移 -930） ----------------
PX0, PY0, PW, PH = 100.0, 110.0, 500.0, 430.0
V0, V1 = 0.48, 1.02
Y0, Y1 = -0.21, 0.075

def XM(v): return PX0 + (v - V0) / (V1 - V0) * PW
def YV(val): return PY0 + (Y1 - val) / (Y1 - Y0) * PH

cells, _n = [], [0]

def esc(s): return sx.escape(s)

def vtx(cid, value, style, x, y, w, h):
    cells.append(
        f'<mxCell id="{cid}" value="{esc(value)}" style="{style}" vertex="1" parent="1">'
        f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')

def ln(cid, x1, y1, x2, y2, color, width=1, dashed=False, dash='6 4', pts=None):
    st = f'endArrow=none;html=1;strokeColor={color};strokeWidth={width};'
    if dashed:
        st += f'dashed=1;dashPattern={dash};'
    mid = ''.join(f'<mxPoint x="{p[0]:.1f}" y="{p[1]:.1f}"/>' for p in (pts or []))
    cells.append(
        f'<mxCell id="{cid}" value="" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
        f'<mxPoint x="{x1:.1f}" y="{y1:.1f}" as="sourcePoint"/><mxPoint x="{x2:.1f}" y="{y2:.1f}" as="targetPoint"/>'
        f'<Array as="points">{mid}</Array></mxGeometry></mxCell>')

def txt(cid, value, x, y, w, h, size=11, color=INK, bold=False, align='center', vert=False):
    st = f'text;html=1;align={align};verticalAlign=middle;fontSize={size};fontColor={color};'
    if bold:
        st += 'fontStyle=1;'
    if vert:
        st += 'horizontal=0;'
    vtx(cid, value, st, x, y, w, h)

def dot(cid, x, y, color, r=4):
    vtx(cid, '', f'ellipse;html=1;fillColor=#FFFFFF;strokeColor={color};strokeWidth=1.6;',
        x - r, y - r, 2 * r, 2 * r)

def diamond(cid, x, y, color, r=5):
    """白心菱形 marker（draw.io 原生 rhombus shape）。"""
    vtx(cid, '', f'rhombus;html=1;fillColor=#FFFFFF;strokeColor={color};strokeWidth=1.6;',
        x - r, y - r, 2 * r, 2 * r)

# ================= 容器 =================
vtx('panelB', '', f'rounded=1;arcSize=2;fillColor={PANEL};strokeColor={LINE};strokeWidth=1;html=1;', 20, 20, 630, 595)

# ================= 坐标系 =================
vtx('shade', '', 'rounded=0;fillColor=#F7E9C9;strokeColor=none;html=1;opacity=55;',
    XM(0.8), PY0, XM(1.02) - XM(0.8), PH)
ln('grid0', PX0, YV(0.0), PX0 + PW, YV(0.0), '#8A99A7', 1.0)
for g in (-0.05, -0.10, -0.15, -0.20):
    ln(f'grid_{g}', PX0, YV(g), PX0 + PW, YV(g), GRID, 1.0)
    txt(f'ytl_{g}', f'{g:.2f}', 42, YV(g) - 9, 50, 18, 10.5, SLATE, align='right')
txt('ytl_0', '0.00', 42, YV(0.0) - 9, 50, 18, 10.5, SLATE, align='right')
vtx('plotbox', '', f'rounded=0;fillColor=none;strokeColor={LINE};strokeWidth=1.2;html=1;', PX0, PY0, PW, PH)
ln('midline', XM(0.5), PY0, XM(0.5), PY0 + PH, '#98A6B2', 1.2, dashed=True, dash='5 4')
ln('hc_line', XM(0.8), PY0, XM(0.8), PY0 + PH, '#D9C48D', 1.0, dashed=True, dash='2 4')
for v in XS:
    ln(f'xt_{v}', XM(v), PY0 + PH, XM(v), PY0 + PH + 6, SLATE, 1.0)
    txt(f'xtl_{v}', BINS_LAB[XS.index(v)], XM(v) - 42, PY0 + PH + 8, 84, 16, 10, INK)
txt('xlabel_b', 'backbone confidence  p<sub>V</sub>  (bucket)', 240, PY0 + PH + 30, 220, 18, 11, INK)
txt('ylabel_b', 'mean correction  Δ = p<sub>final</sub> − p<sub>V</sub>', 20, 250, 22, 250, 11, INK, vert=True)
txt('mid_txt', 'p<sub>V</sub> = 0.5  (decision mid, g → 0)', 126, 114, 210, 16, 9.5, SLATE, align='left')
txt('hc_txt1', 'HIGH-CONFIDENCE REGION  (p<sub>V</sub> &gt; 0.8)', 380, 114, 216, 16, 9.5, AMBER, True, 'right')
txt('hc_txt2', 'rank-level FP suppression; almost no decision flips (0.5%)', 298, 132, 298, 16, 9.5, AMBER, align='right')

# ---------------- 曲线（折线 edge + 形状编码数据点） ----------------
for sid, vals, color, dashed, _lab in SERIES:
    pts = [(XM(v), YV(d)) for v, d in zip(XS, vals)]
    ln(f'line_{sid}', pts[0][0], pts[0][1], pts[-1][0], pts[-1][1], color,
       1.8 if dashed else 2.2, dashed=dashed, dash='6 4', pts=pts[1:-1])
    for p in pts:
        cid = f'dot_{sid}_{p[0]:.0f}'
        if sid in BLUE_SERIES:
            diamond(cid, p[0], p[1], color)
        else:
            dot(cid, p[0], p[1], color)

# ---------------- 图例（白底圆角框，plot 内左下） ----------------
vtx('legend_box', '', 'rounded=1;arcSize=8;fillColor=#FFFFFF;strokeColor=#DFE6EC;strokeWidth=1;html=1;opacity=94;', 106, 452, 228, 88)
LY = 464
for sid, _vals, color, dashed, lab in SERIES:
    ln(f'lg_{sid}', 114, LY + 8, 144, LY + 8, color, 1.8 if dashed else 2.2, dashed=dashed, dash='6 4')
    if sid in BLUE_SERIES:
        diamond(f'lgd_{sid}', 129, LY + 8, color, r=4)
    else:
        dot(f'lgd_{sid}', 129, LY + 8, color, 3.4)
    txt(f'lgt_{sid}', lab, 150, LY, 180, 17, 9.5, SLATE, align='left')
    LY += 19

# ---------------- 组装 ----------------
xml = (f'<mxfile host="app.diagrams.net" modified="2026-12-03" agent="uno-export" version="21.0.0">'
       f'<diagram id="fig4b-diamond" name="Figure4b-PanelB">'
       f'<mxGraphModel dx="800" dy="600" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
       f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="670" pageHeight="640" math="0" shadow="0">'
       f'<root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + ''.join(cells) +
       '</root></mxGraphModel></diagram></mxfile>')
OUT.write_text(xml, encoding='utf-8')
print('saved', OUT, f'{OUT.stat().st_size/1024:.0f} KB, {len(cells)} cells')
