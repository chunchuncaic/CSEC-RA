# -*- coding: utf-8 -*-
"""
Figure 3 矢量导出 —— 与 画_Figure3_时间轴.py (PNG) 同一套版面参数，输出两种格式：

  1) Figure3_定性对比_时间轴.svg    文字/绿框/时间轴/箭头全矢量，真实帧以内嵌 JPEG 保留
  2) Figure3_定性对比_时间轴.drawio draw.io 原生 XML，打开后每个元素独立可编辑

帧来源同 PNG 版：_抽帧核查/_picks/（服务器 oed/{VID}/frames 真实关键帧）。
照片无法矢量化，帧以内嵌位图保留 —— 这是物理限制，不是降级。
"""
import os, io, base64
from PIL import Image, ImageFont
import matplotlib.font_manager as fm
from xml.sax.saxutils import escape

def esc_attr(s):
    """XML 属性值转义（引号也要转，避免 drawio 单元格文字含引号时破坏结构）"""
    return escape(s, {'"': '&quot;', "'": '&apos;'})

HERE = os.path.dirname(os.path.abspath(__file__))
PICKS = os.path.join(HERE, '_抽帧核查', '_picks')

# ---------- 配色（hex，与 PNG 版一致） ----------
C = dict(
    WHITE='#FFFFFF', BLACK='#1A1A1A', INK='#262626', GREY='#787878',
    LGREY='#D6D6D6', GT='#1C1C1C', FUSE='#92BBDE', FUSE_LABEL='#568CC4',
    OURS='#A21C30', RED='#DE2222', GREEN='#16C468', NOTE_GREEN='#0C8448',
    SPIKE_FILL='#D5E7F6', SPIKE_EDGE='#609CD6', ARROW='#5A5A5A',
)

# ---------- 版面（与 PNG 版逐项一致，极扁横幅） ----------
MX, LABEL_W = 30, 150
X0 = MX + LABEL_W + 8                        # 188
FW, FH, GAP = 525, 295, 14                   # 帧保持 16:9，尺寸不动 => 绿框坐标零改动
X1 = X0 + 4 * FW + 3 * GAP                   # 2330
W = X1 + MX                                  # 2360
ROW_H, TOP, PANEL_GAP = 30, 36, 8
TITLE_H, FRAME_BOT, PANEL_BOT, CAP_H = 26, 14, 5, 62
PH = TITLE_H + FH + FRAME_BOT + ROW_H * 3 + PANEL_BOT   # 430
H = TOP + PH * 3 + PANEL_GAP * 2 + CAP_H                # 1404

PANELS = [
    dict(
        tag='Case 1', vid='QWF-14', sub='Camera-cut transitions',
        role='SUCCESS', ap='AP gain +0.120   |   evidence 64/65',
        note='Same entities persist', note_color='NOTE_GREEN',
        frames=[
            ('q14alt__006600.jpg', [[0.20, 0.04, 0.56, 0.97]]),
            ('q14alt__007000.jpg', [[0.30, 0.02, 0.62, 0.97]]),
            ('q14alt__007200.jpg', [[0.26, 0.15, 0.66, 0.92]]),
            ('q14alt__008200.jpg', [[0.55, 0.30, 0.88, 0.95]]),
        ],
        cut_gap=1, fuse_mode='cross', fuse_text='False Positive (camera cut)',
        ours_mode='check', ours_text='Corrected by entity evidence',
    ),
    dict(
        tag='Case 2', vid='Video 40', sub='Character regrouping',
        role='SUCCESS', ap='AP gain +0.114   |   evidence 167/168',
        note='Same entities persist', note_color='NOTE_GREEN',
        frames=[
            ('40sel__000000.jpg', [[0.17, 0.02, 0.62, 0.92], [0.66, 0.47, 0.99, 0.92]]),
            ('40sel__000144.jpg', [[0.28, 0.16, 0.47, 0.90], [0.83, 0.40, 0.99, 0.90]]),
            ('40sel__000671.jpg', [[0.26, 0.22, 0.50, 0.88], [0.55, 0.27, 0.88, 0.60]]),
            ('40sel__001079.jpg', [[0.17, 0.03, 0.50, 0.92], [0.56, 0.28, 0.82, 0.92]]),
        ],
        cut_gap=1, fuse_mode='cross', fuse_text='False Positive (shot change)',
        ours_mode='check', ours_text='Corrected by entity evidence',
    ),
    dict(
        tag='Case 3', vid='S04E03-1', sub='Empty-shot transition',
        role='FAILURE', ap='AP gain -0.002   |   evidence 180/181',
        note='No entity evidence', note_color='GREY',
        frames=[
            ('S04E03-1__004725.jpg', []),
            ('S04E03-1__005100.jpg', []),
            ('S04E03-1__005250.jpg', []),
        ],
        cut_gap=0, fuse_mode='wave', fuse_text='',
        ours_mode='small_cross', ours_text='Slight perturbation',
        right_note=['No detectable entities', 'in these transition shots'],
    ),
]

CAPS = [
    'Top / middle: camera cuts and character regrouping fool the visual-only Fuse (false-positive score peak), but entity evidence keeps Ours correct.',
    'Bottom: entity-free transition shots lack evidence, causing slight degradation. Real keyframes from three val80 clips.',
    'Boxes / peaks / timelines are schematic (not per-candidate outputs); measured AP gain +0.120 / +0.114 / -0.002; see Fig. 4.',
]

# ---------- 字体测量（与 PNG 版同款 DejaVu，保证坐标一致） ----------
_fc = {}
def FT(size, bold=False):
    key = (size, bold)
    if key not in _fc:
        t = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
        path = None
        for f in fm.fontManager.ttflist:
            if f.fname.endswith(t):
                path = f.fname; break
        if path is None:
            path = fm.findfont('DejaVu Sans')
        _fc[key] = ImageFont.truetype(path, size)
    return _fc[key]

def tw(txt, size, bold=False):
    b = FT(size, bold).getbbox(txt); return b[2] - b[0]

def asc(size, bold=False):
    return FT(size, bold).getmetrics()[0]

# ---------- 帧内嵌（缩到显示尺寸 2 倍，质量 88） ----------
_b64 = {}
def frame_b64(fn):
    if fn in _b64:
        return _b64[fn]
    im = Image.open(os.path.join(PICKS, fn)).convert('RGB')
    if im.width > 1090:
        im = im.resize((1090, round(im.height * 1090 / im.width)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=88)
    _b64[fn] = base64.b64encode(buf.getvalue()).decode('ascii')
    return _b64[fn]

# ---------- 生成与 PNG 版完全相同的图元序列 ----------
# E 元素类型: line / polyline / trifill / rect / ell / text / img
E = []
def line(x0, y0, x1, y1, col, w, arrow=0):
    E.append(dict(t='line', x0=x0, y0=y0, x1=x1, y1=y1, c=C[col], w=w, a=arrow))
def polyline(pts, col, w):
    E.append(dict(t='poly', pts=pts, c=C[col], w=w))
def trifill(a, b, top, y, col):
    E.append(dict(t='tri', pts=[(a, y), ((a + b) / 2, top), (b, y)], c=C[col]))
def rect(x, y, w_, h_, stroke=None, sw=0, fill=None):
    E.append(dict(t='rect', x=x, y=y, w=w_, h=h_, s=C[stroke] if stroke else None, sw=sw, f=C[fill] if fill else None))
def ell(cx, cy, r, stroke, sw):
    E.append(dict(t='ell', cx=cx, cy=cy, r=r, s=C[stroke], sw=sw))
def text(x, y, size, bold, col, txt, anchor='l'):
    E.append(dict(t='text', x=x, y=y, size=size, bold=bold, c=C[col], txt=txt, anc=anchor))
def img(x, y, fn):
    E.append(dict(t='img', x=x, y=y, w=FW, h=FH, fn=fn))

# ---- 顶部图例 ----
lx, ly = X0, 12
legend = [
    ('line', 'GT',   'GT (no scene cut)'),
    ('line', 'FUSE', 'Fuse / visual-only'),
    ('line', 'OURS', 'Ours (a3f, +entity evidence)'),
    ('box',  'GREEN', 'persistent entity'),
    ('cross', 'RED',  'false-positive boundary'),
]
for kind, col, txt in legend:
    if kind == 'line':
        line(lx, ly + 7, lx + 26, ly + 7, col, 4)
        lx += 34
    elif kind == 'box':
        rect(lx, ly + 1, 22, 14, stroke=col, sw=3)
        lx += 30
    else:
        r = 6.5
        line(lx + 11 - r, ly + 7 - r, lx + 11 + r, ly + 7 + r, col, 3)
        line(lx + 11 - r, ly + 7 + r, lx + 11 + r, ly + 7 - r, col, 3)
        lx += 28
    text(lx, ly, 15, False, 'INK', txt)
    lx += tw(txt, 15) + 30

# ---- 逐 Panel ----
for pi, P in enumerate(PANELS):
    y = TOP + pi * (PH + PANEL_GAP)
    text(MX, y, 21, True, 'BLACK', P['tag'])
    vx = MX + tw(P['tag'], 21, True) + 12
    text(vx, y, 21, True, 'OURS', P['vid'])
    sx = vx + tw(P['vid'], 21, True) + 14
    text(sx, y + 3, 16, False, 'INK', '-  ' + P['sub'])
    right = P['note'] + '    |    ' + P['ap']
    text(X1, y + 5, 14, False, 'NOTE_GREEN' if P['role'] == 'SUCCESS' else 'GREY', right, anchor='r')

    fy = y + TITLE_H
    frames = P['frames']; n = len(frames)
    for i, (fn, boxes) in enumerate(frames):
        fx = X0 + i * (FW + GAP)
        img(fx, fy, fn)
        for bi, (a, b, c_, e_) in enumerate(boxes):
            bx0, by0 = fx + a * FW, fy + b * FH
            bw, bh = (c_ - a) * FW, (e_ - b) * FH
            rect(bx0, by0, bw, bh, stroke='GREEN', sw=5)
            if pi == 0 and i == 0 and bi == 0:
                rect(bx0, max(fy, by0 - 20), tw('entity', 14, True) + 10, 20, fill='GREEN')
                text(bx0 + 5, max(fy, by0 - 20) + 2, 14, True, 'WHITE', 'entity')
        text(fx + 3, fy + FH + 1, 11, False, 'GREY', fn.split('__')[-1].replace('.jpg', ''))

    # 帧间箭头在帧之后追加，保证 SVG/drawio 中位于上层、箭头尖不被后一帧覆盖
    for i in range(n - 1):
        gx = X0 + i * (FW + GAP) + FW + GAP / 2
        line(gx - 11, fy + FH / 2, gx + 11, fy + FH / 2, 'ARROW', 3, arrow=8)

    if P.get('right_note'):
        rx = X0 + n * FW + (n - 1) * GAP + 40
        ry = fy + FH / 2 - 18
        line(rx - 18, fy, rx - 18, fy + FH, 'LGREY', 2)
        for k, t in enumerate(P['right_note']):
            text(rx, ry + k * 22, 15, False, 'GREY', t)

    y_rows = fy + FH + FRAME_BOT
    cut_x = X0 + P['cut_gap'] * (FW + GAP) + FW + GAP / 2
    rows = [('GT', 'GT', 'gt'), ('Fuse (visual)', 'FUSE', 'fuse'), ('Ours (a3f)', 'OURS', 'ours')]
    for ri, (lab, col, key) in enumerate(rows):
        ry = y_rows + ri * ROW_H
        yl = ry + ROW_H / 2 + 2
        labcol = 'BLACK' if key == 'gt' else ('FUSE_LABEL' if key == 'fuse' else 'OURS')
        text(MX + 4, ry + 3, 20, True, labcol, lab)
        if key == 'gt':
            line(X0, yl, X1, yl, 'GT', 4, arrow=14)
        elif key == 'fuse':
            if P['fuse_mode'] == 'cross':
                a, b, top = cut_x - 28, cut_x + 28, yl - 18
                trifill(a, b, top, yl, 'SPIKE_FILL')
                polyline([(X0, yl), (a, yl), (cut_x, top), (b, yl), (X1 - 14, yl)], 'FUSE', 5)
                line(X1 - 14, yl, X1, yl, 'FUSE', 5, arrow=14)
                line(cut_x - 6.5, top - 6.5, cut_x + 6.5, top + 6.5, 'RED', 5)
                line(cut_x - 6.5, top + 6.5, cut_x + 6.5, top - 6.5, 'RED', 5)
                text(cut_x + 34, yl - 20, 14, True, 'RED', P['fuse_text'])
            else:
                a, b = cut_x - 26, cut_x + 26
                polyline([(X0, yl), (a, yl), (cut_x, yl - 12), (b, yl), (X1 - 14, yl)], 'FUSE', 5)
                line(X1 - 14, yl, X1, yl, 'FUSE', 5, arrow=14)
        else:
            line(X0, yl, X1, yl, 'OURS', 5, arrow=14)
            if P['ours_mode'] == 'check':
                ell(cut_x, yl, 7, 'NOTE_GREEN', 3)
                text(cut_x + 15, yl - 19, 14, True, 'NOTE_GREEN', P['ours_text'])
            else:
                line(cut_x - 5.5, yl - 5.5, cut_x + 5.5, yl + 5.5, 'RED', 4)
                line(cut_x - 5.5, yl + 5.5, cut_x + 5.5, yl - 5.5, 'RED', 4)
                text(cut_x + 15, yl - 19, 14, True, 'OURS', P['ours_text'])

    if pi < len(PANELS) - 1:
        line(MX, y + PH - 3, X1, y + PH - 3, 'LGREY', 2)

cy = TOP + PH * 3 + PANEL_GAP * 2 + 8
for k, t in enumerate(CAPS):
    text(X0, cy + k * 18, 14, False, 'GREY', t)

print('elements:', len(E), ' frames:', len(_b64) if False else sum(1 for e in E if e['t'] == 'img'))

# ============================================================
# 渲染 SVG
# ============================================================
def render_svg():
    o = []
    o.append(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
             f'width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">')
    o.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')
    for e in E:
        if e['t'] == 'img':
            o.append(f'<image x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" '
                     f'xlink:href="data:image/jpeg;base64,{frame_b64(e["fn"])}" '
                     f'href="data:image/jpeg;base64,{frame_b64(e["fn"])}" preserveAspectRatio="none"/>')
        elif e['t'] == 'line':
            o.append(f'<line x1="{e["x0"]}" y1="{e["y0"]}" x2="{e["x1"]}" y2="{e["y1"]}" '
                     f'stroke="{e["c"]}" stroke-width="{e["w"]}"/>')
            if e['a']:
                hd = e['a']; x1_, y1_ = e['x1'], e['y1']
                o.append(f'<polygon points="{x1_},{y1_} {x1_-hd},{y1_-hd*0.60} {x1_-hd},{y1_+hd*0.60}" fill="{e["c"]}"/>')
        elif e['t'] == 'poly':
            pts = ' '.join(f'{p[0]},{p[1]}' for p in e['pts'])
            o.append(f'<polyline points="{pts}" fill="none" stroke="{e["c"]}" stroke-width="{e["w"]}" stroke-linejoin="round"/>')
        elif e['t'] == 'tri':
            pts = ' '.join(f'{p[0]},{p[1]}' for p in e['pts'])
            o.append(f'<polygon points="{pts}" fill="{e["c"]}"/>')
        elif e['t'] == 'rect':
            fill = e['f'] or 'none'
            o.append(f'<rect x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" fill="{fill}" '
                     + (f'stroke="{e["s"]}" stroke-width="{e["sw"]}"' if e['s'] else '') + '/>')
        elif e['t'] == 'ell':
            o.append(f'<circle cx="{e["cx"]}" cy="{e["cy"]}" r="{e["r"]}" fill="none" stroke="{e["s"]}" stroke-width="{e["sw"]}"/>')
        elif e['t'] == 'text':
            baseline = e['y'] + asc(e['size'], e['bold'])
            anc = 'end' if e['anc'] == 'r' else 'start'
            wgt = 'bold' if e['bold'] else 'normal'
            o.append(f'<text x="{e["x"]}" y="{baseline}" text-anchor="{anc}" font-size="{e["size"]}" '
                     f'font-weight="{wgt}" fill="{e["c"]}">{escape(e["txt"])}</text>')
    o.append('</svg>')
    return '\n'.join(o)

# ============================================================
# 渲染 draw.io (mxGraph XML)
# ============================================================
def render_drawio():
    cells = []
    nid = [0]
    def add(style, x, y, w_, h_, value='', vertex=True, edge_pts=None, src=None, dst=None):
        nid[0] += 1
        i = f'c{nid[0]}'
        if vertex:
            cells.append(f'<mxCell id="{i}" value="{esc_attr(value)}" style="{style}" vertex="1" parent="1">'
                         f'<mxGeometry x="{x}" y="{y}" width="{w_}" height="{h_}" as="geometry"/></mxCell>')
        else:
            pts = ''
            if edge_pts:
                pstr = ';'.join(f'{p[0]},{p[1]}' for p in edge_pts)
                pts = (f'<Array as="points">'
                       + ''.join(f'<mxPoint x="{p[0]}" y="{p[1]}"/>' for p in edge_pts)
                       + '</Array>')
            cells.append(f'<mxCell id="{i}" value="" style="{style}" edge="1" parent="1">'
                         f'<mxGeometry relative="1" as="geometry">{pts}'
                         f'<mxPoint x="{x}" y="{y}" as="sourcePoint"/>'
                         f'<mxPoint x="{w_}" y="{h_}" as="targetPoint"/></mxGeometry></mxCell>')

    # 白底
    add('rounded=0;fillColor=#FFFFFF;strokeColor=none;', 0, 0, W, H)
    for e in E:
        if e['t'] == 'img':
            add(f'shape=image;verticalAlign=top;imageAspect=0;aspect=fixed;'
                f'image=data:image/jpeg,{frame_b64(e["fn"])};', e['x'], e['y'], e['w'], e['h'])
        elif e['t'] == 'line':
            # 线本体不挂自动箭头：时间轴末端的 14px 短线若配 block 箭头会尺寸失控，
            # 改为与 SVG 完全一致的实心三角图元（朝右），几何坐标同源、缩放不错位。
            add(f'endArrow=none;html=1;strokeColor={e["c"]};strokeWidth={e["w"]};',
                e['x0'], e['y0'], e['x1'], e['y1'], vertex=False)
            if e['a']:
                hd = e['a']; ax, ay = e['x1'], e['y1']
                add(f'shape=triangle;direction=east;fillColor={e["c"]};strokeColor=none;',
                    ax - hd, ay - hd * 0.60, hd, hd * 1.20)
        elif e['t'] == 'poly':
            pts = e['pts']
            add(f'edgeStyle=none;rounded=0;html=1;endArrow=none;strokeColor={e["c"]};strokeWidth={e["w"]};',
                pts[0][0], pts[0][1], pts[-1][0], pts[-1][1], vertex=False, edge_pts=pts[1:-1])
        elif e['t'] == 'tri':
            p = e['pts']
            add(f'shape=triangle;direction=north;fillColor={e["c"]};strokeColor=none;',
                p[0][0], p[1][1], p[2][0] - p[0][0], p[0][1] - p[1][1])
        elif e['t'] == 'rect':
            st = 'rounded=0;html=1;'
            st += f'fillColor={e["f"]};' if e['f'] else 'fillColor=none;'
            st += f'strokeColor={e["s"]};strokeWidth={e["sw"]};' if e['s'] else 'strokeColor=none;'
            add(st, e['x'], e['y'], e['w'], e['h'])
        elif e['t'] == 'ell':
            add(f'ellipse;html=1;fillColor=none;strokeColor={e["s"]};strokeWidth={e["sw"]};',
                e['cx'] - e['r'], e['cy'] - e['r'], e['r'] * 2, e['r'] * 2)
        elif e['t'] == 'text':
            st = (f'text;html=1;strokeColor=none;fillColor=none;verticalAlign=top;'
                  f'fontSize={e["size"]};fontFamily=Helvetica;')
            if e['bold']:
                st += 'fontStyle=1;'
            st += f'fontColor={e["c"]};'
            if e['anc'] == 'r':
                st += 'align=right;'
                add(st, e['x'] - 620, e['y'] - 2, 620, e['size'] * 1.6, e['txt'])
            else:
                st += 'align=left;'
                add(st, e['x'], e['y'] - 2, tw(e['txt'], e['size'], e['bold']) + 30, e['size'] * 1.6, e['txt'])

    body = ('\n    '.join(cells))
    xml = (f'<mxfile host="app.diagrams.net" modified="2026-11-30T00:00:00.000Z" agent="figure3-export" version="24.0.0">\n'
           f'  <diagram id="figure3" name="Figure 3">\n'
           f'    <mxGraphModel dx="2360" dy="1404" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
           f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" math="0" shadow="0">\n'
           f'      <root>\n        <mxCell id="0"/>\n        <mxCell id="1" parent="0"/>\n'
           f'        {body}\n'
           f'      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n')
    return xml

svg = render_svg()
with open(os.path.join(HERE, 'Figure3_定性对比_时间轴.svg'), 'w', encoding='utf-8') as f:
    f.write(svg)

dx = render_drawio()
with open(os.path.join(HERE, 'Figure3_定性对比_时间轴.drawio'), 'w', encoding='utf-8') as f:
    f.write(dx)

import xml.etree.ElementTree as ET
ET.fromstring(svg); ET.fromstring(dx)
print('SVG OK  ', len(svg) // 1024, 'KB')
print('DRAWIO OK', len(dx) // 1024, 'KB')
print('SAVED: Figure3_定性对比_时间轴.svg / .drawio')
