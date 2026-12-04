#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 E_qualitative.py 产出的真实定性图拼成论文 Figure 3（不重画、不改数据）。

输入（11-24 已产出、真实数据，本脚本只做版面拼接）：
  01_边界对比图/QWF-14_boundary.png      （正面案例，ΔAP +12.0）
  02_证据时间轴/QWF-14_evidence.png
  01_边界对比图/S04E03-1_boundary.png    （失败案例，ΔAP -0.15）
  02_证据时间轴/S04E03-1_evidence.png
输出：
  Figure3_定性分析.png  （2 视频 × 2 面板，含中文标题 / (a)-(d) 标签 / 图注）
"""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

BASE = Path(__file__).resolve().parent
FONTS = [
    '/System/Library/Fonts/Hiragino Sans GB.ttc',
    '/Library/Fonts/Arial Unicode.ttf',
]
def F(sz):
    for p in FONTS:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

# ---- 版面参数 ----
W = 2000                 # 画布宽
PAD = 40                 # 左右边距
GAP = 14                 # 面板间竖向间距
COL_GAP = 18             # 两视频列间距（本版为上下堆叠，保留常量备将来横排）
BG = '#ffffff'
FG = '#1a1a1a'
SUB = '#555555'
LINE = '#d0d0d0'
HL = '#c0392b'           # 正面案例主色
HL2 = '#7f8c8d'          # 失败案例主色

src = [
    ('QWF-14', '正面案例 · ΔAP +12.0', HL, [
        ('a', BASE/'01_边界对比图'/'QWF-14_boundary.png', '边界对比'),
        ('b', BASE/'02_证据时间轴'/'QWF-14_evidence.png', '证据时间轴'),
    ]),
    ('S04E03-1', '失败/边界条件案例 · ΔAP -0.15', HL2, [
        ('c', BASE/'01_边界对比图'/'S04E03-1_boundary.png', '边界对比'),
        ('d', BASE/'02_证据时间轴'/'S04E03-1_evidence.png', '证据时间轴'),
    ]),
]

# 载入并缩放到统一内容宽（保持各自原始宽高比，不裁切、不拉伸）
IW = W - 2*PAD
panels = []
for name, role, color, items in src:
    row = {'name': name, 'role': role, 'color': color, 'imgs': []}
    for tag, path, kind in items:
        im = Image.open(path).convert('RGB')
        h = round(im.height * IW / im.width)
        im = im.resize((IW, h), Image.LANCZOS)
        row['imgs'].append((tag, kind, im))
    panels.append(row)

font_title = F(46); font_role = F(30); font_tag = F(26)
font_tag2 = F(22); font_cap = F(25); font_capb = F(25)

# 图注（按真图内容如实描述，不写图中不存在的元素）
CAPTION = [
    ('b', '图 3  证据仲裁的定性可视化（val80，3 seed 平均）。'),
    ('',  '每部视频两行：上为边界对比——横轴为镜头对索引 k，红=a3f、蓝=fuse（无证据骨干）、灰虚线=BaSSL；'),
    ('',  '黑色竖线与▼为 GT 边界，橙色虚线为 τ=0.5 判决线，图例内为逐视频 AP。下为证据时间轴——6 维证据热图'),
    ('',  '（cont_all / cont_conf / best_cos / cont_subj / cont_R / miss，RdBu_r，NaN→0；标题标注证据覆盖候选数）'),
    ('',  '与置信度门控 g=|pV(fuse)-0.5| 曲线。'),
    ('',  'QWF-14：增益最大片，证据覆盖 64/65，fuse 0.3524 → a3f 0.4722；S04E03-1：如实展示的轻微受损片，覆盖 180/181，'),
    ('',  '0.2368 → 0.2353。选片按 ΔAP=AP(a3f)-AP(fuse) 自动取 gain_top1 与 loss_top1（固定规则可复现）。'),
]

# ---- 计算总高 ----
def text_h(draw, txt, font):
    bb = draw.textbbox((0, 0), txt, font=font)
    return bb[3] - bb[1]

probe = ImageDraw.Draw(Image.new('RGB', (10, 10)))
H = PAD
H += text_h(probe, '图', font_title) + 26          # 主标题
for row in panels:
    H += text_h(probe, '图', font_role) + 22        # 视频角色行
    for tag, kind, im in row['imgs']:
        H += 34 + im.height + GAP                   # (a) 边界对比 标签 + 图
    H += 26                                         # 视频间留白
H += 20
for _, t in CAPTION:
    H += text_h(probe, t or '图', font_cap) + 8
H += PAD
H = int(H)

canvas = Image.new('RGB', (W, H), BG)
d = ImageDraw.Draw(canvas)
y = PAD

# 主标题
title = 'Figure 3   定性分析：边界对比与证据时间轴'
d.text((PAD, y), title, font=font_title, fill=FG); y += text_h(d, title, font_title) + 26
d.line([(PAD, y-8), (W-PAD, y-8)], fill=LINE, width=2)

for row in panels:
    # 视频角色标题行
    d.rectangle([PAD, y+4, PAD+8, y+text_h(d,'图',font_role)+2], fill=row['color'])
    rtxt = f"{row['name']}   {row['role']}"
    d.text((PAD+22, y), rtxt, font=font_role, fill=FG); y += text_h(d, rtxt, font_role) + 22
    for tag, kind, im in row['imgs']:
        lab = f'({tag}) {kind}'
        d.text((PAD, y), lab, font=font_tag, fill=row['color']); y += 34
        canvas.paste(im, (PAD, y)); y += im.height + GAP
    y += 26

# 底部图注
y += 12
for bold, t in CAPTION:
    d.text((PAD, y), t, font=(font_capb if bold else font_cap), fill=(FG if bold else SUB))
    y += text_h(d, t or '图', font_cap) + 8

out = BASE/'Figure3_定性分析.png'
canvas.save(out, 'PNG')
print(f'saved {out}  size={canvas.size}')
