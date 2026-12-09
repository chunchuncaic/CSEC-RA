# -*- coding: utf-8 -*-
"""局部密集抽帧联系表：针对每个案例的目标区段均匀抽 20 帧，用于精确挑帧。"""
from PIL import Image, ImageDraw
import glob, os

BASE = '/root/autodl-tmp/UNO_Improved/outputs_stage1/opt_v28_stage3_9/oed'
OUT = '/root/autodl-tmp/UNO_Improved'
# (vid, 起始帧号, 结束帧号) —— 每段均匀抽 20 张
SEGS = [
    ('S04E03-1', 0, 5600),       # 片头：全黑/字幕卡/过曝转场/暗场空镜
]
n = 20
tw, th = 320, 180
cols, rows = 5, 4
label = 22

for vid, lo, hi in SEGS:
    fs = sorted(glob.glob(f'{BASE}/{vid}/frames/*.jpg'))
    cand = [f for f in fs if lo <= int(os.path.basename(f).split('.')[0]) <= hi]
    if not cand:
        print('NO FRAMES', vid, lo, hi)
        continue
    idx = [int(round(i * (len(cand) - 1) / (n - 1))) for i in range(n)]
    sheet = Image.new('RGB', (cols * tw, rows * (th + label)), 'white')
    d = ImageDraw.Draw(sheet)
    for k, i in enumerate(idx):
        im = Image.open(cand[i]).convert('RGB').resize((tw, th))
        r, c = divmod(k, cols)
        x, y = c * tw, r * (th + label)
        sheet.paste(im, (x, y))
        d.text((x + 4, y + th + 3), f'{vid} {os.path.basename(cand[i])}', fill='black')
    tag = f'{vid}_{lo}_{hi}'.replace('/', '-')
    p = f'{OUT}/_local_{tag}.png'
    sheet.save(p)
    print('SAVED', p, 'cand=', len(cand))
