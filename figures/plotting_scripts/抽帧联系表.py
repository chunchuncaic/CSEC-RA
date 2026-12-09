# -*- coding: utf-8 -*-
"""在服务器上把三个案例视频的真实帧均匀抽样拼成联系表，供人工挑帧。
只读真实帧，不生成/修改任何画面。输出 /root/autodl-tmp/UNO_Improved/_cs_*.png
"""
from PIL import Image, ImageDraw
import glob, os

BASE = '/root/autodl-tmp/UNO_Improved/outputs_stage1/opt_v28_stage3_9/oed'
OUT = '/root/autodl-tmp/UNO_Improved'
VIDS = ['QWF-14', '40', 'S04E03-1']

for vid in VIDS:
    fs = sorted(glob.glob(f'{BASE}/{vid}/frames/*.jpg'))
    if not fs:
        print('NO FRAMES', vid)
        continue
    n = 15
    idx = [int(round(i * (len(fs) - 1) / (n - 1))) for i in range(n)]
    tw, th = 320, 180
    cols, rows = 5, 3
    label = 22
    sheet = Image.new('RGB', (cols * tw, rows * (th + label)), 'white')
    d = ImageDraw.Draw(sheet)
    for k, i in enumerate(idx):
        im = Image.open(fs[i]).convert('RGB').resize((tw, th))
        r, c = divmod(k, cols)
        x, y = c * tw, r * (th + label)
        sheet.paste(im, (x, y))
        d.text((x + 4, y + th + 3), f'{vid}  {os.path.basename(fs[i])}', fill='black')
    p = f'{OUT}/_cs_{vid}.png'
    sheet.save(p)
    print('SAVED', p, 'frames=', len(fs))
