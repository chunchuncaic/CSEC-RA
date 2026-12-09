#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""表 7（FP/TP 分箱的分数降幅 gap）：对齐口径重算。

口径与 补充实验_20261128_a2f_fair/分桶统计_置信度调制.py 完全一致：
  pF = sigmoid(l_fuse)  冻结骨干置信度（正文 p_V）
  pV = sigmoid(l_final) 仲裁后最终分数
  d  = pF - pV          降分，正 = 被压低
  bin 按 pF 分箱，FP = (y=0)，TP = (y=1)，阈值 0.5 只用于 FP/TP 定义
  gap = mean_seed( mean(d | FP, bin) - mean(d | TP, bin) )
  FP/TP count = 3 个 seed 汇总的候选数

用法:
  python t7_bins_aligned.py --dir .        --prefix v6_{mode}_aligned_seed{s}_valpV.npz
  python t7_bins_aligned.py --dir ../outputs/stage6 --prefix v6_{mode}_seed{s}_valpV.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

BINS = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
LAB = ['[0.5, 0.6)', '[0.6, 0.7)', '[0.7, 0.8)', '[0.8, 0.9)', '[0.9, 1.0]']
SEEDS = [0, 1, 2]


def load(path):
    z = np.load(path, allow_pickle=True)
    vids = sorted({k.rsplit('__', 1)[0] for k in z.files})
    F = np.concatenate([z[f'{v}__pF'].astype(np.float64) for v in vids])
    P = np.concatenate([z[f'{v}__pV'].astype(np.float64) for v in vids])
    Y = np.concatenate([z[f'{v}__L'].astype(np.float64) for v in vids])
    return F, P, Y


def bin_table(mode, d, prefix):
    per_seed = []   # [(fp_cnt, tp_cnt, gaps per bin)]
    for s in SEEDS:
        f = Path(d) / prefix.format(mode=mode, s=s)
        F, P, Y = load(f)
        D = F - P
        gaps = []
        for lo, hi in BINS:
            m = (F >= lo) & (F < hi)
            mfp = m & (Y < 0.5)
            mtp = m & (Y >= 0.5)
            gaps.append(float(D[mfp].mean() - D[mtp].mean()))
        per_seed.append((int(((F >= 0.5) & (Y < 0.5)).sum()),
                         int(((F >= 0.5) & (Y >= 0.5)).sum()),
                         [int(((F >= lo) & (F < hi) & (Y < 0.5)).sum()) for lo, hi in BINS],
                         [int(((F >= lo) & (F < hi) & (Y >= 0.5)).sum()) for lo, hi in BINS],
                         gaps))
        print(f'  {mode} seed{s}: 候选{len(F)} 池内FP={per_seed[-1][0]} TP={per_seed[-1][1]}')
    fp_cnt = [sum(p[2][i] for p in per_seed) for i in range(len(BINS))]
    tp_cnt = [sum(p[3][i] for p in per_seed) for i in range(len(BINS))]
    gap = [float(np.mean([p[4][i] for p in per_seed])) for i in range(len(BINS))]
    gap_sd = [float(np.std([p[4][i] for p in per_seed], ddof=1)) for i in range(len(BINS))]
    return fp_cnt, tp_cnt, gap, gap_sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='.')
    ap.add_argument('--prefix', default='v6_{mode}_aligned_seed{s}_valpV.npz')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    out = {}
    for mode in ('a2f', 'a3f'):
        print(f'== {mode} ==')
        fp, tp, gap, sd = bin_table(mode, a.dir, a.prefix)
        out[mode] = dict(fp=fp, tp=tp, gap=gap, gap_sd=sd)

    print('\n| Visual score | FP count | TP count | a2f gap | a3f gap |')
    print('|---|---:|---:|---:|---:|')
    for i, lab in enumerate(LAB):
        print('| %s | %d | %d | %+.3f | %+.3f |' % (
            lab, out['a2f']['fp'][i], out['a2f']['tp'][i],
            out['a2f']['gap'][i], out['a3f']['gap'][i]))

    print('\na2f gap±sd:', ['%+.3f±%.3f' % (g, s) for g, s in zip(out['a2f']['gap'], out['a2f']['gap_sd'])])
    print('a3f gap±sd:', ['%+.3f±%.3f' % (g, s) for g, s in zip(out['a3f']['gap'], out['a3f']['gap_sd'])])
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
        print('saved', a.out)


if __name__ == '__main__':
    main()
