#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Table1 四项指标, 严格复刻定稿口径: 逐 seed 计算后对 seed 取均值.
  macro-AP: 仅含有正例的视频, 逐视频 AP 的均值
  AUC-ROC : 该 seed 合并候选后 pooled
  F1      : 该 seed 合并候选, 阈值 0.5
  mIoU    : shot 单位, 每 GT 段取最佳重叠; 无预测切点的视频记 0
校验: 旧版 a3f 三 seed -> 45.44 / 85.34 / 36.14 / 59.66 (与论文一致)
"""
import sys, glob
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

THR = 0.5


def segs(cuts, n):
    b = [0] + [c + 1 for c in sorted(cuts)] + [n + 1]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1)]


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    u = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / u if u > 0 else 0.0


def one_seed(f):
    d = np.load(f)
    vids = sorted({k.rsplit('__', 1)[0] for k in d.keys()})
    P, Y, aps, mious = [], [], [], []
    for v in vids:
        p = d[f'{v}__pV']; y = d[f'{v}__L']
        P.append(p); Y.append(y)
        if y.sum() > 0:
            aps.append(average_precision_score(y, p))
        n = len(y); g = segs(np.where(y >= .5)[0], n)
        pc = list(np.where(p >= THR)[0])
        if not pc:
            mious.append(0.0)
        else:
            ps = segs(pc, n)
            mious.append(float(np.mean([max(iou(gs, x) for x in ps) for gs in g])))
    P = np.concatenate(P); Y = np.concatenate(Y)
    pr = P >= THR
    tp = int((pr & (Y > .5)).sum()); fp = int((pr & (Y <= .5)).sum()); fn = int(((~pr) & (Y > .5)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return np.mean(aps) * 100, roc_auc_score(Y, P) * 100, f1 * 100, np.mean(mious) * 100


def main(pattern):
    rows = [one_seed(f) for f in sorted(glob.glob(pattern))]
    A = np.array(rows)
    for i, r in enumerate(rows):
        print(f'  seed{i}: macroAP={r[0]:.2f} AUC={r[1]:.2f} F1={r[2]:.2f} mIoU={r[3]:.2f}')
    m = A.mean(0); s = A.std(0, ddof=1)
    print(f'MEAN macroAP={m[0]:.2f}±{s[0]:.2f}  AUC={m[1]:.2f}±{s[1]:.2f}  '
          f'F1={m[2]:.2f}±{s[2]:.2f}  mIoU={m[3]:.2f}±{s[3]:.2f}')


if __name__ == '__main__':
    main(sys.argv[1])
