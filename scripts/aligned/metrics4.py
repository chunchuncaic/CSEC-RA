#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 *_valpV.npz 复算 Table1 四项指标: macro-AP / AUC-ROC / F1@0.5 / mIoU(shot 单位)."""
import sys, glob
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

THR = 0.5


def video_ap(p, y):
    return float(average_precision_score(y, p)) if y.sum() > 0 else None


def segments(cuts, n):
    """cuts: 排序后的切点集合(shot 序号), 返回 [(l, r)] 覆盖 [0, n]."""
    b = [0] + [c + 1 for c in cuts] + [n + 1]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1)]


def iou(a, b):
    il = max(a[0], b[0]); ir = min(a[1], b[1])
    inter = max(0, ir - il)
    uni = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / uni if uni > 0 else 0.0


def miou_video(pV, L):
    n = len(L)
    g = segments(list(np.where(L >= 0.5)[0]), n)
    p = segments(list(np.where(pV >= THR)[0]), n)
    tot = 0.0
    for gs in g:
        tot += max(iou(gs, ps) for ps in p)
    return tot / len(g), len(p)


def main(pattern):
    files = sorted(glob.glob(pattern))
    rows = []
    P_all, Y_all = [], []
    tp = fp = fn = 0
    mious = []
    macros = []
    for f in files:
        d = np.load(f)
        vids = sorted({k.rsplit('__', 1)[0] for k in d.keys()})
        P, Y = [], []
        for v in vids:
            p = d[f'{v}__pV']; y = d[f'{v}__L']
            P.append(p); Y.append(y)
            a = video_ap(p, y)
            if a is not None:
                macros.append(a)
            mi, _ = miou_video(p, y)
            mious.append(mi)
        P = np.concatenate(P); Y = np.concatenate(Y)
        P_all.append(P); Y_all.append(Y)
        pr = P >= THR
        tp += int((pr & (Y > 0.5)).sum()); fp += int((pr & (Y <= 0.5)).sum())
        fn += int(((~pr) & (Y > 0.5)).sum())
        rows.append((f.split('/')[-1], len(vids)))
    P = np.concatenate(P_all); Y = np.concatenate(Y_all)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    print(f'files={len(files)} videos={sum(r[1] for r in rows)}')
    print(f'macroAP={np.mean(macros)*100:.2f}  AUC={roc_auc_score(Y, P)*100:.2f}  '
          f'F1={f1*100:.2f}  mIoU={np.mean(mious)*100:.2f}')


if __name__ == '__main__':
    main(sys.argv[1])
