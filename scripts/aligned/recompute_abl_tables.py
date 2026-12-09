#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""表5/6/8/9 离线复算入口（aligned 锚点口径，2026-12-08）。

只用本仓库 frozen_results/aligned/ 下的冻结产物，不训练、不联网：
  - 表5/6/8：abl_out/abl{A,B,C}_*_{seed}_valpV.npz  -> macro-AP mean±std + paired CI
  - 表9 a3f列：abl_out/ablW{16,24,48}_a3f_*_valpV.npz + 主表 v6_a3f_aligned_*_valpV.npz
  - 表9 fuse列：abl_out/fuse_baseline/*.json 的 val_macro_ap 字段

口径（与论文一致）：
  - 逐 seed 独立计算 macro-AP（仅含有正例视频，逐视频 AP 的均值），再对 3 seed 取 mean±std(ddof=1)
  - Δ = 基线(a3f) − 变体，正=变体更差；paired 95% CI 用未取整逐 seed 差，
    paired t(df=2)=4.303，CI = mean ± 4.303*std(ddof=1)/sqrt(3)

用法：
  python3 scripts/aligned/recompute_abl_tables.py
"""
import json, glob, os
import numpy as np
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))          # 仓库根 CSEC-RA/
FR = os.path.join(ROOT, 'frozen_results', 'aligned')
ABL = os.path.join(FR, 'abl_out')
FUSE = os.path.join(ABL, 'fuse_baseline')
T = 4.303  # paired t, df=2, 95%

EXPECT = {
    'A': {'ev_shuffle': 44.50, 'no_cont': 45.43, 'no_reid': 46.28, 'no_miss': 46.35},
    'B': {'nogate': 46.21, 'hardgate': 44.84, 'evonly': 46.22},
    'C': {'c0.5_m0.5': 46.70, 'c0.7_m0.3': 45.49, 'c0.7_m0.4': 45.94,
          'c0.7_m0.6': 46.44, 'c0.7_m0.7': 46.27, 'c0.7_m0.8': 46.03},
}

def macroap_from_valpV(p):
    d = np.load(p)
    vids = sorted({k.rsplit('__', 1)[0] for k in d.keys()})
    aps = []
    for v in vids:
        y = d[f'{v}__L']
        if y.sum() > 0:
            aps.append(average_precision_score(y, d[f'{v}__pV']))
    return float(np.mean(aps)) * 100

def seeds_macro(pattern):
    fs = sorted(glob.glob(pattern))
    if not fs:
        raise FileNotFoundError(f'无匹配产物: {pattern}')
    return np.array([macroap_from_valpV(f) for f in fs])

def ms(a):
    return a.mean(), a.std(ddof=1)

def paired(base, var):
    """Δ = base - var（正=变体更差）；paired 95% CI 同口径。"""
    d = base - var
    m, s = ms(d)
    hw = T * s / np.sqrt(3)
    return m, (m - hw, m + hw)

def check(name, got, exp, tol=0.02):
    ok = abs(got - exp) <= tol
    print(f'    {"✓" if ok else "✗"} vs 论文 {exp:.2f} (差 {got-exp:+.3f})')
    return ok

def main():
    all_ok = True
    a3f = seeds_macro(os.path.join(FR, 'v6_a3f_aligned_seed*_valpV.npz'))
    print(f'a3f 基线: {a3f.mean():.2f}±{a3f.std(ddof=1):.2f}\n')

    for grp, title in [('A', '表5 证据组件'), ('B', '表6 门控'), ('C', '表8 阈值')]:
        print(f'=== {title}（相对 a3f 的 paired CI）===')
        for name, exp in EXPECT[grp].items():
            v = seeds_macro(os.path.join(ABL, f'abl{grp}_{name}_seed*_valpV.npz'))
            m, s = ms(v)
            d, (lo, hi) = paired(a3f, v)
            print(f'  {name:12s} {m:.2f}±{s:.2f}  Δ={d:+.2f} CI=[{lo:+.2f},{hi:+.2f}]')
            all_ok &= check(name, m, exp)
        print()

    print('=== 表9 窗口敏感性（a3f 来自 valpV；fuse 来自 json）===')
    exp9 = {'W16': 0.4602 * 100, 'W24': 0.4666 * 100, 'W48': 0.4622 * 100}
    def fuse_macro(w):
        if w == 32:
            fs = sorted(glob.glob(os.path.join(FUSE, 'W32_v6_fuse_seed*.json')))
        else:
            fs = sorted(glob.glob(os.path.join(FUSE, f'ablW{w}_fuse_seed*.json')))
        return np.array([json.load(open(p))['val_macro_ap'] * 100 for p in fs])
    exp_gain = {32: 0.0197, 16: 0.0186, 24: 0.0332, 48: 0.0235}
    for w in [32, 16, 24, 48]:
        if w == 32:
            a = a3f
        else:
            a = seeds_macro(os.path.join(ABL, f'ablW{w}_a3f_seed*_valpV.npz'))
        f = fuse_macro(w)
        am, asd = ms(a); fm, fsd = ms(f)
        gain = am - fm
        print(f'  W{w:<2d} fuse {fm:.2f}±{fsd:.2f}  a3f {am:.2f}±{asd:.2f}  '
              f'gain +{gain/100:.4f}')
        ok = abs(gain/100 - exp_gain[w]) <= 0.0002
        print(f'    {"✓" if ok else "✗"} gain vs 论文 {exp_gain[w]:+.4f}')
        all_ok &= ok
    print()
    print('=' * 50)
    print('九表复算结果：', '全部与论文一致 ✓' if all_ok else '存在偏差 ✗（见上方 ✗ 标记）')

if __name__ == '__main__':
    main()
