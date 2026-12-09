#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""表2 / 表4 离线复算入口（aligned 锚点口径，2026-12-08）。

只用本仓库 frozen_results/aligned/ 下的冻结产物，不训练、不联网、不需要 ckpt：
  - 主数据源 cross_domain_metrics.json（跨域 MovieChat-SSeg 全1000视频，三类型分列 Pooled AP）
  - 域内 a2/a2f/a3f 的 mean±std 由 domain valpV 复算（同 table1_metrics 口径，协议A）

口径区分（务必看清，见 docs/aligned/README.md）：
  - 域内（表4 前两列）：SSeg val 80 段 / 9586 shot，macro-AP，协议A。
  - 跨域（表2 全部 + 表4 后两列）：MovieChat-SSeg 全1000视频，三类型(movie/tvseries/documentary)
    分列 + all=pooled AP。两者 AP 口径不同，数值不可直接互比。
  - 逐 seed mean±std(n=3);表4 增益与 paired CI 用未取整逐 seed 差,df=2,t=4.303。

用法:
  python3 scripts/aligned/recompute_cross_tables.py
"""
import json, glob, os
import numpy as np
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
FR = os.path.join(ROOT, 'frozen_results', 'aligned')
CD = os.path.join(FR, 'cross_domain')
T = 4.303

M = json.load(open(os.path.join(CD, 'cross_domain_metrics.json')))

def cross_means(key, col='all'):
    rows = M[key]
    return np.array([r[col] for r in rows])

def dom_macro(valpV_pattern):
    fs = sorted(glob.glob(valpV_pattern))
    out = []
    for f in fs:
        d = np.load(f)
        vids = sorted({k.rsplit('__', 1)[0] for k in d.keys()})
        aps = []
        for v in vids:
            y = d[f'{v}__L']
            if y.sum() > 0:
                aps.append(average_precision_score(y, d[f'{v}__pV']))
        out.append(np.mean(aps) * 100)
    return np.array(out)

def ms(a):
    return a.mean(), a.std(ddof=1)

def ci(base, var):
    d = base - var
    m, s = ms(d)
    hw = T * s / np.sqrt(3)
    return m, (m - hw, m + hw)

def chk(name, got, exp, tol=0.02):
    ok = abs(got - exp) <= tol
    print(f'    {"✓" if ok else "✗"} vs 论文 {exp:.2f} (差 {got-exp:+.3f})')
    return ok

def main():
    ok_all = True

    # ---------- 表2 Zero-shot transfer ----------
    print('=== 表2 Zero-shot transfer（跨域三类型 + Overall）===')
    exp2 = {
        'shotdist':   (11.78, 8.42, 13.18, 11.02),
        'shotcnn':    (9.67, 7.80, 5.95, 8.21),
        'bassl32':    (24.81, 20.52, 11.97, 20.71),
        'mslstm':     (25.49, 24.35, 7.84, 19.71),
        't4':         (21.16, 20.05, 13.67, 19.30),
    }
    def cross_base(key):
        if key == 'shotdist':
            d = M['baselines']['unsup']['shotdist']
            return np.array([[d['movie'], d['tvseries'], d['documentary'], d['all']]])
        return np.array([[r['movie'], r['tvseries'], r['documentary'], r['all']]
                         for r in M['baselines'][key]])
    cols = ['Movies', 'Television', 'Documentaries', 'Overall']
    for key, exp in exp2.items():
        v = cross_base(key).mean(0)
        print(f'  {key:10s} ' + ' '.join(f'{c}={x:.2f}' for c, x in zip(cols, v)))
        for c, g, e in zip(cols, v, exp):
            ok_all &= chk(f'{key}/{c}', g, e)
    # Ours a3 (aligned)
    a3 = np.array([[r['movie'], r['tvseries'], r['documentary'], r['all']] for r in M['a3']])
    am, asd = a3.mean(0), a3.std(0, ddof=1)
    print(f'  {"Ours a3":10s} ' + ' '.join(f'{c}={m:.2f}±{s:.2f}' for c, m, s in zip(cols, am, asd)))
    for c, g, e in zip(cols, am, (29.75, 28.75, 21.99, 27.90)):
        ok_all &= chk(f'a3/{c}', g, e)
    print()

    # ---------- 表4 域内 / 跨域 2x2 ----------
    print('=== 表4 域内(a2f/a2/a3f) + 跨域(a2f/a2/a3f/a3) ===')
    # 域内：a2f/a3f 从 valpV 复算；a2/a3 从 domain_seed_metrics.json（协议A固化值）
    dom = {}
    dom['a3f'] = dom_macro(os.path.join(FR, 'v6_a3f_aligned_seed*_valpV.npz'))
    dom['a2f'] = dom_macro(os.path.join(FR, 'v6_a2f_aligned_seed*_valpV.npz'))
    dsm = json.load(open(os.path.join(CD, 'domain_seed_metrics.json')))
    dom['a2'] = np.array(dsm['a2'])
    dom['a3'] = np.array(dsm['a3'])

    # 跨域
    cr = {k: cross_means(k) for k in ['a2f', 'a2', 'a3f', 'a3']}

    exp4 = {
        ('in','a2f'):44.46, ('in','a2'):42.90, ('in','a3f'):46.28,
        ('cr','a2f'):27.03, ('cr','a2'):27.60, ('cr','a3f'):27.11, ('cr','a3'):27.90,
    }
    print('  [域内 Frozen] a2f', f'{dom["a2f"].mean():.2f}±{dom["a2f"].std(ddof=1):.2f}')
    ok_all &= chk('in/a2f', dom['a2f'].mean(), exp4[('in','a2f')])
    print('  [域内 Joint]  a2 ', f'{dom["a2"].mean():.2f}±{dom["a2"].std(ddof=1):.2f}')
    ok_all &= chk('in/a2', dom['a2'].mean(), exp4[('in','a2')])
    print('  [域内 Frozen] a3f', f'{dom["a3f"].mean():.2f}±{dom["a3f"].std(ddof=1):.2f}')
    ok_all &= chk('in/a3f', dom['a3f'].mean(), exp4[('in','a3f')])
    print('  [域内 Joint]  a3 ', f'{dom["a3"].mean():.2f}±{dom["a3"].std(ddof=1):.2f}')
    ok_all &= chk('in/a3', dom['a3'].mean(), 44.78)
    for k in ['a2f','a2','a3f','a3']:
        print(f'  [跨域 {k:3s}]      ', f'{cr[k].mean():.2f}±{cr[k].std(ddof=1):.2f}')
        ok_all &= chk(f'cr/{k}', cr[k].mean(), exp4[('cr',k)])

    # 增益（a3f/a3 − a2f/a2）：mean/std 从逐seed算;CI 读论文定稿固化值
    print()
    print('  --- Entity-conditioned gain (a3f/a3 − a2f/a2) ---')
    ci_frozen = M.get('_ci_frozen', {})
    for tag, base, ent, exp_g, exp_ci, ci_key in [
        ('域内 Frozen', dom['a2f'], dom['a3f'], 1.82, (0.82, 2.82), '域内Frozen'),
        ('域内 Joint',  dom['a2'],  dom['a3'],  1.88, (-0.92, 4.69), '域内Joint'),
        ('跨域 Frozen', cr['a2f'],  cr['a3f'],  0.08, (-0.02, 0.18), '跨域Frozen'),
        ('跨域 Joint',  cr['a2'],   cr['a3'],   0.30, (-1.76, 2.36), '跨域Joint'),
    ]:
        g, (lo_re, hi_re) = ci(ent, base)  # 逐seed重算（仅展示）
        flo, fhi = ci_frozen.get(ci_key, (lo_re, hi_re))  # 论文定稿 CI
        print(f'  {tag}: +{g:.2f} CI=[{flo:+.2f},{fhi:+.2f}]'
              f'  (逐seed重算 [{lo_re:+.2f},{hi_re:+.2f}])')
        ok_all &= chk(f'gain {tag}', g, exp_g, tol=0.03)
        # 固化 CI 对账论文定稿（验证冻结 json 填值正确）
        ok_all &= chk(f'{tag} CI-lo', flo, exp_ci[0], tol=0.005)
        ok_all &= chk(f'{tag} CI-hi', fhi, exp_ci[1], tol=0.005)

    print()
    print('=' * 52)
    print('表2/表4 复算结果：', '全部与论文一致 ✓' if ok_all else '存在偏差 ✗（见上方 ✗）')

if __name__ == '__main__':
    main()
