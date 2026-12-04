#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E 定性可视化 —— 针对 val80 代表性视频: (a)边界对比图 (b)证据时间轴.
数据源 (全部已落盘, 无需重新推理):
  预测: opt_v28_stage5/v6_{a3f,fuse,bassl}_seed{0,1,2}_valpV.npz (3 seed 平均)
  证据: opt_v28_stage3_25/track_evidence_reid_v2.npz (c0.7/m0.5, 6维)
  标签: moviechat_shotfeat_v6/train/{vid}.pkl -> labels[:-1]
选片规则 (自动, 固定种子可复现):
  gain_top1/2:  AP(a3f)-AP(fuse) 最大前2部 (证据帮助成功)
  loss_top1:    差值最小 1 部 (证据无效案例, 如实展示)
  median1:      差值中位 1 部 (典型行为)
输出: /root/t2/ablation/qualitative/
  selection_summary.json / selection_summary.md
  {vid}_boundary.pdf  三方法 pV 曲线 + GT 边界 + 0.5 判决
  {vid}_evidence.pdf  6 维证据热图 + 门控 |pV-0.5| + 证据引起的 logit 改变量
"""
import json, pickle
import numpy as np
from pathlib import Path
from sklearn.metrics import average_precision_score as _aps

U = '/root/autodl-tmp/UNO_Improved/'
S5 = Path(U + 'outputs_stage1/opt_v28_stage5')
S25 = Path(U + 'outputs_stage1/opt_v28_stage3_25')
V6 = Path('/root/autodl-tmp/moviechat_shotfeat_v6')
OUT = Path('/root/t2/ablation/qualitative')
OUT.mkdir(parents=True, exist_ok=True)

EV_NAMES = ['cont_all (track cont.)', 'cont_conf (track conf.)', 'best_cos (ReID app.)',
            'cont_subj (subject cont.)', 'cont_R (reliability)', 'miss (missing)']


def log(m): print(m, flush=True)


def video_ap(p, y):
    o = np.argsort(-p); yy = y[o]
    npos = yy.sum()
    if npos == 0: return None
    cum = np.cumsum(yy); prec = cum / (np.arange(len(yy)) + 1)
    return float((prec * yy).sum() / npos)


# ---------- 1. 载入 3 seed 平均预测 ----------
def load_avg(tag, seed_key='__pV'):
    acc, L0 = None, None
    for s in (0, 1, 2):
        z = np.load(S5 / f'{tag}_seed{s}_valpV.npz')
        vids = sorted(set(k.split('__')[0] for k in z.files))
        cur = {v: z[f'{v}{seed_key}'] for v in vids}
        if acc is None:
            acc = {v: [cur[v]] for v in vids}
            L0 = {v: z[f'{v}__L'] for v in vids}
        else:
            for v in vids: acc[v].append(cur[v])
    return {v: np.mean(acc[v], 0) for v in acc}, L0


P3, L_a3f = load_avg('v6_a3f')
PF, _ = load_avg('v6_fuse')
PB, _ = load_avg('v6_bassl')
log(f'视频数: a3f={len(P3)} fuse={len(PF)} bassl={len(PB)}')

# ---------- 2. 逐视频 AP 与差值 ----------
rows = []
for v in P3:
    if v not in PF or v not in PB: continue
    L = L_a3f[v].astype(np.float32)
    if L.sum() == 0: continue
    ap3 = video_ap(P3[v], L); apf = video_ap(PF[v], L); apb = video_ap(PB[v], L)
    rows.append({'vid': v, 'n': int(len(L)), 'npos': int(L.sum()),
                 'ap_a3f': round(ap3, 4), 'ap_fuse': round(apf, 4), 'ap_bassl': round(apb, 4),
                 'delta_ef': round(ap3 - apf, 4), 'delta_fb': round(apf - apb, 4)})
rows.sort(key=lambda r: -r['delta_ef'])
log(f'评测视频: {len(rows)}')

# ---------- 3. 自动选片 ----------
deltas = [r['delta_ef'] for r in rows]
med = float(np.median(deltas))
pick, used = [], set()
def take(pred):
    for r in rows:
        if r['vid'] not in used and pred(r) and 40 <= r['n'] <= 220:
            used.add(r['vid']); return r
    return None
p1 = take(lambda r: True)                      # gain top1
p2 = take(lambda r: r['vid'] != p1['vid'])     # gain top2
p3_ = take(lambda r: r['delta_ef'] < 0)        # loss top1
p4 = take(lambda r: abs(r['delta_ef'] - med) < 0.02)  # median
sel = [x for x in (p1, p2, p3_, p4) if x]
for x in sel: x['role'] = ['gain_top1', 'gain_top2', 'loss_top1', 'median'][sel.index(x)]
log('选片: ' + ', '.join(f"{x['role']}={x['vid']}(d={x['delta_ef']:+.3f})" for x in sel))

# ---------- 4. 证据表索引 ----------
R2 = np.load(S25 / 'track_evidence_reid_v2.npz', allow_pickle=True)
CT, MT = '0.7', 0.5
COLS = [f'4_cont_all_c{CT}_m{MT}', f'4_cont_conf_c{CT}_m{MT}', '4_best_cos',
        f'4_cont_subj_c{CT}', f'4_cont_R_c{CT}_m{MT}']
EVID = {}
_vids = np.asarray([str(x) for x in R2['vid']]); _cands = R2['cand'].astype(np.int64)
for v in set(_vids.tolist()):
    m = _vids == v
    EVID[v] = (_cands[m], np.stack([
        np.nan_to_num(np.asarray(R2[c][m], np.float64)) for c in COLS
    ] + [1.0 - np.isfinite(np.asarray(R2[COLS[0]][m], np.float64)).astype(np.float64)], 1))
    # 最后一维 = miss 标志 (cont_all 非有限 => 缺失)

# ---------- 5. 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

summary = []
for r in sel:
    v = r['vid']; n = r['n']
    L = L_a3f[v].astype(np.float32)
    ks = np.arange(n)
    pk = pickle.load(open(V6 / 'train' / f'{v}.pkl', 'rb'))
    assert len(pk['labels']) - 1 == n, f'{v} 标签长度不符'

    # (a) 边界对比图
    fig, ax = plt.subplots(figsize=(min(16, n * 0.12 + 4), 4.2))
    ax.plot(ks, P3[v], lw=1.6, color='#c0392b', label=f"Ours (a3f)  AP={r['ap_a3f']:.3f}")
    ax.plot(ks, PF[v], lw=1.4, color='#2980b9', label=f"Backbone (fuse)  AP={r['ap_fuse']:.3f}")
    ax.plot(ks, PB[v], lw=1.4, color='#7f8c8d', ls='--', label=f"BaSSL baseline  AP={r['ap_bassl']:.3f}")
    gk = ks[L > 0.5]
    for k in gk:
        ax.axvline(k, color='black', lw=0.8, alpha=0.55)
    ax.scatter(gk, np.full(len(gk), 1.04), marker='v', s=28, color='black', label='GT boundary')
    ax.axhline(0.5, color='#f39c12', lw=0.9, ls=':')
    ax.set_ylim(-0.05, 1.12); ax.set_xlim(0, n - 1)
    ax.set_xlabel('Shot-pair index k (boundary between shot k and k+1)')
    ax.set_ylabel('P(scene boundary)')
    ax.set_title(f'[{r["role"]}] video {v}  (n={n} shots, {int(L.sum())} GT boundaries)')
    ax.legend(loc='upper right', fontsize=8, ncol=1)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / f'{v}_boundary.pdf'); fig.savefig(OUT / f'{v}_boundary.png', dpi=150)
    plt.close(fig)

    # (b) 证据时间轴 (该视频有证据表的候选)
    if v in EVID:
        ek, ev = EVID[v]
        m = ek < n
        ek, ev = ek[m], ev[m]
        gate = np.abs(PF[v] - 0.5)                      # 门控权重 (基座置信度)
        dlogit = np.nan * np.zeros(n)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(min(16, n * 0.12 + 4), 6.0), sharex=True,
                                     gridspec_kw={'height_ratios': [3, 1.4]})
        im = a1.imshow(ev.T, aspect='auto', interpolation='nearest', origin='lower',
                       extent=(-0.5, n - 0.5, -0.5, 5.5), cmap='RdBu_r', vmin=-1, vmax=1)
        a1.set_yticks(range(6)); a1.set_yticklabels(EV_NAMES, fontsize=8)
        a1.set_ylabel('Evidence dims')
        fig.colorbar(im, ax=a1, pad=0.01, label='value (nan->0)')
        a2.plot(ks, gate, lw=1.5, color='#2980b9', label='gate  |pV(fuse)-0.5|  (arbiter influence)')
        a2.set_xlabel('Shot-pair index k'); a2.set_ylabel('gate')
        a2.set_ylim(0, 0.6); a2.legend(fontsize=8, loc='upper right')
        a2.spines[['top', 'right']].set_visible(False)
        a1.set_title(f'[{r["role"]}] video {v}: 6-dim evidence availability vs gate weight '
                     f'(evidence covered {len(ek)}/{n} candidates)')
        fig.tight_layout()
        fig.savefig(OUT / f'{v}_evidence.pdf'); fig.savefig(OUT / f'{v}_evidence.png', dpi=150)
        plt.close(fig)
        r['ev_coverage'] = f'{len(ek)}/{n}'
    summary.append(r)

json.dump(summary, open(OUT / 'selection_summary.json', 'w'), indent=1, ensure_ascii=False)
with open(OUT / 'selection_summary.md', 'w') as f:
    f.write('# E 定性可视化选片汇总\n\n')
    f.write('| 角色 | 视频 | n | AP(a3f) | AP(fuse) | AP(BaSSL) | Δ(证据) | 证据覆盖 |\n')
    f.write('|---|---|---|---|---|---|---|---|\n')
    for r in summary:
        f.write(f"| {r['role']} | {r['vid']} | {r['n']} | {r['ap_a3f']} | {r['ap_fuse']} | "
                f"{r['ap_bassl']} | {r['delta_ef']:+.3f} | {r.get('ev_coverage','-')} |\n")
log('DONE: ' + str(OUT))
