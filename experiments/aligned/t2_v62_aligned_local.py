#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 6.2: v6 主创新复验 —— 门控实体仲裁 (750 训练, val80 授权, test 封存).
基座: v6 fuse (pair 配对流 + ctx BiLSTM 上下文流 logit 融合, opt_v6_1 同结构).
关系证据已按定稿降级移出 (A4/a4r 均无净增益); 最终方法 = v6 + a3.
--mode:
  a2  置信度重校准: l_final = l_fused + g·MLP([pV, g]),   g=|pV-0.5|
  a3  a2 + 实体追踪证据 6 维 (4_cont_all/conf, best_cos, subj, R, 缺失指示)
证据来源: opt_v28_stage3_25/track_evidence_reid_v2.npz, 按 (vid,cand) 对齐,
缺失候选补零+缺失指示 (缺失感知编码).
用法: python opt_v6_2_arbit.py --mode a3 --seed 0
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import json, time, pickle, argparse, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score as _aps

U = '/Users/sunxinxin/WorkBuddy/小论文/local_run/mn_pack/'
S4 = Path(U + 'opt_v28_stage4')
S5 = Path(U + 'ckpt')
S25 = Path(U)
S18 = Path(U)
V6 = Path(U + 'mn_t2_shotfeat_v6')
S5.mkdir(parents=True, exist_ok=True)
W = 32
HALF_L, HALF_R = 15, 16
EPOCHS = 25
PATIENCE = 4
BATCH = 256
LR = 3e-4

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=('a2', 'a3'))
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--tag', type=str, default=None)
ap.add_argument('--ev', default='aligned', choices=('old','aligned'),
                help='old=旧口径证据(回放验证), aligned=新口径')
ARGS = ap.parse_args()
MODE, SEED = ARGS.mode, ARGS.seed
EVKIND = ARGS.ev
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
S5.mkdir(parents=True, exist_ok=True)


def log(m): print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


def video_ap(p, y):
    o = np.argsort(-p); y = y[o]
    npos = y.sum()
    if npos == 0: return None
    cum = np.cumsum(y); prec = cum / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / npos)


def ap_total(pv, lab):
    return float(_aps(np.concatenate(lab), np.concatenate(pv)))


# ---------- 证据表: 6 维实体追踪证据 ----------
EVNPZ = 'track_evidence_reid_v2.npz' if EVKIND == 'old' else 'track_evidence_reid_v2_aligned.npz'
R2 = np.load(S25 / EVNPZ, allow_pickle=True)
MT = 0.5
CT = '0.7'
COL = {c: np.asarray(R2[c], np.float64) for c in
       (f'4_cont_all_c{CT}_m{MT}', f'4_cont_conf_c{CT}_m{MT}', '4_best_cos',
        f'4_cont_subj_c{CT}', f'4_cont_R_c{CT}_m{MT}')}
VIDS = np.asarray([str(v) for v in R2['vid']])
CANDS = R2['cand'].astype(np.int64)


def ev_vector(i):
    c_all = COL[f'4_cont_all_c{CT}_m{MT}'][i]
    miss = 0.0 if np.isfinite(c_all) else 1.0
    return np.array([
        np.nan_to_num(COL[f'4_cont_all_c{CT}_m{MT}'][i]),
        np.nan_to_num(COL[f'4_cont_conf_c{CT}_m{MT}'][i]),
        np.nan_to_num(COL['4_best_cos'][i]),
        np.nan_to_num(COL[f'4_cont_subj_c{CT}'][i]),
        np.nan_to_num(COL[f'4_cont_R_c{CT}_m{MT}'][i]),
        miss,
    ], np.float32)


EVT = {}
for i in range(len(VIDS)):
    EVT[(VIDS[i], int(CANDS[i]))] = ev_vector(i)
log(f'证据行: {len(EVT)}  videos: {len(set(k[0] for k in EVT))}')
EV_A3 = 6
ZEV = np.zeros(EV_A3, np.float32)

# ---------- 数据 (与 v6_1 一致) ----------
sp = json.load(open(S18 / 'split_full_750_80_170.json'))
train_ids, val_ids = sp['train'], sp['val']
rng = random.Random(1000 + SEED)
tr_shuf = sorted(train_ids); rng.shuffle(tr_shuf)
inner_val_ids = set(tr_shuf[:75])
inner_tr_ids = tr_shuf[75:]

FEATS, LABS = {}, {}
for v in train_ids + val_ids:
    d0 = np.load(S4 / 'clip_feats' / f'{v}.npz')['feats'].astype(np.float32)
    FEATS[v] = d0 / (np.linalg.norm(d0, axis=1, keepdims=True) + 1e-8)
    pk = pickle.load(open(V6 / 'train' / f'{v}.pkl', 'rb'))
    L = np.asarray(pk['labels'], np.float32)[:-1].astype(np.float32)
    FEATS[v] = FEATS[v][:len(L) + 1].astype(np.float32)
    LABS[v] = L
D = FEATS[train_ids[0]].shape[1]
log(f'videos: inner_tr={len(inner_tr_ids)} inner_val={len(inner_val_ids)} val80={len(val_ids)} dim={D} mode={MODE}')

PAIRX, WINX, WINRP, WINMK, YALL, VGALL, EVALL = [], [], [], [], [], [], []
for v in inner_tr_ids + sorted(inner_val_ids) + val_ids:
    F = FEATS[v]; L = LABS[v]; n = len(L)
    is_train = v in inner_tr_ids
    for k in (range(1, n) if is_train else range(0, n)):
        a, b = F[k], F[k + 1]
        PAIRX.append(np.concatenate([a, b, np.abs(a - b), a * b]))
        lo, hi = k - HALF_L, k + HALF_R
        idx = np.clip(np.arange(lo, hi + 1), 0, n - 1)
        m = ((np.arange(lo, hi + 1) >= 0) & (np.arange(lo, hi + 1) <= n - 1)).astype(np.float32)
        WINX.append(idx); WINRP.append(k - lo); WINMK.append(m)
        YALL.append(L[k]); VGALL.append(v)
        EVALL.append(EVT.get((v, k), ZEV))
PAIRX = np.asarray(PAIRX, np.float32)
WINX = np.asarray(WINX, np.int64); WINRP = np.asarray(WINRP, np.int64)
WINMK = np.asarray(WINMK, np.float32)
YALL = np.asarray(YALL, np.float32); VGALL = np.asarray(VGALL)
EVALL = np.asarray(EVALL, np.float32)
n_tr = sum(len(LABS[v]) - 1 for v in inner_tr_ids)
n_iv = sum(len(LABS[v]) for v in sorted(inner_val_ids))
SL_TR = slice(0, n_tr); SL_IV = slice(n_tr, n_tr + n_iv); SL_VA = slice(n_tr + n_iv, len(YALL))
log(f'windows train={n_tr} inner_val={n_iv} val80={len(YALL) - n_tr - n_iv}')


def batch_feat(vid_idx, Xw, MK):
    B = len(vid_idx)
    out = np.zeros((B, W, D), np.float32)
    for i, v in enumerate(vid_idx):
        out[i] = FEATS[v][Xw[i]] * MK[i][:, None]
    return out


class PosEmb(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.emb = nn.Embedding(W, d)
        self.emb.weight.data.mul_(0.02)

    def forward(self, rp):
        return self.emb(rp)


class PairNet(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 512), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CtxNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.inp = nn.Linear(d, 512) if d != 512 else nn.Identity()
        self.pos = PosEmb(512)
        self.lstm = nn.LSTM(512, 256, num_layers=2, batch_first=True,
                            dropout=0.1, bidirectional=True)
        self.ln = nn.LayerNorm(512)
        self.head = nn.Linear(512, 1)

    def forward(self, x, rp):
        e = self.inp(x) + self.pos(rp)[:, None, :]
        h, _ = self.lstm(e)
        return self.head(self.ln(h[:, HALF_L])).squeeze(-1)


class V6ArbitNet(nn.Module):
    """v6 fuse 基座 + 置信度门控仲裁. 门控 g=|pV-0.5|."""

    def __init__(self, d, mode):
        super().__init__()
        self.pair = PairNet(4 * d)
        self.ctx = CtxNet(d)
        self.w = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.b0 = nn.Parameter(torch.zeros(1))
        ev_d = 0 if mode == 'a2' else EV_A3
        self.ev_d = ev_d
        self.arb = nn.Sequential(nn.Linear(2 + ev_d, 32), nn.ReLU(), nn.Linear(32, 1))
        if ev_d:
            nn.init.zeros_(self.arb[2].weight)   # 仲裁零初始化: 起点即 fuse, 保证不退化
            nn.init.zeros_(self.arb[2].bias)

    def forward(self, xp, xc, rp, ev):
        lp = self.pair(xp)
        lc = self.ctx(xc, rp)
        fused = lp * self.w[0] + lc * self.w[1] + self.b0
        pV = torch.sigmoid(fused)
        g = (pV - 0.5).abs()
        ev_in = ev[:, :self.ev_d] if self.ev_d else torch.zeros(len(pV), 0, device=pV.device)
        arb_in = torch.cat([pV.unsqueeze(1), g.unsqueeze(1), ev_in], dim=1)
        l_final = fused + g * self.arb(arb_in).squeeze(-1)
        return lp, lc, fused, l_final


TAG = ARGS.tag if ARGS.tag else f'mn_{MODE}_{EVKIND}_seed{SEED}'
OUTJ = S5 / f'{TAG}.json'
CKPT = S5 / f'{TAG}.ckpt'
if OUTJ.exists():
    log(f'{TAG} 已有结果, 跳过'); raise SystemExit

model = V6ArbitNet(D, MODE).cpu()
Ytr = YALL[SL_TR]
pw = float((1 - Ytr).sum() / max(Ytr.sum(), 1))
ev_hit = float(np.mean([1.0 if (str(v), int(k)) in EVT else 0.0
                        for v, k in zip(VGALL[SL_TR][:5000], WINX[SL_TR][:5000, HALF_L])]))
log(f'pos_rate={Ytr.mean():.4f} ev_hit≈{ev_hit:.3f}')
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
PWT = torch.tensor(pw, device='cpu')
start_ep, best_tot, best_state, bad = 0, -1.0, None, 0
if CKPT.exists():
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
    start_ep, best_tot, bad = ck['epoch'], ck['best'], ck['bad']
    log(f'续训: epoch={start_ep} best={best_tot:.4f}')


def predict(sl):
    model.eval()
    PS = {'p': [], 'c': [], 'f': [], 'fin': []}
    idx = np.arange(sl.start, sl.stop)
    with torch.no_grad():
        for s in range(0, len(idx), 1024):
            ss = idx[s:s + 1024]
            xpb = torch.from_numpy(PAIRX[ss]).cpu()
            xb = torch.from_numpy(batch_feat(VGALL[ss], WINX[ss], WINMK[ss])).cpu()
            rp = torch.from_numpy(WINRP[ss]).cpu()
            evb = torch.from_numpy(EVALL[ss]).cpu()
            lp, lc, lf, lfin = model(xpb, xb, rp, evb)
            PS['p'].append(torch.sigmoid(lp).cpu().numpy())
            PS['c'].append(torch.sigmoid(lc).cpu().numpy())
            PS['f'].append(torch.sigmoid(lf).cpu().numpy())
            PS['fin'].append(torch.sigmoid(lfin).cpu().numpy())
    return {k: np.concatenate(v) for k, v in PS.items() if v}


def eval_sl(sl):
    ps = predict(sl)
    Y = YALL[sl]; VG = VGALL[sl]
    per = {}
    for k in ps:
        per[k] = {}
        for v in set(VG.tolist()):
            m = VG == v
            if Y[m].sum() > 0: per[k][v] = (ps[k][m], Y[m])
    P = per['fin']
    macro = float(np.mean([video_ap(*P[v]) for v in P]))
    tot = ap_total([P[v][0] for v in P], [P[v][1] for v in P])
    PF = per['f']
    macro0 = float(np.mean([video_ap(*PF[v]) for v in PF]))
    return macro, tot, per, macro0


for ep in range(start_ep, EPOCHS):
    model.train()
    perm = np.random.permutation(n_tr)
    tot_loss = 0.0
    for s in range(0, len(perm), BATCH):
        sel = perm[s:s + BATCH]
        ss = SL_TR.start + sel
        yb = torch.from_numpy(YALL[ss]).cpu()
        xpb = torch.from_numpy(PAIRX[ss]).cpu()
        xb = torch.from_numpy(batch_feat(VGALL[ss], WINX[ss], WINMK[ss])).cpu()
        rp = torch.from_numpy(WINRP[ss]).cpu()
        evb = torch.from_numpy(EVALL[ss]).cpu()
        lp, lc, fused, lfin = model(xpb, xb, rp, evb)
        loss = nn.functional.binary_cross_entropy_with_logits(lfin, yb, pos_weight=PWT) \
             + nn.functional.binary_cross_entropy_with_logits(fused, yb, pos_weight=PWT) \
             + nn.functional.binary_cross_entropy_with_logits(lp, yb, pos_weight=PWT) \
             + nn.functional.binary_cross_entropy_with_logits(lc, yb, pos_weight=PWT)
        opt.zero_grad(); loss.backward(); opt.step()
        tot_loss += float(loss) * len(sel)
    macro, tot, _, macro0 = eval_sl(SL_IV)
    log(f'ep{ep}: loss={tot_loss / n_tr:.4f} inner_val final={macro:.4f} (fused={macro0:.4f}) APt={tot:.4f}')
    if tot > best_tot:
        best_tot, best_state, bad = tot, {k: v.clone() for k, v in model.state_dict().items()}, 0
    else:
        bad += 1
    torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                'epoch': ep + 1, 'best': best_tot, 'bad': bad}, CKPT)
    if bad >= PATIENCE:
        log(f'early stop @ep{ep}'); break

if best_state is not None:
    model.load_state_dict(best_state)
macro, tot, per, macro0 = eval_sl(SL_VA)
res = {'mode': MODE, 'seed': SEED, 'val_macro_ap': round(macro, 5),
       'val_ap_total': round(tot, 5), 'val_macro_fused_only': round(macro0, 5),
       'inner_val_best_ap_total': round(best_tot, 5), 'epochs_trained': ep + 1}
if MODE == 'a3':
    res['w_pair'], res['w_ctx'] = [round(float(x), 4) for x in model.w.detach().cpu().numpy()]
json.dump(res, open(OUTJ, 'w'), indent=1)
np.savez(S5 / f'{TAG}_valpV.npz',
         **{f'{v}__pV': per['fin'][v][0] for v in per['fin']},
         **{f'{v}__pF': per['f'][v][0] for v in per['f']},
         **{f'{v}__L': per['fin'][v][1] for v in per['fin']})
log(f'DONE {TAG}: val final macro={macro:.4f} APt={tot:.4f} (fused {macro0:.4f})')
