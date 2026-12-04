#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""消融 D：上下文流窗口长度敏感性 —— 针对 ctx BiLSTM 的 W=32 镜头窗口 (K 敏感性).
两阶段:
  --mode fuse  重训 fuse 骨干 (pair+ctx+融合, 与 opt_v6_1_fuse.py 同结构同超参, 仅 W 不同)
  --mode a3f   在该 W 的 fuse ckpt 上冻结重训 a3f 仲裁头 (与 opt_v6_3_frozen.py 同构)
W 与半窗换算: HALF_L=(W-1)//2, HALF_R=W//2 (W=32 -> 15/16, 与主实验一致)
输出: outputs_stage1/ablation_v9_stage6/ablW{W}_{mode}_seed{S}.json
用法: python D_ablation_window.py --win 16 --mode fuse --seed 0
      python D_ablation_window.py --win 16 --mode a3f  --seed 0   (依赖同W fuse ckpt)
"""
import os, json, time, pickle, argparse, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score as _aps

U = '/root/autodl-tmp/UNO_Improved/'
S4 = Path(U + 'outputs_stage1/opt_v28_stage4')
S5 = Path(U + 'outputs_stage1/opt_v28_stage5')
S25 = Path(U + 'outputs_stage1/opt_v28_stage3_25')
S18 = Path(U + 'outputs_stage1/opt_v28_stage3_18b_full')
ABL = Path(U + 'outputs_stage1/ablation_v9_stage6')
V6 = Path('/root/autodl-tmp/moviechat_shotfeat_v6')
EPOCHS = 25
PATIENCE = 4
BATCH = 256

ap = argparse.ArgumentParser()
ap.add_argument('--win', type=int, required=True, choices=(16, 24, 48))
ap.add_argument('--mode', required=True, choices=('fuse', 'a3f'))
ap.add_argument('--seed', type=int, default=0)
ARGS = ap.parse_args()
W, MODE, SEED = ARGS.win, ARGS.mode, ARGS.seed
HALF_L, HALF_R = (W - 1) // 2, W // 2
LR = 3e-4
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
ABL.mkdir(parents=True, exist_ok=True)


def log(m): print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


def video_ap(p, y):
    o = np.argsort(-p); y = y[o]
    npos = y.sum()
    if npos == 0: return None
    cum = np.cumsum(y); prec = cum / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / npos)


def ap_total(pv, lab):
    return float(_aps(np.concatenate(lab), np.concatenate(pv)))


# ---------- 证据表 (仅 a3f 模式用, 与 opt_v6_3_frozen.py 同源: c0.7/m0.5) ----------
if MODE == 'a3f':
    R2 = np.load(S25 / 'track_evidence_reid_v2.npz', allow_pickle=True)
    MT, CT = 0.5, '0.7'
    COL = {c: np.asarray(R2[c], np.float64) for c in
           (f'4_cont_all_c{CT}_m{MT}', f'4_cont_conf_c{CT}_m{MT}', '4_best_cos',
            f'4_cont_subj_c{CT}', f'4_cont_R_c{CT}_m{MT}')}
    VIDS = np.asarray([str(v) for v in R2['vid']])
    CANDS = R2['cand'].astype(np.int64)
    EV_A3 = 6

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
    ZEV = np.zeros(EV_A3, np.float32)
    log(f'证据行: {len(EVT)}')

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
log(f'dim={D} W={W} HALF={HALF_L}/{HALF_R} mode={MODE} seed={SEED}')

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
        if MODE == 'a3f':
            EVALL.append(EVT.get((v, k), ZEV))
PAIRX = np.asarray(PAIRX, np.float32)
WINX = np.asarray(WINX, np.int64); WINRP = np.asarray(WINRP, np.int64)
WINMK = np.asarray(WINMK, np.float32)
YALL = np.asarray(YALL, np.float32); VGALL = np.asarray(VGALL)
if MODE == 'a3f':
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


class FuseNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.pair = PairNet(4 * d)
        self.ctx = CtxNet(d)
        self.w = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.b0 = nn.Parameter(torch.zeros(1))

    def forward(self, xp, xc, rp):
        lp = self.pair(xp)
        lc = self.ctx(xc, rp)
        return lp, lc, lp * self.w[0] + lc * self.w[1] + self.b0


class V6ArbitNet(nn.Module):
    def __init__(self, d, ev_d):
        super().__init__()
        self.pair = PairNet(4 * d)
        self.ctx = CtxNet(d)
        self.w = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.b0 = nn.Parameter(torch.zeros(1))
        self.ev_d = ev_d
        self.arb = nn.Sequential(nn.Linear(2 + ev_d, 32), nn.ReLU(), nn.Linear(32, 1))
        if ev_d:
            nn.init.zeros_(self.arb[2].weight)
            nn.init.zeros_(self.arb[2].bias)

    def load_fuse(self, ck):
        sd = ck['model']
        own = self.state_dict()
        for k in sd:
            if k in own:
                own[k] = sd[k]
        self.load_state_dict(own)
        log(f'载入 W={W} fuse ckpt (epoch={ck.get("epoch")})')

    def freeze_base(self):
        for p in self.pair.parameters():
            p.requires_grad_(False)
        for p in self.ctx.parameters():
            p.requires_grad_(False)
        self.w.requires_grad_(False)
        self.b0.requires_grad_(False)

    def forward(self, xp, xc, rp, ev):
        lp = self.pair(xp)
        lc = self.ctx(xc, rp)
        fused = lp * self.w[0] + lc * self.w[1] + self.b0
        pV = torch.sigmoid(fused)
        g = (pV - 0.5).abs()
        ev_in = ev[:, :self.ev_d]
        arb_in = torch.cat([pV.unsqueeze(1), g.unsqueeze(1), ev_in], dim=1)
        l_final = fused + g * self.arb(arb_in).squeeze(-1)
        return lp, lc, fused, l_final


TAG = f'ablW{W}_{MODE}_seed{SEED}'
OUTJ = ABL / f'{TAG}.json'
CKPT = ABL / f'{TAG}.ckpt'
BASE_CKPT = (S5 / f'v6_fuse_seed{SEED}.ckpt') if (W == 32 and MODE == 'a3f') else (ABL / f'ablW{W}_fuse_seed{SEED}.ckpt')
if OUTJ.exists():
    log(f'{TAG} 已有结果, 跳过'); raise SystemExit

if MODE == 'fuse':
    model = FuseNet(D).cuda()
    log(f'W={W} fuse 全参重训 (EPOCHS={EPOCHS})')
else:
    if not BASE_CKPT.exists():
        log(f'缺少基座 {BASE_CKPT}, 先跑 --mode fuse'); raise SystemExit
    model = V6ArbitNet(D, EV_A3).cuda()
    model.load_fuse(torch.load(BASE_CKPT, map_location='cuda', weights_only=False))
    model.freeze_base()
    log(f'W={W} 冻结骨干, 只训仲裁头')

Ytr = YALL[SL_TR]
pw = float((1 - Ytr).sum() / max(Ytr.sum(), 1))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)
PWT = torch.tensor(pw, device='cuda')
start_ep, best_tot, best_state, bad = 0, -1e18, None, 0
if CKPT.exists():
    ck = torch.load(CKPT, map_location='cuda', weights_only=False)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
    start_ep, best_tot, bad = ck['epoch'], ck['best'], ck['bad']
    log(f'续训: epoch={start_ep} best={best_tot:.4f}')


def predict(sl):
    model.eval()
    PS = {'f': [], 'fin': []}
    idx = np.arange(sl.start, sl.stop)
    with torch.no_grad():
        for s in range(0, len(idx), 1024):
            ss = idx[s:s + 1024]
            xpb = torch.from_numpy(PAIRX[ss]).cuda()
            xb = torch.from_numpy(batch_feat(VGALL[ss], WINX[ss], WINMK[ss])).cuda()
            rp = torch.from_numpy(WINRP[ss]).cuda()
            if MODE == 'fuse':
                _, _, lf = model(xpb, xb, rp)
                PS['f'].append(torch.sigmoid(lf).cpu().numpy())
            else:
                evb = torch.from_numpy(EVALL[ss]).cuda()
                _, _, lf, lfin = model(xpb, xb, rp, evb)
                PS['f'].append(torch.sigmoid(lf).cpu().numpy())
                PS['fin'].append(torch.sigmoid(lfin).cpu().numpy())
    return {k: np.concatenate(v) for k, v in PS.items() if v}


def eval_sl(sl):
    ps = predict(sl)
    key = 'fin' if MODE == 'a3f' else 'f'
    Y = YALL[sl]; VG = VGALL[sl]
    per = {}
    for v in set(VG.tolist()):
        m = VG == v
        if Y[m].sum() > 0: per[v] = (ps[key][m], Y[m])
    macro = float(np.mean([video_ap(*per[v]) for v in per]))
    tot = ap_total([per[v][0] for v in per], [per[v][1] for v in per])
    return macro, tot, per


for ep in range(start_ep, EPOCHS):
    model.train()
    perm = np.random.permutation(n_tr)
    tot_loss = 0.0
    for s in range(0, len(perm), BATCH):
        sel = perm[s:s + BATCH]
        ss = SL_TR.start + sel
        yb = torch.from_numpy(YALL[ss]).cuda()
        xpb = torch.from_numpy(PAIRX[ss]).cuda()
        xb = torch.from_numpy(batch_feat(VGALL[ss], WINX[ss], WINMK[ss])).cuda()
        rp = torch.from_numpy(WINRP[ss]).cuda()
        if MODE == 'fuse':
            lp, lc, lf = model(xpb, xb, rp)
            loss = nn.functional.binary_cross_entropy_with_logits(lf, yb, pos_weight=PWT) \
                 + nn.functional.binary_cross_entropy_with_logits(lp, yb, pos_weight=PWT) \
                 + nn.functional.binary_cross_entropy_with_logits(lc, yb, pos_weight=PWT)
        else:
            evb = torch.from_numpy(EVALL[ss]).cuda()
            _, _, fused, lfin = model(xpb, xb, rp, evb)
            loss = nn.functional.binary_cross_entropy_with_logits(lfin, yb, pos_weight=PWT)
        opt.zero_grad(); loss.backward(); opt.step()
        tot_loss += float(loss) * len(sel)
    macro, tot, _ = eval_sl(SL_IV)
    log(f'ep{ep}: loss={tot_loss / n_tr:.4f} inner_val {MODE}={macro:.4f} APt={tot:.4f}')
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
macro, tot, per = eval_sl(SL_VA)
res = {'ablation': 'D_window', 'win': W, 'mode': MODE, 'seed': SEED,
       'val_macro_ap': round(macro, 5), 'val_ap_total': round(tot, 5),
       'inner_val_best_ap_total': round(best_tot, 5), 'epochs_trained': ep + 1}
json.dump(res, open(OUTJ, 'w'), indent=1)
np.savez(ABL / f'{TAG}_valpV.npz',
         **{f'{v}__pV': per[v][0] for v in per},
         **{f'{v}__L': per[v][1] for v in per})
log(f'DONE {TAG}: val {MODE} macro={macro:.4f} APt={tot:.4f}')
