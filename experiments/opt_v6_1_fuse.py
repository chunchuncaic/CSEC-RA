#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 6.1: v6 骨干 —— 配对流 + 上下文流 logit 融合 (750 训练, val80 授权, test 封存).
发现依据: base_siamese 0.3942/0.2716 > A4 0.3587 > A0 0.3372 (val80, 3 seed) ——
相邻镜头差分是最强单信号, 被 W=32 窗口 BiLSTM 稀释; v6 = 两流互补融合.
--arch:
  pair  Siamese 配对流: MLP([f_k, f_k+1, |diff|, 乘积])            (等价 base_siamese)
  ctx   W=32 BiLSTM 上下文流                                        (等价 A0/mslstm)
  fuse  双流 logit 可学习融合: l = w_p*l_p + w_c*l_c + b0           (v6 骨干)
两流同 y 监督 + 各自辅助 BCE, 融合项联合训练.
用法: python opt_v6_1_fuse.py --arch fuse --seed 0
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
S18 = Path(U + 'outputs_stage1/opt_v28_stage3_18b_full')
V6 = Path('/root/autodl-tmp/moviechat_shotfeat_v6')
W = 32
HALF_L, HALF_R = 15, 16
EPOCHS = 25
PATIENCE = 4
BATCH = 256

ap = argparse.ArgumentParser()
ap.add_argument('--arch', required=True, choices=('pair', 'ctx', 'fuse'))
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--lr', type=float, default=None)
ap.add_argument('--tag', type=str, default=None)
ARGS = ap.parse_args()
ARCH, SEED = ARGS.arch, ARGS.seed
LR = ARGS.lr if ARGS.lr is not None else {'pair': 1e-3, 'ctx': 3e-4, 'fuse': 3e-4}[ARCH]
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
log(f'videos: inner_tr={len(inner_tr_ids)} inner_val={len(inner_val_ids)} val80={len(val_ids)} dim={D} arch={ARCH} lr={LR}')

# ---------- 统一候选: k=1..n-1 (train) / k=0..n-1 (eval), 两流数据严格同序对齐 ----------
PAIRX, WINX, WINRP, WINMK, YALL, VGALL = [], [], [], [], [], []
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
PAIRX = np.asarray(PAIRX, np.float32)
WINX = np.asarray(WINX, np.int64); WINRP = np.asarray(WINRP, np.int64)
WINMK = np.asarray(WINMK, np.float32)
YALL = np.asarray(YALL, np.float32); VGALL = np.asarray(VGALL)
n_tr = sum(len(LABS[v]) - 1 for v in inner_tr_ids)
n_iv = sum(len(LABS[v]) for v in sorted(inner_val_ids))
# 分段: [0,n_tr) train | [n_tr, n_tr+n_iv) inner_val | 其余 val80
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
    """pair + ctx 双流, logit 可学习融合 (w 等权初始化)."""

    def __init__(self, d):
        super().__init__()
        self.pair = PairNet(4 * D)
        self.ctx = CtxNet(d)
        self.w = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.b0 = nn.Parameter(torch.zeros(1))

    def forward(self, xp, xc, rp):
        lp = self.pair(xp)
        lc = self.ctx(xc, rp)
        return lp, lc, lp * self.w[0] + lc * self.w[1] + self.b0


TAG = ARGS.tag if ARGS.tag else f'v6_{ARCH}_seed{SEED}'
OUTJ = S5 / f'{TAG}.json'
CKPT = S5 / f'{TAG}.ckpt'
if OUTJ.exists():
    log(f'{TAG} 已有结果, 跳过'); raise SystemExit

model = {'pair': lambda: PairNet(4 * D), 'ctx': lambda: CtxNet(D), 'fuse': lambda: FuseNet(D)}[ARCH]().cuda()
Ytr = YALL[SL_TR]
pw = float((1 - Ytr).sum() / max(Ytr.sum(), 1))
log(f'pos_rate={Ytr.mean():.4f}')
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
PWT = torch.tensor(pw, device='cuda')
start_ep, best_tot, best_state, bad = 0, -1.0, None, 0
if CKPT.exists():
    ck = torch.load(CKPT, map_location='cuda', weights_only=False)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
    start_ep, best_tot, bad = ck['epoch'], ck['best'], ck['bad']
    log(f'续训: epoch={start_ep} best={best_tot:.4f}')


def predict(sl):
    """对 [sl] 段统一推理, 返回各输出流的 sigmoid 概率数组."""
    model.eval()
    PS = {'p': [], 'c': [], 'f': []}
    idx = np.arange(sl.start, sl.stop)
    with torch.no_grad():
        for s in range(0, len(idx), 1024):
            ss = idx[s:s + 1024]
            if ARCH == 'pair':
                lp = model(torch.from_numpy(PAIRX[ss]).cuda())
                PS['p'].append(torch.sigmoid(lp).cpu().numpy())
            elif ARCH == 'ctx':
                xb = torch.from_numpy(batch_feat(VGALL[ss], WINX[ss], WINMK[ss])).cuda()
                rp = torch.from_numpy(WINRP[ss]).cuda()
                lc = model(xb, rp)
                PS['c'].append(torch.sigmoid(lc).cpu().numpy())
            else:
                xpb = torch.from_numpy(PAIRX[ss]).cuda()
                xb = torch.from_numpy(batch_feat(VGALL[ss], WINX[ss], WINMK[ss])).cuda()
                rp = torch.from_numpy(WINRP[ss]).cuda()
                lp, lc, lf = model(xpb, xb, rp)
                PS['p'].append(torch.sigmoid(lp).cpu().numpy())
                PS['c'].append(torch.sigmoid(lc).cpu().numpy())
                PS['f'].append(torch.sigmoid(lf).cpu().numpy())
    return {k: np.concatenate(v) for k, v in PS.items() if v}


def eval_sl(sl):
    """返回 (macro, ap_total, per{v:(p,L)}) 用主输出 (fuse=fused, 其余=该流)."""
    ps = predict(sl)
    key = 'f' if ARCH == 'fuse' else ('p' if ARCH == 'pair' else 'c')
    p = ps[key]; Y = YALL[sl]; VG = VGALL[sl]
    per = {}
    for v in set(VG.tolist()):
        m = VG == v
        if Y[m].sum() > 0: per[v] = (p[m], Y[m])
    macro = float(np.mean([video_ap(*per[v]) for v in per]))
    tot = ap_total([per[v][0] for v in per], [per[v][1] for v in per])
    return macro, tot, per, ps


for ep in range(start_ep, EPOCHS):
    model.train()
    perm = np.random.permutation(n_tr)
    tot_loss = 0.0
    for s in range(0, len(perm), BATCH):
        sel = perm[s:s + BATCH]
        ss = SL_TR.start + sel
        yb = torch.from_numpy(YALL[ss]).cuda()
        if ARCH == 'pair':
            xb = torch.from_numpy(PAIRX[ss]).cuda()
            loss = nn.functional.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=PWT)
        elif ARCH == 'ctx':
            xb = torch.from_numpy(batch_feat(VGALL[ss], WINX[ss], WINMK[ss])).cuda()
            rp = torch.from_numpy(WINRP[ss]).cuda()
            loss = nn.functional.binary_cross_entropy_with_logits(model(xb, rp), yb, pos_weight=PWT)
        else:
            xpb = torch.from_numpy(PAIRX[ss]).cuda()
            xb = torch.from_numpy(batch_feat(VGALL[ss], WINX[ss], WINMK[ss])).cuda()
            rp = torch.from_numpy(WINRP[ss]).cuda()
            lp, lc, fused = model(xpb, xb, rp)
            loss = nn.functional.binary_cross_entropy_with_logits(fused, yb, pos_weight=PWT) \
                 + nn.functional.binary_cross_entropy_with_logits(lp, yb, pos_weight=PWT) \
                 + nn.functional.binary_cross_entropy_with_logits(lc, yb, pos_weight=PWT)
        opt.zero_grad(); loss.backward(); opt.step()
        tot_loss += float(loss) * len(sel)
    macro, tot, _, _ = eval_sl(SL_IV)
    log(f'ep{ep}: loss={tot_loss / n_tr:.4f} inner_val macro={macro:.4f} APt={tot:.4f}')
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
macro, tot, per, ps = eval_sl(SL_VA)
res = {'arch': ARCH, 'seed': SEED, 'lr': LR, 'val_macro_ap': round(macro, 5),
       'val_ap_total': round(tot, 5), 'inner_val_best_ap_total': round(best_tot, 5),
       'epochs_trained': ep + 1}
if ARCH == 'fuse':
    res['w_pair'], res['w_ctx'], res['b0'] = [round(float(x), 4) for x in model.w.detach().cpu().numpy()] + [round(float(model.b0.detach()), 4)]
    # 保存融合与两流分支的 val80 预测 (供后续分析/仲裁)
    np.savez(S5 / f'{TAG}_valpV.npz',
             **{f'{v}__pV': per[v][0] for v in per},
             **{f'{v}__L': per[v][1] for v in per})
else:
    np.savez(S5 / f'{TAG}_valpV.npz',
             **{f'{v}__pV': per[v][0] for v in per},
             **{f'{v}__L': per[v][1] for v in per})
json.dump(res, open(OUTJ, 'w'), indent=1)
log(f'DONE {TAG}: val macro={macro:.4f} APt={tot:.4f}')
