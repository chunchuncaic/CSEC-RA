#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 6.4: BaSSL-head (a) 同协议复现 —— 冻结文件 §三 判据实验 (只评 val80, test 封存).
方案 (a) 已拍板: 用同一 CLIP ViT-B/32 特征替换 BaSSL 的 learned shot repr, 只比判决头.
忠实保留 BaSSL finetune 判决链: shot_emb(+CLS+pos) -> BertEncoder(2L/8H/768, 官方 finetune cfg)
  -> CLS pooler -> head_sbd=Linear(768,2), prob[:,1]=边界置信度 (finetune_wrapper.py L37/L79-81).
窗口对齐我方 W=32 (HALF_L=15,HALF_R=16), 同 split(inner 75 早停)/同预算(EPOCHS=25,PATIENCE=4,BATCH=256)/同 3 seed.
损失: BaSSL 原生 CE(2类) (finetune_wrapper shared_step).
输出: v6_bassl_seed{S}.json + v6_bassl_seed{S}_valpV.npz (对称面板/CI 复用) + 收敛曲线.
红线: 不评 test; 结果只决定叙事归属 (四档决策树, 冻结文件 §三).
用法: nohup python opt_v6_4_bassl_head.py > logs_v64_bassl.log 2>&1 &
"""
import os, json, time, pickle, random, argparse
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
TYPE_CSV = '/root/autodl-tmp/moviechat-sseg-retry1/bassl_anno_summary.csv'

W_DEFAULT = 32                          # 我方 v6 窗口 (冻结协议数)
EPOCHS, PATIENCE, BATCH = 25, 4, 256    # 同预算 (opt_v6_1 现值)
HID, NLAYER, NHEAD = 768, 2, 8          # BaSSL 官方 finetune cfg
LR, WD = 3e-4, 1e-4
SEEDS = (0, 1, 2)

# 收敛自检 (冻结文件 §三 决策树第一条: <0.38 先排除没训好): --convcheck 覆盖预算
# --W: 对照方法窗口敏感性对照 (冻结文件 §六 增补条目: 规则先注册、再看分)
_ARGS = argparse.ArgumentParser()
_ARGS.add_argument('--convcheck', action='store_true')
_ARGS.add_argument('--seeds', type=str, default=None)
_ARGS.add_argument('--lr', type=float, default=None)   # 自检学习率; 缺省=3e-4 (与协议跑一致)
_ARGS.add_argument('--W', type=int, default=W_DEFAULT)  # 窗口长度; 32=冻结协议数, 8=敏感性对照
_A = _ARGS.parse_args()
W = _A.W
HALF_L = (W - 1) // 2          # W=32 -> 15, W=8 -> 3
HALF_R = W - 1 - HALF_L        # W=32 -> 16, W=8 -> 4
WSUF = '' if W == W_DEFAULT else f'_k{W}'
if _A.convcheck:
    EPOCHS, PATIENCE = 60, 10
    if _A.lr is not None:
        LR = _A.lr
    SEEDS = tuple(int(s) for s in _A.seeds.split(',')) if _A.seeds else (0, 2)
    TAGSUF = '_convcheck' + WSUF
    print(f'[CONVCHECK] epochs={EPOCHS} patience={PATIENCE} lr={LR} seeds={SEEDS} W={W}', flush=True)
else:
    TAGSUF = WSUF
    print(f'[PROTOCOL] W={W} HALF_L={HALF_L} HALF_R={HALF_R} epochs={EPOCHS} patience={PATIENCE} '
          f'lr={LR} seeds={SEEDS} TAGSUF={TAGSUF!r}', flush=True)


def log(m): print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


def video_ap(p, y):
    o = np.argsort(-p); y = y[o]
    npos = y.sum()
    if npos == 0: return None
    cum = np.cumsum(y); prec = cum / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / npos)


def ap_total(pv, lab):
    return float(_aps(np.concatenate(lab), np.concatenate(pv)))


# ---------- 数据 (与 opt_v6_1_fuse.py 逐行同源) ----------
sp = json.load(open(S18 / 'split_full_750_80_170.json'))
train_ids, val_ids = sp['train'], sp['val']
TYPE = {}
import csv
for r in csv.DictReader(open(TYPE_CSV)):
    TYPE[str(r['video_id'])] = r.get('type', '?')

FEATS, LABS = {}, {}
for v in train_ids + val_ids:
    d0 = np.load(S4 / 'clip_feats' / f'{v}.npz')['feats'].astype(np.float32)
    FEATS[v] = d0 / (np.linalg.norm(d0, axis=1, keepdims=True) + 1e-8)
    pk = pickle.load(open(V6 / 'train' / f'{v}.pkl', 'rb'))
    L = np.asarray(pk['labels'], np.float32)[:-1].astype(np.float32)
    FEATS[v] = FEATS[v][:len(L) + 1].astype(np.float32)
    LABS[v] = L
D = FEATS[train_ids[0]].shape[1]
log(f'videos: train={len(train_ids)} val80={len(val_ids)} dim={D}')

def build_windows(inner_tr_ids, inner_val_ids):
    """与 opt_v6_1_fuse.py 逐行同源: train 候选 k=1..n-1, 评估 k=0..n-1, W=32 窗口."""
    WINX, WINRP, WINMK, YALL, VGALL = [], [], [], [], []
    for v in inner_tr_ids + sorted(inner_val_ids) + val_ids:
        F = FEATS[v]; L = LABS[v]; n = len(L)
        is_train = v in inner_tr_ids
        for k in (range(1, n) if is_train else range(0, n)):
            lo, hi = k - HALF_L, k + HALF_R
            idx = np.clip(np.arange(lo, hi + 1), 0, n - 1)
            m = ((np.arange(lo, hi + 1) >= 0) & (np.arange(lo, hi + 1) <= n - 1)).astype(np.float32)
            WINX.append(idx); WINRP.append(k - lo); WINMK.append(m)
            YALL.append(L[k]); VGALL.append(v)
    WINX = np.asarray(WINX, np.int64); WINMK = np.asarray(WINMK, np.float32)
    YALL = np.asarray(YALL, np.float32); VGALL = np.asarray(VGALL)
    n_tr = sum(len(LABS[v]) - 1 for v in inner_tr_ids)
    n_iv = sum(len(LABS[v]) for v in sorted(inner_val_ids))
    return WINX, WINMK, YALL, VGALL, slice(0, n_tr), slice(n_tr, n_tr + n_iv), slice(n_tr + n_iv, len(YALL))


def batch_feat(vids, Xw, MK):
    B = len(vids)
    out = np.zeros((B, W, D), np.float32)
    for i, v in enumerate(vids):
        out[i] = FEATS[v][Xw[i]] * MK[i][:, None]
    return out


# ---------- BaSSL 判决头 (a): shot_emb + BertEncoder + CLS + head_sbd ----------
class BasslHead(nn.Module):
    def __init__(self, dim_in, hid, nl, nh):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim_in, hid), nn.LayerNorm(hid), nn.Dropout(0.1))
        self.cls = nn.Parameter(torch.zeros(1, 1, hid))
        self.pos = nn.Parameter(torch.zeros(1, W + 1, hid))
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.cls, std=0.02)
        from transformers.models.bert.modeling_bert import BertConfig, BertEncoder
        cfg = BertConfig(hidden_size=hid, num_hidden_layers=nl, num_attention_heads=nh,
                         intermediate_size=4 * hid, hidden_act='gelu',
                         hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1)
        self.encoder = BertEncoder(cfg)
        self.head_sbd = nn.Linear(hid, 2)   # BaSSL finetune_wrapper.py L37

    def _encode(self, e, ext):
        out = self.encoder(e, attention_mask=ext)
        return out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]

    def forward(self, x):                   # x [B, W, D]
        B = x.shape[0]
        e = self.proj(x)                    # [B,W,H]
        cls = self.cls.expand(B, -1, -1)    # [B,1,H]
        e = torch.cat([cls, e], dim=1) + self.pos[:, :W + 1]
        ext = self._mask(x)                 # [B,1,1,W+1]
        h = self._encode(e, ext)
        return self.head_sbd(h[:, 0])       # CLS pooler -> [B,2]

    def _mask(self, x):
        valid = (x.abs().sum(-1) > 0).float()          # 全零窗口位 = padding
        col = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
        return (1.0 - col[:, None, None, :]) * -1e9


def run_seed(SEED):
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    # 与 opt_v6_1_fuse.py 完全一致的 per-seed 内切分: rng(1000+seed), 75 部早停
    rng = random.Random(1000 + SEED)
    tr_shuf = sorted(train_ids); rng.shuffle(tr_shuf)
    inner_val_ids = set(tr_shuf[:75]); inner_tr_ids = tr_shuf[75:]
    WINX, WINMK, YALL, VGALL, SL_TR, SL_IV, SL_VA = build_windows(inner_tr_ids, inner_val_ids)
    log(f'seed{SEED} windows train={SL_TR.stop} inner_val={SL_IV.stop-SL_IV.start} val80={len(YALL)-SL_IV.stop}')
    dev = 'cuda'
    net = BasslHead(D, HID, NLAYER, NHEAD).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    tr_idx = np.arange(SL_TR.start, SL_TR.stop)
    curve = []
    best_iv, best_state, bad = -1, None, 0
    for ep in range(EPOCHS):
        net.train()
        perm = np.random.permutation(len(tr_idx))
        tot = 0.0
        for s in range(0, len(perm), BATCH):
            bi = tr_idx[perm[s:s + BATCH]]
            x = torch.from_numpy(batch_feat(VGALL[bi], WINX[bi], WINMK[bi])).to(dev)
            y = torch.from_numpy(YALL[bi]).long().to(dev)
            logits = net(x)
            loss = nn.functional.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(bi)
        # 早停: inner_val macro-AP
        net.eval()
        ivp, ivl = predict(net, SL_IV, dev, WINX, WINMK, YALL, VGALL)
        macro = np.mean([a for a in (video_ap(ivp[i], ivl[i]) for i in range(len(ivp))) if a is not None])
        curve.append({'epoch': ep, 'train_loss': tot / len(tr_idx), 'inner_val_macro': round(macro, 4)})
        log(f'seed{SEED} ep{ep}: loss={tot/len(tr_idx):.4f} inner_val_macro={macro:.4f}')
        if macro > best_iv + 1e-5:
            best_iv, bad = macro, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    net.load_state_dict(best_state)
    torch.save({'model': best_state}, S5 / f'v6_bassl{TAGSUF}_seed{SEED}.ckpt')
    # val80 评估 (只此一次, 不调参)
    vp, vl = predict(net, SL_VA, dev, WINX, WINMK, YALL, VGALL)
    vids = sorted(set(VGALL[SL_VA]))
    per = {v: (vp[i], vl[i]) for i, v in enumerate(vids)}
    macro = float(np.mean([a for a in (video_ap(per[v][0], per[v][1]) for v in vids) if a is not None]))
    apT = ap_total([per[v][0] for v in vids], [per[v][1] for v in vids])
    bytype = {}
    for t in ('movie', 'tvseries', 'documentary'):
        vs = [v for v in vids if TYPE.get(v, '?') == t]
        aps = [video_ap(per[v][0], per[v][1]) for v in vs]
        aps = [a for a in aps if a is not None]
        if aps: bytype[t] = round(float(np.mean(aps)), 4)
    res = {'tag': f'v6_bassl{TAGSUF}_seed{SEED}', 'protocol': 'bassl_head_a', 'seed': SEED,
           'convcheck': bool(_A.convcheck),
           'val_macro_ap': macro, 'val_ap_total': apT, 'val_by_type': bytype,
           'best_inner_val': best_iv, 'curve': curve}
    json.dump(res, open(S5 / f'v6_bassl{TAGSUF}_seed{SEED}.json', 'w'), indent=1)
    np.savez(S5 / f'v6_bassl{TAGSUF}_seed{SEED}_valpV.npz',
             **{f'{v}__pV': per[v][0] for v in vids},
             **{f'{v}__L': per[v][1] for v in vids})
    log(f'seed{SEED} DONE: val macro={macro:.4f} APt={apT:.4f} by_type={bytype}')
    return res


def predict(net, sl, dev, WINX, WINMK, YALL, VGALL):
    idx = np.arange(sl.start, sl.stop)
    ps, ls, done = [], [], 0
    while done < len(idx):
        bi = idx[done:done + 512]
        x = torch.from_numpy(batch_feat(VGALL[bi], WINX[bi], WINMK[bi])).to(dev)
        with torch.no_grad():
            prob = torch.softmax(net(x), dim=1)[:, 1]
        ps.append(prob.cpu().numpy()); done += len(bi)
    p = np.concatenate(ps)
    out_p, out_l = [], []
    for v in sorted(set(VGALL[sl])):
        m = VGALL[sl] == v
        out_p.append(p[m]); out_l.append(YALL[sl][m])
    return out_p, out_l


if __name__ == '__main__':
    allr = []
    for s in SEEDS:
        allr.append(run_seed(s))
    ms = [r['val_macro_ap'] for r in allr]
    log(f'ALL DONE: macro mean={np.mean(ms):.4f}±{np.std(ms):.4f} seeds={[round(x,4) for x in ms]}')
    json.dump({'mean': float(np.mean(ms)), 'std': float(np.std(ms)), 'W': W,
               'halves': [HALF_L, HALF_R], 'runs': allr},
              open(S5 / f'v6_bassl{TAGSUF}_summary.json', 'w'), indent=1)
