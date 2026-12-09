#!/usr/bin/env python
"""表2 目标域 test170 aligned 证据重建（与 25a_build_aligned 同一 cutf 规则）。
输入行集: UNO_Improved/.../track_evidence_reid_v2_test.npz (170部/16738行, 旧口径)
输出    : UNO_Improved/.../track_evidence_reid_v2_test_aligned.npz (5键, W=4/c0.7/m0.5)
只改 cutf/lo_l/hi_r 三行平移 + 路径; 其余逐位沿用 t2_evbuild.py。
"""
import os, json, time
import numpy as np
from pathlib import Path

U2 = '/root/autodl-tmp/UNO_Improved/'
OED9 = Path(U2 + 'outputs_stage1/opt_v28_stage3_9/oed')
REID = Path(U2 + 'outputs_stage1/opt_v28_stage3_24/appearance_reid')
S25 = Path(U2 + 'outputs_stage1/opt_v28_stage3_25')
S4 = Path(U2 + 'outputs_stage1/opt_v28_stage4')
SHOT = '/root/autodl-tmp/moviechat-sseg-retry1/data/shot'
OUT_NPZ = S25 / 'track_evidence_reid_v2_test_aligned.npz'
CATS = ['person', 'adult', 'child', 'baby', 'hand', 'foot', 'head', 'face', 'eye', 'ear',
        'door', 'doorway', 'table', 'chair', 'sofa/couch', 'bed', 'window', 'mirror',
        'picture', 'television', 'floor', 'ceiling', 'wall', 'refrigerator', 'counter',
        'shelf', 'closet/cabinet', 'lamp', 'bathroom accessory', 'sink', 'tap',
        'towel', 'clothes', 'book', 'food', 'dish']
CAT_IDX = {c: i for i, c in enumerate(CATS)}
C_TAUS = (0.7,)
M_TAUS = (0.5,)
W_LIST = (4,)


def log(m):
    print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


rec = np.load(S25 / 'track_evidence_reid_v2_test.npz', allow_pickle=True)
vid = rec['vid']; cand = rec['cand'].astype(np.int64)
pV = rec['pV'].astype(np.float64); lab = rec['lab'].astype(np.float64)
is_tr = rec['is_tr'] if 'is_tr' in rec else np.isin(vid, set(json.load(
    open(U2 + 'outputs_stage1/opt_v28_stage3_18b_full/split_full_750_80_170.json'))['train']))
from collections import defaultdict
vid_groups = defaultdict(list)
for i, v in enumerate(vid.tolist()):
    vid_groups[v].append(i)
log(f'证据行 {len(pV)}, 视频 {len(vid_groups)}')


def load_ends(v):
    # T2: mn_t2_shot 每行 5 字段 (start end kf1 kf2 kf3), 不能扁平两两解析;
    # 改读 t2_feats 落盘的 clip_feats npz 'ends' (每镜头末帧, 与特征/标签同源对齐),
    # 与 25a 在其 2 字段 shot 文件上的 ENDS 语义逐位一致.
    return np.load(S4 / 'clip_feats' / f'{v}.npz')['ends'].astype(np.int64)


def load_feats(v):
    F = np.load(REID / f'{v}.npz')['feats'].astype(np.float32)
    F /= (np.linalg.norm(F, axis=1, keepdims=True) + 1e-8)
    return F


def greedy_cluster(ci, cats, conf, Fw, tau):
    o = np.argsort(-conf[ci])
    ci_s = ci[o]
    reps, rep_cat = [], []
    assign = np.full(len(ci_s), -1, np.int64)
    for k, i in enumerate(ci_s):
        best, bc = -1, tau
        for j, r in enumerate(reps):
            if rep_cat[j] != cats[i]:
                continue
            cs = float(Fw[r] @ Fw[i])
            if cs >= bc:
                bc, best = cs, j
        if best < 0:
            reps.append(i); rep_cat.append(cats[i])
            assign[k] = len(reps) - 1
        else:
            assign[k] = best
    return assign, np.asarray(reps, np.int64)


def all_keys():
    ks = set()
    for W in W_LIST:
        for c in C_TAUS:
            for m in M_TAUS:
                ks |= {f'{W}_cont_all_c{c}_m{m}', f'{W}_cont_conf_c{c}_m{m}', f'{W}_cont_R_c{c}_m{m}'}
            ks |= {f'{W}_best_cos', f'{W}_cont_subj_c{c}', f'{W}_n_entL_c{c}', f'{W}_n_entR_c{c}'}
    return sorted(ks)


# 兼容键 (nan 占位, 与 25a 全键集一致)
FULL_COMPAT = []
for W in (2, 4, 6):
    for c in (0.5, 0.7):
        for m in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            FULL_COMPAT += [f'{W}_cont_all_c{c}_m{m}', f'{W}_cont_conf_c{c}_m{m}', f'{W}_cont_R_c{c}_m{m}']
        FULL_COMPAT += [f'{W}_best_cos', f'{W}_cont_subj_c{c}', f'{W}_n_entL_c{c}', f'{W}_n_entR_c{c}']
compat_keys = sorted(set(FULL_COMPAT) - set(all_keys()))

res = {k: np.full(len(vid), np.nan) for k in all_keys()}
res_nc = {k: np.full(len(vid), np.nan) for k in compat_keys}
t0 = time.time()
done, err = 0, []
for vi, (v, rows) in enumerate(sorted(vid_groups.items())):
    try:
        idxp = OED9 / v / 'appearance' / f'{v}.index.json'
        if not idxp.exists():
            err.append(v)
            continue
        ENDS = load_ends(v)
        nS = len(ENDS)
        records = json.load(open(idxp))['records']
        keep = np.asarray([r['category'] in CAT_IDX for r in records])
        ft = np.asarray([r['frame_id'] for r in records], np.int64)[keep]
        fcat = np.asarray([CAT_IDX.get(r['category'], -1) for r in records], np.int64)[keep]
        fconf = np.asarray([(1.0 if r.get('confidence') is None else float(r['confidence']))
                            for r in records], np.float64)[keep]
        ffi = np.asarray([int(r['feat_idx_global']) for r in records], np.int64)[keep]
        foid = np.asarray([r['local_object_id'] for r in records])[keep]
        fis = np.asarray([1 if r['local_object_id'].startswith('s') else 0 for r in records])[keep]
        Fk = load_feats(v)[ffi]
        out = {k: np.full(len(rows), np.nan) for k in all_keys()}
        for n, i in enumerate(rows):
            c = int(cand[i])
            if c + 1 >= nS:
                continue
            cutf = int(ENDS[c])
            for W in W_LIST:
                lo_l = int(ENDS[max(0, c - W)])
                hi_r = int(ENDS[min(nS - 1, c + W)])
                L = np.where((ft >= lo_l) & (ft < cutf))[0]
                R = np.where((ft >= cutf) & (ft < hi_r))[0]
                if len(L) == 0 or len(R) == 0:
                    continue
                for ct in C_TAUS:
                    _, repL = greedy_cluster(L, fcat, fconf, Fk, ct)
                    _, repR = greedy_cluster(R, fcat, fconf, Fk, ct)
                    nL, nR = len(repL), len(repR)
                    if nL == 0 or nR == 0:
                        continue
                    tagc = f'_c{ct}'
                    out[f'{W}_n_entL{tagc}'][n] = nL
                    out[f'{W}_n_entR{tagc}'][n] = nR
                    sL = set(foid[repL][fis[repL] == 1].tolist())
                    sR = set(foid[repR][fis[repR] == 1].tolist())
                    out[f'{W}_cont_subj{tagc}'][n] = (len(sL & sR) / len(sL)) if sL else np.nan
                    cosLR = Fk[repL] @ Fk[repR].T
                    okLR = (fcat[repL][:, None] == fcat[repR][None, :])
                    oL = np.argsort(-fconf[repL])
                    bc_all = np.where(okLR, cosLR, -1.0).max(axis=1)
                    out[f'{W}_best_cos'][n] = float(np.maximum(bc_all, 0.0).mean())
                    for mt in M_TAUS:
                        matchedL = np.zeros(nL, bool); matchedR = np.zeros(nR, bool)
                        for a in oL:
                            row = np.where(okLR[a] & ~matchedR & (cosLR[a] >= mt), cosLR[a], -1.0)
                            b = int(np.argmax(row))
                            if row[b] >= mt:
                                matchedL[a] = True; matchedR[b] = True
                        tm = f'_m{mt}'
                        out[f'{W}_cont_all{tagc}{tm}'][n] = float(matchedL.mean())
                        out[f'{W}_cont_conf{tagc}{tm}'][n] = float(
                            (matchedL * fconf[repL]).sum() / max(fconf[repL].sum(), 1e-8))
                        out[f'{W}_cont_R{tagc}{tm}'][n] = float(matchedR.mean())
        for k, arr in out.items():
            res[k][np.asarray(rows)] = arr
        done += 1
    except Exception as ex:
        err.append(v)
        if len(err) <= 3:
            import traceback
            log(f'ERR {v}: {ex}')
            traceback.print_exc()
    if (vi + 1) % 20 == 0 or vi == len(vid_groups) - 1:
        log(f'{vi+1}/{len(vid_groups)} done={done} err={len(err)} ({time.time()-t0:.0f}s)')

C_rel = np.zeros(len(vid)); C_obj = np.zeros(len(vid))
np.savez_compressed(OUT_NPZ, vid=vid, cand=cand, pV=pV, lab=lab, is_tr=is_tr,
                    C_rel=C_rel, C_obj=C_obj, **res, **res_nc)
log(f'EV BUILD DONE: {OUT_NPZ} done={done} err={len(err)} {err[:8]}')