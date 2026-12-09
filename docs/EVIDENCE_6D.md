# OED + DINOv2 输出 → 六维实体证据（CSEC-RA 最易漏的一步）

> 本文说明**六维证据表的字段与算法口径**，用于核对冻结产物。
> 下面链路中的 `opt_v28_stage3_*` 系列脚本属**中间调试过程，不在本发布版**，
> 仅在本地完整版 `CSEC-RA-full/` 留存；本仓库直接提供其最终产物
> `frozen_results/track_evidence_reid_v2.npz` 与消费端 `opt_v6_2_arbit.py`。

本文回答一个具体问题：OED 检测的实体框、DINOv2 的 ReID 向量，
**怎样变成仲裁头输入里的 `ev ∈ R^6`**（冻结骨干配置 `a3f` 见
`experiments/opt_v6_3_frozen.py`，联合训练配置 `a3` 见 `opt_v6_2_arbit.py`）。

## 1. 链路总览（历史链路，脚本仅存完整版）

```
原始视频帧
  │
  ├─ experiments/opt_v28_stage3_9_oed.py          OED 检测
  │      → outputs_stage1/opt_v28_stage3_9/oed/<vid>/appearance/<vid>.index.json
  │        records[]: bbox_xyxy_px / category / feat_idx_global / frame_id /
  │                   block_id / confidence / local_object_id / role / timestamp
  │
  ├─ experiments/opt_v28_stage3_24_reid.py        DINOv2 ReID
  │      → outputs_stage1/opt_v28_stage3_24/appearance_reid/<vid>.npz
  │        feats: (N, 384)  float32, L2-normalized
  │        ★ 用 record['feat_idx_global'] 索引 feats，不是 local_object_id
  │
  ├─ experiments/opt_v28_stage3_20*.py            候选切口与行集
  │      → outputs_stage1/opt_v28_stage3_20/recon_evidence.npz
  │        vid / cand / pV / lab / W4_C_rel / W4_C_obj
  │
  ├─ experiments/opt_v28_stage3_25a_build.py      构建六维证据（核心）
  │      → outputs_stage1/opt_v28_stage3_25/track_evidence_reid_v2.npz
  │        （本仓库 frozen_results/ 内即此文件）
  │
  └─ experiments/opt_v6_2_arbit.py                消费证据，组装 ev ∈ R^6
         → a3f 主结果；冻结预测 v6_a3f_seed*_valpV.npz
```

## 2. 输入格式（务必按此核对）

### 2.1 OED appearance index JSON

路径：`.../opt_v28_stage3_9/oed/<video_id>/appearance/<video_id>.index.json`

```json
{
  "records": [
    {
      "bbox_xyxy_px": [317.85, 130.68, 840.02, 636.53],
      "category": "person",
      "feat_idx_global": 1024,
      "frame_id": 7200,
      "block_id": 3,
      "confidence": 0.91,
      "local_object_id": 7,
      "role": "subject",
      "timestamp": 288.0
    }
  ]
}
```

- `bbox_xyxy_px` 是**像素坐标**（`imshow` 默认 extent 即像素，勿再归一化）。
- `feat_idx_global` 是**全局特征索引**，`feats[feat_idx_global]` 才是该实体的 DINOv2 向量；
  同一实体的 `local_object_id` 在不同帧会编号重复，不能作去重键。

### 2.2 DINOv2 ReID 特征

路径：`.../opt_v28_stage3_24/appearance_reid/<video_id>.npz`，键 `feats`，形状 `(N, 384)`，
已 L2 归一化，可直接用余弦相似度（`np.dot`）。

### 2.3 候选切口行集

`recon_evidence.npz` 的 `vid` / `cand` 是证据表的主键；`cand` 与标注
`annotations/bassl/anno.test.ndjson` 的镜头边界前缀和一一对应
（**`length` 单位是帧，不是秒**，勿乘 fps）。

## 3. 构建脚本的关键配置（`opt_v28_stage3_25a_build.py`）

| 常量 | 值 | 含义 |
|---|---|---|
| `C_TAUS` | `(0.5, 0.7)` | 同侧实体去重聚类阈值 `c`（论文用 `c=0.7`） |
| `M_TAUS` | `(0.3, 0.4, 0.5, 0.6, 0.7, 0.8)` | 跨侧匹配阈值 `m`（论文用 `m=0.5`） |
| `CATS` | 36 类 | `person / adult / child / ... / food / dish`，同类目才允许匹配 |
| `W` | 4 | 镜头窗口（W=4：切口左右各若干镜头） |
| `OUT_NPZ` | `track_evidence_reid_v2.npz` | `--src reid` 分支的输出 |

**算法**（与论文 3.2 节一致）：对每个候选切口，取 W=4 窗口内所有帧的实体记录 →
按 `c=0.7` 贪心聚类合并同侧重复实体，簇质心作代表 → 跨侧按同类目 +
`cos ≥ m` 做一对一贪心匹配 → 得到匹配集合 `M_k` → 归一化为连续性指标。

> 注意：Figure 4 里的 2×2 热力图是**切口紧邻镜头的示意裁剪**；
> `cont_all` 在**完整 W=4 窗口**上聚合。以 QWF-14 / cand=49 为例，
> `n_L=18`、`n_R=27`、`|M|=9`，故 `cont_all = 9/18 = 0.50`、`cont_R = 9/27 = 0.33`。

## 4. 输出：`track_evidence_reid_v2.npz` 的六列

| 列名 | 含义 |
|---|---|
| `4_cont_all_c0.7_m0.5` | 左侧簇的匹配比例（主证据） |
| `4_cont_conf_c0.7_m0.5` | 按置信度加权的匹配比例 |
| `4_best_cos` | 跨侧最佳余弦相似度 |
| `4_cont_subj_c0.7` | 主体类实体的连续性 |
| `4_cont_R_c0.7_m0.5` | 右侧簇的匹配比例 |
| `vid`, `cand` | 主键，用于按 `(vid, cand)` 对齐到候选切口 |

## 5. 消费：`opt_v6_2_arbit.py` 组装 `ev ∈ R^6`

```python
MT, CT = 0.5, '0.7'
COL = {c: np.asarray(R2[c], np.float64) for c in
       (f'4_cont_all_c{CT}_m{MT}', f'4_cont_conf_c{CT}_m{MT}', '4_best_cos',
        f'4_cont_subj_c{CT}', f'4_cont_R_c{CT}_m{MT}')}

def ev_vector(i):
    c_all = COL[f'4_cont_all_c{CT}_m{MT}'][i]
    miss  = 0.0 if np.isfinite(c_all) else 1.0
    return np.array([np.nan_to_num(COL[f'4_cont_all_c{CT}_m{MT}'][i]),
                     np.nan_to_num(COL[f'4_cont_conf_c{CT}_m{MT}'][i]),
                     np.nan_to_num(COL['4_best_cos'][i]),
                     np.nan_to_num(COL[f'4_cont_subj_c{CT}'][i]),
                     np.nan_to_num(COL[f'4_cont_R_c{CT}_m{MT}'][i]),
                     miss], np.float32)     # ← 缺失感知编码：第 6 维
```

- 第 6 维是**缺失指示**：证据表里没有该候选时补零向量 + `miss=1`。
- 按 `(vid, cand)` 建 `EVT` 字典，训练 / 推理时逐候选查表。
- `a3` 模式 = `a2`（置信度重校准 `g=|p_V-0.5|`）+ 这 6 维证据；**最终方法 = v6 + a3**。

## 6. 复现时最常见的三个坑

1. **把 `length` 当秒**：`anno.test.ndjson` 的 `length` 单位是帧，边界 = 前缀和。
2. **用 `local_object_id` 去重 / 索引特征**：必须用 `feat_idx_global`。
3. **混用 pooled 与 per-seed 口径**：Table 7 / Figure 4 是 per-seed，见
   `docs/口径核实_Table7与Figure4.md`。
