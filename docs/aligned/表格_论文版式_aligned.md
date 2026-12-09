# 论文版式表格（aligned 锚点，2026-12-08）

> 口径：逐 seed 独立训练与评测，mean ± std（n=3）；Δ 与配对 95% CI 由未取整的逐 seed 差值相对 a3f 计算（paired t, df=2, t=4.303）。

**Table 1  In-domain scene boundary detection on MovieChat-SSeg val80.** Scores are in percent. Detector parameters include the arbitration head where applicable and exclude the frozen feature extractors. An asterisk identifies a baseline implemented under the shared protocol in Section 4.1. Ours uses frozen entity-conditioned arbitration (a3f).

| Method | Detector params | Macro-AP ↑ | AUC-ROC ↑ | F1 ↑ | mIoU ↑ |
|---|---:|---:|---:|---:|---:|
| ShotDist$^{*}$ | 0 | 19.30 | 64.44 | 15.59 | 45.47 |
| ShotCNN$^{*}$ | 0.35 M | 14.79 | 67.54 | 16.52 | 32.12 |
| BaSSL-head$^{*}$ | 14.6 M | 36.91 | 81.27 | 8.76 | 10.88 |
| MS-LSTM$^{*}$ | 1.05 M | 37.00 | 81.31 | 25.46 | 53.79 |
| Shot Transformer$^{*}$ | 6.36 M | 41.60 | 84.17 | 31.11 | 58.94 |
| **Ours** | **4.29 M** | **46.28** | **85.92** | **36.61** | **59.77** |

**Table 3  Visual fusion and arbitration on val80.** Δ reports the macro-AP change from the preceding row. The matched zero-evidence head and a3f use the same architecture and initialization.

| Configuration | Macro-AP (%) | Δ (pp) |
|---|---:|---:|
| Equal-weight pair and context ensemble | 43.02 | — |
| Visual-only fusion (fuse) | 44.31 | +1.29 |
| Frozen score-only arbitration (a2f) | 44.46 | +0.15 |
| Matched zero-evidence arbitration (a2f-fair) | 44.47 | +0.01 |
| Frozen entity-conditioned arbitration (a3f) | 46.28 | +1.81 |

**Table 5  Entity evidence ablations on val80.** Δ and paired CIs use unrounded seed differences relative to a3f. The matched head retains the full architecture and initialization and receives six zeros. The shuffle permutes intact vectors across fitting, checkpoint-selection, and val80 rows. Feature ablations remove the specified head inputs.

| Configuration | Macro-AP (%) | Δ (pp) | Paired 95% CI (pp) |
|---|---:|---:|---:|
| Frozen entity-conditioned arbitration (a3f) | 46.28 | — | — |
| Matched zero-evidence arbitration (a2f-fair)$^{\dagger}$ | 44.47 | −1.81 | — |
| Frozen score-only arbitration (a2f)$^{\dagger}$ | 44.46 | −1.82 | — |
| Shuffled evidence | 44.50 | −1.78 | [−3.08, −0.48] |
| Without continuity statistics | 45.43 | −0.85 | [−2.29, +0.60] |
| Without mean best cosine similarity | 46.28 | 0.00 | [−0.23, +0.23] |
| Without missingness flag | 46.35 | +0.07 | [−0.29, +0.44] |

$^{\dagger}$ Evidence-free control: neither its inputs nor its initialization depend on the boundary anchor, so re-anchoring leaves it unchanged and the previous-run value is reused. A paired CI against the re-run a3f would require re-training it, so only the point Δ is reported.

**Table 6  Residual-head inputs and modulation on val80.** The continuous gate increases with distance from the decision midpoint. The binary gate is active for visual scores strictly between 0.25 and 0.75. Macro-AP is in percent. Δ and paired 95% CIs are in percentage points relative to a3f.

| Variant | Macro-AP | Δ | 95% CI |
|---|---:|---:|---:|
| Full (a3f) | 46.28 | — | — |
| Unmodulated | 46.21 | −0.07 | [−1.36, +1.23] |
| Hard gate | 44.84 | −1.44 | [−3.44, +0.55] |
| Evidence only | 46.22 | −0.06 | [−0.45, +0.34] |

**Table 8  Sensitivity to entity association thresholds on val80.** The cosine thresholds $c$ and $m$ govern within-side deduplication and across-cut matching, respectively. The separate mean similarity feature uses representatives from the default clustering setting throughout.

| Clustering threshold $c$ | Matching threshold $m$ | Macro-AP |
|---|---|---:|
| 0.7 (default) | 0.5 (default) | 46.28 |
| 0.5 | 0.5 | 46.70 |
| 0.7 | 0.3 | 45.49 |
| 0.7 | 0.4 | 45.94 |
| 0.7 | 0.6 | 46.44 |
| 0.7 | 0.7 | 46.27 |
| 0.7 | 0.8 | 46.03 |

---
## 与旧表的差异（只动了受影响的行）

| 表 | 行 | 旧值 | 新值 | 说明 |
|---|---|---|---|---|
| 1 | Ours | 45.44 / 85.34 / 36.14 / 59.66 | 46.28 / 85.92 / 36.61 / 59.77 | 结构未改，4.29 M 不变 |
| 3 | a3f | 45.44 | 46.28 | 末行 Δ 由 +0.97 → +1.81 |
| 5 | 基线 + 4 个 ablation | 45.44 | 46.28 | 全部 3 seeds 重训 |
| 6 | Full/Unmod/Hard/Ev-only | 45.44 / 45.37 / 44.57 / 45.21 | 46.28 / 46.21 / 44.84 / 46.22 | 3 seeds 重训 |
| 8 | 7 个阈值组合 | 45.44 基线 | 46.28 基线 | 3 seeds 重训 |

## 正文表述红线（按新值写，别再沿用旧措辞）

1. **表 5** `Without mean best cosine similarity` = 46.28，与 a3f 持平（Δ 0.00，CI [−0.23, +0.23]）。不能写“去掉 ReID 掉分”，应写“连续性统计已承载主要增益，平均余弦在 aligned 锚点下与它高度重叠（r=0.87）而冗余”。
2. **表 5** `Without missingness flag` = 46.35（Δ +0.07，CI 跨 0），只能写“无显著影响”。
3. **表 5** `Shuffled evidence` = 44.50（Δ −1.78，CI [−3.08, −0.48] 不跨 0）——这是唯一稳健显著的证据消融，应作为主要证据。
4. **表 6** Hard gate 下降 −1.44 但 CI [−3.44, +0.55] 跨 0；Unmodulated / Evidence only 的 Δ 都在噪声内。正文写“软门控更稳定”，不要写“显著更优”。
5. **表 8** 默认 (0.7, 0.5) = 46.28；(0.5, 0.5) = 46.70 高 +0.42 但 CI [−0.20, +1.04] 跨 0。按“阈值稳健性”（m 从 0.3 到 0.8 全区间波动 < 1.3 pp）论证，不要宣称最优。
6. 逐 seed 原始值：`local_run/v6_a3f_aligned_seed{0,1,2}.json`、`local_run/abl_out/*_seed{0,1,2}.json`。
