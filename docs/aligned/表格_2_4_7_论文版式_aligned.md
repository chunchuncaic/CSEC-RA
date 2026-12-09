# 表 2 / 表 4 / 表 7：按论文版式重排（对齐口径真值）

> 版式、列名、caption 与论文原稿逐字一致；只把数值换成对齐口径重跑的结果。
> 配套 LaTeX：`表格_2_4_7_论文版式_aligned.tex`（booktabs，可直接贴进正文）。

## 表 2（Zero-shot transfer）

**Table 2　Zero-shot transfer from MovieNet-SSeg to MovieChat-SSeg.** Pooled AP (%) is computed over the candidate cuts in each category and over all target cuts in the Overall column. An asterisk identifies a shared-protocol baseline. Ours uses joint training (a3).

| Method | Movies | Television | Documentaries | Overall |
|---|---:|---:|---:|---:|
| ShotDist* | 11.78 | 8.42 | 13.18 | 11.02 |
| ShotCNN* | 9.67 | 7.80 | 5.95 | 8.21 |
| BaSSL-head* | 24.81 | 20.52 | 11.97 | 20.71 |
| MS-LSTM* | 25.49 | 24.35 | 7.84 | 19.71 |
| Shot Transformer* | 21.16 | 20.05 | 13.67 | 19.30 |
| **Ours** | **29.75** | **28.75** | **21.99** | **27.90** |

逐 seed（n=3）：Movies 29.24 / 30.01 / 30.01｜Television 28.34 / 29.35 / 28.55｜Documentaries 21.91 / 21.62 / 22.44｜Overall 27.42 / 28.25 / 28.03 ⇒ 标准差 0.44 / 0.53 / 0.42 / 0.43。
若审稿要求报方差，可写成 `29.75±0.44` 形式，数值不变。

**与原稿的差异**：Ours 行由 30.51 / 30.24 / 20.77 / 28.70 更新为 29.75 / 28.75 / 21.99 / 27.90（Movies −0.76、TV −1.49、Docs **+1.22**、Overall −0.80）。对次优 BaSSL-head 的领先幅度由 +7.99 变为 **+7.19**（Overall），排序结论不变。

---

## 表 4（Arbitration inputs and training regimes）

**Table 4　Arbitration inputs and training regimes.** The score-only and entity-conditioned heads use a2f and a3f with a frozen backbone and a2 and a3 under joint training. Each gain compares the two configurations within its column. CIs are paired over seeds.

|  | In-domain macro-AP (%) | | Transfer pooled AP (%) | |
|---|:--:|:--:|:--:|:--:|
| **Arbitration input** | **Frozen** | **Joint** | **Frozen** | **Joint** |
| Visual score and confidence | 44.46 | 42.90 | 27.03 | 27.60 |
| With entity evidence | 46.28 | 44.78 | 27.11 | 27.90 |
| **Entity-conditioned gain (pp)** | **+1.82** | **+1.88** | **+0.08** | **+0.30** |
| Paired 95% CI (pp) | [0.82, 2.82] | [−0.92, 4.69] | [−0.02, 0.18] | [−1.76, 2.36] |

逐 seed：
- 域内 Frozen：a2f 43.38 / 44.89 / 45.11｜a3f 45.08 / 46.38 / 47.38
- 域内 Joint：a2 42.31 / 42.72 / 43.67｜a3 44.22 / 45.72 / 44.41
- 跨界 Frozen：27.03（a2f，对齐重训与旧值逐位一致）｜a3f 27.07 / 26.93 / 27.33
- 跨界 Joint：27.60（a2，不读证据故不变）｜a3 27.42 / 28.25 / 28.03

**与原稿的差异（4 处）**：

| 格 | 原稿 | 现在 | 说明 |
|---|---|---|---|
| 域内 Joint·a3 | 44.54 | **44.78** | 对齐重评 |
| 域内 gain·Joint | +1.64 | **+1.88** | 44.78 − 42.90 |
| 跨界 Frozen·a3f | 27.58 | **27.11** | 对齐重训 |
| 跨界 gain·Frozen | +0.55 | **+0.08** | CI 由显著变跨 0 |
| 跨界 Joint·a3 | 28.70 | **27.90** | 对齐重训 |
| 跨界 gain·Joint | +1.10 | **+0.30** | CI 跨 0 |
| 域内 CI·Frozen | —（原稿留空） | **[0.82, 2.82]** | a2f 逐 seed 已补齐，可填 |

**唯一需要改措辞的地方**：原稿"冻结证据增益跨域 +0.55 [0.07,1.03] 显著"这一句失效（新值 +0.08，CI [−0.02,0.18] 跨 0）。域内 +1.82 [+0.82,+2.82] 仍不跨 0，**这是全表唯一可以写"显著"的一格**。Joint 列 +1.88 逐 seed 差值 1.91 / 3.00 / 0.74 全为正但 CI 跨 0，只能写"一致为正的趋势"。

---

## 表 7（Score reduction gaps by visual-score bin）

**Table 7　Score reduction gaps by visual-score bin on val80.** FP and TP denote false and true positives at a visual decision threshold of 0.5. Counts cover candidate-seed observations. Reduction is the visual score minus the boundary score. The gap subtracts the mean TP reduction from the mean FP reduction within each seed and then averages across seeds.

| Visual score | FP count | TP count | a2f gap | a3f gap |
|---|---:|---:|---:|---:|
| [0.5, 0.6) | 324 | 61 | +0.002 | +0.019 |
| [0.6, 0.7) | 348 | 60 | −0.001 | +0.029 |
| [0.7, 0.8) | 419 | 77 | +0.001 | +0.047 |
| [0.8, 0.9) | 491 | 127 | −0.000 | +0.049 |
| [0.9, 1.0] | 994 | 589 | +0.008 | +0.022 |

gap 的逐 seed 标准差（df=2）：
- a2f：±0.002 / ±0.001 / ±0.001 / ±0.001 / ±0.012
- a3f：±0.008 / ±0.001 / ±0.017 / ±0.026 / ±0.021

**口径校验**：同一脚本在归档旧预测上重算，逐格复现原稿（FP 324/348/419/491/994、a2f +0.006/−0.003/−0.001/−0.007/+0.007、a3f +0.010/+0.012/+0.019/+0.021/+0.014），说明脚本与论文口径同源，换的只是对齐口径的 valpV。

**与原稿的差异（结论方向变强）**：

- a3f gap 由 0.010–0.021 抬到 **0.019–0.049**，几乎翻倍；a2f 对照被压到 **−0.000 ~ +0.008**（近似 0，符合"无证据头≈恒等"的预期）。
- 峰值位置从 [0.8,0.9) 的 0.021 移到 **0.049**，且 0.6–0.7 桶由 0.012 → 0.029，**"证据在中等置信区拉开 FP/TP 排序"这一叙事比原稿更清楚**。
- TP 计数第 1 桶 60 → **61**：对齐后有一个候选的骨干分数跨过 0.5，属窗口平移带来的正常一例变化；FP 计数完全不变。
- 第 4 桶 a2f 值 −0.000 实为 **−0.0003**，按原稿三位小数呈现。
