# 口径核实：Table 7 的 gap 与 Figure 4 曲线「数值对不上」

**核实日期**：2026-12-04
**触发**：用户发现 Table 7 的 `a2f gap / a3f gap` 与 Figure 4 四条曲线读出的 FP−TP 间距对不上（尤其 a2f 中间桶符号相反）。
**数据源**：仓库内 `frozen_results/v6_{a3f,a2f}_seed{0,1,2}_valpV.npz`（冻结预测，未重训；原服务器 `outputs/stage6/` 已归档至此）。
**一键复算**：`python scripts/recompute_paper_numbers.py`。
`__pF` = 骨干视觉分 $p_V$；`__pV` = 仲裁后 $p_{final}$；`__L` = 标签。
a3f / a2f 逐 seed 逐候选 `__pF` / `__L` 完全一致（已断言），故严格配对。

---

## 一、结论（哪个值是对的）

> **Table 7 是对的，应保留。Figure 4 曲线误用了另一种口径，已按 Table 7 统一重画。**

两个数**都没有算错**，错在**口径混用**：

| | 定义 | 出处 |
|---|---|---|
| **per-seed**（正确口径） | 每个 seed 内先算 mean(FP reduction) − mean(TP reduction)，再对 3 个 seed **等权平均** | **Table 7** caption、正文 4.4.4、`补充实验_20261128_a2f_fair/分桶统计_数值表.md` 的 sep 列、英文稿 §4 正文 |
| **pooled**（误用口径） | 3 个 seed 的全部候选**合并**后算均值，再相减 | 旧版 Figure 4 曲线、旧 Figure 4 caption "pooled across candidate–seed observations" |

判定依据（为什么以 Table 7 为准）：
1. **论文既定口径**：Table 7 caption 明写 "within each seed and then averages across seeds"；正文 4.4.4 的 sep（+0.021 vs −0.007、加权 +0.016 vs +0.003）、分桶统计表全部基于 per-seed。
2. **当初刻意选 per-seed**：`分桶统计_置信度调制.py` 注释明确写了——翻转率/合并量受 seed 间整体分数平移污染，「3 seed 直接取均值会得出 33.3% 这类无意义数字」，故有意采用 within-seed-then-average。
3. **pooled 在本数据上失真**：各 seed 桶内样本数差 2–3 倍（如 0.9–1.0 桶 FP：seed0=294 / seed1=245 / seed2=455），且 a2f 的 seed2 有整体分数平移；合并后被大 seed 主导，把 a2f 中间桶的 gap 符号都带反。

---

## 二、两种口径完整对照（独立重算，非硬编码）

`reduction = p_V − p_final`（正 = 被压低）；`gap = mean(FP red) − mean(TP red)`。
Figure 4 纵轴 `Δ = p_final − p_V = −reduction`，故 **曲线间距 Δ_TP − Δ_FP 应等于 gap**。

| 桶 | Table 7 a3f | Table 7 a2f | per-seed a3f | per-seed a2f | **pooled a3f（旧图）** | **pooled a2f（旧图）** |
|---|--:|--:|--:|--:|--:|--:|
| [0.5,0.6) | +0.010 | +0.006 | +0.0096 | +0.0062 | +0.0086 | +0.0134 |
| [0.6,0.7) | +0.012 | −0.003 | +0.0117 | −0.0033 | +0.0251 | **+0.0232** |
| [0.7,0.8) | +0.019 | −0.001 | +0.0192 | −0.0005 | +0.0339 | **+0.0363** |
| [0.8,0.9) | +0.021 | −0.007 | +0.0210 | −0.0065 | +0.0314 | **+0.0105** |
| [0.9,1.0] | +0.014 | +0.007 | +0.0139 | +0.0074 | +0.0184 | +0.0106 |

- per-seed 列四舍五入到 3 位 **逐项等于 Table 7**（✓）。
- pooled 列不仅数值差 1–3 倍，**a2f 中间三桶连符号都反了**（Table 7 为负，旧图为正）——这正是用户看到的「对不上」。
- FP/TP count（324/60、348/60、419/77、491/127、994/589）两口径一致，与 Table 7 相同，无需改。

### 交叉验证：正文数字也在 per-seed 口径上
- 0.8–1.0 两桶按 FP count 加权 gap：a3f = **+0.0162**、a2f = **+0.0028** ≈ 英文稿正文 "0.016 / 0.003" ✓
- 极自信区 1485 个 FP、69.9% 降分、0.5% 翻转、加权 sep +0.016/+0.003：均出自 per-seed 分桶统计表 ✓
- （注：若把 3 seed 直接汇总算，降分率/翻转率会变成 72.6% / 0.74%，那是第三种口径，正文未采用，不必改。）

---

## 三、改了什么（已全部重渲染并校验）

**统一到 per-seed 口径**。新的 Δ = p_final − p_V（per-seed mean over 3 seeds）：

| | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-1.0 |
|---|--:|--:|--:|--:|--:|
| a3f_fp | −0.0340 | −0.0739 | −0.0922 | −0.0740 | −0.0213 |
| a3f_tp | −0.0244 | −0.0622 | −0.0730 | −0.0530 | −0.0074 |
| a2f_fp | −0.0522 | −0.1161 | −0.1354 | −0.0944 | −0.0173 |
| a2f_tp | −0.0460 | −0.1194 | −0.1360 | −0.1009 | −0.0099 |

校验：`Δ_TP − Δ_FP` 逐项 = `[+0.010,+0.012,+0.019,+0.021,+0.014]` (a3f)、`[+0.006,−0.003,−0.001,−0.007,+0.007]` (a2f) —— 与 Table 7 **全 MATCH**（舍入 ±0.001）。

改动文件：
- 脚本（4 个）：`画_Figure4_过程可视化.py`、`画_Figure4b_右图独立_菱形marker.py`、`导出_Figure4_drawio.py`、`导出_Figure4b_drawio.py` —— 数据 + 口径注释/图内文字全部改为 per-seed。
- 出图（6 个）：`Figure4_过程可视化.{png,svg,drawio}`、`Figure4b_右图独立_菱形marker.{png,svg,drawio}`。
- 图内文字同步：`per-seed mean over 3 seeds`；底部图注加 "FP−TP gap = Table 7 gap"。
- 备份预览 `仓库备份_UNO_Paper_Release/figures_预览/figures/{paper_figures,plotting_scripts,ablation_reports/E_定性可视化}/` 已同步。
- 形状编码不变：红=a3f 圆、蓝=a2f 三角（主图/主 drawio）/ 菱形（独立版）；SVG/XML 有效、无重复 ID、帧图仍内嵌。

**形态变化（符合正文叙事）**：改完后红色 a3f 的 FP 实线明显低于 TP 虚线（gap 全正），蓝色 a2f 两条几乎重合/交叉（gap ≈ 0 或负）——直观支撑正文「a3f 拉开 FP/TP 排序、a2f 几乎不拉开」。旧 pooled 图里 a2f 也呈明显正 gap，与 Table 7/正文冲突。

---

## 四、英文稿 caption 需同步修正（重要，尚未代改）

用户截图的两处 caption 口径声明不一致，是矛盾的根源。图已改为 per-seed，**Figure 4 caption 必须同步改**，否则文字仍与图/表冲突：

**Table 7 caption —— 保持不变（本来就对）**
> Table 7. Score reduction gaps by visual-score bin on val80. FP and TP denote false and true positives at a visual decision threshold of 0.5. Counts cover candidate–seed observations. Reduction is the visual score minus the final score. The gap subtracts the mean TP reduction from the mean FP reduction within each seed and then averages across seeds.

**Figure 4 caption —— 把 "pooled across candidate–seed observations" 改为 per-seed 表述**
- 原文：
  > Curves show the mean final score minus the visual score for a3f and a2f by ground-truth label, **pooled across candidate–seed observations**. Shading marks the two highest visual-score bins.
- 建议改为：
  > Curves show the mean final score minus the visual score for a3f and a2f by ground-truth label, **computed within each seed and then averaged across the three seeds (the same convention as Table 7)**; the FP–TP curve gap equals the reduction gap in Table 7. Shading marks the two highest visual-score bins.

正文 §4 "Class-specific score corrections..." 段落（含 0.016 / 0.003、69.9% / 0.5%）**无需改动**，本来就是 per-seed 口径。

英文稿位置：`/Users/sunxinxin/Desktop/小论文/整理6.docx`（及 `12月3日第七版_20261203173759.pdf` 等版本）。**未擅自代改桌面 docx**（个人文件、多版本，需用户指定定稿文件后再改）。
