# CSEC-RA 复现手册

本文分**两条互相独立的路径**，请先选对：

- **路径 A（推荐，默认）**：从仓库内**已保存的冻结预测**复算论文全部数字——
  不需要权重、不需要数据集本体、不需要 GPU，只读 6 个 `valpV.npz`。
- **路径 B**：从原始数据**重新训练**——需要数据集、GPU 与服务器级存储；
  权重已随仓库提供（`checkpoints/main/`），用于验证训练过程本身，不用于核对论文数字。

> 术语（与定稿一致）：
> `a3f` = 冻结骨干 frozen（加载训练好的 v6 fuse 基座并冻结，只训 321 参数仲裁头）
> → **论文主结果 45.44% macro-AP**；
> `a3` = 联合训练 joint（pair/ctx 两流 + 融合参数 + 仲裁头一起优化）
> → 用于 Table 4 的 Joint 列与跨域迁移；
> `a2f` = 冻结骨干的纯分数对照；`a2f-fair` = 架构/初始化对齐的零证据对照。
> **两者是不同训练配置，不要混写。**

---

## 路径 A：复算论文数字（无需权重 / 数据集）

### A.0 环境

```bash
conda create -n csec-ra python=3.10 -y && conda activate csec-ra
pip install -r requirements.txt
```
复算脚本只依赖 `numpy`；重渲染 Figure 4 另需 `matplotlib`。

### A.1 一条命令复算主结果 + Table 7 + Figure 4

```bash
python scripts/recompute_paper_numbers.py
```

只读 `frozen_results/v6_{a3f,a2f}_seed{0,1,2}_valpV.npz`（每文件含
`{vid}__pF` 骨干分 / `{vid}__pV` 仲裁后最终分 / `{vid}__L` 标签），输出：

1. **主结果**：逐视频 AP → 80 个 val 视频等权平均 → 3 seed 等权平均
   = **45.44% macro-AP**（a3f）；对照 a2f = 44.46%。
2. **Table 7**：按骨干分 5 桶，每 seed 内 `mean(FP reduction) − mean(TP reduction)`，
   再 3 seed 等权平均 = a3f `+0.010/+0.012/+0.019/+0.021/+0.014`、
   a2f `+0.006/−0.003/−0.001/−0.007/+0.007`。
3. **Figure 4 曲线**：每桶 `Δ = p_final − p_V` 的 per-seed 均值（8 条数值）。

> ⚠️ `frozen_results/frozen_eval_v6.json` 里 `test_eval/frozen/AP = 0.4354`
> 是**旧 test 协议**（旧版 post-process 流水线）的冻结评测，**不是**论文主结果。
> 定稿主结果口径为 val80 上的冻结骨干 macro-AP，只能由上式算出。

### A.2 重渲染 Figure 4

```bash
python figures/plotting_scripts/画_Figure4b_右图独立_菱形marker.py
```

Figure 4 Panel (b) **独立版**：直接从 `frozen_results/` 现场复算 per-seed Δ，
**不依赖任何电影帧、不依赖服务器路径**，输出到 `figures/paper_figures/`。
红色 a3f 圆形 / 蓝色 a2f 菱形，灰度打印与色弱亦可区分。

`画_Figure4_过程可视化.py` 与 `导出_Figure4_drawio.py` 是双 Panel 版
（Panel a 含 4 张真实电影帧），脚本随仓库提供，公开前请按素材可分享范围核对。

### A.3 口径铁律

- Table 7 / Figure 4 全部为 **per-seed**：seed 内算差，再 3 seed 等权平均。
  各 seed 桶内样本数差 2–3 倍，且 a2f seed2 有整体分数平移，**pooled 会把
  a2f 中间三桶的符号带反**（与 Table 7 冲突）。旧版绘图脚本曾用 pooled，已修正。
- Figure 4 曲线 `Δ_TP − Δ_FP` 逐项等于 Table 7 的 reduction gap。
- 详见 `docs/口径核实_Table7与Figure4.md` 与 `docs/Table7_置信度调制数值表.md`。

### A.4 复算所需文件清单（均在仓库内，均 <100 MB）

| 目标 | 文件 |
|---|---|
| 主结果 45.44 | `frozen_results/v6_a3f_seed{0,1,2}_valpV.npz` |
| Table 7 / Figure 4 | `frozen_results/v6_{a3f,a2f}_seed{0,1,2}_valpV.npz` |
| 六维实体证据 | `frozen_results/track_evidence_reid_v2.npz` |
| val80 划分 | `data_splits/split_full_750_80_170.json`（750 / 80 / 170） |
| 配置 | `configs/frozen_config.json`、`frozen_results/frozen_config.json` |

---

## 路径 B：从原始数据重新训练（需要权重与数据集）

> 仅用于验证训练过程；**论文数字请用路径 A 复算**。
> 下列命令中的路径全部通过 `.env` 的 `DATA_ROOT` / `CKPT_DIR` / `OUTPUT_DIR`
> 指定（模板见 `.env.example`），不写死任何服务器绝对路径。原工程脚本内含
> 服务器侧历史路径，迁移到本机前请先按 `.env.example` 替换为本机路径。

### B.1 数据读取与划分

| 项 | 位置 |
|---|---|
| 数据加载代码 | `datasets/` |
| val80 划分（论文实际使用） | `data_splits/split_full_750_80_170.json`（750 / 80 / 170） |

原始视频与受限标注（`ag_train_excluding_dev.json` 等）由作者按数据使用协议提供，
通过 `DATA_ROOT` 挂载；原工程索引 `docs/INDEX_server.md` 仅在本地完整版留存。

### B.2 冻结协议（勿改动）

冻结评测口径已固化在 `configs/frozen_config.json`（seed、`m=0.5`、`c=0.7`）与
`scripts/recompute_paper_numbers.py` 的复算实现（逐视频 AP → 80 视频平均 → 3 seed
平均）。历史冻结协议脚本 `scripts/frozen/` 属中间过程，不在本仓库，仅存本地完整版。

### B.3 OED + DINOv2 → 六维实体证据（最易漏）

**上游证据构建脚本（`opt_v28_stage3_*` 系列）属中间调试过程，不在本发布版**，
仅在本地完整版 `CSEC-RA-full/experiments/` 留存。本仓库直接提供其**最终产物**
`frozen_results/track_evidence_reid_v2.npz`（31.43 MiB，六列证据），以及消费端
`experiments/opt_v6_2_arbit.py` 组装 `ev ∈ R^6` 的代码。

输入格式、36 类 CATS、`C_TAUS`/`M_TAUS`、六列字段名、`ev_vector()` 代码与
三个常见坑，全部见 `docs/EVIDENCE_6D.md`（该文说明了历史链路口径，用于核对产物）。

**复现论文结果无需重跑 B.3**，直接读冻结产物即可。

### B.4 训练入口（★ a3f 与 a3 是两个不同脚本）

| 配置 | 脚本 | 命令 | 说明 |
|---|---|---|---|
| **a3f 冻结骨干（论文主结果）** | `experiments/opt_v6_3_frozen.py` | `--mode a3f --seed {0,1,2}` | `choices=('a2f','a3f')`；`freeze_base()` 冻结 v6 fuse 基座，只训仲裁头（321 参数）。产出 `v6_a3f_seed{S}_valpV.npz`，即路径 A 的主结果来源 |
| a3 联合训练（对照） | `experiments/opt_v6_2_arbit.py` | `--mode a3 --seed 0` | `choices=('a2','a3')`；pair/ctx/fused/仲裁 4 路 loss 一起优化，对应 Table 4 的 Joint 列 |
| a2f-fair 零证据对照 | `experiments/opt_v6_3_frozen_a2f_fair.py` | `--mode a2f_fair --seed {0,1,2}` | 架构/初始化对齐 a3f，证据通道恒置 0 |

`main.py` / `engine.py` 为训练与评测循环；本仓库 `experiments/` 只保留上表 5 个
**产出论文结果**的 v6 主线脚本。中间调试 / 试跑 / 历史版本脚本与各版本历史输出
（`frozen_results/opt_v7~v27/`、试跑日志）**不在本仓库**，仅在本地完整版留存；
中间调试权重（`checkpoints/oof/` 633 个、snapshot、diagnostic）也已移除，完整版留存。
`checkpoints/` 现只含最终权重：UNO 骨干 + aligned 12 个 ckpt。

> 从零训练需 `CKPT_DIR` 指向 `checkpoints/main/uno_baseline_epoch4.pth`
> （1.2 GiB，已随仓库；GitHub 分发走 Release，见 `checkpoints/README.md` §3）。
> **诚实边界**：完整重训链路还需要服务器上的两类中间产物，仓库暂未归档——
> `outputs_stage1/opt_v28_stage4/clip_feats/` 特征缓存与
> `opt_v28_stage5/v6_fuse_seed{0,1,2}.ckpt`（`opt_v6_3_frozen.py` 的 `BASE_CKPT`）。
> 完整前向链路需要 GPU 与约 400 GiB 原始数据，非复算所需。

---

## 上传 GitHub 前的自检清单

- [ ] `README.md` / `models/` / `scripts/` 显示在仓库首页（根目录，无外层套壳）
- [ ] 方法全称为 `Cross-Shot Entity Continuity with Residual Arbitration (CSEC-RA)`
- [ ] `.env.example` 只含占位值；仓库内无 `.env` / 密钥 / 证书 / 服务器绝对路径
- [ ] `checkpoints/` 只含最终权重（1 个 UNO 骨干 + 12 个 aligned ckpt）；调试权重已移除，
      >100 MB 权重已规划 GitHub Release 分发（见 `checkpoints/README.md` §3）
- [ ] `data_splits/` 含 val80 划分；原始视频 / 受限标注由 README 提供获取方式
- [ ] `frozen_results/` 含六维证据 npz 与 6 个 valpV npz（共 12 个必需产物）
- [ ] `experiments/` 只有 5 个 v6 主线脚本；中间调试 / 历史版本脚本未混入仓库
- [ ] `scripts/` 只有 `recompute_paper_numbers.py`；`scripts/frozen/` 未入库
- [ ] `python scripts/recompute_paper_numbers.py` 输出 **45.44% MATCH**
- [ ] 绘图脚本为 **per-seed** 版本；`Figure4b` 独立版可运行且不依赖电影帧
- [ ] `docs/EVIDENCE_6D.md` 的字段口径与 `frozen_results/track_evidence_reid_v2.npz` 一致
- [ ] `figures/frame_assets/` 与内嵌电影帧的成品图 / `.drawio` 已按素材可分享范围逐张核对
- [ ] **`frozen_results/track_evidence_reid_v2.npz` = 31.43 MiB**，超过网页端
      25 MiB 上传限制 → 使用 `git push` / GitHub Desktop，勿用网页拖拽
- [ ] UNO 主权重（1.2 GiB）超 100 MB 硬上限 → 走 GitHub Release 附件或网盘，
      不走普通 `git push`；aligned 12 个 ckpt（16~49 MB）及其余文件可正常推送
