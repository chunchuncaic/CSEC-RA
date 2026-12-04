# Checkpoints — 权重与实验产物

本目录随仓库提供**全部权重与实验产物**（2026-12-05 起，不再是「只登记清单」）。

## 1. 权重清单

| 路径 | 大小 | 用途 |
|---|---|---|
| `main/uno_baseline_epoch4.pth` | 1.2 GiB | **复现必需**：UNO 骨干，原工程链路 `opt_v28_stage3_1_relation_audit.py:42`（完整版留存）引用，由原始视频产生基础镜头分数 `p_V` |
| `main/uno_baseline_snapshot.pth` | 1.2 GiB | 训练快照，代码中无加载点（存档） |
| `main/new_uno_32000/diagnostic_step_32000.pth` | 1.2 GiB | 诊断存档，代码中无加载点 |
| `oof/` | 1.5 GiB | 633 个 `opt_v7 ~ opt_v27` 的 OOF / 消融 checkpoint（`best.pth` / `best_res.pth` / `stores.pkl` / `report.json`），复现消融表中间过程用 |

> 判定依据：主链脚本只引用 `uno_baseline_epoch4.pth`；其余文件为调参迭代记录，
> 按「全部权重随仓库」的要求保留以便审计，但不属于复现论文主结果的最小集合。

## 2. 上传 GitHub 的分发方式（重要）

GitHub **单文件硬上限 100 MB**，3 个主权重各 1.2 GiB，不能直接 `git push`；Git LFS
免费配额（1 GiB 存储/月带宽）也不够。可行方案：

- **方式 A（推荐）：GitHub Release 附件**——单文件上限 2 GiB，免费。把
  `checkpoints/main/*.pth` 逐个（或打成 tar.gz 后）挂到 Release，然后把
  `checkpoints/download_weights.sh` 里的下载地址补上。
- **方式 B：网盘 / OneDrive**——README 写明链接与校验值。

`checkpoints/oof/` 内文件均 <100 MB，可正常 `git push`；
但建议打包成 tar.gz 再传，文件数太多时 git 会很慢。各 `frozen_results/opt_v*`
历史输出不在本仓库，仅在本地完整版留存。

## 3. 复现论文数字其实不需要这些权重

论文主表（a3f 域内 **45.44**）、Table 7、Figure 4 全部由**冻结产物**复现，
这些文件已随本仓库入库：

| 文件 | 大小 | 作用 |
|---|---|---|
| `frozen_results/final_score_frozen.npy` | 71 KB | 旧 v6 流水线冻结分数，仅溯源用 |
| `frozen_results/frozen_eval_v6.json` | 2.4 KB | 冻结评测指标（AP 0.4354 属旧 test 协议，非主结果） |
| `frozen_results/frozen_config.json` | 667 B | 冻结配置（seed / 阈值 / 口径） |
| `frozen_results/track_evidence_reid_v2.npz` | 31 MB | **六维实体证据表**（OED + DINOv2 输出） |
| `frozen_results/v6_{a3f,a2f}_seed{0,1,2}_valpV.npz` | 6 × 171 KB | **主结果 45.44 的来源**（3 个 a3f）；6 个一起复算 Table 7 / Figure 4 |
| `data_splits/split_full_750_80_170.json` | — | **val80 划分**（750 训练 / 80 验证 / 170 测试） |

一键复算：`python scripts/recompute_paper_numbers.py`（只读冻结预测，输出 45.44%）。
完整步骤见 `docs/REPRODUCE.md`，其中「复算」与「重新训练」两条路径已分开写。

## 4. 重训链路的诚实边界

从原始视频**重新跑完整前向链路**还需要服务器上的中间产物与上游脚本，
本仓库暂未包含（脚本与历史输出仅在本地完整版留存）：

- `outputs_stage1/opt_v28_stage4/clip_feats/`（逐视频 CLIP 特征缓存）
- `outputs_stage1/opt_v28_stage5/v6_fuse_seed{0,1,2}.ckpt`（`opt_v6_3_frozen.py`
  的 `BASE_CKPT`，冻结骨干的融合权重）

即：**复算与绘图完全离线闭环**；**重训**需要服务器特征缓存 + 上述 ckpt +
`uno_baseline_epoch4.pth`（已随仓库）。如需对外保证全链路重训，请把 stage4/5
产物一并归档。

## 5. 主结果来源订正（对齐 12.5 定稿）

论文主结果 **45.44% macro-AP** 由 `frozen_results/v6_a3f_seed{0,1,2}_valpV.npz`
（冻结骨干 a3f 的 3 seed 预测）复算。
术语：`a3f` = 冻结骨干（`opt_v6_3_frozen.py --mode a3f`，主结果）；
`a3` = 联合训练（`opt_v6_2_arbit.py --mode a3`，Table 4 的 Joint 列）。两者不可混写。
