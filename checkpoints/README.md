# Checkpoints — 最终权重

本目录**只保留最终权重**（2026-12-09 清理）：aligned 新模型 12 个 + UNO 骨干 1 个。
中间调试权重（`oof/` 633 个、`uno_baseline_snapshot.pth`、`diagnostic_step_32000.pth`）
已移出，**完整版 `CSEC-RA-full/checkpoints/` 仍逐字节保留全部**，需要时可从那里取回。

## 1. 权重清单（全部为最终权重）

| 路径 | 大小 | 用途 |
|---|---|---|
| `main/uno_baseline_epoch4.pth` | 1.2 GiB | **重训必需**：UNO 骨干，主链脚本 `opt_v28_stage3_1_relation_audit.py:42`（完整版留存）引用，由原始视频产生基础镜头分数 `p_V` |
| `aligned/indomain/v6_a2f_aligned_seed{0,1,2}.ckpt` | 3 × 16 MB | 域内 aligned A2F（无证据对照），表 1/4/7 来源 |
| `aligned/indomain/v6_a3f_aligned_seed{0,1,2}.ckpt` | 3 × 16 MB | 域内 aligned A3F（**主结果**），表 1/4/5/6/8/9 来源 |
| `aligned/cross/mn_a3_aligned_seed{0,1,2}.ckpt` | 3 × 49 MB | 跨域 aligned A3 Joint，表 2/4 跨域来源 |
| `aligned/cross/mn_a3f_aligned_seed{0,1,2}.ckpt` | 3 × 16 MB | 跨域 aligned A3F，表 2/4 跨域来源 |

> 合计 13 个权重 / 约 1.5 GiB。aligned 权重为**实体证据锚点对齐口径**
> （`cutf = ENDS[c]`，窗口以切点居中）真跑产出，与论文九表数值一一对应。

## 2. 已移除的中间调试权重（仅在完整版留存）

| 路径 | 数量 | 体积 | 性质 |
|---|---:|---:|---|
| `oof/`（`opt_v7 ~ opt_v27`、`fold*`、`ckpt_*`） | 633 | 1.5 GiB | 调参迭代 / 消融试跑 checkpoint |
| `main/uno_baseline_snapshot.pth` | 1 | 1.2 GiB | 训练快照，代码无加载点 |
| `main/new_uno_32000/diagnostic_step_32000.pth` | 1 | 1.2 GiB | 诊断存档，代码无加载点 |

判定依据：主链脚本只引用 `uno_baseline_epoch4.pth`；上述文件为调参迭代记录，
不产出论文任何最终数字。完整版 `CSEC-RA-full/checkpoints/` 内容与清理前逐字节一致，
已 trash 到废纸篓的文件也可恢复。

## 3. 上传 GitHub 的分发方式（重要）

GitHub **单文件硬上限 100 MB**，`uno_baseline_epoch4.pth`（1.2 GiB）不能直接 `git push`；
Git LFS 免费配额（1 GiB 存储/月带宽）也不够。可行方案：

- **方式 A（推荐）：GitHub Release 附件**——单文件上限 2 GiB，免费。把
  `checkpoints/main/uno_baseline_epoch4.pth` 挂到 Release，然后把
  `checkpoints/download_weights.sh` 里的下载地址补上。
- **方式 B：网盘 / OneDrive**——README 写明链接与校验值。

`aligned/` 下 12 个 ckpt 均 <100 MB（16 MB / 49 MB），可正常 `git push`。

## 4. 复算论文数字不需要任何权重

九表数字全部由 `frozen_results/aligned/` 的**冻结产物**（valpV + json + 证据 npz）复现，
已随仓库入库，离线闭环。复算入口见 `scripts/aligned/README.md`，
完整步骤见 `docs/REPRODUCE.md`。权重仅用于**重新训练**。

## 5. 重训链路的诚实边界

从原始视频**重新跑完整前向链路**还需要上游特征缓存与基座 ckpt：

- `outputs_stage1/opt_v28_stage4/clip_feats/`（逐视频 CLIP 特征缓存，本地 `local_run/`）
- `v6_fuse_seed{0,1,2}.ckpt`（冻结骨干的融合基座，本地 `local_run/ckpt/`，未随仓库）

即：**复算与绘图完全离线闭环**；**重训**需额外补齐上述两项。
如需对外保证全链路重训，请把它们一并归档。

## 6. 主结果口径（对齐 aligned 定稿）

论文主表 **46.28±1.15 macro-AP**（表 1 Ours）由
`frozen_results/aligned/v6_a3f_aligned_seed{0,1,2}_valpV.npz` 复算。
术语：`a3f` = 冻结骨干（表 1/4/5/6/8/9 主结果）；
`a3` = 联合训练（表 4 Joint 列）；`a2f` = 无证据对照。三者不可混写。
