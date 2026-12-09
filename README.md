# CSEC-RA

Cross-Shot Entity Continuity with Residual Arbitration (CSEC-RA)
— 视频场景边界检测 · 跨镜头实体连续性与残差仲裁

缩写：**C**ross-**S**hot **E**ntity **C**ontinuity with **R**esidual **A**rbitration。

> 本仓库为**最终产出结果版**（2026-12-05 起）：只保留**产出论文结果的代码**
> （5 个 v6 主线训练脚本 + 一键复算 + 模型定义）、复现必需冻结产物，
> 以及**最终权重**（UNO 骨干 + aligned 12 个 ckpt）。
> 中间调试 / 试跑 / 历史版本脚本与历史输出**不在本仓库**，仅在本地完整版
> `CSEC-RA-full/` 留存。`.env` / 密钥 / 原始视频由 `.gitignore` 排除，不入 git。

**术语对齐定稿**：`a3f` = 冻结骨干（frozen backbone，只训 321 参数仲裁头），是论文
主结果 45.44% macro-AP 的出处；`a3` = 联合训练（joint，两个流 + 融合 + 头一起训），
用于跨域迁移对照；`a2f` = 冻结骨干的纯分数对照；`a2f-fair` = 架构/初始化对齐的
零证据对照。请勿把 `--mode a3` 与 `a3f` 混为一谈。

## 首页导航

| 目录 | 内容 | 状态 |
|---|---|---|
| **`README.md`** | 本文件 | 根目录，直接显示 |
| **`models/`** | DINOv2 / DSGG / temporal 模型定义，含实体证据构建 | 根目录，直接显示 |
| **`scripts/`** | 最终复算入口 `recompute_paper_numbers.py` | 根目录，直接显示 |
| `util/` `configs/` `__init__.py` | 工具、参数解析、分布式、冻结配置 | 根目录 |
| `datasets/` `data_splits/` | 数据读取代码 + **val80 划分** | 根目录 |
| `experiments/` | 产出论文结果的 5 个 v6 主线训练脚本 | 仅最终代码 |
| `checkpoints/` | **仅最终权重**（UNO 骨干 + aligned 12 个 ckpt，约 1.5 GiB）+ 分发说明 | 调试权重已移除，>100 MB 走 Release |
| `frozen_results/` | 12 个复现必需冻结产物（六维证据、valpV、主结果）+ **`aligned/` 对齐版产物** | 仅最终结果 |
| `docs/` | 复现文档 + **`docs/aligned/` 对齐版说明** | 保留 |

> **实体证据锚点对齐版（aligned，2026-12-08）**：预测切点由 `ENDS[c+1]` 改为证据锚点
> `ENDS[c]`、窗口居中，模型结构 / 超参 / 训练逻辑未动；九个表全部按新口径真跑重算。
> 核心代码在 `experiments/aligned/` + `scripts/aligned/`，冻结产物在
> `frozen_results/aligned/`，离线复算命令与口径见 **`docs/aligned/README.md`**。
> 消融 / 评测 / 调试脚本、全部 aligned ckpt 仅在本地完整版 `CSEC-RA-full/` 留存。

`.env.example` **只含占位值**；LICENSE 为适用于本发布代码的 MIT。

## 环境安装

```bash
conda create -n csec-ra python=3.10 -y && conda activate csec-ra
pip install -r requirements.txt
cp .env.example .env      # 按本机路径填写；.env 已被 .gitignore 排除
```

## 复现论文数字（无需权重 / 数据集本体）

> 本仓库**只保留最终产出结果的代码**。OED / DINOv2 六维证据构建链、v6 冻结协议
> 历史脚本、各版本消融试跑脚本等**中间过程代码**均已移出，仅在本地完整版
> `CSEC-RA-full/` 留存；其**最终结果**（`track_evidence_reid_v2.npz`、6 个 valpV、
> `frozen_config.json`）已冻结入库，字段与算法口径见 `docs/EVIDENCE_6D.md`。

> 本仓库**只保留最终产出结果的代码**。OED / DINOv2 六维证据构建链、v6 冻结协议
> 历史脚本、各版本消融试跑脚本等**中间过程代码**均已移出，仅在本地完整版
> `CSEC-RA-full/` 留存；其**最终结果**（`track_evidence_reid_v2.npz`、6 个 valpV、
> `frozen_config.json`）已冻结入库，字段与算法口径见 `docs/EVIDENCE_6D.md`。

最容易漏的一步是 **OED 与 DINOv2 的输出如何转成六维实体证据**：
输入格式、脚本链、配置与 `ev ∈ R^6` 的组装代码全部写在 **`docs/EVIDENCE_6D.md`**。

```bash
# 主结果 45.44% macro-AP + Table 7 gap + Figure 4 数值（只读冻结预测，一条命令全算）
python scripts/recompute_paper_numbers.py
```

`recompute_paper_numbers.py` 只依赖 numpy，从 3 个
`frozen_results/v6_a3f_seed{0,1,2}_valpV.npz` 按「逐视频 AP → 80 视频平均 →
3 seed 等权平均」算出 **45.44%**，并从 6 个 valpV 复算 Table 7 的 per-seed gap
与 Figure 4 的 Δ 曲线，逐项与定稿数值一致。

> ⚠️ 不要读 `frozen_results/frozen_eval_v6.json` 里的 `test_eval/frozen/AP = 0.4354`
> （43.54%）作为主结果——那是**旧 test 协议**的冻结评测，不是论文定稿的
> val80 冻结骨干 macro-AP。该文件仅用于旧流水线溯源。

| 目标 | 文件 |
|---|---|
| **主结果 45.44** | `frozen_results/v6_a3f_seed{0,1,2}_valpV.npz`（经 `scripts/recompute_paper_numbers.py`） |
| Table 7 / Figure 4 | `frozen_results/v6_{a3f,a2f}_seed{0,1,2}_valpV.npz` |
| 六维证据 | `frozen_results/track_evidence_reid_v2.npz` |
| val80 划分 | `data_splits/split_full_750_80_170.json` |
| 口径说明 | `docs/口径核实_Table7与Figure4.md` |

**口径**：Table 7 / Figure 4 为 **per-seed**（seed 内算差，再 3 seed 平均），勿与 pooled
混用。Figure 4 的 `Δ_TP − Δ_FP` 数值逐项等于 Table 7 的 reduction gap。

从原始数据重新训练的完整步骤（需要 1.2 GiB 主权重与数据集本体）见
**`docs/REPRODUCE.md`**，与上面的「复算」路径分开写。

## 数据集与权重

- **原始视频 / 受限标注**：`moviechat-sseg-retry1` 等 4 个数据集（约 400 GiB）与
  `ag_train_excluding_dev.json` 等标注索引受数据使用协议约束，不随代码分发；
  由作者按申请提供，路径通过 `.env` 的 `DATA_ROOT` 挂载（模板见 `.env.example`）。
  `data_splits/` 只含论文实际使用的 val80 划分 json（`uno_32000` 等中间索引仅在完整版留存）。
- **权重：只随仓库提供最终权重**。`checkpoints/main/uno_baseline_epoch4.pth`（重训必需，
  1.2 GiB）+ `checkpoints/aligned/` 下 12 个 aligned ckpt（域内 a2f/a3f、跨域 a3/a3f 各 3 seed，
  16~49 MB）。中间调试权重（oof 633 个、snapshot、diagnostic）已移除，完整版 `CSEC-RA-full/`
  仍逐字节留存。`uno_baseline_epoch4.pth` **不能走普通 `git push`**（GitHub 单文件硬上限 100 MB），
  需挂 GitHub Release 附件（单文件 ≤2 GiB）或网盘分发，见 `checkpoints/README.md` §3。
- **重训链路的中间产物**：`outputs_stage1/opt_v28_stage4/clip_feats/` 特征缓存与
  `opt_v28_stage5/v6_fuse_seed{0,1,2}.ckpt` 在服务器，暂未归档；
  **数值复算完全离线闭环**，重训需先补齐这两类产物。

## 上传 GitHub 前请注意

1. **单文件大小**：
   - `frozen_results/track_evidence_reid_v2.npz`（31.43 MiB）超过 GitHub **网页端单文件
     25 MiB** 限制，请用命令行 `git push` 或 **GitHub Desktop** 推送。
   - `checkpoints/main/` 下 3 个权重各 **1.2 GiB**，超过 GitHub 单文件硬上限
     **100 MB**，普通 `git push` / 网页 / Git LFS 免费配额都不可行。请发布到
     **GitHub Release 附件**（单文件 ≤2 GiB，免费），再把地址补进
     `checkpoints/download_weights.sh`；或用网盘并在 README 写明链接与校验值。
## 安全

仓库内**不含任何真实 `.env`、密钥或证书**；`.gitignore` 排除密钥类、原始视频、
缓存与 `__pycache__`，并白名单放行 `checkpoints/`（最终权重）、`frozen_results/`
（复现必需产物）、`data_splits/`（val80 划分）。

## License

MIT，见 [LICENSE](LICENSE)。
