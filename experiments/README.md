# experiments — 产出论文最终结果的训练入口

本仓库**只保留产出论文结果的 5 个 v6 主线脚本** + **`aligned/` 对齐版核心脚本
（证据构建、a3f/a3 对齐训练）**。中间调试 / 试跑 / 历史版本
脚本（`opt_v28_stage3_*`、`diag_*`、`check_*`、`_probe_*`、`opt_v7~v27` 等约 285 个）
与历史输出**不在本仓库**，仅在本地完整版 `CSEC-RA-full/experiments/` 留存。

> **`aligned/`（实体证据锚点对齐版，2026-12-08）**：切点 `ENDS[c]`、窗口居中，
> 五个核心脚本（两个证据构建 + 两个对齐训练 + 数据管线参考）。消融脚本
> （A/B/C/W_ablation_al.py）只在完整版。复算入口在 `../scripts/aligned/`，
> 口径与命令见 `../docs/aligned/README.md`。

## 保留的 5 个脚本

| 脚本 | 作用 | 命令 |
|---|---|---|
| `opt_v6_1_fuse.py` | v6 基座（pair 配对流 + ctx BiLSTM 融合），a3f 加载并冻结它 | 内部上游 |
| `opt_v6_2_arbit.py` | **a3 联合训练**（对照，非主结果）：两流 + 融合 + 仲裁头一起优化，对应 Table 4 的 Joint 列 | `--mode a3 --seed 0` |
| `opt_v6_3_frozen.py` | **论文主结果 a3f**（冻结骨干）：`freeze_base()` 冻结 v6 fuse 基座，只训 321 参数仲裁头，产出 `v6_a3f_seed{S}_valpV.npz` | `--mode a3f --seed {0,1,2}` |
| `opt_v6_3_frozen_a2f_fair.py` | 架构 / 初始化对齐 a3f 的零证据对照 `a2f-fair` | `--mode a2f_fair --seed {0,1,2}` |
| `opt_v6_4_bassl_head.py` | BaSSL head 协议对照 | 见脚本内参数 |

> 术语：`a3f` = 冻结骨干 = 论文主结果 45.44%；`a3` = 联合训练 = 对照。
> 两者是**不同脚本、不同训练配置**，不可混写。

## 复算（无需权重 / 数据 / GPU）

```bash
python scripts/recompute_paper_numbers.py        # 45.44% + Table 7 + Figure 4，一条命令
python figures/plotting_scripts/画_Figure4b_右图独立_菱形marker.py   # 重渲染 Figure 4b
```

## 训练（需要数据与权重，见 docs/REPRODUCE.md 路径 B）

```bash
# 论文主结果（冻结骨干 a3f）
PYTHONPATH=. python experiments/opt_v6_3_frozen.py --mode a3f --seed 0
# 联合训练对照（a3）
PYTHONPATH=. python experiments/opt_v6_2_arbit.py --mode a3 --seed 0
```

原工程脚本内的服务器绝对路径需按 `.env.example` 的 `DATA_ROOT` / `CKPT_DIR` 替换。
`opt_v6_3_frozen.py` 的 `BASE_CKPT`（`v6_fuse_seed{S}.ckpt`）与 `clip_feats` 特征缓存
在服务器上，重训前需先归档，详见 `docs/REPRODUCE.md`「路径 B」。
