# data_splits — 论文实际使用的划分

| 文件 | 内容 |
|---|---|
| `split_full_750_80_170.json` | **val80 划分**：`train` 750 / `val` 80 / `test` 170 个视频 id，含 `version` / `seed` / `created_at` / `stratify` / `counts` / 各类 `*_type_dist` |

`experiments/opt_v6_2_arbit.py` 等最终产出脚本读取
`split_full_750_80_170.json` 的 `train` / `val` / `test` 字段（val80 授权、test 封存）；
上游构建脚本 `opt_v28_stage3_25a_build.py` 属中间过程，仅在完整版留存。

## 未包含的内容（由 README 提供获取方式）

- **原始视频**：`moviechat-sseg-retry1` 等 4 个数据集本体（约 400 GiB）受数据使用协议
  约束，由作者按申请提供；本机路径通过 `.env` 的 `DATA_ROOT` 挂载（模板见 `.env.example`），不写死服务器绝对路径。
- **受限标注**：`ag_train_excluding_dev.json`（188 MB）等训练标注索引，受数据使用协议约束，
  不随代码分发；完整版本地留存，复现时按 `DATA_ROOT` 挂载。
- **OED 检测结果 / DINOv2 ReID 特征**：上游由 `opt_v28_stage3_9_oed.py` 与
  `opt_v28_stage3_24_reid.py`（中间过程，仅完整版留存）从视频生成；其最终产物
  `frozen_results/track_evidence_reid_v2.npz` 已入库，口径见 `docs/EVIDENCE_6D.md`。
