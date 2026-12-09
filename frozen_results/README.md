# frozen_results — 复现必需冻结产物（12 个，全部 <100 MB；仅最终结果）

上传 GitHub 版只保留**复现论文数字所必需**的文件；各版本历史输出
（`opt_v7 ~ opt_v27/`）、标注视频与缓存仅在本地完整版 `CSEC-RA-full/frozen_results/`。

| 文件 | 说明 |
|---|---|
| `final_score_frozen.npy` | 旧 v6 流水线冻结分数，**仅溯源用，不是主结果** |
| `frozen_eval_v6.json` | 冻结评测指标；其中 `test_eval/frozen/AP=0.4354` 属**旧 test 协议**，不是论文主结果 45.44 |
| `frozen_config.json` | 冻结配置：seed、阈值 `m=0.5`、聚类 `c=0.7`、口径 |
| `blockscores.npz` | 镜头级基础分数 |
| `track_evidence_reid_v2.npz` | **六维实体证据表**（`4_cont_all` / `4_cont_conf` / `4_best_cos` / `4_cont_subj` / `4_cont_R` / 缺失指示），由 OED + DINOv2 构建，见 `docs/EVIDENCE_6D.md` |
| `v6_a3f_seed{0,1,2}_valpV.npz` | **主结果 45.44% macro-AP 的来源**：a3f（冻结骨干）3 seed 冻结预测；`{vid}__pF` 骨干分 / `{vid}__pV` 仲裁后 / `{vid}__L` 标签 |
| `v6_a2f_seed{0,1,2}_valpV.npz` | a2f（对照）3 seed 冻结预测，与 a3f 共享冻结基座 |

**口径提醒**：Table 7 与 Figure 4 使用 **per-seed** 口径（seed 内算差，再对 3 seed 等权平均）。
详见 `docs/口径核实_Table7与Figure4.md`。请勿与 pooled 口径混用。

**一键复算**：`python scripts/recompute_paper_numbers.py`（只读这 6 个 valpV，输出 45.44% 主结果 + Table 7 gap + Figure 4 曲线，与定稿逐项一致）。
