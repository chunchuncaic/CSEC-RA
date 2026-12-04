# E 定性可视化

**针对什么**：val80 上代表性视频的预测行为 —— 直观展示证据模块在哪些场景起作用。
**数据来源**（全部已落盘，无需重新推理）：
- 预测概率：`opt_v28_stage5/v6_{fuse,a2f,a3f}_seed{S}_valpV.npz`（每视频 pV/L）
- 基线预测：`opt_v28_stage5/v6_bassl_*` 等 valpV（若缺，用 bassl-head 复现行）
- 证据表：`opt_v28_stage3_25/track_evidence_reid_v2.npz`（每候选 6 维证据 + miss）
- shot 边界/镜头表：`moviechat_shotfeat_v6/train/{vid}.pkl`

## 实际产物（2026-11-24 已生成）

脚本 `E_qualitative.py`（服务器上 `/root/t2/ablation/E_qualitative.py`），自动选片规则：
3 seed 平均 pV → 逐视频 AP → 按 Δ=AP(a3f)−AP(fuse) 选 gain_top1/2、loss_top1、median，各片长度限制 40~220 shots。

| 角色 | 视频 | Δ(证据增益) | 说明 |
|---|---|---|---|
| gain_top1 | QWF-14 | +0.120 | 证据帮助成功（AP 0.472 vs 0.352，BaSSL 0.169） |
| gain_top2 | 40 | +0.114 | 证据帮助成功 |
| loss_top1 | S04E03-1 | −0.002 | 证据无效/轻微负面案例，如实展示 |
| median | WRP-3 | +0.027 | 典型行为 |

每个视频两份图（PNG 预览 + PDF 供论文）：`01_边界对比图/`（a3f/fuse/BaSSL 三条 pV 曲线 + GT 边界 + 0.5 判决线）、`02_证据时间轴/`（6 维证据热图 + 门控 |pV−0.5| 曲线）。图内标签为英文（服务器无中文字体），中文说明在《选片汇总.md》。

## 复现

```bash
cd /root/t2/ablation
/root/miniconda3/bin/python E_qualitative.py
# 产物在 /root/t2/ablation/qualitative/
```
