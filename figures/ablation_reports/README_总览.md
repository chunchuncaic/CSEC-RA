# 消融与可视化总览（2026-11-24）

**统一对象：表1 域内 MovieChat 750/80/170，val80 评测（预注册协议）**
所有消融都围绕**表1 最终方法 a3f（冻结 fuse 骨干 + 门控证据仲裁头）**展开，3 seed（0/1/2），与表1 同一数据划分（`split_full_750_80_170.json`）、同一特征（`moviechat_shotfeat_v6` + `clip_feats`）、同一评测（val80 macro AP + APt）。

## 方法结构回顾（消融针对的三个部件）

```
CLIP 特征 ──┬─ pair 流 (相邻镜头差分 MLP)      ─┐
            └─ ctx 流  (W=32 BiLSTM 上下文)    ─┤→ logit 融合 l = w_p·lp + w_c·lc + b0
实体追踪证据 (6维, c0.7/m0.5) ──────────────────┘        ↓
                                        软门控仲裁: g=|pV−0.5|
                                        l_final = l + g·arb([pV, g, ev])
```

## 消融矩阵（每个目录针对一个部件）

| 目录 | **针对什么** | 变体 | 对照 | 脚本 | 状态 |
|---|---|---|---|---|---|
| `A_证据组件消融/` | **6 维证据各组件贡献**（轨迹连续性 vs ReID 外观 vs 缺失感知 vs 证据真实性） | no_cont / no_reid / no_miss / ev_shuffle | 表1 a3f（全量6维）、a2f（无证据） | A_ablation_evidence.py | |
| `B_门控机制消融/` | **软门控 g=\|pV−0.5\| 设计必要性** | nogate / hardgate(0.25) / evonly | 表1 a3f（软门控） | B_ablation_gating.py | |
| `C_EV阈值敏感性/` | **证据表聚类超参 c0.7/m0.5 鲁棒性**（换阈值只重算证据列+重训仲裁头，不重训基座） | (0.5,0.5)/(0.7,0.3)/(0.7,0.4)/(0.7,0.6)/(0.7,0.7)/(0.7,0.8) | c0.7/m0.5 = 表1 a3f | C_ablation_ev_threshold.py | |
| `D_窗口长度敏感性/` | **ctx 流 W=32 窗口长度**（需重训 fuse 骨干） | W∈{16,24,48} × fuse+a3f | W=32 = 表1 fuse/a3f | D_ablation_window.py | |
| `E_定性可视化/` | **代表性视频的预测行为**：边界对比图（vs GT vs 基线）+ 证据时间轴 | 3-5 部 val80 视频 | — | 待写 | |

## 权重与输出位置（防混淆）

- **所有消融输出**统一写到服务器 `UNO_Improved/outputs_stage1/ablation_v9_stage6/`，**不污染冻结的 `opt_v28_stage5/`（表1权重目录）**
- A/B/C 加载的基座 = `opt_v28_stage5/v6_fuse_seed{S}.ckpt`（表1 权重，**只读**）
- D 的 fuse 重训权重 = `ablation_v9_stage6/ablW{W}_fuse_seed{S}.ckpt`（新产物，与表1 W=32 权重无关）
- 结果 json/npz 文件名规则：`abl{A|B|C|D}_{变体}_seed{S}.json`

## 运行方式（服务器）

```bash
cd /root/t2/ablation   # 上传位置
# A+B+C 全部快速（每 seed ~30s），顺序跑:
for s in 0 1 2; do
  for v in no_cont no_reid no_miss ev_shuffle; do python A_ablation_evidence.py --variant $v --seed $s; done
  for v in nogate hardgate evonly; do                python B_ablation_gating.py --variant $v --seed $s; done
done
# C:
for s in 0 1 2; do for cm in "0.5 0.5" "0.7 0.3" "0.7 0.4" "0.7 0.6" "0.7 0.7" "0.7 0.8"; do
  set -- $cm; python C_ablation_ev_threshold.py --c $1 --m $2 --seed $s; done; done
# D (每 fuse 训练 ~10min，放 nohup 后台):
for w in 16 24 48; do for s in 0 1 2; do python D_ablation_window.py --win $w --mode fuse --seed $s; done; done
# D 第二阶段 (依赖同W fuse):
for w in 16 24 48; do for s in 0 1 2; do python D_ablation_window.py --win $w --mode a3f --seed $s; done; done
```

## 断点续跑

每个脚本内置跳过逻辑：结果 json 已存在则跳过；ckpt 存在则续训。安全重复执行。
