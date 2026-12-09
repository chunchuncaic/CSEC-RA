# A 证据组件消融

**针对什么**：a3f 仲裁头输入的 6 维实体追踪证据，验证每个证据组件的独立贡献。
**在哪跑**：服务器 UNO_Improved（val80 协议，冻结表1 fuse 骨干，只训仲裁头，每 seed ~30s）。

| 变体 | 含义 | 证据维度 | 验证的问题 |
|---|---|---|---|
| （对照 a3f） | 全量证据 | 6 | 表1 已有，不重跑 |
| no_cont | 去轨迹连续性（cont_all/conf/subj/R） | 2（best_cos+miss） | 增益主要来自轨迹还是外观？ |
| no_reid | 去 ReID 外观（best_cos） | 5 | 外观证据独立贡献？ |
| no_miss | 去 miss 缺失标志 | 5 | 缺失感知编码是否必要？ |
| ev_shuffle | 证据 (v,k) 对齐打乱（置换检验） | 6 | 增益是证据内容还是仲裁头容量？ |
| （对照 a2f） | 无证据纯重校准 | 0 | 表1 已有，不重跑 |

脚本：`A_ablation_evidence.py --variant X --seed S`（S∈0,1,2）
输出：`ablation_v9_stage6/ablA_{variant}_seed{S}.json` + `_valpV.npz`
结论（已按实际结果核实）：ev_shuffle 0.4432±0.0072 回落到 a2f 0.4446±0.0076 水平（差 0.0014，在 1 个 std 内）→ 证据增益确实来自证据内容而非仲裁头容量；no_cont 掉 0.0065 为最大单项贡献，no_reid/no_miss 单独去除无损失（贡献与轨迹连续性证据冗余/耦合）。
