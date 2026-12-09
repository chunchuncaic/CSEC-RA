# D 窗口长度敏感性

**针对什么**：ctx 流 BiLSTM 的 W=32 镜头窗口 —— 验证窗口长度选择合理、结果不依赖特定 K。
**在哪跑**：服务器 UNO_Improved。W≠32 时 pair 数据不变、ctx 窗口与位置编码改变 → **需要重训 fuse 骨干**（每 seed ~10min，两阶段）。

| 变体 | 说明 |
|---|---|
| （对照）W=32 | 表1 fuse/a3f 已有，不重跑 |
| W=16 / 24 / 48 | ①fuse 全参重训（mode fuse）→ ②冻结骨干训 a3f（mode a3f） |

半窗换算：HALF_L=(W−1)//2, HALF_R=W//2。

脚本：`D_ablation_window.py --win {16|24|48} --mode {fuse|a3f} --seed S`（a3f 依赖同 W 的 fuse ckpt）
输出：`ablation_v9_stage6/ablW{W}_{mode}_seed{S}.json` + ckpt（注意：D 的 fuse ckpt 是**新产物**，与表1 W=32 权重无关，都在 ablation_v9_stage6/）
预期结论写法：fuse 与 a3f 的增益方向在所有 W 下保持 → 方法对窗口长度鲁棒。
