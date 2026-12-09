# 实体证据锚点对齐版（aligned）— 核心代码与离线复算

本目录是 2026-12-08 完成的「实体证据锚点对齐（aligned）」新口径,相对旧版只改了**预测切点与证据窗口**,模型结构、超参数、训练逻辑一律未动。所有论文表格数值均按新口径真跑重算,不下载、不减算。

## 一、改了什么（三行核心）

旧口径预测切点用 `ENDS[c+1]`,新口径直接对齐到证据锚点 `ENDS[c]`,窗口以切点居中:

```python
cutf  = ENDS[c]                         # 旧: ENDS[c+1]
lo_l  = ENDS[max(0, c - W)]             # 窗口左界
hi_r  = ENDS[min(nS - 1, c + W)]        # 窗口右界
```

影响范围:凡读取实体证据的变体(a3 / a3f / 表5证据组件 / 表6门控 / 表8阈值 / 表9窗口)。**不读证据的 a2 / a2f / fuse / ensemble 不受影响,沿用旧值**(用户已确认)。

## 二、目录内容（轻量版 = 核心 + 复算）

| 位置 | 文件 | 作用 |
|---|---|---|
| `experiments/aligned/` | `t2_evbuild_aligned.py` | 训练侧证据表重建(域内 val) |
| | `t2_evbuild_test170_aligned.py` | 目标域 test170 证据表重建(跨域) |
| | `opt_v6_3_frozen_aligned_local.py` | a3f 冻结仲裁头训练/数据管线参考 |
| | `t2_v63f_aligned_local.py` | a3f 冻结对齐训练(主权重产出) |
| | `t2_v62_aligned_local.py` | a3 Joint 对齐训练 |
| `scripts/aligned/` | `eval_indomain_a3.py` | 域内协议A 只评测入口(a2/a2f/a3/a3f) |
| | `table1_metrics.py` / `metrics4.py` | 表1 四指标复算(逐 seed) |
| | `t7_bins_aligned.py` | 表7 FP/TP 分箱 gap 复算 |
| | `recompute_abl_tables.py` | **表5/6/8/9 一键复算(含 paired CI,自动对账论文)** |
| | `recompute_cross_tables.py` | **表2/表4 一键复算(域内+跨域,自动对账论文)** |
| `frozen_results/aligned/` | `v6_{a2f,a3f}_aligned_seed{0,1,2}_valpV.npz` | 域内冻结预测(协议A,表1/4/5/6/8/9) |
| | `mn_{a3,a3f}_aligned_seed{0,1,2}_valpV.npz` | MovieNet 协议B 训练自存(192 key);**不用于表2/4复算**,仅存档 |
| | `track_evidence_reid_v2_aligned.npz` | 对齐后证据表(31 MiB) |
| | `track_evidence_reid_v2_test_aligned.npz` | 跨域测试证据表 |
| | `t7_bins_aligned.json` | 表7 gap 结果 |
| | `abl_out/` (98 文件,5.6 MiB) | **表5/6/8/9 消融冻结预测**:ablA/B/C_{variant}_seed{0,1,2}_valpV.npz + json,ablW{16,24,48}_a3f_* |
| | `abl_out/fuse_baseline/` (12 json) | 表9 fuse 列:W16/24/48 归档 + W32 主表 fuse 基线 |
| | `cross_domain/` (7 文件) | **表2/4 跨域冻结结果**:cross_domain_metrics.json(三类型×三seed×各方法) + domain_seed_metrics.json(域内a2/a3) + 2份原始json溯源 + dom_a2_seed*.json |
| `docs/aligned/` | 九个表的 md/tex 版式 + 图4改值说明 | 论文可贴版式 |

消融/跨域**训练与评测**脚本(A/B/C/W、`t2_eval1000`)、全部 ckpt、图4 drawio **仅在本地完整版 `CSEC-RA-full/` 留存**;但九个表的**冻结产物+复算入口已全部随轻量版归档,九个表数字可离线复算**。

## 三、离线复算（无需权重 / 数据 / GPU,只依赖 numpy + sklearn）

```bash
cd CSEC-RA
# 表1 Ours(a3f): 期望 46.28±1.15 / 85.92 / 36.61 / 59.77
P=/frozen_results/aligned
python scripts/aligned/table1_metrics.py "$P/v6_a3f_aligned_seed*_valpV.npz"

# 表7 gap(FP/TP 分箱): 期望 gap a3f = +0.019/+0.029/+0.047/+0.049/+0.022
python scripts/aligned/t7_bins_aligned.py --dir "$P" --prefix 'v6_{mode}_aligned_seed{s}_valpV.npz'

# 表5/6/8/9 一键复算(自动对账论文,全部 ✓ 即通过)
python scripts/aligned/recompute_abl_tables.py
#   -> 表5 shuffle 44.50(唯一显著 CI[+0.48,+3.08]) / no_cont 45.43 / no_reid 46.28 / no_miss 46.35
#   -> 表6 nogate 46.21 / hardgate 44.84 / evonly 46.22
#   -> 表8 (0.5,0.5)=46.70 / m0.3=45.49 ... m0.8=46.03
#   -> 表9 gain W32 +0.0197 / W16 +0.0186 / W24 +0.0332 / W48 +0.0235

# 表2/表4 一键复算(域内+跨域,自动对账论文,全部 ✓ 即通过)
python scripts/aligned/recompute_cross_tables.py
#   -> 表2 Ours a3: 29.75/28.75/21.99/27.90(三类型+Overall), 5 个基线行
#   -> 表4 域内 a2f/a2/a3f/a3 = 44.46/42.90/46.28/44.78, 跨域 = 27.03/27.60/27.11/27.90
#   -> 表4 四格增益 + 配对CI(域内Frozen +1.82 显著;其余跨0)
```

> 复算口径要点:主结果用逐 seed mean±std(n=3);Δ 与 paired 95%CI 用未取整逐 seed 差值,`hw = 4.303 * d.std(ddof=1)/sqrt(3)`(df=2,t=4.303)。**两种 AP 口径务必分清(见下节)**:域内=协议A;跨域=MovieChat 全1000视频三类型 pooled AP。切勿用域内公式去套 `mn_*_aligned_valpV.npz`(协议B)——会得到 53/54 虚高假值,不是表2 的 27.90。

## 三·补、两种评测口径的区分（关键）

| 口径 | 用于 | 数据 | AP 定义 | 复算入口 |
|---|---|---|---|---|
| **域内·协议A** | 表1、表4 前两列、表5/6/8/9 | SSeg val 80 段 / 9586 shot | 逐视频 AP 均值(仅含有正例视频) | `table1_metrics.py` / `recompute_abl_tables.py` |
| **跨域·三类型** | 表2 全部、表4 后两列 | MovieChat-SSeg 全 1000 视频 | movie/tvseries/documentary 分列 + all=pooled AP | `recompute_cross_tables.py` |

- 两者的数值(如域内 46.28 vs 跨域 27.90)**不可直接互比**,因为评测集与 AP 定义都不同。
- `frozen_results/aligned/cross_domain/cross_domain_metrics.json` 固化了跨域三类型逐 seed 结果;其 `a3f` 三 seed 来自 `eval_a3f_aligned{,_s1,_s2}.log`,`a3` 来自 02:44 `t2_rows_metrics.json`,基线行来自 stage6 全方法 json——均已在 json 的 `_sources` 字段标注溯源。
- 表4 跨域 Joint 的配对 CI 因逐 seed 仅存 2 位小数(取整损失约 ±0.06),按论文定稿固化在 `_ci_frozen` 字段;其余 CI 可由逐 seed 精确重算。四格显著/跨0结论不受影响。

## 四、诚实边界

- **九个表全部可在本仓库离线复算**(产物+脚本齐全):表1/5/6/7/8/9 由 valpV 复算,表2/表4 由 `cross_domain/` 冻结 json 复算。2026-12-09 补齐 abl_out 与 cross_domain 后实测,全部数字逐位对齐论文。
- **复现 ≠ 重训/重评测**:本仓库提供的是"从冻结预测复现论文数字"的最小闭环。若要**用 ckpt 重新推理**或**从零重训**,仍需完整版的 `t2_eval1000_local.py` 评测脚本 + `clip_feats/`(230 MiB) + `mn_pack` 特征/标签/证据 + 原始 MovieNet/MovieChat 数据(约 400 GiB),这些不在轻量版。
- `mn_*_aligned_valpV.npz`(192 key,协议B)仅为训练自存存档,**不参与表2/4复算**;切勿用域内 `table1_metrics.py` 套算它(得 53/54 虚高假值)。表2/4 正确来源是 `cross_domain/cross_domain_metrics.json`。
- 重训需要上游 `v6_fuse_seed{0,1,2}.ckpt` 基座与 `opt_v28_stage4/clip_feats/` 特征缓存,未在轻量版归档;对齐证据构建脚本见完整版。
- 证据 npz(31 MiB)超 GitHub 网页端 25 MiB 限制,用命令行 `git push` 或 GitHub Desktop。
- 图4 drawio 内嵌真实电影帧,公开前按可分享范围逐张核对(仅完整版)。
