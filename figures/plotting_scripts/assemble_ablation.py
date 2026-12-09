#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""汇总脚本（本地运行）：读取各消融目录/结果/ 下的 abl*.json，
与表1同 seed 的 a3f/a2f/fuse 基线对照，输出:
  各消融目录/结果/消融结果表.md
  消融总报告.md（根目录）
  消融汇总图.svg / .png（均值±标准差柱状图）
用法: python assemble_ablation.py
"""
import json, re, statistics
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)


def load_jsons(d):
    out = {}
    for f in sorted(d.glob('abl*.json')):
        try: out[f.stem] = json.load(open(f))
        except Exception: pass
    return out


def stats(rows):
    if not rows: return None
    m = [float(r['val_macro_ap']) for r in rows]
    t = [float(r['val_ap_total']) for r in rows]
    return (round(statistics.mean(m), 4), round(statistics.pstdev(m), 4),
            round(statistics.mean(t), 4), round(statistics.pstdev(t), 4), len(m))


def fmt(s):
    return '—' if s is None else f'{s[0]:.4f} ± {s[1]:.4f} (APt {s[2]:.4f}±{s[3]:.4f}, n={s[4]})'


# ---------- 基线 (从服务器下载的 S5 json, 或 结果/ 下的副本) ----------
BASE = {}
for k, fn in [('a3f', 'v6_a3f'), ('a2f', 'v6_a2f'), ('fuse', 'v6_fuse')]:
    rows = []
    for s in SEEDS:
        for d in (ROOT / '结果', *(ROOT / x / '结果' for x in ROOT.iterdir() if x.is_dir())):
            f = d / f'{fn}_seed{s}.json'
            if f.exists(): rows.append(json.load(open(f))); break
    BASE[k] = stats(rows)
print('基线:', {k: fmt(v) for k, v in BASE.items()})

# ---------- A: 证据组件 ----------
A = load_jsons(ROOT / 'A_证据组件消融' / '结果')
groupsA = defaultdict(list)
for k, r in A.items(): groupsA[r.get('variant', k)].append(r)
variantsA = [('（对照）a3f 全量6维', None), ('no_cont 去轨迹连续性', 'no_cont'),
             ('no_reid 去ReID外观', 'no_reid'), ('no_miss 去缺失感知', 'no_miss'),
             ('ev_shuffle 证据乱序', 'ev_shuffle'), ('（对照）a2f 无证据', None)]
linesA = ['# A 证据组件消融结果（val80, 3 seed）', '',
          '目标：验证 a3f 的 6 维实体追踪证据各组件贡献。基座均为冻结 fuse，只训仲裁头。', '',
          '| 变体 | macro AP (mean±std) | APt | 相对 a3f |', '|---|---|---|---|']
baseA = BASE['a3f']
for name, key in variantsA:
    s = stats(groupsA.get(key, [])) if key else (BASE['a3f'] if 'a3f' in name else BASE['a2f'])
    delta = '' if (not s or not baseA) else f'{s[0] - baseA[0]:+.4f}'
    linesA.append(f'| {name} | {fmt(s)} | — | {delta} |')
linesA += ['', '注：a3f/a2f 为表1既有结果（同协议同seed），其余为本轮重训。']
(ROOT / 'A_证据组件消融' / '结果' / '消融结果表.md').write_text('\n'.join(linesA))

# ---------- B: 门控 ----------
B = load_jsons(ROOT / 'B_门控机制消融' / '结果')
groupsB = defaultdict(list)
for k, r in B.items(): groupsB[r.get('variant', k)].append(r)
linesB = ['# B 门控机制消融结果（val80, 3 seed）', '',
          '目标：验证软门控 g=|pV−0.5| 的设计必要性。基座均为冻结 fuse。', '',
          '| 变体 | macro AP (mean±std) | APt | 相对 a3f |', '|---|---|---|---|']
for name, key in [('（对照）a3f 软门控+[pV,g,ev]', None), ('nogate 去门控', 'nogate'),
                  ('hardgate 硬门控0.25', 'hardgate'), ('evonly 仲裁只看证据', 'evonly')]:
    s = stats(groupsB.get(key, [])) if key else BASE['a3f']
    delta = '' if (not s or not baseA) else f'{s[0] - baseA[0]:+.4f}'
    linesB.append(f'| {name} | {fmt(s)} | — | {delta} |')
(ROOT / 'B_门控机制消融' / '结果' / '消融结果表.md').write_text('\n'.join(linesB))

# ---------- C: EV阈值 ----------
C = load_jsons(ROOT / 'C_EV阈值敏感性' / '结果')
groupsC = defaultdict(list)
for k, r in C.items(): groupsC[(str(r.get('c')), str(r.get('m')))].append(r)
linesC = ['# C EV 聚类阈值敏感性结果（val80, 3 seed）', '',
          '目标：验证证据增益对 c/m 阈值不敏感。只换证据列+重训仲裁头，基座不变。', '',
          '| c / m | 证据覆盖率 | macro AP (mean±std) | APt | 相对基线 c0.7/m0.5 |', '|---|---|---|---|---|']
linesC.append(f'| （基线）0.7 / 0.5 | 见 stage3_25 报告 | {fmt(BASE["a3f"])} | — | 0 |')
for (c, m), rows in sorted(groupsC.items(), key=lambda x: (x[0][0], x[0][1])):
    s = stats(rows)
    cov = round(statistics.mean([float(r.get('ev_coverage', 0)) for r in rows]), 3)
    delta = '' if (not s or not baseA) else f'{s[0] - baseA[0]:+.4f}'
    linesC.append(f'| {c} / {m} | {cov:.3f} | {fmt(s)} | — | {delta} |')
(ROOT / 'C_EV阈值敏感性' / '结果' / '消融结果表.md').write_text('\n'.join(linesC))

# ---------- D: 窗口 ----------
D = load_jsons(ROOT / 'D_窗口长度敏感性' / '结果')
groupsD = defaultdict(list)
for k, r in D.items(): groupsD[(r.get('win'), r.get('mode'))].append(r)
linesD = ['# D 窗口长度敏感性结果（val80, 3 seed）', '',
          '目标：验证方法对 ctx 流窗口 W 不敏感。W≠32 时重训 fuse 骨干。', '',
          '> 【第二轮 11-28 更正】末列为 **仲裁总增益（a3f − fuse）**，含无证据重校准，',
          '> 不是纯证据增益（a3f − a2f = +0.98）。仅 W=32 有 a2f 对照可拆分：',
          '> +0.0113 = 重校准 +0.0015 + 纯证据 +0.0098；W∈{16,24,48} 无 a2f 权重、不拆分。', '',
          '| W | fuse（骨干） | a3f（+证据） | 仲裁总增益（a3f − fuse） |', '|---|---|---|---|']
linesD.append(f'| 32（表1基线） | {fmt(BASE["fuse"])} | {fmt(BASE["a3f"])} | '
              f'{BASE["a3f"][0] - BASE["fuse"][0]:+.4f} |' if BASE['a3f'] and BASE['fuse'] else '')
for w in (16, 24, 48):
    sf = stats(groupsD.get((w, 'fuse'), [])); sa = stats(groupsD.get((w, 'a3f'), []))
    gain = f'{sa[0] - sf[0]:+.4f}' if (sf and sa) else '—'
    linesD.append(f'| {w} | {fmt(sf)} | {fmt(sa)} | {gain} |')
(ROOT / 'D_窗口长度敏感性' / '结果' / '消融结果表.md').write_text('\n'.join(linesD))

# ---------- 总报告 ----------
_ev_shuf = stats(groupsA.get('ev_shuffle', []))
_ev_shuf_s = f'{_ev_shuf[0]:.4f}' if _ev_shuf else 'n/a'
all_parts = ['# 消融与定性分析总报告（2026-11-24）', '',
             '统一协议：表1 域内 MovieChat val80，3 seed（0/1/2），与表1 同一划分/特征/评测。',
             '全部消融输出在服务器 `UNO_Improved/outputs_stage1/ablation_v9_stage6/`，不污染冻结权重。', '',
             '## 一、证据组件消融（A）', '\n'.join(linesA[3:]), '',
             '## 二、门控机制消融（B）', '\n'.join(linesB[3:]), '',
             '## 三、证据阈值敏感性（C）', '\n'.join(linesC[3:]), '',
             '   c = 同侧实体聚类的余弦阈值；m = 跨边界实体匹配的余弦阈值（均为 [0,1] 连续值，非"最少提及数"）。',
             '## 四、窗口长度敏感性（D）', '\n'.join(linesD[3:]), '',
             '## 五、定性可视化（E）',
             '已产 4 部代表性视频（gain_top1/2、loss_top1、median）的边界对比图与证据时间轴，',
             '见 `E_定性可视化/01_边界对比图/` 与 `02_证据时间轴/`，选片规则与 AP 见各目录《选片汇总.md》。',
             '4 部：QWF-14（+0.120）/ 40（+0.114）/ S04E03-1（−0.002）/ WRP-3（+0.027，中位）。', '',
             '## 六、结论与论文写作建议（2026-11-28 逐条核实修订）', '',
             '1. **证据内容真实有效**：证据乱序（ev_shuffle）降至 ' + _ev_shuf_s
             + '，**接近并略低于**无证据对照 a2f（0.4446，低 0.14 AP），',
             '   说明增益来自证据与候选的对齐关系，而非仲裁头额外参数容量；随机证据还带来轻微噪声。勿写"恰好回落"。',
             '2. **主贡献是轨迹连续性证据**：no_cont 掉点最大；单独去掉 ReID 外观或 miss 标志几乎不变，',
             '   表明二者是补充信息（写作时不要夸大单个组件，主张"轨迹连续性为主、多源互补"）。',
             '3. **连续调制的价值在避免硬门控损害**：hardgate 掉点最大（−0.87）；',
             '   但 **【第二轮 11-28 更正】nogate（−0.07）与 evonly（−0.23）均落在 3 seed std（0.53~0.75 AP）内、都不显著**。',
             '   诚实表述为"连续调制与无条件仲裁、仅看证据基本相当，价值主要在避免二值硬门控的损害"，',
             '   **不主张"优于所有替代实现"，也不写"明显优于仅看证据"**。',
             '   ⚠️ 门控方向（2026-11-25 更正）：g=|pV−0.5| 是基座**置信度**（pV 越极端 g 越大），不是"犹豫度"；',
             '   hardgate（g01=1[|pV−0.5|<0.25]，即只在犹豫处开）掉点最大，恰反证置信度加权方向的正确性。',
             '   方法名由 "disagreement-gated" 改为 "confidence-modulated"，详见《论文表格定稿与实验方法说明_20261125.md》§3.5。',
             '4. **阈值不敏感（措辞更正）**：c/m 六组变体相对冻结值最大正偏差 +0.08（0.7/0.6）、',
             '   最大负偏差 −0.42（0.7/0.3），波动均在 0.5 AP 内，冻结值接近最优。',
             '   **如实说明：0.5/0.5（+0.02）与 0.7/0.6（+0.08）数值略高于冻结值**，但差异在噪声量级、未用于事后选择；',
             '   旧稿"没有任何一组超过冻结值"为错误表述，已删。结论仍为"未从阈值选择中显著获益"。',
             '5. **窗口鲁棒【第二轮 11-28 口径更正】**：W∈{16,24,48} 下**仲裁总增益（a3f − fuse）**始终为正',
             '   （+0.011~+0.018），与 W=32 的 +0.011 同量级，支持"融合之上的仲裁不依赖特定窗口长度"。',
             '   该列含无证据重校准，**不是**纯证据增益（a3f−a2f=+0.0098）；各 W 无 a2f 对照、不可拆分。',
             '   注意 W≠32 时重训了 fuse 骨干，与表 3~5（冻结骨干）训练预算不同。',
             '6. **定性材料（4 部齐全）**：QWF-14（ΔAP +0.120，AP 0.472 vs fuse 0.352 / BaSSL 0.169）为增益最大主案例；',
             '   40（+0.114）为增益次大；S04E03-1（−0.002）为失败案例；WRP-3（+0.027）为中位案例。如实体现在过度宣称。', '',
             '> 全部数字为 3 seed 均值；基线 a3f/a2f/fuse 直接取表1冻结结果（同协议同 seed），未在消融中重新选择。',
             '> 2026-11-28 两轮修订：结论段与《论文第三四章完整稿_20261125.md》4.4 逐条对齐；',
             '> 第二轮核心为两个增益口径严格二分（纯证据 a3f−a2f vs 总仲裁 a3f−fuse）、表 6/窗口 D 列名更正、',
             '> evonly −0.23 不显著。勿再引用旧表述。']
(ROOT / '消融总报告.md').write_text('\n'.join(all_parts))
print('DONE: 4 份消融结果表 + 消融总报告.md')

# ---------- 汇总柱状图 ----------
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels, means, stds, colors = [], [], [], []
    for nm, key in [('a3f (full ev)', None), ('no_cont', 'no_cont'), ('no_reid', 'no_reid'),
                    ('no_miss', 'no_miss'), ('ev_shuffle', 'ev_shuffle')]:
        s = stats(groupsA.get(key, [])) if key else BASE['a3f']
        if s: labels.append(nm); means.append(s[0]); stds.append(s[1]); colors.append('#c0392b' if key is None else '#2980b9')
    for nm, key in [('a2f (no ev)', 'a2f')]:
        s = BASE['a2f']
        if s: labels.append(nm); means.append(s[0]); stds.append(s[1]); colors.append('#7f8c8d')
    for nm, key in [('nogate', 'nogate'), ('hardgate', 'hardgate'), ('evonly', 'evonly')]:
        s = stats(groupsB.get(key, []))
        if s: labels.append(nm); means.append(s[0]); stds.append(s[1]); colors.append('#8e44ad')
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(range(len(labels)), means, yerr=stds, capsize=4, color=colors, alpha=0.88)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=22, ha='right', fontsize=9)
    ax.set_ylabel('val80 macro AP'); ax.set_ylim(0.40, 0.48)
    ax.set_title('Ablation summary (A: evidence components, B: gating; 3 seeds)')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / '消融汇总图.svg'); fig.savefig(ROOT / '消融汇总图.png', dpi=160)
    print('DONE: 消融汇总图.svg/.png')
except Exception as e:
    print('图生成失败(不影响结果):', e)
