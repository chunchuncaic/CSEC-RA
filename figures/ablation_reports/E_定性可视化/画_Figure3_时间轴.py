# -*- coding: utf-8 -*-
"""
Figure 3 —— 定性对比图（顶会风格「多案例时间轴」横幅排版）

三个案例面板，每面板 4 行：
  1) 真实视频帧序列（帧间向右箭头 + 人物绿框 + 边缘文字标注）
  2) GT      黑色带箭头实线，无切断符号
  3) Fuse    浅蓝线，机位切换处红色大叉 + "False Positive (camera cut)"
  4) Ours    深红线，成功案例画小号绿色空心圆圈 + "Corrected by entity evidence"
             失败案例画一个很小的红叉 + "Slight perturbation"

帧来源（真实、未改动画面）：服务器
  /root/autodl-tmp/UNO_Improved/outputs_stage1/opt_v28_stage3_9/oed/{VID}/frames/*.jpg
已下载到 _抽帧核查/_picks/。逐张放大核对过画面内容：
  Case 1 QWF-14   : 006600/007000/007200/008200 —— 烛光房间内同一军官多机位，人物持续
  Case 2 Video 40 : 000000/000144/000671/001079 —— 飞艇内卡尔爷爷与罗素反复组合
  Case 3 S04E03-1 : 004725/005100/005250 —— 百叶窗光影 / 天花板顶光 / 蓝色暗场，均**无人物**
    （注：005150 投影幕前站着一个人物，与 "No entity evidence" 矛盾，已弃用）
绿框 / 红叉 / 尖峰 / 圆圈 / 时间轴均为按案例语义绘制的**示意标注**（schematic），
不是逐候选模型输出（Fuse 尖峰并非真实 pV 曲线）；案例角色（success/failure）与真实证据增益一致：
  QWF-14  AP gain +0.120 (64/65) | Video 40  +0.114 (167/168) | S04E03-1  -0.002 (180/181)

版面（2026-11-30 二次收紧）：参考顶会「多案例时间轴」的扁长条形，帧尺寸与真实 16:9 不变
（绿框归一化坐标零改动），只把标题 / 标注区 / 行高 / 上下留白挤干，整图约 2360x1404（约 1.68:1）。
"""
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as fm
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PICKS = os.path.join(HERE, '_抽帧核查', '_picks')
OUT = os.path.join(HERE, 'Figure3_定性对比_时间轴.png')

# ---------- 字体（纯英文，DejaVu Sans，避免中文字体缺字） ----------
def _fp(bold=False):
    target = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    for f in fm.fontManager.ttflist:
        if f.fname.endswith(target):
            return f.fname
    return fm.findfont('DejaVu Sans')

def F(size, bold=False):
    return ImageFont.truetype(_fp(bold), size)

# ---------- 配色 ----------
WHITE = (255, 255, 255)
BLACK = (26, 26, 26)
INK   = (38, 38, 38)
GREY  = (120, 120, 120)
LGREY = (214, 214, 214)
GT    = (28, 28, 28)          # GT 黑
FUSE  = (146, 187, 222)       # Fuse 浅蓝（线）
FUSE_LABEL = (86, 140, 196)   # Fuse 标签文字用稍深的蓝，白底缩小后仍可读
OURS  = (162, 28, 48)         # Ours 深红
RED   = (222, 34, 34)         # 红叉
GREEN = (22, 196, 104)        # 绿框 / 对勾
NOTE_GREEN = (12, 132, 72)
SPIKE_FILL = (213, 231, 246)  # Fuse 尖峰淡蓝填充（示意得分飙升，非真实曲线）
SPIKE_EDGE = (96, 156, 214)   # Fuse 尖峰稍深的蓝描边，缩放后仍醒目

# ---------- 版面（极扁横幅：帧尺寸与真实 16:9 不变，仅把纵向留白挤干） ----------
MX = 30
LABEL_W = 150
X0 = MX + LABEL_W + 8         # 188
FW, FH, GAP = 525, 295, 14    # 帧保持 16:9，尺寸不动 => 绿框归一化坐标零改动
X1 = X0 + 4 * FW + 3 * GAP    # 2330，帧区右缘顶满
W = X1 + MX                   # 2360
ROW_H = 30                    # 三行时间轴行高压到 30
TOP = 36                      # 顶部图例区
PANEL_GAP = 8
TITLE_H = 26                  # 标题行（语义标注 + AP/evidence 合并到右端）
FRAME_BOT = 14                # 帧下（放帧号小字）
PANEL_BOT = 5
CAP_H = 62                    # 底部 3 行图注

# ---------- 绿框归一化坐标（依据真实帧中人物位置逐张核对） ----------
# 每项: (文件名, [归一化框 [x0,y0,x1,y1], ...])
PANELS = [
    dict(
        tag='Case 1', vid='QWF-14', sub='Camera-cut transitions',
        role='SUCCESS', ap='AP gain +0.120   |   evidence 64/65',
        note='Same entities persist', note_color=NOTE_GREEN,
        frames=[
            ('q14alt__006600.jpg', [[0.20, 0.04, 0.56, 0.97]]),
            ('q14alt__007000.jpg', [[0.30, 0.02, 0.62, 0.97]]),
            ('q14alt__007200.jpg', [[0.26, 0.15, 0.66, 0.92]]),
            ('q14alt__008200.jpg', [[0.55, 0.30, 0.88, 0.95]]),
        ],
        cut_gap=1,
        fuse_mode='cross',
        fuse_text='False Positive (camera cut)',
        ours_mode='check',
        ours_text='Corrected by entity evidence',
    ),
    dict(
        tag='Case 2', vid='Video 40', sub='Character regrouping',
        role='SUCCESS', ap='AP gain +0.114   |   evidence 167/168',
        note='Same entities persist', note_color=NOTE_GREEN,
        # 绿框依据 10% 网格标定逐格重读（旧版框偏左/切脸/压水印，已全部重标）
        frames=[
            ('40sel__000000.jpg', [[0.17, 0.02, 0.62, 0.92], [0.66, 0.47, 0.99, 0.92]]),  # Carl 正面 + Russell
            ('40sel__000144.jpg', [[0.28, 0.16, 0.47, 0.90], [0.83, 0.40, 0.99, 0.90]]),  # Muntz + Russell
            ('40sel__000671.jpg', [[0.26, 0.22, 0.50, 0.88], [0.55, 0.27, 0.88, 0.60]]),  # Muntz + Carl 侧脸
            ('40sel__001079.jpg', [[0.17, 0.03, 0.50, 0.92], [0.56, 0.28, 0.82, 0.92]]),  # Muntz + Carl
        ],
        cut_gap=1,
        fuse_mode='cross',
        fuse_text='False Positive (shot change)',
        ours_mode='check',
        ours_text='Corrected by entity evidence',
    ),
    dict(
        tag='Case 3', vid='S04E03-1', sub='Empty-shot transition',
        role='FAILURE', ap='AP gain -0.002   |   evidence 180/181',
        note='No entity evidence', note_color=GREY,
        frames=[
            ('S04E03-1__004725.jpg', []),   # 百叶窗光影（无人物）
            ('S04E03-1__005100.jpg', []),   # 天花板顶光（无人物）
            ('S04E03-1__005250.jpg', []),   # 蓝色暗场（无人物）
        ],
        cut_gap=0,
        fuse_mode='wave',
        fuse_text='',
        ours_mode='small_cross',
        ours_text='Slight perturbation',
        right_note=['No detectable entities', 'in these transition shots'],
    ),
]

# ---------- 绘图小工具 ----------
def tw(draw, txt, font):
    b = draw.textbbox((0, 0), txt, font=font)
    return b[2] - b[0]

def arrow_right(d, x, y, length, color, width=3, head=11):
    xe = x + length
    d.line([(x, y), (xe - head, y)], fill=color, width=width)
    d.polygon([(xe, y), (xe - head, y - head * 0.62), (xe - head, y + head * 0.62)], fill=color)

def cross(d, x, y, size, color, width=7):
    r = size / 2.0
    d.line([(x - r, y - r), (x + r, y + r)], fill=color, width=width)
    d.line([(x - r, y + r), (x + r, y - r)], fill=color, width=width)

def check(d, x, y, size, color, width=7):
    d.line([(x - size * 0.50, y), (x - size * 0.10, y + size * 0.42)], fill=color, width=width)
    d.line([(x - size * 0.10, y + size * 0.42), (x + size * 0.55, y - size * 0.48)], fill=color, width=width)

def timeline(d, x0, x1, y, color, width=4, wave_x=None, spike_x=None):
    """带右箭头的水平时间轴。
    wave_x  处画一段轻微波动（失败案例 Fuse 的轻微扰动）；
    spike_x 处画一个向上的尖峰（成功案例 Fuse 被视觉剧变'欺骗'、边界得分飙升的示意，
            非真实 pV 曲线 —— 图注已声明 schematic，见文件末尾 caps）。
    """
    head = 14
    if wave_x is None and spike_x is None:
        d.line([(x0, y), (x1 - head, y)], fill=color, width=width)
    elif spike_x is not None:
        a, b = spike_x - 28, spike_x + 28
        top = y - 18
        d.line([(x0, y), (a, y)], fill=color, width=width)
        # 淡蓝填充三角 + 中蓝描边，让「得分飙升」在缩放后仍醒目（纯示意）
        d.polygon([(a, y), (spike_x, top), (b, y)], fill=SPIKE_FILL)
        d.line([(a, y), (spike_x, top), (b, y)], fill=SPIKE_EDGE, width=width + 1, joint='curve')
        d.line([(b, y), (x1 - head, y)], fill=color, width=width)
    else:
        a, b = wave_x - 26, wave_x + 26
        d.line([(x0, y), (a, y)], fill=color, width=width)
        d.line([(a, y), (wave_x, y - 12), (b, y)], fill=color, width=width, joint='curve')
        d.line([(b, y), (x1 - head, y)], fill=color, width=width)
    d.polygon([(x1, y), (x1 - head, y - head * 0.60), (x1 - head, y + head * 0.60)], fill=color)

# ---------- 计算总高 ----------
def panel_h():
    # 标题行 TITLE_H + 帧 FH + 帧下 FRAME_BOT + 三行时间轴 + 底部 PANEL_BOT
    return TITLE_H + FH + FRAME_BOT + ROW_H * 3 + PANEL_BOT

H = TOP + panel_h() * 3 + PANEL_GAP * 2 + CAP_H
img = Image.new('RGB', (W, H), WHITE)
d = ImageDraw.Draw(img)

# ---------- 顶部图例 ----------
f_leg = F(15)
lx, ly = X0, 12
legend = [
    ('line', GT,   'GT (no scene cut)'),
    ('line', FUSE, 'Fuse / visual-only'),
    ('line', OURS, 'Ours (a3f, +entity evidence)'),
    ('box',  GREEN, 'persistent entity'),
    ('cross', RED,  'false-positive boundary'),
]
for kind, col, txt in legend:
    if kind == 'line':
        d.line([(lx, ly + 7), (lx + 26, ly + 7)], fill=col, width=4)
        lx += 34
    elif kind == 'box':
        d.rectangle([lx, ly + 1, lx + 22, ly + 15], outline=col, width=3)
        lx += 30
    else:
        cross(d, lx + 11, ly + 7, 13, col, 3)
        lx += 28
    d.text((lx, ly), txt, font=f_leg, fill=INK)
    lx += tw(d, txt, f_leg) + 30

# ---------- 逐 Panel ----------
f_tag   = F(21, True)
f_sub   = F(16)
f_ap    = F(14)
f_label = F(20, True)   # 审阅意见4：行标签保持加粗（紧凑行高下仍清晰）
f_evt   = F(14, True)
f_ent   = F(12, True)
f_rnote = F(15)

for pi, P in enumerate(PANELS):
    y = TOP + pi * (panel_h() + PANEL_GAP)
    # 标题行：左侧案例名，右侧把「语义标注 + 实测 AP/evidence」合并成一行小字
    d.text((MX, y), P['tag'], font=f_tag, fill=BLACK)
    vx = MX + tw(d, P['tag'], f_tag) + 12
    d.text((vx, y + 1), P['vid'], font=f_tag, fill=OURS)
    sx = vx + tw(d, P['vid'], f_tag) + 14
    d.text((sx, y + 3), '-  ' + P['sub'], font=f_sub, fill=INK)
    right = P['note'] + '    |    ' + P['ap']
    rw = tw(d, right, f_ap)
    d.text((X1 - rw, y + 5), right, font=f_ap,
           fill=GREY if P['role'] == 'FAILURE' else NOTE_GREEN)

    fy = y + TITLE_H              # 帧顶（标注已并入标题行，无独立留白）
    frames = P['frames']
    n = len(frames)
    for i, (fn, boxes) in enumerate(frames):
        fx = X0 + i * (FW + GAP)
        p = os.path.join(PICKS, fn)
        assert os.path.exists(p), 'missing frame: ' + p
        im = Image.open(p).convert('RGB').resize((FW, FH), Image.LANCZOS)
        img.paste(im, (fx, fy))
        # 绿框（审阅意见1：entity 小字全图只保留第一帧第一处，其余靠绿框 + 顶部图例自解释）
        for bi, (a, b, c, e) in enumerate(boxes):
            bx0, by0 = fx + a * FW, fy + b * FH
            bx1, by1 = fx + c * FW, fy + e * FH
            d.rectangle([bx0, by0, bx1, by1], outline=GREEN, width=5)
            if pi == 0 and i == 0 and bi == 0:
                lab = 'entity'
                lw, lh = tw(d, lab, f_ent), 20
                ly2 = max(fy, by0 - lh)
                d.rectangle([bx0, ly2, bx0 + lw + 10, ly2 + lh], fill=GREEN)
                d.text((bx0 + 5, ly2 + 2), lab, font=f_ent, fill=WHITE)
        # 帧下小标签（帧号，便于溯源）
        d.text((fx + 3, fy + FH + 1), fn.split('__')[-1].replace('.jpg', ''), font=F(11), fill=GREY)

    # 帧间向右箭头统一在所有帧贴完后画，避免箭头尖被后一帧覆盖
    for i in range(n - 1):
        gx = X0 + i * (FW + GAP) + FW + GAP / 2
        arrow_right(d, gx - 11, fy + FH / 2, 22, (90, 90, 90), 3, 8)

    # 失败案例右侧空白：无实体说明
    if P.get('right_note'):
        rx = X0 + n * FW + (n - 1) * GAP + 40
        ry = fy + FH / 2 - 18
        d.line([(rx - 18, fy), (rx - 18, fy + FH)], fill=LGREY, width=2)
        for k, t in enumerate(P['right_note']):
            d.text((rx, ry + k * 22), t, font=f_rnote, fill=GREY)

    # ------- 三行时间轴 -------
    rows = [
        ('GT',   GT,   'gt'),
        ('Fuse (visual)', FUSE, 'fuse'),
        ('Ours (a3f)',    OURS, 'ours'),
    ]
    y_rows = fy + FH + FRAME_BOT
    cut_x = X0 + P['cut_gap'] * (FW + GAP) + FW + GAP / 2

    for ri, (lab, col, key) in enumerate(rows):
        ry = y_rows + ri * ROW_H
        yl = ry + ROW_H / 2 + 2
        # 审阅意见4：标签文字统一用较深的颜色（不直接用浅蓝线色），加粗加大保证缩小可读
        labcol = BLACK if key == 'gt' else (FUSE_LABEL if key == 'fuse' else OURS)
        d.text((MX + 4, ry + 3), lab, font=f_label, fill=labcol)
        if key == 'gt':
            timeline(d, X0, X1, yl, col, 4)
        elif key == 'fuse':
            # 审阅意见2：成功案例 Fuse 线在红叉处画向上尖峰（示意得分飙升=高置信假阳性）
            timeline(d, X0, X1, yl, col, 5,
                     wave_x=cut_x if P['fuse_mode'] == 'wave' else None,
                     spike_x=cut_x if P['fuse_mode'] == 'cross' else None)
            if P['fuse_mode'] == 'cross':
                cross(d, cut_x, yl - 18, 13, RED, 5)   # 红叉落在尖峰顶端
                d.text((cut_x + 34, yl - 20), P['fuse_text'], font=f_evt, fill=RED)
        else:  # ours
            timeline(d, X0, X1, yl, col, 5)
            if P['ours_mode'] == 'check':
                # 审阅意见3：绿勾弱化 —— 换成小号绿色空心圆圈，不与红叉抢戏
                r = 7
                d.ellipse([cut_x - r, yl - r, cut_x + r, yl + r], outline=NOTE_GREEN, width=3)
                d.text((cut_x + 15, yl - 19), P['ours_text'], font=f_evt, fill=NOTE_GREEN)
            else:
                cross(d, cut_x, yl, 11, RED, 4)
                d.text((cut_x + 15, yl - 19), P['ours_text'], font=f_evt, fill=OURS)

    # Panel 分隔线
    if pi < len(PANELS) - 1:
        d.line([(MX, y + panel_h() - 3), (X1, y + panel_h() - 3)], fill=LGREY, width=2)

# ---------- 底部图注（诚实口径） ----------
cy = TOP + panel_h() * 3 + PANEL_GAP * 2 + 8
f_cap = F(14)
# 审阅意见1：图注从整段压成 3 句，前两句直接点明成功/失败机制，第三句保留诚实口径
# （新增 Fuse 尖峰后，schematic 声明更不能丢：尖峰不是真实 pV 曲线）
caps = [
    'Top / middle: camera cuts and character regrouping fool the visual-only Fuse (false-positive score peak), but entity evidence keeps Ours correct.',
    'Bottom: entity-free transition shots lack evidence, causing slight degradation. Real keyframes from three val80 clips.',
    'Boxes / peaks / timelines are schematic (not per-candidate outputs); measured AP gain +0.120 / +0.114 / -0.002; see Fig. 4.',
]
for k, t in enumerate(caps):
    d.text((X0, cy + k * 18), t, font=f_cap, fill=GREY)

img.save(OUT)
print('SAVED', OUT, img.size)
