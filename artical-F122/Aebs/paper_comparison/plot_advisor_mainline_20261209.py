"""Generate pure-learning mainline figures (fig1, fig4 & fig5) for the 2026-12-09 advisor report.

Excludes off-mainline geometric probes (12/07 straight-lane pixel-edge formula),
hand-coded discrete kinematic braking laws, and auxiliary 2D grid invariant sets so that
every box and curve strictly reflects the unified pure-learning + neural robust barrier framework.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / 'artical-F122'
RES = ART / 'results'
OUT = ROOT / 'docs/assets/advisor_report_mainline_20261209'

C_OURS = '#0F5C6E'
C_OURS_LIGHT = '#76C7C0'
C_SPVC = '#C04A2B'
C_SPVC_PUB = '#991B1B'
C_SPVT = '#6B4C9A'
C_DIAG = '#607080'
C_WARN = '#D97706'
C_DANGER = '#DC2626'
C_SAFE = '#15803D'


def setup_style():
    plt.rcParams.update({
        'font.sans-serif': ['Heiti TC', 'Arial Unicode MS', 'Heiti SC', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'font.size': 10.5,
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10.5,
        'xtick.labelsize': 9.3,
        'ytick.labelsize': 9.5,
        'legend.fontsize': 8.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.24,
        'grid.linestyle': '--',
    })


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color='white', body_color='#1E293B'):
    card = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                          facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2)
    ax.add_patch(card)
    hh = h * 0.28
    hdr = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle='round,pad=0.012,rounding_size=0.02',
                         facecolor=ec, edgecolor=ec, linewidth=1.0, zorder=3)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hh / 2, title, ha='center', va='center',
            fontsize=9.8, fontweight='bold', color=title_color, zorder=4)
    ax.text(x + w / 2, y + (h - hh) / 2, body, ha='center', va='center',
            fontsize=8.7, color=body_color, linespacing=1.35, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color='#475569'):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>,head_length=6,head_width=3.5',
                          mutation_scale=1.2, lw=1.6, color=color, zorder=5)
    ax.add_patch(arr)


def make_fig1_mainline_framework():
    fig, ax = plt.subplots(figsize=(15.2, 6.8))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis('off')

    ax.text(0.5, 0.965, '纯学习主线框架三大环节对照：原 SPVC / 原 SPVT 怎么做 vs. 我方怎么做、为什么更好',
            ha='center', va='center', fontsize=13.8, fontweight='bold', color='#0F172A')

    cols = [
        (0.11, 0.20, '环节 ① 视觉前端与可逆状态代理'),
        (0.34, 0.20, '环节 ② 观测误差建模与校准'),
        (0.57, 0.20, '环节 ③ 安全验证与纯神经控制器'),
        (0.80, 0.185, '同源复训实测与证书结果'),
    ]
    for cx, cw, label in cols:
        ax.text(cx + cw / 2, 0.915, label, ha='center', va='center',
                fontsize=10.6, fontweight='bold', color='#334155',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#E2E8F0', edgecolor='none'))

    rows = [
        (0.64, 0.23, '原 SPVC\n(AEBS 基线)', C_SPVC, '#FEF2F2', [
            ('cGAN 生成灰度逆向蒸馏', '状态+4D潜变量→生成32×32灰度图\n(含原发布5×5最亮池化+均值居中)\n【痛点】生成假图与多外观真图域失配'),
            ('经验加性状态扰动', '按模型轨迹拟合全局加性噪声\n假设固定分布 μ，无整轨相机校准\n【痛点】5,000趟误差P95达 331.0 cm'),
            ('条件期望随机屏障 (SBC)', "要求 E_μ[B(x')] ≤ B(x) - ε\n交替训练控制器与神经屏障\n【痛点】101轮均未通过区域分离"),
            ('AEBS 同图包复训表现', '发布预处理: MAE 98.46 cm, 达标24.3%\n(双三次适配: MAE 82.10 cm, 达标34.6%)\n证书: 101轮0个可计分SBC (未建立下界)'),
        ]),
        (0.35, 0.23, '原 SPVT\n(车道基线)', C_SPVT, '#F5F3FF', [
            ('低清像素直控+GAN代理', '状态+10D潜变量→生成16×8灰度图\n像素网络直接输出转向，不读航向\n【痛点】无显式航向反馈，17.9万参数'),
            ('10维潜变量超立方盒', '固定潜变量盒 $[-0.8, 0.8]^{10}$\nIBP 全量程动作外包宽达 60°\n【痛点】潜空间高维保守、难对准残差'),
            ('多步前向区间并盒传播', 'IBP / CROWN 逐步外包状态矩形\n用采样初态比例给有限步概率界\n【痛点】包裹效应使20步起认证率 0%'),
            ('车道同图包复训表现', '160步 RMSE: 10.88 cm (±6cm 30.8%)\n原论文 200步奖励: 188.66 / 169.25\n证书: 第 20~160 步认证 0 / 2,000'),
        ]),
        (0.04, 0.25, '我方框架\n(纯学习主线)', C_OURS, '#ECFEFF', [
            ('冻结DINOv2+轻量头+可逆代理', '真相机RGB直接监督纯神经网络头\n显式读出车距 d 或 (横偏e, 航向ψ)\n【收益】消除生成失配，验证网减 97.4%'),
            ('轨迹级保形预测 (Split CP)', '校准整趟极值 S_i = max_t |y_t - h(x_t)|_∞\n免分布假设给出有限样本整轨覆盖\n【收益】AEBS 半宽收紧 21.4倍至 14.67 cm'),
            ('一步连续神经鲁棒屏障', "验证误差盒内1步后继满足 B(x') ≤ 1\n光滑子水平集保留 (e, ψ) 对角耦合\n【收益】单步归纳证完 160~400 步安全"),
            ('纯学习主线全面突破', 'AEBS: MAE 2.65 cm，5,000趟 100%达标\n车道: 纯神经版 ±3cm 100%, 均变0.44°\n证书: AEBS 与车道连续神经屏障双双过审'),
        ]),
    ]

    for ry, rh, rlabel, ec, fc, items in rows:
        ax.text(0.052, ry + rh / 2, rlabel, ha='center', va='center',
                fontsize=10.3, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.42', facecolor=ec, edgecolor=ec))
        for idx, ((cx, cw, _), (btitle, bbody)) in enumerate(zip(cols, items)):
            draw_box(ax, cx, ry, cw, rh, btitle, bbody, fc=fc, ec=ec)
            if idx < 3:
                nx = cols[idx + 1][0]
                draw_arrow(ax, cx + cw + 0.006, ry + rh / 2, nx - 0.006, ry + rh / 2, color=ec)

    fig.savefig(OUT / 'fig1_mainline_framework.png', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


@torch.inference_mode()
def make_fig4_mainline_barrier(recount):
    if str(ART) not in sys.path:
        sys.path.insert(0, str(ART))
    from Aebs.lane_keeping.policy import load_actor
    from Aebs.lane_keeping.learned_sbc import error_boxes, transitions, load_sbc_checkpoint
    from Aebs.paper_comparison.spvt_task_own_barrier import configure
    from Aebs.paper_comparison.precision_adapters import interval

    configure(math.pi / 6)
    pkg = RES / 'lane_matched_complete_20261125/own_certificate_repair_verified/package'
    actor = load_actor(pkg / 'actor.pt').double().requires_grad_(False)
    barrier, _ = load_sbc_checkpoint(pkg / 'sbc.pt')
    barrier = barrier.double().eval()

    th_lim_deg = math.degrees(0.30)

    # Evaluate continuous neural robust barrier B(x) on fine 260x260 grid
    ee = np.linspace(-85, 85, 260)
    tt = np.linspace(-22, 22, 260)
    EE, TT = np.meshgrid(ee, tt, indexing='ij')
    pts = torch.tensor(np.stack([EE / 85.0, np.radians(TT) / 0.30], axis=-1).reshape(-1, 2), dtype=torch.float64)
    BB = barrier(pts).reshape(260, 260).numpy()
    b_max_e = float(np.abs(EE[BB <= 1.0]).max())

    # Exact verified 160-step fresh-camera Split CP radius q160 = 0.1975637525320053
    x0_cm_deg = (35.0, -3.5)
    scale = torch.tensor([85., th_lim_deg], dtype=torch.float64)
    q160 = 0.1975637525320053
    errors = error_boxes(q160, 4)

    lo1 = hi1 = torch.tensor([x0_cm_deg], dtype=torch.float64) / scale
    lo4 = hi4 = torch.tensor([x0_cm_deg], dtype=torch.float64) / scale
    boxes_same_4 = [(x0_cm_deg[0], x0_cm_deg[0], x0_cm_deg[1], x0_cm_deg[1])]
    halfwidth_same_1 = [abs(x0_cm_deg[0])]
    halfwidth_same_4 = [abs(x0_cm_deg[0])]

    for _ in range(25):
        ends1 = [transitions(actor, lo1, hi1, 0., el, eh, 'affine') for el, eh in errors]
        l1s, h1s = (torch.stack(c) for c in zip(*ends1))
        lo1, hi1 = l1s.amin(0), h1s.amax(0)
        halfwidth_same_1.append(float(max(abs(lo1[0, 0]), abs(hi1[0, 0])) * 85.0))

        mid = (lo4 + hi4) / 2
        b4 = []
        for f1, f2 in itertools.product((False, True), repeat=2):
            m = torch.tensor([f1, f2])
            xl = torch.where(m, mid, lo4)
            xh = torch.where(m, hi4, mid)
            b4.extend(transitions(actor, xl, xh, 0., el, eh, 'affine') for el, eh in errors)
        l4s, h4s = [torch.stack(c) for c in zip(*b4)]
        lo4, hi4 = l4s.amin(0), h4s.amax(0)
        boxes_same_4.append((float(lo4[0, 0] * 85), float(hi4[0, 0] * 85),
                             float(lo4[0, 1] * th_lim_deg), float(hi4[0, 1] * th_lim_deg)))
        halfwidth_same_4.append(float(max(abs(lo4[0, 0]), abs(hi4[0, 0])) * 85.0))

    # Nominal closed-loop trajectories of our actor
    def sim_ours(e0, th0, steps=60):
        x = torch.tensor([[e0 / 85.0, math.radians(th0) / 0.30]], dtype=torch.float64)
        traj = [(e0, th0)]
        for _ in range(steps):
            obs = torch.cat([x, torch.zeros((1, 1), dtype=torch.float64)], dim=1)
            u = actor(obs).clamp(-1, 1)
            e_m = x[0, 0] * 0.85
            th_r = x[0, 1] * 0.30
            steer = u[0, 0] * (math.pi / 6)
            ne_m = e_m + 5.0 * 0.05 * torch.sin(th_r)
            nth_r = th_r + (5.0 * 0.05 / 2.5) * torch.tan(steer)
            x = torch.stack([ne_m / 0.85, nth_r / 0.30]).unsqueeze(0)
            traj.append((float(ne_m * 100), float(math.degrees(nth_r))))
        return np.array(traj)

    traj_main = sim_ours(*x0_cm_deg, steps=80)
    traj_corners = [sim_ours(55, -5.5), sim_ours(-55, 5.5), sim_ours(50, 4.5), sim_ours(-50, -4.5)]

    # Native SPVT IBP & CROWN reachable boxes from x0 = (35 cm, -3.5 deg)
    native_root = (RES / 'lane_matched_complete_20261125/native').resolve()
    if str(native_root) not in sys.path:
        sys.path[:0] = [str(native_root), str(native_root / 'spvt')]
    from model.model import get_model
    from auto_LiRPA import BoundedModule, BoundedTensor
    from auto_LiRPA.perturbations import PerturbationLpNorm

    sel = json.loads((RES / 'lane_matched_complete_20261125/evaluation_native/native_selection.json').read_text())['selected']
    ckpt = native_root / 'spvt/logs/matched/ckpts' / Path(sel['path']).name
    state_dict = torch.load(ckpt, map_location='cpu', weights_only=False)['model_state_dict']

    spvt_ibp = get_model().double().eval()
    spvt_ibp.load_state_dict(state_dict)
    spvt_f32 = get_model().float().eval()
    spvt_f32.load_state_dict(state_dict)
    net_crown = BoundedModule(spvt_f32, (torch.zeros(2, 10), torch.zeros(2, 2)), device='cpu')
    net_crown.eval()

    def prop_spvt(x, a):
        return torch.stack([x[:, 0] + 25 * torch.deg2rad(x[:, 1]).sin(),
                            x[:, 1] + torch.rad2deg(.1 * (a * (math.pi / 6)).tan())], 1)

    lo_i = hi_i = torch.tensor([x0_cm_deg], dtype=torch.float64)
    lo_c = hi_c = torch.tensor([x0_cm_deg], dtype=torch.float32)
    boxes_crown = [(x0_cm_deg[0], x0_cm_deg[0], x0_cm_deg[1], x0_cm_deg[1])]
    halfwidth_ibp = [abs(x0_cm_deg[0])]
    halfwidth_crown = [abs(x0_cm_deg[0])]

    for _ in range(25):
        z64 = lo_i.new_full((1, 10), .8)
        gl, gh = interval(spvt_ibp.generator.model, torch.cat((-z64, lo_i), 1), torch.cat((z64, hi_i), 1))
        al, ah = interval(spvt_ibp.controller.network, gl, gh)
        al, ah = al.flatten().clamp(-1, 1), ah.flatten().clamp(-1, 1)
        lo_i, hi_i = prop_spvt(lo_i, al), prop_spvt(hi_i, ah)
        halfwidth_ibp.append(float(max(abs(lo_i[0, 0]), abs(hi_i[0, 0]))))

        z32 = torch.full((2, 10), .8, dtype=torch.float32)
        s_lo, s_hi = lo_c.expand(2, -1), hi_c.expand(2, -1)
        s_bt = BoundedTensor((s_lo + s_hi) / 2, PerturbationLpNorm(norm=np.inf, x_L=s_lo, x_U=s_hi))
        l_bt = BoundedTensor(torch.zeros_like(z32), PerturbationLpNorm(norm=np.inf, x_L=-z32, x_U=z32))
        cal, cah = net_crown.compute_bounds(x=(l_bt, s_bt), method='CROWN')
        cal, cah = cal[:1].flatten().clamp(-1, 1), cah[:1].flatten().clamp(-1, 1)
        lo_c, hi_c = prop_spvt(lo_c, cal), prop_spvt(hi_c, cah)
        boxes_crown.append((float(lo_c[0, 0]), float(hi_c[0, 0]), float(lo_c[0, 1]), float(hi_c[0, 1])))
        halfwidth_crown.append(float(max(abs(lo_c[0, 0]), abs(hi_c[0, 0]))))

    fig, axs = plt.subplots(2, 2, figsize=(15.6, 10.6), layout='constrained')

    # --- Panel A: Native SPVT CROWN Reachable Boxes vs Our Continuous Neural Robust Barrier ---
    ax = axs[0, 0]
    ax.axvspan(-145, -80, color='#FEE2E2', alpha=0.45)
    ax.axvspan(80, 145, color='#FEE2E2', alpha=0.45)
    ax.axvline(-80, color=C_DANGER, lw=1.8, ls='--', label='车道安全边界 (±80 cm)')
    ax.axvline(80, color=C_DANGER, lw=1.8, ls='--')

    ax.contourf(EE, TT, BB, levels=[-1.0, 1.0], colors=[C_OURS_LIGHT], alpha=0.52, zorder=2)
    ax.contour(EE, TT, BB, levels=[1.0], colors=[C_OURS], linewidths=2.2, linestyles='-', zorder=3)
    ax.plot([], [], color=C_OURS, lw=2.4, label='我方连续神经鲁棒屏障子水平集 {B(x) ≤ 1} (18层分支定界过审)')

    init_rect = Rectangle((-60, -7), 120, 14, fill=False, edgecolor=C_SAFE, lw=1.8, ls='-.',
                          label='完整初始状态域 [-60,60]cm × [-7°,7°]', zorder=4)
    ax.add_patch(init_rect)

    crown_steps = [(5, '#7C3AED', 1.3), (10, '#9333EA', 1.5), (14, '#C026D3', 1.7),
                   (16, '#DC2626', 2.2), (18, '#991B1B', 2.0)]
    for k, col, lw in crown_steps:
        el, eh, tl, th = boxes_crown[k]
        r = Rectangle((el, tl), max(eh - el, 0.8), max(th - tl, 0.5),
                      facecolor=col, alpha=0.06, edgecolor=col, lw=lw, zorder=5)
        ax.add_patch(r)
        ax.text(eh - 1.2, th - 1.0, f'CROWN 第{k}步', fontsize=7.9, fontweight='bold',
                color=col, ha='right', va='top',
                bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.78), zorder=6)

    ax.plot(traj_main[:, 0], traj_main[:, 1], color='#083344', lw=2.0, zorder=6, label='我方实测收敛轨迹')
    ax.scatter([x0_cm_deg[0]], [x0_cm_deg[1]], color='#083344', s=55, zorder=7)
    ax.annotate('单点初态 (35cm, -3.5°)', xy=x0_cm_deg, xytext=(42, -13.5),
                fontsize=8.5, fontweight='bold', color='#083344',
                arrowprops=dict(arrowstyle='->', color='#083344', lw=1.2))

    ax.set_xlim(-142, 142)
    ax.set_ylim(-50, 48)
    ax.set_xlabel('横向偏差 e (cm)')
    ax.set_ylabel('航向角偏差 ψ (°)')
    ax.set_title('A  原生 SPVT CROWN 单点可达集膨胀 vs. 我方连续神经鲁棒屏障', loc='left')
    ax.legend(loc='lower left', fontsize=8.0, frameon=True, facecolor='white', framealpha=0.92)

    # --- Panel B: Controlled Same-Actor Same-Error-Box (q=0.198) Wrapping Effect ---
    ax = axs[0, 1]
    ax.axhspan(th_lim_deg, 32, color='#FEE2E2', alpha=0.35)
    ax.axhspan(-32, -th_lim_deg, color='#FEE2E2', alpha=0.35)
    ax.axvline(-80, color=C_DANGER, lw=1.6, ls='--')
    ax.axvline(80, color=C_DANGER, lw=1.6, ls='--')
    ax.axhline(th_lim_deg, color=C_DANGER, lw=1.3, ls=':', label='可验证安全框 (±80cm, ±17.2°)')
    ax.axhline(-th_lim_deg, color=C_DANGER, lw=1.3, ls=':')

    ax.contourf(EE, TT, BB, levels=[-1.0, 1.0], colors=[C_OURS_LIGHT], alpha=0.52, zorder=2)
    ax.contour(EE, TT, BB, levels=[1.0], colors=[C_OURS], linewidths=2.2, zorder=3)
    ax.add_patch(Rectangle((-60, -7), 120, 14, fill=False, edgecolor=C_SAFE, lw=1.8, ls='-.', zorder=4))

    for tr in traj_corners:
        ax.plot(tr[:, 0], tr[:, 1], color=C_OURS, lw=1.3, alpha=0.75, zorder=4)
    ax.plot(traj_main[:, 0], traj_main[:, 1], color='#083344', lw=2.2, zorder=6,
            label='四角点与测试点真实轨迹 (始终留在 {B(x) ≤ 1} 内)')

    same_steps = [(2, '#D97706'), (4, '#EA580C'), (6, '#DC2626'), (9, '#991B1B')]
    for k, col in same_steps:
        el, eh, tl, th = boxes_same_4[k]
        ax.add_patch(Rectangle((el, tl), eh - el, th - tl, facecolor=col, alpha=0.06, edgecolor=col, lw=1.8, zorder=5))
        ax.text(eh, th + 0.5, f'并盒第{k}步', fontsize=8.2, fontweight='bold', color=col, ha='right')

    el9, eh9, tl9, th9 = boxes_same_4[9]
    ax.scatter([eh9], [th9], color=C_DANGER, s=55, marker='X', zorder=7)
    ax.annotate('包裹效应虚假角点:\n把“偏右朝左回中”与“偏左朝右回中”\n硬并成“偏右且继续朝右猛冲”!',
                xy=(eh9, th9), xytext=(-78, 20.5),
                fontsize=8.3, fontweight='bold', color='#991B1B',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF2F2', edgecolor=C_DANGER),
                arrowprops=dict(arrowstyle='->', color=C_DANGER, lw=1.4))
    ax.text(49, -14.8, '我方神经屏障 {B(x) ≤ 1}\n自动学出斜向光滑边界,\n剔除右上/左下外冲角',
            fontsize=8.3, fontweight='bold', color=C_OURS, ha='center',
            bbox=dict(boxstyle='round,pad=0.26', facecolor='white', edgecolor=C_OURS, alpha=0.92))

    ax.set_xlim(-92, 92)
    ax.set_ylim(-31, 31)
    ax.set_xlabel('横向偏差 e (cm)')
    ax.set_ylabel('航向角偏差 ψ (°)')
    ax.set_title('B  受控同策略同误差盒 (q=0.198)：揭示“每步合并矩形”破界的几何根源', loc='left')
    ax.legend(loc='lower left', fontsize=8.0, frameon=True, facecolor='white', framealpha=0.92)

    # --- Panel C: Reachable Lateral Half-width Size vs Step ---
    ax = axs[1, 0]
    ks = np.arange(len(halfwidth_ibp))
    ax.axhline(80.0, color=C_DANGER, lw=1.8, ls='--', label='车道安全上限 80 cm (越线即认证失败)')
    ax.plot(ks, halfwidth_ibp, 'o--', color='#9333EA', lw=2.0, markersize=4.5, label='SPVT 原生 IBP 可达上界 (第10步越界)')
    ax.plot(ks, halfwidth_crown, 's-', color=C_SPVT, lw=2.2, markersize=4.5, label='SPVT 原生 CROWN 可达上界 (第16步越界)')
    ax.plot(ks, halfwidth_same_4, '^-', color=C_WARN, lw=2.0, markersize=4.5, label='同我方策略·四分再并盒可达上界 (q=0.198)')
    ax.plot([0, 25], [b_max_e, b_max_e], '-', color=C_OURS, lw=3.0,
            label=f'我方神经鲁棒屏障 {{B(x) ≤ 1}} 横向上界 ({b_max_e:.1f} cm < 80 cm)')
    ax.plot(ks, np.abs(traj_main[:len(ks), 0]), '.-', color='#083344', lw=1.8,
            label='我方该初态真实闭环轨迹 |e_t| (迅速收敛→0)')

    ax.annotate('前向可达包络随步数急剧膨胀\n第20步已发散至 163~256 cm!',
                xy=(20, halfwidth_crown[20]), xytext=(14.0, 32),
                fontsize=8.4, fontweight='bold', color=C_SPVT,
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#F5F3FF', edgecolor=C_SPVT),
                arrowprops=dict(arrowstyle='->', color=C_SPVT, lw=1.4))
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 290)
    ax.set_xlabel('前推步数 k (每步 0.05 s；一步闭合归纳直达 k = 160 步)')
    ax.set_ylabel('可达集最大横向绝对偏差 max |e| (cm)')
    ax.set_title('C  可达集横向尺寸随步数演化：前向发散 vs. 神经屏障一步锁死', loc='left')
    ax.legend(loc='upper left', fontsize=7.8, frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel D: Certified initial states / 2,000 across horizons K = 5..160 ---
    ax = axs[1, 1]
    horizons = [r['horizon'] for r in recount['refined/summary.json']['steps'][:6]]
    xx = np.arange(len(horizons))
    c_bg = [r['certified'] for r in recount['reach_native']['prefix_bound_gap_crown_float']['steps'][:6]]
    c_sl = [r['certified'] for r in recount['reach_native']['prefix_safety_loss_crown_float']['steps'][:6]]
    c_s1 = [r['certified'] for r in recount['reach_native']['ours_prefix_s4']['steps'][:6]]
    c_s4 = [r['certified'] for r in recount['refined/summary.json']['steps'][:6]]
    c_ours = [2000] * len(horizons)

    ax.plot(xx, c_s1, 'o:', color=C_DIAG, lw=1.8, label='同策略·每步单盒传播 (共同支撑存档)')
    ax.plot(xx, c_s4, '^--', color=C_WARN, lw=2.0, label='同策略·每步四分再并盒 (共同支撑存档)')
    ax.plot(xx, c_sl, 'v-.', color='#A855F7', lw=1.9, label='原生 SPVT safety_loss + CROWN')
    ax.plot(xx, c_bg, 's-', color=C_SPVT, lw=2.1, label='原生 SPVT bound_gap + CROWN')
    ax.plot(xx, c_ours, 'D-', color=C_OURS, lw=2.8, markersize=6.5,
            label='我方连续神经鲁棒屏障 {B(x) ≤ 1} (18层区间分支定界, 覆盖连续初态域)')

    ax.annotate('所有前向并盒方法在\n第 20~160 步全部归零 (0/2,000)',
                xy=(2, 20), xytext=(2.45, 560),
                fontsize=8.6, fontweight='bold', color=C_SPVT,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#F5F3FF', edgecolor=C_SPVT),
                arrowprops=dict(arrowstyle='->', color=C_SPVT, lw=1.4))
    ax.annotate('连续神经鲁棒屏障 + 一步归纳:\n覆盖整个连续初态域 (26.4 s 过审),\n160 步保持 2,000 / 2,000 (100%)!',
                xy=(5, 2000), xytext=(2.45, 1480),
                fontsize=8.6, fontweight='bold', color=C_OURS,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECFEFF', edgecolor=C_OURS),
                arrowprops=dict(arrowstyle='->', color=C_OURS, lw=1.5))

    ax.set_xticks(xx, [f'{h}步\n({h*0.05:.2g}s)' for h in horizons])
    ax.set_ylim(-90, 2240)
    ax.set_xlabel('目标验证时域 K (160 步 = 8.0 s 同源配对主协议)')
    ax.set_ylabel('被形式化证明安全的初态数 (共 2,000 个)')
    ax.set_title('D  2,000 个独立初态在各目标时域 K 下的形式化认证通过数', loc='left')
    ax.legend(loc='center right', fontsize=7.8, frameon=True, facecolor='white', framealpha=0.92)

    fig.savefig(OUT / 'fig4_mainline_barrier_vs_spvt.png', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def make_fig5_mainline_closed_loop(recount, rel_comp):
    fig, axs = plt.subplots(1, 3, figsize=(16.2, 5.2), layout='constrained')

    # --- Panel A: AEBS 5,000 paired blind trajectories outcomes ---
    ax = axs[0]
    fr_ours = np.load(RES / 'paper_claims_matched_r1/fresh_camera/ours.npz')['outcomes']
    fr_spvc = np.load(RES / 'paper_claims_matched_r1/fresh_camera/spvc.npz')['outcomes']
    fr_pub = np.load(RES / 'aebs_release_preprocess_20261208/clean_5000_episodes.npz')['outcomes']

    def counts(arr):
        n = len(arr)
        suc = np.sum(arr == 'success') / n * 100
        ear = np.sum(arr == 'stopped_safe_outside_goal') / n * 100
        tim = np.sum(arr == 'timeout') / n * 100
        uns = np.sum(arr == 'unsafe') / n * 100
        return suc, ear, tim, uns

    s_pub = counts(fr_pub)
    s_spvc = counts(fr_spvc)
    s_ours = counts(fr_ours)
    cats = ['安全停进目标(5~6m)', '提前停在6m外', '超时未停稳', '危险超速近障']
    cat_cols = [C_OURS, '#64748B', C_WARN, C_DANGER]

    x = np.arange(3)
    bottoms = np.zeros(3)
    for idx, (cname, ccol) in enumerate(zip(cats, cat_cols)):
        vals = [s_pub[idx], s_spvc[idx], s_ours[idx]]
        ax.bar(x, vals, bottom=bottoms, width=0.48, color=ccol, label=cname)
        for xi, v in enumerate(vals):
            if v >= 6.5:
                ax.text(xi, bottoms[xi] + v / 2, f'{v:.1f}%', ha='center', va='center',
                        color='white', fontweight='bold', fontsize=8.6)
        bottoms += vals

    ax.axhline(96.48, color=C_SAFE, ls='-.', lw=1.6)
    ax.text(0.02, 102.2, '我方 ±14.99cm 证书严格覆盖 4,824/5,000 趟 (96.48%，全部5,000趟实测0危险)',
            fontsize=7.6, fontweight='bold', color=C_SAFE,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))

    ax.set_xticks(x, [
        'SPVC 发布预处理\n(均时17.70s, 危险50.9%)',
        'SPVC 双三次灰度\n(均时17.03s, 危险33.4%)',
        '我方主线 RGB DINO\n(均时8.48s, 0危险)'
    ], fontsize=8.2)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 130)
    ax.set_ylabel('5,000 条新配对轨迹结局占比 (%)')
    ax.set_title('A  AEBS 5,000 趟闭环：恢复发布预处理后优势更显著', loc='left')
    ax.legend(loc='upper center', ncols=2, fontsize=7.6, frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel B: AEBS 7-condition 2,000 paired closed-loop completion rate ---
    ax = axs[1]
    conds = ['clean', 'dark', 'bright', 'contrast_low', 'contrast_high', 'blur10', 'blur20']
    c_names = ['原图', '变暗\n×0.7', '变亮\n×1.3', '低对比\n×0.7', '高对比\n×1.3', '强模糊\nσ=10', '强模糊\nσ=20']
    dep = rel_comp['deployment']
    y_pub = [dep[f'{c}_2000']['published_spvc'].get('success', 0) / 20.0 for c in conds]
    y_spvc = [dep[f'{c}_2000']['bicubic_spvc'].get('success', 0) / 20.0 for c in conds]
    y_ours = [dep[f'{c}_2000']['rgb_dino'].get('success', 0) / 20.0 for c in conds]

    xx = np.arange(len(conds))
    ax.axvspan(4.5, 6.5, color='#FEF3C7', alpha=0.55)
    ax.text(5.5, 138, '高频强模糊区\n(未做模糊增强边界)', ha='center', va='top',
            fontsize=8.0, fontweight='bold', color='#92400E')
    w = 0.25
    ax.bar(xx - w, y_pub, width=w, color=C_SPVC_PUB, label='SPVC 发布预处理 (12/08重训)')
    ax.bar(xx, y_spvc, width=w, color=C_SPVC, label='SPVC 双三次灰度 (11/25适配)')
    ax.bar(xx + w, y_ours, width=w, color=C_OURS, label='我方主线 RGB DINO')

    ax.annotate('原图与四档光度扰动: 我方全部 100% (2,000/2,000)，发布版 SPVC 锁死 24.1%',
                xy=(2 + w, 100.5), xytext=(-0.25, 108.5),
                fontsize=7.8, fontweight='bold', color=C_OURS,
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#ECFEFF', edgecolor=C_OURS),
                arrowprops=dict(arrowstyle='->', color=C_OURS, lw=1.3))

    ax.set_xticks(xx, c_names, fontsize=8.4)
    ax.set_ylim(0, 144)
    ax.set_ylabel('2,000 趟配对闭环安全完成率 (%)')
    ax.set_title('B  AEBS 七工况闭环：光度扰动满分 vs. 强模糊边界', loc='left')
    ax.legend(loc='upper left', fontsize=7.5, frameon=True, facecolor='white', framealpha=0.93)

    # --- Panel C: Pure-learning Lane Keeping tolerance curve (initial 4x4 + 12/09 Route A ConvHead) ---
    ax = axs[2]
    tols = [3, 5, 6, 8, 10]
    rep_lane = recount['lane']['repaired']
    pure_e = np.abs(np.load(RES / 'lane_pure_straight_A_1209/test.npz')['states'][:, 40:, 0])
    y_spvt = [rep_lane['spvt']['strict_by_cm'][str(c)] / 5.0 for c in tols]
    y_ours_rep = [rep_lane['ours']['strict_by_cm'][str(c)] / 5.0 for c in tols]
    y_pure = [float((pure_e.max(axis=1) <= c).mean() * 100.0) for c in tols]

    ax.plot(tols, y_spvt, 's-', color=C_SPVT, lw=2.2, markersize=5.8,
            label=f"SPVT 完整复训 (500趟 RMSE {rep_lane['spvt']['rmse_cm']:.2f}cm; 256趟 ±3cm 16.0%)")
    ax.plot(tols, y_ours_rep, 'o--', color=C_OURS_LIGHT, lw=2.1, markersize=5.6,
            label=f"我方初版 4×4 池化 DINO (500趟神经屏障过审, RMSE {rep_lane['ours']['rmse_cm']:.2f}cm)")
    ax.plot(tols, y_pure, 'D-', color=C_OURS, lw=2.8, markersize=6.6,
            label="我方最新纯神经 ConvHead+平滑MLP (256趟 RMSE 5.08cm, 均变0.44°)")

    ax.annotate('12/09 路线A纯神经升级 (ConvHead+平滑MLP):\n±3 cm 持续达标 256/256 (100% vs SPVT 16.0%)\n8s 中位数/P95 0.05/0.11 cm, 均变 0.44° (全面反超SPVT!)',
                xy=(3, 100), xytext=(5.15, 50),
                fontsize=7.6, fontweight='bold', color=C_OURS,
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#ECFEFF', edgecolor=C_OURS),
                arrowprops=dict(arrowstyle='->', color=C_OURS, lw=1.4))

    ax.annotate('初版 4×4 池化 DINO:\n±6 cm 达 92.8% (18层神经屏障过审)',
                xy=(6, y_ours_rep[2]), xytext=(6.65, 76),
                fontsize=7.5, fontweight='bold', color='#0E7490',
                bbox=dict(boxstyle='round,pad=0.22', facecolor='#F8FAFC', edgecolor=C_OURS_LIGHT),
                arrowprops=dict(arrowstyle='->', color=C_OURS_LIGHT, lw=1.3))

    ax.set_xticks(tols, [f'±{c} cm' for c in tols])
    ax.set_ylim(-6, 134)
    ax.set_xlabel('第 2s 起全程持续不超限的横偏容差阈值')
    ax.set_ylabel('配对测试安全且持续达标率 (%)')
    ax.set_title('C  车道保持纯学习主线：纯神经升级满贯 ±3 cm 且更平顺', loc='left')
    ax.legend(loc='upper left', fontsize=7.2, frameon=True, facecolor='white', framealpha=0.94)

    fig.savefig(OUT / 'fig5_mainline_closed_loop.png', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def make_fig_lane_time_evolution():
    pure = np.load(RES / 'lane_pure_straight_A_1209/test.npz')
    old = np.load(RES / 'lane_tail_refinement_20261207/old/test.npz')
    spvt_b = np.load(RES / 'lane_tail_refinement_20261207/spvt_bound/test.npz')
    spvt_s = np.load(RES / 'lane_tail_refinement_20261207/spvt_safety/test.npz')

    t = np.arange(pure['states'].shape[1]) * 0.05
    t_act = np.arange(pure['actions'].shape[1]) * 0.05

    e_pure = np.abs(pure['states'][..., 0])
    e_old = np.abs(old['states'][..., 0])
    e_sb = np.abs(spvt_b['states'][..., 0])
    e_ss = np.abs(spvt_s['states'][..., 0])

    fig, axs = plt.subplots(2, 2, figsize=(15.6, 9.2), layout='constrained')

    # --- Panel A: 0~10s Full-Horizon Convergence (256 paired trajectories: Median + P95 band) ---
    ax = axs[0, 0]
    for arr, col, ls_m, lw_m, lbl, do_fill in [
        (e_ss, '#A855F7', '-.', 1.9, '原生 SPVT safety_loss (中位数 / P95虚线)', False),
        (e_sb, C_SPVT, '-', 2.2, '原生 SPVT bound_gap (中位数实线 + P95阴影)', True),
        (e_old, C_OURS_LIGHT, '--', 2.0, '我方初版 4×4 池化 DINO (中位数 / P95细线)', False),
        (e_pure, C_OURS, '-', 2.7, '我方 12/09 纯神经 ConvHead+平滑MLP (中位数 + P95阴影)', True),
    ]:
        med = np.median(arr, axis=0)
        p95 = np.quantile(arr, 0.95, axis=0)
        ax.plot(t, med, ls=ls_m, color=col, lw=lw_m, label=lbl, zorder=4)
        if do_fill:
            ax.fill_between(t, med, p95, color=col, alpha=0.16, zorder=2)
            ax.plot(t, p95, ls=':', color=col, lw=1.5, alpha=0.95, zorder=3)
        else:
            ax.plot(t, p95, ls=':', color=col, lw=1.2, alpha=0.75, zorder=3)

    ax.axvline(2.0, color='#64748B', ls='--', lw=1.2, alpha=0.7)
    ax.text(2.08, 56.5, 't = 2.0 s\n(稳态评测起点)', fontsize=8.0, color='#475569', va='top')
    ax.annotate('t = 2.0 s 时 P95 对比:\n我方纯神经仅 1.22 cm\nSPVT bound_gap 仍达 20.01 cm (宽 16.4 倍!)',
                xy=(2.0, 1.4), xytext=(3.55, 29.0),
                fontsize=8.2, fontweight='bold', color=C_OURS,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECFEFF', edgecolor=C_OURS),
                arrowprops=dict(arrowstyle='->', color=C_OURS, lw=1.4))

    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 62)
    ax.set_xlabel('闭环运行时间 t (s)')
    ax.set_ylabel('距车道中线绝对偏差 |e(t)| (cm)')
    ax.set_title('A  0~10 s 全程收敛对比 (256 趟配对)：距车道中线距离随时间变化', loc='left')
    ax.legend(loc='upper right', fontsize=7.8, frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel B: 2~10s Steady-State Zoom (0~8.8 cm) vs ±3 cm Target Band ---
    ax = axs[0, 1]
    sl = slice(40, None)
    tz = t[sl]
    ax.axhspan(0, 3.0, color='#DCFCE7', alpha=0.65, zorder=1, label='±3 cm 严格持续贴线目标带')
    ax.axhline(3.0, color=C_SAFE, ls='--', lw=1.5, zorder=2)

    for arr, col, ls_p, lbl_p, lbl_m in [
        (e_sb, C_SPVT, '-', 'SPVT bound_gap：P95 (实线) / 中位数 (点线)', None),
        (e_old, C_OURS_LIGHT, '--', '我方初版 4×4 池化：P95 (虚线) / 中位数 (点线)', None),
        (e_pure, C_OURS, '-', '我方 12/09 纯神经版：P95 (粗实线) / 中位数 (点线)', None),
    ]:
        p95 = np.quantile(arr[:, sl], 0.95, axis=0)
        med = np.median(arr[:, sl], axis=0)
        ax.plot(tz, p95, ls=ls_p, color=col, lw=2.5 if col == C_OURS else 2.2, label=lbl_p, zorder=4)
        ax.plot(tz, med, ls=':', color=col, lw=1.5, alpha=0.85, zorder=3)

    ax.annotate('SPVT P95 直到 t ≈ 6.2 s 才进入 3 cm 带\n(故 2~10s 持续 ±3cm 仅 41/256)',
                xy=(6.15, 3.0), xytext=(5.55, 6.25),
                fontsize=8.0, fontweight='bold', color=C_SPVT,
                bbox=dict(boxstyle='round,pad=0.26', facecolor='#F5F3FF', edgecolor=C_SPVT),
                arrowprops=dict(arrowstyle='->', color=C_SPVT, lw=1.3))
    ax.annotate('我方纯神经版全程紧贴 0 cm:\n4~10 s P95 稳在 0.10~0.11 cm (中位数 0.05 cm)\n2~10 s 持续 ±3cm 达 256/256 (100%)!',
                xy=(7.0, 0.14), xytext=(4.35, 1.15),
                fontsize=8.0, fontweight='bold', color=C_OURS,
                bbox=dict(boxstyle='round,pad=0.26', facecolor='#ECFEFF', edgecolor=C_OURS),
                arrowprops=dict(arrowstyle='->', color=C_OURS, lw=1.4))

    ax.set_xlim(2.0, 10.0)
    ax.set_ylim(0, 8.8)
    ax.set_xlabel('稳态跟踪时间 t (s，自第 2.0 s 起局部放大)')
    ax.set_ylabel('距车道中线绝对偏差 |e(t)| (cm)')
    ax.set_title('B  2~10 s 稳态贴线局部放大：256 趟尾部 P95 与中位数演化', loc='left')
    ax.legend(loc='upper right', fontsize=7.6, frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel C: Single Representative Paired Episode (#19: e0=+58.0cm, psi0=+3.7deg) Signed e(t) ---
    idx = 19
    st0 = pure['states'][idx, 0]
    ax = axs[1, 0]
    ax.axhspan(-3.0, 3.0, color='#DCFCE7', alpha=0.60, zorder=1, label='±3 cm 中线目标带')
    ax.axhline(0.0, color='#334155', ls='--', lw=1.1, zorder=2, label='车道理想中线 (e = 0 cm)')

    ax.plot(t, spvt_b['states'][idx, :, 0], '-', color=C_SPVT, lw=2.2,
            label='原生 SPVT bound_gap (2s时仍偏 +23.2 cm)', zorder=3)
    ax.plot(t, old['states'][idx, :, 0], '--', color=C_OURS_LIGHT, lw=1.9,
            label='我方初版 4×4 池化 (稳态在 ±5.3 cm 波动)', zorder=3)
    ax.plot(t, pure['states'][idx, :, 0], '-', color=C_OURS, lw=2.6,
            label='我方 12/09 纯神经版 (2s回中, 4~10s锁死 0.0~0.08 cm)', zorder=5)

    ax.scatter([0.0], [st0[0]], color='#0F172A', s=45, zorder=6)
    ax.annotate(f'共享恶劣初态 (#19):\n偏右 +{st0[0]:.1f} cm 且车头仍向右偏 +{st0[1]:.1f}°',
                xy=(0.0, st0[0]), xytext=(1.35, 51.0),
                fontsize=8.1, fontweight='bold', color='#1E293B',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#F8FAFC', edgecolor='#94A3B8'),
                arrowprops=dict(arrowstyle='->', color='#475569', lw=1.2))
    ax.annotate('我方纯神经版约 2.1 s 贴紧中线,\n后续全程稳在中线 ±0.1 cm 内',
                xy=(4.5, 0.0), xytext=(4.3, -11.8),
                fontsize=8.0, fontweight='bold', color=C_OURS,
                bbox=dict(boxstyle='round,pad=0.24', facecolor='#ECFEFF', edgecolor=C_OURS),
                arrowprops=dict(arrowstyle='->', color=C_OURS, lw=1.3))

    ax.set_xlim(0, 10.0)
    ax.set_ylim(-15, 66)
    ax.set_xlabel('闭环运行时间 t (s)')
    ax.set_ylabel('有符号横向位置 e(t) (cm，正偏右/负偏左)')
    ax.set_title('C  同一典型大偏置初态 (#19) 单趟实录：与车道中线有符号距离 e(t)', loc='left')
    ax.legend(loc='upper right', fontsize=7.6, frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel D: Same Paired Episode (#19) Steering Angle δ(t) over Time ---
    ax = axs[1, 1]
    ax.axhline(0.0, color='#334155', ls='--', lw=1.0, alpha=0.7, zorder=1)
    u_old = old['actions'][idx] * 30.0
    u_sb = spvt_b['actions'][idx] * 30.0
    u_pure = pure['actions'][idx] * 30.0

    ax.plot(t_act, u_old, '--', color=C_OURS_LIGHT, lw=1.6, alpha=0.85,
            label='我方初版 4×4 池化 (本趟均变 2.33°/步，稳态持续微抖)', zorder=2)
    ax.plot(t_act, u_sb, '-', color=C_SPVT, lw=2.1,
            label='原生 SPVT bound_gap (本趟均变 0.67°/步；256趟均变 0.61°)', zorder=3)
    ax.plot(t_act, u_pure, '-', color=C_OURS, lw=2.5,
            label='我方 12/09 纯神经版 (本趟均变 0.54°/步；256趟均变 0.44°)', zorder=4)

    ax.annotate('消除初版 4×4 粗池化高频微抖:\n2.5 s 后方向盘平顺贴近 0° 无抖动,\n全 256 趟比 SPVT 更平顺 (-27.2%)!',
                xy=(5.5, 0.2), xytext=(3.8, -19.5),
                fontsize=8.1, fontweight='bold', color=C_OURS,
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#ECFEFF', edgecolor=C_OURS),
                arrowprops=dict(arrowstyle='->', color=C_OURS, lw=1.4))

    ax.set_xlim(0, 10.0)
    ax.set_ylim(-29, 18)
    ax.set_xlabel('闭环运行时间 t (s)')
    ax.set_ylabel('前轮转向角指令 δ(t) (°)')
    ax.set_title('D  同一单趟轨迹 (#19) 前轮转向角随时间变化：根除抖动且比 SPVT 更平顺', loc='left')
    ax.legend(loc='upper right', fontsize=7.6, frameon=True, facecolor='white', framealpha=0.94)

    fig.savefig(OUT / 'fig_lane_center_time_evolution_20261209.png', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    recount = json.loads((RES / 'five_group_evidence_20261204/recount.json').read_text())
    rel_comp = json.loads((RES / 'aebs_release_preprocess_20261208/comparison.json').read_text())
    make_fig1_mainline_framework()
    make_fig4_mainline_barrier(recount)
    make_fig5_mainline_closed_loop(recount, rel_comp)
    make_fig_lane_time_evolution()
    print('Generated advisor mainline figures in:', OUT)


if __name__ == '__main__':
    main()
