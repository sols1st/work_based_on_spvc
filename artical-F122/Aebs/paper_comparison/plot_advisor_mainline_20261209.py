"""Generate pure-learning mainline figures (fig1 & fig5) for the 2026-12-09 advisor report.

Excludes off-mainline geometric probes (12/07 straight-lane pixel-edge formula) and
hand-coded discrete kinematic braking laws so that every box and curve strictly reflects
the unified pure-learning framework.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / 'artical-F122'
RES = ART / 'results'
OUT = ROOT / 'docs/assets/advisor_report_mainline_20261209'

C_OURS = '#0F5C6E'
C_OURS_LIGHT = '#76C7C0'
C_SPVC = '#C04A2B'
C_SPVC_PUB = '#991B1B'
C_SPVT = '#6B4C9A'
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
            ('车道同图包复训表现', '160步 RMSE: 10.88 cm (±6cm 30.8%)\n原论文 200步奖励: 188.66 / 169.25\n证书: 20~200步认证 0 / 2,000'),
        ]),
        (0.04, 0.25, '我方框架\n(纯学习主线)', C_OURS, '#ECFEFF', [
            ('冻结DINOv2+轻量头+可逆代理', '真相机RGB直接监督纯神经网络头\n显式读出车距 d 或 (横偏e, 航向ψ)\n【收益】消除生成失配，验证网减 97.4%'),
            ('轨迹级保形预测 (Split CP)', '校准整趟极值 S_i = max_t |y_t - h(x_t)|_∞\n免分布假设给出有限样本整轨覆盖\n【收益】AEBS 半宽收紧 21.4倍至 14.67 cm'),
            ('一步鲁棒屏障 / 正不变集', '验证误差盒内全部1步后继留在集合内\n保留 (e, ψ) 对角耦合，兼容平滑损失\n【收益】单步归纳证完 160~400 步安全'),
            ('纯学习主线全面突破', 'AEBS: MAE 2.65 cm，5,000趟 100%达标\n车道: 纯DINO RMSE 7.29 cm (±6cm 92.8%)\n证书: AEBS 5.2万区间过审；车道200步100%'),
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

    # --- Panel C: Pure-learning Lane Keeping 500 paired episodes tolerance curve ---
    ax = axs[2]
    tols = [3, 5, 6, 8, 10]
    rep_lane = recount['lane']['repaired']
    y_spvt = [rep_lane['spvt']['strict_by_cm'][str(c)] / 5.0 for c in tols]
    y_ours_rep = [rep_lane['ours']['strict_by_cm'][str(c)] / 5.0 for c in tols]

    ax.plot(tols, y_spvt, 's-', color=C_SPVT, lw=2.3, markersize=6.2,
            label=f"SPVT 完整复训 (RMSE {rep_lane['spvt']['rmse_cm']:.2f}cm, 200步奖励 188.66)")
    ax.plot(tols, y_ours_rep, 'o-', color=C_OURS, lw=2.6, markersize=6.5,
            label=f"我方纯池化 DINO 过审版 (RMSE {rep_lane['ours']['rmse_cm']:.2f}cm, 奖励 191.38)")

    for c_i, v_s, v_o in zip(tols, y_spvt, y_ours_rep):
        if c_i in (6, 8, 10):
            ax.text(c_i, v_o + 3.2, f'{v_o:.1f}%', ha='center', va='bottom',
                    fontsize=8.3, fontweight='bold', color=C_OURS)
            ax.text(c_i, v_s - 6.2, f'{v_s:.1f}%', ha='center', va='top',
                    fontsize=8.1, fontweight='bold', color=C_SPVT)

    ax.annotate('±6 cm 持续达标率:\nSPVT 30.8% → 我方纯DINO 92.8% (+62.0%)\n且通过 18 层连续神经鲁棒屏障审计!',
                xy=(6, y_ours_rep[2]), xytext=(4.8, 56),
                fontsize=8.1, fontweight='bold', color=C_OURS,
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#ECFEFF', edgecolor=C_OURS),
                arrowprops=dict(arrowstyle='->', color=C_OURS, lw=1.4))

    ax.annotate('±3 cm 细粒度尾段 (0% vs 14.8%):\n受限于单层 4×4 粗池化分辨率,\n为下一步多尺度纯神经头改进点',
                xy=(3, 0.5), xytext=(4.8, 10),
                fontsize=7.8, color='#475569',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#F8FAFC', edgecolor='#94A3B8'),
                arrowprops=dict(arrowstyle='->', color='#64748B', lw=1.2))

    ax.set_xticks(tols, [f'±{c} cm' for c in tols])
    ax.set_ylim(-8, 123)
    ax.set_xlabel('第 2s 起全程持续不超限的横偏容差阈值')
    ax.set_ylabel('500 趟配对测试安全且持续达标率 (%)')
    ax.set_title('C  车道保持纯学习主线：±6~10 cm 与全程 RMSE 大幅领先', loc='left')
    ax.legend(loc='upper left', fontsize=7.6, frameon=True, facecolor='white', framealpha=0.93)

    fig.savefig(OUT / 'fig5_mainline_closed_loop.png', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    recount = json.loads((RES / 'five_group_evidence_20261204/recount.json').read_text())
    rel_comp = json.loads((RES / 'aebs_release_preprocess_20261208/comparison.json').read_text())
    make_fig1_mainline_framework()
    make_fig5_mainline_closed_loop(recount, rel_comp)
    print('Generated advisor mainline figures in:', OUT)


if __name__ == '__main__':
    main()
