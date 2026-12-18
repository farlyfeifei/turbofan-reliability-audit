# -*- coding: utf-8 -*-
"""Generate 5 publication-grade 300 DPI Simplified Chinese figures (v2: zero-overlap polish)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

BENCH = Path("/workspace/turbofan-audit-bench")
OUT_DIR = Path("/workspace/turbofan-audit-paper/latex_paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_REG_PATH = "/workspace/turbofan-audit-paper/figures/fonts/NotoSansCJKsc-Regular.otf"
FONT_BOLD_PATH = "/workspace/turbofan-audit-paper/figures/fonts/NotoSansCJKsc-Bold.otf"
font_manager.fontManager.addfont(FONT_REG_PATH)
font_manager.fontManager.addfont(FONT_BOLD_PATH)
FP_REG = font_manager.FontProperties(fname=FONT_REG_PATH)
FP_BOLD = font_manager.FontProperties(fname=FONT_BOLD_PATH)

plt.rcParams["font.family"] = FP_REG.get_name()
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_TEAL = "#0F766E"
C_GREEN = "#15803D"
C_AMBER = "#B45309"
C_ORANGE = "#D97706"
C_RED = "#B91C1C"
C_GRAY = "#64748B"

def load(rel):
    return json.loads((BENCH / rel).read_text(encoding="utf-8"))

p16 = load("analysis_round16a_seq_opt_and_budget/posthoc_design_success_16a.json")
bud = load("analysis_round16a_seq_opt_and_budget/budget_phase_transition_16a.json")
p15a = load("analysis_round15a_twosided_seq/posthoc_design_success_15a.json")
p15b = load("analysis_round15b_weighted_exact/posthoc_design_success_15b.json")
p14b = load("analysis_round14b_adaptive_exact/posthoc_design_success_14b.json")
p5 = load("analysis_round5/posthoc_seed_sensitivity.json")
miscal = load("analysis_round4/audit_d9_miscalibration.json")

# Figure 2 (zero-overlap legend at top)
def make_fig2():
    items = [
        ("V1 静态 SRS", 60.99, "single", "17/18"),
        ("Q1 概率比例 PPS", 67.43, "single", "18/18"),
        ("Q3 分库 γ PPS", 73.77, "single", "18/18"),
        ("Q4 截断尺度 PPS", 77.23, "single", "18/18"),
        ("Region-C 序贯域", 100*p15a["C1_exact"]["P18"], "counter", "16/18"),
        ("逆向序贯 (先 FD004)", 100*p15a["A1_exact"]["P18"], "counter", "17/18"),
        ("3+3+2 双边序贯", 100*p15a["B1_exact"]["P18"], "counter", "18/18"),
        ("S1 先 FD002 序贯", 100*p16["S1_ref_exact"]["P18"], "main", "18/18"),
        ("W2 逆权富集序贯", 100*p15b["W2_exact"]["P18"], "main", "18/18"),
        ("A1 序贯联合权重 (主推)", 100*p16["A1_exact"]["P18"], "best", "18/18"),
        ("A2 联合权重 + 富集", 100*p16["A2_exact"]["P18"], "alt", "17/18"),
    ]
    labels = [x[0] for x in items]
    vals = [x[1] for x in items]
    cats = [x[2] for x in items]
    locked = [x[3] for x in items]
    color_map = {
        "single": "#4A7BB7",
        "counter": "#C05656",
        "main": "#2A8C7D",
        "best": "#0F5132",
        "alt": "#D97706",
    }
    colors = [color_map[c] for c in cats]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y = np.arange(len(items))
    bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor="white", linewidth=0.8)

    ax.axvline(77.23, color=C_BLUE, linestyle=":", linewidth=1.1, alpha=0.85)
    ax.text(76.9, -0.78, "Q4 静态上限 77.23%", ha="right", va="bottom",
            fontproperties=FP_REG, fontsize=7.8, color=C_BLUE)

    ax.axvline(80.54, color=C_GREEN, linestyle="--", linewidth=1.1, alpha=0.85)
    ax.text(80.8, -0.78, "B=10 近似平台 ~80.5%", ha="left", va="bottom",
            fontproperties=FP_BOLD, fontsize=7.8, color=C_GREEN)

    ax.axvline(90.0, color=C_RED, linestyle="-.", linewidth=1.1, alpha=0.85)
    ax.text(90.4, 1.5, "90% 工程门槛\n(距 B=10 约差 9.5pp)", ha="left", va="center",
            fontproperties=FP_REG, fontsize=7.8, color=C_RED)

    for i, (bar, v, lk) in enumerate(zip(bars, vals, locked)):
        fmt = f"{v:.3f}%" if i >= 9 else f"{v:.2f}%"
        ax.text(v + 0.45, bar.get_y() + bar.get_height()/2,
                f"{fmt} [锁盘 {lk}]", va="center", ha="left",
                fontproperties=FP_BOLD if i == 9 else FP_REG,
                fontsize=8.2, color="#0F172A")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontproperties=FP_REG, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_ylim(len(items)-0.3, -1.35)
    ax.set_xlim(50, 99.5)
    ax.set_xlabel("精确设计层全对概率 P(正确数 = 18)（%，最坏 Type I ≤ 0.05）",
                  fontproperties=FP_BOLD, fontsize=9.2)
    ax.set_title("锁定主盘（B=10）下各阶段策略精确设计层性能与序贯机理对比",
                 fontproperties=FP_BOLD, fontsize=10.5, pad=36, color=C_NAVY)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    handles = [
        mpatches.Patch(color=color_map["single"], label="单阶段静态演进（V1→Q4）"),
        mpatches.Patch(color=color_map["counter"], label="序贯反例（顺序/双边/Region-C）"),
        mpatches.Patch(color=color_map["main"], label="序贯主线（S1→W2）"),
        mpatches.Patch(color=color_map["best"], label="主推策略 A1（锁盘 18/18）"),
        mpatches.Patch(color=color_map["alt"], label="富集变体 A2（锁盘 17/18）"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, 1.12),
              ncol=3, frameon=True, framealpha=0.95, prop=FP_REG, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_strategy_evolution.png", bbox_inches="tight")
    plt.close(fig)

# Figure 3 (clean legend at top of left panel, no arrow overlap on right panel)
def make_fig3():
    v1_p2 = p5["exact_enumeration"]["V1"]["P_reject_FD002_s11"]
    v1_p4 = p5["exact_enumeration"]["V1"]["P_reject_FD004_s11"]
    v1_18, v1_17, v1_16 = v1_p2*v1_p4, v1_p2*(1-v1_p4)+(1-v1_p2)*v1_p4, (1-v1_p2)*(1-v1_p4)

    q4_p2 = p14b["Q4_exact"]["FD002"]
    q4_p4 = p14b["Q4_exact"]["FD004"]
    q4_18, q4_17, q4_16 = q4_p2*q4_p4, q4_p2*(1-q4_p4)+(1-q4_p2)*q4_p4, (1-q4_p2)*(1-q4_p4)

    s1_p2 = p16["S1_ref_exact"]["P_FD002_reject"]
    s1_18 = p16["S1_ref_exact"]["P18"]
    s1_p4_fail2 = p16["component_powers"]["S1_n4"]
    s1_17 = (s1_p2 - s1_18) + (1 - s1_p2)*s1_p4_fail2
    s1_16 = (1 - s1_p2)*(1 - s1_p4_fail2)

    a1_p2 = p16["A1_exact"]["P_FD002_reject"]
    a1_18 = p16["A1_exact"]["P18"]
    a1_p4_fail2 = p16["component_powers"]["FD004_n4_opt"]
    a1_17 = (a1_p2 - a1_18) + (1 - a1_p2)*a1_p4_fail2
    a1_16 = (1 - a1_p2)*(1 - a1_p4_fail2)

    names = ["V1\n静态 SRS", "Q4\n截断 PPS", "S1\n先FD002序贯", "A1\n联合权重(主推)"]
    p18s = np.array([v1_18, q4_18, s1_18, a1_18]) * 100
    p17s = np.array([v1_17, q4_17, s1_17, a1_17]) * 100
    p16s = np.array([v1_16, q4_16, s1_16, a1_16]) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1.12, 1.0]})

    x = np.arange(len(names))
    w = 0.52
    ax1.bar(x, p18s, width=w, color=C_TEAL, label="正确数=18（全对）")
    ax1.bar(x, p17s, width=w, bottom=p18s, color=C_ORANGE, label="正确数=17（1不足）")
    ax1.bar(x, p16s, width=w, bottom=p18s+p17s, color="#CBD5E1", label="正确数=16（2不足）")

    for i in range(len(names)):
        lbl18 = f"{p18s[i]:.3f}%" if i == 3 else f"{p18s[i]:.2f}%"
        ax1.text(x[i], p18s[i]/2, lbl18, ha="center", va="center",
                 fontproperties=FP_BOLD, fontsize=8.4, color="white")
        ax1.text(x[i], p18s[i] + p17s[i]/2, f"{p17s[i]:.1f}%", ha="center", va="center",
                 fontproperties=FP_BOLD, fontsize=8.0, color="#1E293B")
        ax1.text(x[i], 101.2, f"P(16)={p16s[i]:.2f}%", ha="center", va="bottom",
                 fontproperties=FP_REG, fontsize=7.4, color="#475569")

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontproperties=FP_REG, fontsize=8.4)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("设计层概率占比（%）", fontproperties=FP_BOLD, fontsize=9.0)
    ax1.set_title("(a) 精确设计层正确判定数分布对比", fontproperties=FP_BOLD, fontsize=9.8, color=C_NAVY, pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, prop=FP_REG, fontsize=7.4)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    comp_labels = ["V1\nFD004 n=4", "Q4/S1\nFD004 n=4", "A1 联合\nFD004 n=4", "S1 温和\nFD004 n=5", "A1 联合\nFD004 n=5"]
    comp_vals = [
        v1_p4 * 100,
        p16["component_powers"]["S1_n4"] * 100,
        p16["component_powers"]["FD004_n4_opt"] * 100,
        p16["component_powers"]["S1_n5"] * 100,
        p16["component_powers"]["FD004_n5_opt"] * 100,
    ]
    comp_colors = ["#64748B", C_BLUE, "#2563EB", C_TEAL, C_GREEN]
    x2 = np.arange(len(comp_labels))
    bars2 = ax2.bar(x2, comp_vals, width=0.54, color=comp_colors, edgecolor="white")
    for b, v in zip(bars2, comp_vals):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.55, f"{v:.2f}%", ha="center", va="bottom",
                 fontproperties=FP_BOLD, fontsize=8.0, color="#0F172A")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(comp_labels, fontproperties=FP_REG, fontsize=7.9)
    ax2.set_ylim(68, 101.5)
    ax2.set_ylabel("FD004/drop_s11 单库检验功效（%）", fontproperties=FP_BOLD, fontsize=9.0)
    ax2.set_title("(b) 余量转移后 FD004 单库功效抬升机理", fontproperties=FP_BOLD, fontsize=9.8, color=C_NAVY, pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    ax2.annotate("早停释放余量抬升至 n=5 (+5.6pp)",
                 xy=(3.15, 96.4), xytext=(0.15, 98.2),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2),
                 fontproperties=FP_BOLD, fontsize=7.8, color=C_GREEN)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_outcome_distribution.png", bbox_inches="tight")
    plt.close(fig)

# Figure 4 (clean SRS annotation)
def make_fig4():
    Bs = [8, 9, 10, 11, 12, 13, 14]
    srs = [100 * bud["by_B"][str(b)]["static_SRS_best"]["P18"] for b in Bs]
    pps = [100 * bud["by_B"][str(b)]["static_PPS_best"]["P18"] for b in Bs]
    seq = [100 * bud["by_B"][str(b)]["sequential_best"]["P18"] for b in Bs]

    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.axvspan(8.75, 11.25, color="#ECFDF5", alpha=0.65, label="紧预算序贯占优区 (B=9~11)")
    ax.axvline(10, color=C_NAVY, linestyle="--", linewidth=1.1, alpha=0.7)
    ax.text(10.08, 22, "锁定主盘\nB = 10", fontproperties=FP_BOLD, fontsize=8.3, color=C_NAVY)

    ax.axhline(90.0, color=C_RED, linestyle=":", linewidth=1.2)
    ax.text(8.05, 90.9, "90% 工程门槛", fontproperties=FP_BOLD, fontsize=8.2, color=C_RED)
    ax.axhline(95.0, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax.text(8.05, 95.8, "95% 参考线（B≤14 均未达到）", fontproperties=FP_REG, fontsize=7.8, color="#64748B")

    ax.plot(Bs, srs, marker="s", linewidth=2.0, markersize=6, color="#64748B", label="静态 SRS（精确计数）")
    ax.plot(Bs, pps, marker="o", linewidth=2.2, markersize=6.5, color=C_BLUE, label="静态截断 PPS")
    ax.plot(Bs, seq, marker="^", linewidth=2.2, markersize=7, color=C_TEAL, label="序贯早停（n_max ≤ 4）")

    ax.annotate("A1/序贯: 80.48%\nvs PPS 77.23%", xy=(10, seq[2]), xytext=(9.05, 84.8),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1),
                fontproperties=FP_BOLD, fontsize=7.8, color=C_TEAL)

    ax.annotate("静态 PPS 首次跨 90%\nB=13: 90.85% (6+5)", xy=(13, pps[5]), xytext=(11.2, 93.2),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
                fontproperties=FP_BOLD, fontsize=8.0, color=C_BLUE)

    ax.annotate("静态 SRS 首次跨 90%\nB=14: 90.90% (7+5)", xy=(14, srs[6]), xytext=(12.25, 65.5),
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
                fontproperties=FP_REG, fontsize=8.0, color="#334155")

    ax.set_xticks(Bs)
    ax.set_xlim(7.8, 14.3)
    ax.set_ylim(15, 100.5)
    ax.set_xlabel("全局复核预算 B（次，含 2 次锚点复核）", fontproperties=FP_BOLD, fontsize=9.2)
    ax.set_ylabel("精确设计层全对概率 P(18)（%）", fontproperties=FP_BOLD, fontsize=9.2)
    ax.set_title("严格最坏 Type I ≤ 0.05 下的预算相变曲线（敏感性分析，不修改锁定主盘）",
                 fontproperties=FP_BOLD, fontsize=10.2, color=C_NAVY, pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, prop=FP_REG, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_budget_phase_transition.png", bbox_inches="tight")
    plt.close(fig)

# Figure 5 (zero overlaps!)
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))

    strat = ["A1 联合权重\n(主推)", "S1 先FD002\n序贯", "W1 IPW\n富集", "A2 联合\n+富集"]
    exact_p18 = [
        100 * p16["A1_exact"]["P18"],
        100 * p16["S1_ref_exact"]["P18"],
        100 * p15b["W1_exact"]["P18"],
        100 * p16["A2_exact"]["P18"],
    ]
    mc_p18 = [
        100 * p16["seed_sensitivity_A1"]["share_correct_18"],
        100 * p14b["seed_sensitivity_S1"]["share_correct_18"],
        100 * p15b["seed_sensitivity_W1"]["share_correct_18"],
        100 * p16["seed_sensitivity_A2"]["share_correct_18"],
    ]
    x = np.arange(len(strat))
    w = 0.34
    b1 = ax1.bar(x - w/2, exact_p18, width=w, color=C_BLUE, label="精确设计层 P(18)")
    b2 = ax1.bar(x + w/2, mc_p18, width=w, color=C_TEAL, label="500 种子实测占比（0 危险）")

    for i, (b, v) in enumerate(zip(b1, exact_p18)):
        lbl = f"{v:.3f}%" if i in (0, 3) else f"{v:.2f}%"
        ax1.text(b.get_x() + b.get_width()/2, v + 0.3, lbl, ha="center", va="bottom",
                 fontproperties=FP_REG, fontsize=7.6, color=C_NAVY)
    for b, v in zip(b2, mc_p18):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.3, f"{v:.1f}%", ha="center", va="bottom",
                 fontproperties=FP_BOLD, fontsize=7.9, color=C_TEAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(strat, fontproperties=FP_REG, fontsize=8.4)
    ax1.set_ylim(75, 86.2)
    ax1.set_ylabel("正确数 = 18 比例（%）", fontproperties=FP_BOLD, fontsize=9.0)
    ax1.set_title("(a) 跨 500 随机种子稳健性（危险误判均为 0%）", fontproperties=FP_BOLD, fontsize=9.5, color=C_NAVY, pad=8)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, prop=FP_REG, fontsize=7.6)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    w1_f2 = 100 * miscal["worlds"]["W1_uninformative_boundary"]["FD002"]["false_over_rate_given_true_not_over"]
    w1_u2 = 100 * miscal["worlds"]["W1_uninformative_boundary"]["FD002"]["undercoverage_rate"]
    w2_f2 = 100 * miscal["worlds"]["W2_anti_informative"]["FD002"]["false_over_rate_given_true_not_over"]
    w2_u2 = 100 * miscal["worlds"]["W2_anti_informative"]["FD002"]["undercoverage_rate"]
    w2_f4 = 100 * miscal["worlds"]["W2_anti_informative"]["FD004"]["false_over_rate_given_true_not_over"]
    w2_u4 = 100 * miscal["worlds"]["W2_anti_informative"]["FD004"]["undercoverage_rate"]

    cats = ["无信息边界\n(FD002)", "反向失准\n(FD002)", "反向失准\n(FD004)", "设计层保证 A1\n(任意失准最坏)"]
    false_over = [w1_f2, w2_f2, w2_f4, 4.998]
    undercov = [w1_u2, w2_u2, w2_u4, 4.998]

    x2 = np.arange(len(cats))
    b3 = ax2.bar(x2 - w/2, false_over, width=w, color=[C_ORANGE, C_RED, C_ORANGE, C_GREEN],
                 label="误报超限率 / 最坏 Type I")
    b4 = ax2.bar(x2 + w/2, undercov, width=w, color=["#FDBA74", "#FCA5A5", "#FDE68A", "#86EFAC"],
                 label="单侧下界欠覆盖率（目标 ≤5%）")

    ax2.axhline(5.0, color=C_NAVY, linestyle="--", linewidth=1.2)
    ax2.annotate("名义 α = 5.0% 红线", xy=(2.45, 5.0), xytext=(2.05, 13.5),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1),
                 fontproperties=FP_BOLD, fontsize=7.8, color=C_NAVY)

    for b, v in zip(b3, false_over):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom",
                 fontproperties=FP_BOLD, fontsize=7.5, color="#1E293B")
    for b, v in zip(b4, undercov):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom",
                 fontproperties=FP_REG, fontsize=7.5, color="#475569")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontproperties=FP_REG, fontsize=8.0)
    ax2.set_ylim(0, 31.5)
    ax2.set_ylabel("失准压力测试错误率（%）", fontproperties=FP_BOLD, fontsize=9.0)
    ax2.set_title("(b) 模型辅助 PPI 失准风险 vs 精确设计层保证", fontproperties=FP_BOLD, fontsize=9.5, color=C_NAVY, pad=8)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, prop=FP_REG, fontsize=7.4)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_robustness_and_miscalibration.png", bbox_inches="tight")
    plt.close(fig)

make_fig2()
make_fig3()
make_fig4()
make_fig5()
print("V2 FIGURES UPDATED")
