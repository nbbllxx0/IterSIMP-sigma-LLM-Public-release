"""
generate_figures.py  —  legacy Paper 4 figure scratchpad
Produces early draft figures as high-res PNGs.

Canonical current figure generators for the submission are
regenerate_fig3.py and regenerate_composite_postfix.py.
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator
import os

OUT = "./outputs"
os.makedirs(OUT, exist_ok=True)

# ── Shared style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         9,
    "axes.titlesize":    10,
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linewidth":    0.5,
    "lines.linewidth":   1.5,
})

# Colour palette
C_LLM   = "#185FA5"   # blue
C_RULE  = "#888780"   # gray
C_V1    = "#EF9F27"   # amber
C_DIFF  = "#E24B4A"   # red accent for improvement arrow

LABEL_MAP = {
    "l_bracket":            "l-bracket",
    "frame_structure":      "frame",
    "portal_frame":         "portal frame",
    "cantilever_15pct":     "cant. 15%",
    "cantilever_two_holes": "cant. 2-holes",
    "michell_truss":        "Michell truss",
    "mbb_beam":             "MBB beam",
        "bridge_sparse":        "bridge sparse",
    "asymmetric_low_vf":    "asym. low-vf",
    "bridge_with_hole":     "bridge+hole",
    "dual_load":            "dual load",
    "mbb_asymmetric":       "MBB asym.",
}

# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — Sensitivity curve
# ─────────────────────────────────────────────────────────────────────────────
def fig1_sensitivity():
    pcts    = [40,   45,   50,   55,   60,   70]
    sigmas  = [110.4,112.8,120.3,148.5,213.3,272.7]
    # Current calibration data: deterministic calibration and matched rule
    # studies coincide at every percentile.
    llm_y   = [62,   62,   62,   62,   75,   87]
    rule_y  = [62,   62,   62,   62,   75,   87]

    fig, ax = plt.subplots(figsize=(5.5, 3.4))

    ax.plot(pcts, llm_y,  "o-", color=C_LLM,  label="Calibration study", zorder=3,
            markersize=5, markerfacecolor="white", markeredgewidth=1.5)
    ax.plot(pcts, rule_y, "s--", color=C_RULE, label="Rule-based",       zorder=3,
            markersize=5, markerfacecolor="white", markeredgewidth=1.5)

    # Shade any rule-advantage region if future data diverge.
    ax.fill_between(pcts, llm_y, rule_y,
                    where=[r > l for l, r in zip(llm_y, rule_y)],
                    alpha=0.12, color=C_RULE, zorder=1)

    # Mark primary evaluation point.
    ax.annotate("Primary eval point\n(q=50, σ=120.3)",
                xy=(50, 62), xytext=(41, 74),
                fontsize=7.5, color="#444",
                arrowprops=dict(arrowstyle="->", color="#444", lw=0.9),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#aaa", lw=0.6, alpha=0.85))
    ax.annotate("Rule ahead\n(12/16 vs 11/16)",
                xy=(60, 75), xytext=(63, 78),
                fontsize=7.5, color=C_RULE,
                arrowprops=dict(arrowstyle="->", color=C_RULE, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_RULE, lw=0.6, alpha=0.85))

    ax.set_xlabel("σ_yield calibration percentile")
    ax.set_ylabel("Problems passing all gate checks (%)")
    ax.set_xticks(pcts)
    ax.set_xticklabels([f"q={p}\nσ={s:.0f}" for p, s in zip(pcts, sigmas)], fontsize=7)
    ax.set_ylim(55, 95)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(loc="upper left", framealpha=0.9)

    fig.tight_layout()
    path = os.path.join(OUT, "fig1_sensitivity.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Compliance improvement bar chart
# ─────────────────────────────────────────────────────────────────────────────
def fig2_compliance_bars():
    # 3-seed means ± std from experimental logs (seeds 42, 123, 7)
    # Verified against Table 4 of the paper
    data = [
        ("l_bracket",           13.090,  0.000,  93.991, 0.000),
        ("frame_structure",      7.303,  0.226,  17.986, 0.046),
        ("portal_frame",        48.084,  0.138,  81.545, 0.000),
        ("cantilever_15pct",   101.203, 11.049, 138.482, 0.000),
        ("cantilever_two_holes", 96.545,  1.778, 117.188, 0.000),
        ("michell_truss",       26.793,  2.722,  29.644, 0.000),
        ("mbb_beam",           115.385, 55.620, 154.184, 0.000),
        ("bridge_sparse",      253.382,  5.273, 293.401, 0.000),
        ("asymmetric_low_vf",  165.254,  0.711, 185.775, 0.000),
        ("bridge_with_hole",   232.240, 14.561, 251.081, 0.181),
    ]
    # Sort by % improvement descending
    data.sort(key=lambda x: (x[4]-x[2])/max(x[4],1e-9), reverse=True)

    labels   = [LABEL_MAP.get(d[0], d[0]) for d in data]
    llm_mean = [d[1] for d in data]
    llm_std  = [d[2] for d in data]
    rule_mean= [d[3] for d in data]
    rule_std = [d[4] for d in data]
    delta_pct= [(r - l) / max(r,1e-9) * 100 for l, r in zip(llm_mean, rule_mean)]

    n = len(data)
    x = np.arange(n)
    w = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.2))

    bars_rule = ax.bar(x - w/2, rule_mean, w, color=C_RULE, alpha=0.75,
                       label="Rule-based", yerr=rule_std, capsize=3,
                       error_kw=dict(elinewidth=0.8, ecolor="#555"))
    bars_llm  = ax.bar(x + w/2, llm_mean,  w, color=C_LLM,  alpha=0.85,
                       label="LLM (IterSIMP-σ)", yerr=llm_std, capsize=3,
                       error_kw=dict(elinewidth=0.8, ecolor="#0C447C"))

    # Annotate % improvement above each pair
    for i, dp in enumerate(delta_pct):
        y_top = max(rule_mean[i], llm_mean[i]) + max(rule_std[i], llm_std[i]) + 2
        ax.text(x[i], y_top + 1, f"−{dp:.0f}%", ha="center", va="bottom",
                fontsize=7, color=C_LLM, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("Best compliance (lower is better)")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(axis="x", alpha=0)

    fig.tight_layout()
    path = os.path.join(OUT, "fig2_compliance_bars.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Convergence curves (4-panel)
# ─────────────────────────────────────────────────────────────────────────────
def fig3_convergence():
    panels = [
        ("frame_structure", "Frame structure",
         [17.986, 7.502,  8.082, 12.379, 10.924],
         [17.986, 22.997, 33.440, 22.997, 33.440], False),
        ("l_bracket", "L-bracket",
         [93.991, 13.090],
         [93.991, 93.991, 93.991, 93.991, 93.991], False),
        ("portal_frame", "Portal frame",
         [98.476, 153.806, 61.194, 207.937, 48.084],
         [98.476, 146.226, 380.575, 81.545,  81.545], False),
        ("michell_truss", "Michell truss",
         [38.385, 55.032, 36.256, 981.419, 34.961],
         [38.385, 62.557, 29.644,  42.745,  2630.952], True),
    ]

    def running_best(traj):
        best = traj[0]
        out = []
        for v in traj:
            best = min(best, v)
            out.append(best)
        return out

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))
    axes = axes.flatten()

    for ax, (key, title, llm_traj, rule_traj, use_best) in zip(axes, panels):
        if use_best:
            llm_plot  = running_best(llm_traj)
            rule_plot = running_best(rule_traj)
            ylabel    = "Best compliance so far"
        else:
            llm_plot  = llm_traj
            rule_plot = rule_traj
            ylabel    = "Best compliance at step"

        steps_llm  = list(range(1, len(llm_plot)  + 1))
        steps_rule = list(range(1, len(rule_plot) + 1))

        # Clip extreme values for plotting visibility
        clip = max(max(llm_plot), max(rule_plot[:len(llm_plot) if len(llm_plot)<len(rule_plot) else len(rule_plot)]))
        plot_max = min(clip * 1.2, max(llm_plot[-1], rule_plot[-1]) * 2.5)

        rule_clipped = [min(v, plot_max) for v in rule_plot]
        llm_clipped  = [min(v, plot_max) for v in llm_plot]

        ax.plot(steps_rule, rule_clipped, "s--", color=C_RULE, label="Rule-based",
                markersize=4, markerfacecolor="white", markeredgewidth=1.2, zorder=3)
        ax.plot(steps_llm,  llm_clipped,  "o-",  color=C_LLM,  label="LLM",
                markersize=4, markerfacecolor="white", markeredgewidth=1.2, zorder=4)

        # Mark clipped points with upward arrows
        for i, (v, vc) in enumerate(zip(rule_plot, rule_clipped)):
            if v > plot_max * 0.99:
                ax.annotate("", xy=(steps_rule[i], plot_max * 0.98),
                            xytext=(steps_rule[i], plot_max * 0.88),
                            arrowprops=dict(arrowstyle="->", color=C_RULE, lw=0.8))

        # Annotate final values
        ax.text(steps_llm[-1] + 0.05,  llm_clipped[-1],
                f"{llm_plot[-1]:.1f}", fontsize=6.5, color=C_LLM, va="center")
        ax.text(steps_rule[-1] + 0.05, rule_clipped[-1],
                f"{rule_plot[-1]:.1f}", fontsize=6.5, color=C_RULE, va="center")

        ax.set_title(title, fontsize=9, pad=4)
        ax.set_xlabel("Design step")
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.set_xticks(range(1, max(len(llm_plot), len(rule_plot)) + 1))
        ax.legend(fontsize=7, framealpha=0.85)
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    path = os.path.join(OUT, "fig3_convergence.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — Three-way ablation (grouped horizontal bars)
# ─────────────────────────────────────────────────────────────────────────────
def fig4_ablation():
    # Single-run (seed 42) values from experimental logs
    # Verified against Table 7 of the paper
    data = [
        ("portal_frame",         47.975,  62.630,  81.545),
        ("cantilever_two_holes",  95.387, 115.447, 117.188),
        ("mbb_beam",             36.727, 154.735, 154.184),
        ("michell_truss",        29.161,  23.074,  29.644),
        ("frame_structure",       7.143,   6.642,  17.940),
        ("cantilever_15pct",    116.829, 103.732, 138.482),
        ("dual_load",           285.815, 289.014, 291.015),
        ("bridge_sparse",       254.575, 261.606, 293.401),
    ]
    # Sort by rule compliance (largest first)
    data.sort(key=lambda x: x[3], reverse=True)

    labels = [LABEL_MAP.get(d[0], d[0]) for d in data]
    v2  = np.array([d[1] for d in data])
    v1  = np.array([d[2] for d in data])
    rule= np.array([d[3] for d in data])

    n = len(data)
    y = np.arange(n)
    h = 0.25

    fig, ax = plt.subplots(figsize=(7, 4.6))

    ax.barh(y + h,   rule, h, color=C_RULE, alpha=0.75, label="Rule-based",              zorder=2)
    ax.barh(y,       v1,   h, color=C_V1,   alpha=0.85, label="v1-LLM (frozen seed)",    zorder=3)
    ax.barh(y - h,   v2,   h, color=C_LLM,  alpha=0.90, label="v2-LLM (soft-seed, original)",zorder=4)

    # Annotate % improvement v2 vs rule at end of each v2 bar
    for i in range(n):
        delta = (rule[i] - v2[i]) / rule[i] * 100
        ax.text(v2[i] + max(rule)*0.01, y[i] - h,
                f"−{delta:.0f}%", va="center", fontsize=6.5,
                color=C_LLM, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Best compliance (lower is better)")
    ax.legend(loc="lower right", framealpha=0.9, fontsize=7.5)
    ax.invert_yaxis()

    fig.tight_layout()
    path = os.path.join(OUT, "fig4_ablation.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Run all
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating Paper 4 figures...")
    fig1_sensitivity()
    fig2_compliance_bars()
    fig3_convergence()
    fig4_ablation()
    print("Done. All figures saved to", OUT)
