"""
Regenerate fig3_convergence.png using post-fix step-level trajectories.
4 panels: three lower-retained-compliance LLM cases and one higher-retained-
          compliance LLM case.
"""
import argparse
import os, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Regenerate the paper convergence figure.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "postfix")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper_outputs")
    return parser.parse_args()


ARGS = parse_args()
OUT = ARGS.out_dir
BASE = ARGS.results_dir
OUT.mkdir(parents=True, exist_ok=True)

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
C_LLM  = "#185FA5"
C_RULE = "#888780"

# Map problem -> which dir to search (llm_2d or llm_2d_rest) for seed=42 rep1
# Based on file listings we saw earlier:
#   llm_2d/rep1s42/: bridge_with_hole, cantilever_two_holes, frame_structure,
#                    l_bracket, portal_frame, t_bracket
#   llm_2d_rest/rep1s42/: the other 10
DIRMAP_LLM = {
    "frame_structure":     BASE/"llm_2d/20260413_154658_llm_stress_p60_si120_rep1s42",
    "bridge_sparse":       BASE/"llm_2d_rest/20260413_160421_llm_stress_p60_si120_rep1s42",
    "cantilever_15pct":    BASE/"llm_2d_rest/20260413_160421_llm_stress_p60_si120_rep1s42",
    "michell_truss":       BASE/"llm_2d_rest/20260413_160421_llm_stress_p60_si120_rep1s42",
}
DIRMAP_RULE = {
    "frame_structure":     BASE/"rule_2d/20260413_154705_nollm_stress_p60_si120_rep1s42",
    "bridge_sparse":       BASE/"rule_2d_rest/20260413_160429_nollm_stress_p60_si120_rep1s42",
    "cantilever_15pct":    BASE/"rule_2d_rest/20260413_160429_nollm_stress_p60_si120_rep1s42",
    "michell_truss":       BASE/"rule_2d_rest/20260413_160429_nollm_stress_p60_si120_rep1s42",
}

def load_traj(base_dir: Path, problem: str):
    p = base_dir / problem / "iteration_trace.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    steps = d.get("steps", [])
    # final_compliance per step (per-step SIMP output), fall back to best_compliance if None
    final = [s.get("final_compliance") if s.get("final_compliance") is not None
             else s.get("best_compliance") for s in steps]
    best  = [s.get("best_compliance") for s in steps]
    actions = [s.get("applied_action") for s in steps]
    return final, best, actions


def running_best(traj):
    best, out = traj[0], []
    for v in traj:
        best = min(best, v)
        out.append(best)
    return out


def compact_log_tick(value, _):
    if value <= 0:
        return ""
    if 1 <= value < 100000:
        return f"{value:.0f}"
    exponent = int(round(np.log10(value)))
    if np.isclose(value, 10 ** exponent):
        return f"1e{exponent}"
    return f"{value:.0g}"


def action_label(action):
    if not action:
        return ""
    parts = str(action).split("+")
    labels = {
        "reinforce_stress_hotspot": "HS",
        "widen_member": "W",
        "redistribute_material": "R",
        "change_volfrac": "vf",
        "change_filter_radius": "flt",
        "change_penalization": "pen",
        "increase_max_iter": "it",
    }
    return "+".join(labels.get(p, p[:3]) for p in parts[:3])


ACTION_LEGEND = (
    "Action tags: HS hotspot seed; W widen member; R redistribute; "
    "vf volume change; flt filter; pen penalty; it max iterations"
)


panels = [
    ("cantilever_15pct", "Low-volume cantilever (+28.0% LLM policy)"),
    ("michell_truss",    "Michell truss (+12.1% LLM policy)"),
    ("frame_structure",  "Central-void frame (+3.5% LLM policy)"),
    ("bridge_sparse",    "Sparse bridge (-26.8% LLM policy)"),
]

fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.0))
axes = axes.flatten()

for ax, (key, title) in zip(axes, panels):
    llm_dir = DIRMAP_LLM.get(key)
    rule_dir = DIRMAP_RULE.get(key)
    if llm_dir is None or rule_dir is None:
        ax.set_title(f"{title} (data missing)"); continue
    llm_data  = load_traj(llm_dir, key)
    rule_data = load_traj(rule_dir, key)
    if llm_data is None or rule_data is None:
        ax.set_title(f"{title} (trace missing)"); continue

    llm_fin, llm_best, llm_actions = llm_data
    rule_fin, rule_best, rule_actions = rule_data

    # Use per-step best-so-far (running minimum on the final_compliance sequence)
    llm_plot  = running_best(llm_fin)  if llm_fin  else llm_best
    rule_plot = running_best(rule_fin) if rule_fin else rule_best

    steps_llm  = list(range(1, len(llm_plot)  + 1))
    steps_rule = list(range(1, len(rule_plot) + 1))

    positive_vals = [v for v in (llm_plot + rule_plot + llm_fin + rule_fin) if v and v > 0]
    y_min = max(min(positive_vals) * 0.75, 1e-6)
    y_max = max(positive_vals) * 1.80

    ax.plot(steps_rule, rule_fin, "s:", color=C_RULE, alpha=0.30,
            markersize=3, markerfacecolor="white", markeredgewidth=0.9, zorder=2)
    ax.plot(steps_llm, llm_fin, "o:", color=C_LLM, alpha=0.30,
            markersize=3, markerfacecolor="white", markeredgewidth=0.9, zorder=2)
    ax.plot(steps_rule, rule_plot, "s--", color=C_RULE, label="Rule retained",
            markersize=4, markerfacecolor="white", markeredgewidth=1.2, zorder=3)
    ax.plot(steps_llm,  llm_plot,  "o-",  color=C_LLM,  label="LLM retained",
            markersize=4, markerfacecolor="white", markeredgewidth=1.2, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(y_min, y_max)
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=5))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(compact_log_tick))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.get_offset_text().set_visible(False)

    ax.text(steps_llm[-1] + 0.05,  llm_plot[-1],
            f"{llm_plot[-1]:.1f}", fontsize=7, color=C_LLM, va="center")
    ax.text(steps_rule[-1] + 0.05, rule_plot[-1],
            f"{rule_plot[-1]:.1f}", fontsize=7, color=C_RULE, va="center")

    for x, action in zip(steps_llm, llm_actions):
        label = action_label(action)
        if not label:
            continue
        ax.text(x, 0.03, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=6.2, color=C_LLM,
                bbox=dict(boxstyle="round,pad=0.12", fc="white",
                          ec=C_LLM, lw=0.30, alpha=0.82))
    for x, action in zip(steps_rule, rule_actions):
        label = action_label(action)
        if not label:
            continue
        ax.text(x, 0.13, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=6.2, color=C_RULE,
                bbox=dict(boxstyle="round,pad=0.12", fc="white",
                          ec=C_RULE, lw=0.30, alpha=0.82))

    ax.set_title(title, fontsize=9, pad=4)
    ax.set_xlabel("Design step")
    ax.set_ylabel("Per-step final compliance\nand running minimum", fontsize=8)
    ax.set_xticks(range(1, max(len(llm_plot), len(rule_plot)) + 1))
    ax.legend(fontsize=7, framealpha=0.85, loc="best")
    ax.grid(True, alpha=0.25)

fig.suptitle(r"Raw per-step final compliance (faint) and retained running minimum "
             r"at $\sigma_{\rm yield} = 120.3$ (seed 42; log scale)",
             fontsize=10, y=0.995)
fig.text(0.5, 0.012, ACTION_LEGEND, ha="center", va="bottom", fontsize=7.2)
fig.tight_layout(rect=(0, 0.045, 1, 0.97))
path = os.path.join(OUT, "fig3_convergence.png")
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {path}")
