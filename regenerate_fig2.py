"""
Regenerate fig2_compliance_bars.png with post-fix three-seed data.

The plotted metric is the retained-best compliance ratio for all 16 primary
2D problems. Final gate-pass counts are annotated separately so the figure does
not imply that every retained-best state is a final feasible state.
"""
import json
import os
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Regenerate the paper compliance-bar figure.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "postfix")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper_outputs")
    return parser.parse_args()


ARGS = parse_args()
BASE = ARGS.results_dir
OUT = ARGS.out_dir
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

C_LLM = "#185FA5"
C_RULE = "#888780"

LABEL_MAP = {
    "asymmetric_low_vf": "Asymmetric\ncantilever",
    "bridge_sparse": "Sparse\nbridge",
    "bridge_with_hole": "Bridge\nwith void",
    "cantilever_15pct": "Low-volume\ncantilever",
    "cantilever_basic": "Basic\ncantilever",
    "cantilever_two_holes": "Cantilever\n2 voids",
    "deep_beam": "Deep\nbeam",
    "dual_load": "Dual-load\ncantilever",
    "frame_structure": "Central-void\nframe",
    "l_bracket": "L-bracket",
    "mbb_asymmetric": "Asymmetric\nMBB",
    "mbb_beam": "MBB\nbeam",
    "michell_truss": "Michell\ntruss",
    "portal_frame": "Portal\nframe",
    "simply_supported_beam": "Simply\nsupported",
    "t_bracket": "T-bracket",
}

PROBLEM_ORDER_2D = [
    "asymmetric_low_vf",
    "bridge_sparse",
    "bridge_with_hole",
    "cantilever_15pct",
    "cantilever_basic",
    "cantilever_two_holes",
    "deep_beam",
    "dual_load",
    "frame_structure",
    "l_bracket",
    "mbb_asymmetric",
    "mbb_beam",
    "michell_truss",
    "portal_frame",
    "simply_supported_beam",
    "t_bracket",
]


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _merge_repeat_summaries(*paths):
    merged = {}
    for path in paths:
        payload = _load_json(path)
        merged.update(payload["per_problem"])
    return merged


agg = _load_json(BASE / "final_table4_agg.json")["per_problem"]
llm_repeat = _merge_repeat_summaries(
    BASE / "llm_2d" / "repeat_summary_LLM.json",
    BASE / "llm_2d_rest" / "repeat_summary_LLM.json",
)
rule_repeat = _merge_repeat_summaries(
    BASE / "rule_2d" / "repeat_summary_rule_based.json",
    BASE / "rule_2d_rest" / "repeat_summary_rule_based.json",
)


def _pass_count(record):
    checks = record["checks_all"]
    return f"{sum(v == 11 for v in checks)}/{len(checks)}"


# problem, llm_mean, llm_std, llm_pass, rule_mean, rule_std, rule_pass
data = []
for problem in PROBLEM_ORDER_2D:
    rec = agg[problem]
    llm_rec = llm_repeat[problem]
    rule_rec = rule_repeat[problem]
    data.append(
        (
            problem,
            float(rec["llm"]),
            float(llm_rec["compliance_std"]),
            _pass_count(llm_rec),
            float(rec["rule"]),
            float(rule_rec["compliance_std"]),
            _pass_count(rule_rec),
        )
    )
data.sort(key=lambda x: x[1] / x[4])

labels = [LABEL_MAP.get(d[0], d[0]) for d in data]
llm_mean = np.array([d[1] for d in data])
llm_std = np.array([d[2] for d in data])
llm_pass = [d[3] for d in data]
rule_mean = np.array([d[4] for d in data])
rule_std = np.array([d[5] for d in data])
rule_pass = [d[6] for d in data]
ratio = llm_mean / rule_mean
improvement_pct = (rule_mean - llm_mean) / rule_mean * 100
ratio_err = llm_std / rule_mean

fig, ax = plt.subplots(figsize=(7.6, 5.2))
y = np.arange(len(data))
colors = np.where(ratio < 1.0, C_LLM, "#B34D4D")
ax.axvline(1.0, color="#222222", linewidth=1.0, linestyle="--", zorder=1)
ax.errorbar(
    ratio,
    y,
    xerr=ratio_err,
    fmt="o",
    markersize=4.5,
    color="#333333",
    ecolor="#777777",
    elinewidth=0.8,
    capsize=2,
    zorder=2,
)
ax.scatter(ratio, y, s=30, c=colors, edgecolors="#222222", linewidths=0.4, zorder=3)

# The annotation columns live outside the data axes: the sparse-bridge
# whisker reaches the right spine and would otherwise strike through them.
_ann = ax.get_yaxis_transform()
for i, dp in enumerate(improvement_pct):
    ax.text(
        1.045,
        y[i],
        f"{dp:+.1f}%",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#333333",
        transform=_ann,
        clip_on=False,
    )
    ax.text(
        1.19,
        y[i],
        f"{llm_pass[i]} / {rule_pass[i]}",
        ha="center",
        va="center",
        fontsize=6.3,
        color="#333333",
        transform=_ann,
        clip_on=False,
    )

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=7.2)
ax.invert_yaxis()
ax.set_xlim(0.68, 1.58)
ax.set_xlabel(r"Retained-best compliance ratio, $C_{\rm LLM}/C_{\rm rule}$")
ax.set_ylabel("")
ax.set_title(
    "All 16 two-dimensional controller-policy comparisons; final gate pass shown separately\n"
    r"($\sigma_{\rm yield} = 120.3$, $N = 3$ seeds)",
    fontsize=8.5,
    pad=12,
)
ax.text(1.045, -1.0, r"$\Delta C_{\rm rep}$", ha="center", va="bottom",
        fontsize=6.5, transform=_ann, clip_on=False)
ax.text(1.19, -1.0, "Gate pass\nLLM / rule", ha="center", va="bottom",
        fontsize=6.5, transform=_ann, clip_on=False)
ax.grid(axis="y", alpha=0)

fig.tight_layout(rect=[0, 0, 1, 0.92])
path = OUT / "fig2_compliance_bars.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {path}")
