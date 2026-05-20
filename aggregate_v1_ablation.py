"""
aggregate_v1_ablation.py
------------------------
Aggregate the three-seed v1-ablation runs and produce:
1. Per-problem passive-solid LLM compliance means (mean +/- std).
2. Three-condition geometric mean ratios for Eq.(decomposition) update.
3. Refreshed fig4_ablation.png with all-16 retained-compliance ratios.
4. JSON dump for plug-in into tab:ablation.

Reads:
  results/postfix/v1_ablation/repeat_summary_LLM.json (3-seed agg)
  results/postfix/llm_2d{,_rest}/repeat_summary_LLM.json     (soft-seed LLM)
  results/postfix/rule_2d{,_rest}/repeat_summary_rule_based.json
"""
import json
import argparse
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate v1 ablation summaries and regenerate ablation figure.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "postfix")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper_outputs")
    return parser.parse_args()


ARGS = parse_args()
BASE = ARGS.results_dir
OUT = ARGS.out_dir
OUT.mkdir(parents=True, exist_ok=True)

C_LLM  = "#185FA5"
C_V1   = "#EF9F27"
C_RULE = "#888780"


def load_summary(p: Path) -> dict:
    return json.load(open(p)).get("per_problem", {})


def main():
    candidates = [
        BASE / "v1_ablation/repeat_summary_v1_ablation.json",
        BASE / "v1_ablation/repeat_summary_LLM.json",
    ]
    v1_path = next((c for c in candidates if c.exists()), None)
    if v1_path is None:
        raise SystemExit("No v1 ablation summary found at any expected path")
    print(f"v1: {v1_path}")
    v1 = load_summary(v1_path)

    v2_main = load_summary(BASE / "llm_2d/repeat_summary_LLM.json")
    v2_rest = load_summary(BASE / "llm_2d_rest/repeat_summary_LLM.json")
    v2 = {**v2_main, **v2_rest}

    rule_main = load_summary(BASE / "rule_2d/repeat_summary_rule_based.json")
    rule_rest = load_summary(BASE / "rule_2d_rest/repeat_summary_rule_based.json")
    rule = {**rule_main, **rule_rest}

    # Per-problem table (only problems present in all three)
    rows = []
    for prob in sorted(v1):
        if prob not in v2 or prob not in rule:
            continue
        v2c = v2[prob]["compliance_mean"]
        v1c = v1[prob]["compliance_mean"]
        rc  = rule[prob]["compliance_mean"]
        v2_s = v2[prob]["compliance_std"]
        v1_s = v1[prob]["compliance_std"]
        d_v2_rule = (rc - v2c) / rc * 100 if rc else 0
        d_v2_v1   = (v1c - v2c) / v1c * 100 if v1c else 0
        rows.append((prob, v2c, v2_s, v1c, v1_s, rc,
                     d_v2_rule, d_v2_v1))

    # Per-problem print and JSON
    print(f"\n{'Problem':<25} {'v2':>9} {'+-':>5} {'v1':>9} {'+-':>5} {'Rule':>9} "
          f"{'D v2/r':>8} {'D v2/v1':>8}")
    out = {}
    for r in rows:
        print(f"{r[0]:<25} {r[1]:>9.2f} {r[2]:>5.2f} {r[3]:>9.2f} {r[4]:>5.2f} "
              f"{r[5]:>9.2f} {r[6]:>+7.1f}% {r[7]:>+7.1f}%")
        out[r[0]] = {"v2_mean": r[1], "v2_std": r[2],
                      "v1_mean": r[3], "v1_std": r[4],
                      "rule":     r[5],
                      "d_v2_rule": r[6], "d_v2_v1": r[7]}

    # All-16 geometric mean ratios.
    # The per-problem table above covers the 13 multi-step 2D problems
    # explicitly run in the v1 ablation.  For the three single-step
    # control problems omitted from that table, v1 falls back to rule and
    # therefore contributes a unit ratio in the aggregate.
    all_16 = ["bridge_sparse", "bridge_with_hole", "cantilever_two_holes",
              "cantilever_15pct", "asymmetric_low_vf", "frame_structure",
              "l_bracket", "t_bracket", "simply_supported_beam",
              "portal_frame", "mbb_asymmetric", "deep_beam",
              "michell_truss", "cantilever_basic", "mbb_beam", "dual_load"]
    r_v2_rule, r_v1_rule, r_v2_v1 = [], [], []
    for p in all_16:
        if p not in rule: continue
        rc = rule[p]["compliance_mean"]
        v2c = v2.get(p, rule[p])["compliance_mean"]
        # control problems were not in v1 run; v1 = rule there (no LLM seed effect)
        v1c = v1.get(p, rule[p])["compliance_mean"]
        if rc > 0:
            r_v2_rule.append(v2c/rc)
            r_v1_rule.append(v1c/rc)
        if v1c > 0:
            r_v2_v1.append(v2c/v1c)
    from scipy.stats import gmean
    g_v2_rule = gmean(r_v2_rule)
    g_v1_rule = gmean(r_v1_rule)
    g_v2_v1   = gmean(r_v2_v1)
    print(f"\n--- Geometric mean ratios (16 2D problems) ---")
    print(f"  C_v2 / C_rule = {g_v2_rule:.4f}  ({(g_v2_rule-1)*100:+.2f}%)")
    print(f"  C_v1 / C_rule = {g_v1_rule:.4f}  ({(g_v1_rule-1)*100:+.2f}%)")
    print(f"  C_v2 / C_v1   = {g_v2_v1:.4f}  ({(g_v2_v1-1)*100:+.2f}%)")

    out["_geomean"] = {
        "C_v2_over_rule":  g_v2_rule,
        "C_v1_over_rule":  g_v1_rule,
        "C_v2_over_v1":    g_v2_v1,
    }
    out["_geomean_basis"] = {
        "problems_in_ratio": all_16,
        "unit_ratio_controls": ["cantilever_basic", "dual_load", "mbb_beam"],
        "note": "Per-problem rows cover the 13 multi-step 2D problems; geometric means include all 16 2D problems."
    }
    json.dump(out, open(BASE/"v1_ablation_agg.json", "w"), indent=2)
    print(f"\nSaved -> {BASE/'v1_ablation_agg.json'}")

    # ── Refresh fig4_ablation.png ────────────────────────────────────────────
    PROB_LABEL = {
        "asymmetric_low_vf": "Asymmetric low-volume cantilever",
        "bridge_sparse": "Sparse bridge",
        "bridge_with_hole": "Bridge with circular void",
        "cantilever_15pct": "Low-volume cantilever",
        "cantilever_basic": "Basic cantilever",
        "cantilever_two_holes": "Cantilever with two voids",
        "deep_beam": "Deep beam",
        "dual_load": "Dual-load cantilever",
        "frame_structure": "Central-void frame",
        "l_bracket": "L-bracket",
        "mbb_asymmetric": "Asymmetric MBB",
        "mbb_beam": "MBB beam",
        "michell_truss": "Michell truss",
        "portal_frame": "Portal frame",
        "simply_supported_beam": "Simply supported beam",
        "t_bracket": "T-bracket",
    }
    all_16 = out["_geomean_basis"]["problems_in_ratio"]
    unit_controls = set(out["_geomean_basis"]["unit_ratio_controls"])
    rows = []
    for p_name in all_16:
        if p_name in out and p_name != "_geomean":
            soft_ratio = out[p_name]["v2_mean"] / out[p_name]["rule"]
            solid_ratio = out[p_name]["v1_mean"] / out[p_name]["rule"]
        elif p_name in unit_controls:
            soft_ratio = 1.0
            solid_ratio = 1.0
        else:
            continue
        rows.append((p_name, soft_ratio, solid_ratio))
    rows.sort(key=lambda row: row[2])

    labels = [PROB_LABEL.get(p_name, p_name) for p_name, _, _ in rows]
    soft_ratio_arr = np.array([row[1] for row in rows])
    solid_ratio_arr = np.array([row[2] for row in rows])

    n = len(rows)
    y = np.arange(n)
    offset = 0.16

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    ax.axvline(1.0, color="#222222", linestyle="--", linewidth=1.0, zorder=1)
    ax.scatter(soft_ratio_arr, y - offset, s=28, color=C_LLM,
               edgecolors="#1d1d1d", linewidths=0.35,
               label="Soft-seed LLM / rule", zorder=3)
    ax.scatter(solid_ratio_arr, y + offset, s=28, color=C_V1,
               edgecolors="#1d1d1d", linewidths=0.35,
               label="Passive-solid LLM / rule", zorder=3)
    for i in range(n):
        ax.plot([soft_ratio_arr[i], solid_ratio_arr[i]], [y[i] - offset, y[i] + offset],
                color="#BBBBBB", linewidth=0.65, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlabel(r"Retained-best compliance ratio vs rule, $C/C_{\rm rule}$")
    ax.set_title(
        "Soft-seed and passive-solid materialization across all 16 two-dimensional problems",
        fontsize=8.5,
        pad=10,
    )
    ax.set_xlim(0.70, 1.32)
    ax.legend(loc="lower right", framealpha=0.9, fontsize=7.2)
    ax.invert_yaxis()
    ax.grid(axis="y", alpha=0)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig.tight_layout()
    p = OUT / "fig4_ablation.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()
