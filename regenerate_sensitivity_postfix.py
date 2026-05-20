"""
Regenerate current sensitivity figures from post-fix single-seed sweep outputs.

Outputs:
  - paper_outputs/fig1_sensitivity.png
  - paper_outputs/fig11_cross_pct.png
  - paper_outputs/current_sensitivity_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors


ROOT = Path(__file__).resolve().parent
DEFAULT_LLM = ROOT / "results" / "postfix_sweep_20260418_llm" / "sweep_summary.json"
DEFAULT_RULE = ROOT / "results" / "postfix_sweep_20260418_rule" / "sweep_summary.json"
DEFAULT_OUT = ROOT / "paper_outputs"

C_LLM = "#185FA5"
C_RULE = "#888780"

PROB_LABEL = {
    "l_bracket": "L-bracket",
    "frame_structure": "Central-void frame",
    "portal_frame": "Portal frame",
    "cantilever_15pct": "Low-volume cantilever",
    "mbb_beam": "MBB beam",
    "cantilever_two_holes": "Cantilever with two voids",
    "bridge_sparse": "Sparse bridge",
    "asymmetric_low_vf": "Asymmetric low-volume cantilever",
    "michell_truss": "Michell truss",
    "bridge_with_hole": "Bridge with circular void",
    "dual_load": "Dual-load cantilever",
    "t_bracket": "T-bracket",
    "mbb_asymmetric": "Asymmetric MBB beam",
    "cantilever_basic": "Basic cantilever",
    "deep_beam": "Deep beam",
    "simply_supported_beam": "Simply supported beam",
}


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_trace(trace_path: Path):
    with trace_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_dataset(summary_path: Path):
    summary = load_json(summary_path)
    sweep = summary["sweep"]
    pct_keys = sorted(sweep, key=lambda x: float(x))
    pcts = [int(float(k)) for k in pct_keys]
    sigmas = [float(sweep[k]["sigma_yield"]) for k in pct_keys]
    pass_counts = [int(sweep[k]["n_full_11"]) for k in pct_keys]
    total_counts = [int(sweep[k]["n_total"]) for k in pct_keys]

    per_problem = {}
    for pct_key, pct in zip(pct_keys, pcts):
        run_dir = Path(sweep[pct_key]["results_dir"])
        for problem_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            trace = load_trace(problem_dir / "iteration_trace.json")
            eval_summary = trace["eval_summary"]
            problem = problem_dir.name
            per_problem.setdefault(problem, {})[pct] = {
                "best_compliance_any_step": float(eval_summary["best_compliance_any_step"]),
                "final_compliance": float(eval_summary["final_compliance"]),
                "n_checks_passed_final": int(eval_summary["n_checks_passed_final"]),
                "eval_passed": bool(eval_summary["eval_passed"]),
            }

    return {
        "condition": summary["condition"],
        "percentiles": pcts,
        "sigmas": sigmas,
        "pass_counts": pass_counts,
        "total_counts": total_counts,
        "per_problem": per_problem,
    }


def build_combined(llm, rule):
    p50 = 50
    problems = sorted(set(llm["per_problem"]) | set(rule["per_problem"]))
    cross_pct = {}
    delta_pct50 = {}
    for problem in problems:
        cross_pct[problem] = {}
        for pct in llm["percentiles"]:
            llm_c = llm["per_problem"][problem][pct]["best_compliance_any_step"]
            rule_c = rule["per_problem"][problem][pct]["best_compliance_any_step"]
            cross_pct[problem][pct] = {"llm": llm_c, "rule": rule_c}
        llm50 = cross_pct[problem][p50]["llm"]
        rule50 = cross_pct[problem][p50]["rule"]
        delta_pct50[problem] = (rule50 - llm50) / max(rule50, 1e-12) * 100.0

    return {
        "percentiles": llm["percentiles"],
        "sigmas": llm["sigmas"],
        "llm_pass_counts": llm["pass_counts"],
        "rule_pass_counts": rule["pass_counts"],
        "n_total": llm["total_counts"],
        "cross_pct": cross_pct,
        "delta_pct50": delta_pct50,
    }


def save_summary(path: Path, combined):
    with path.open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    print(f"Saved {path}")


def make_fig1(out_dir: Path, combined):
    pcts = combined["percentiles"]
    sigmas = combined["sigmas"]
    llm_y = [round(100 * n / t) for n, t in zip(combined["llm_pass_counts"], combined["n_total"])]
    rule_y = [round(100 * n / t) for n, t in zip(combined["rule_pass_counts"], combined["n_total"])]

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(
        pcts,
        llm_y,
        "o-",
        color=C_LLM,
        label="Calibration study",
        zorder=3,
        markersize=5,
        markerfacecolor="white",
        markeredgewidth=1.5,
    )
    ax.plot(
        pcts,
        rule_y,
        "s--",
        color=C_RULE,
        label="Matched rule study",
        zorder=3,
        markersize=5,
        markerfacecolor="white",
        markeredgewidth=1.5,
    )

    ax.annotate(
        "Primary evaluation point\n(q=50, sigma=120.3)",
        xy=(50, 62),
        xytext=(41, 74),
        fontsize=7.5,
        color="#444",
        arrowprops=dict(arrowstyle="->", color="#444", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#aaa", lw=0.6, alpha=0.85),
    )
    ax.annotate(
        "Curves coincide\nat every percentile",
        xy=(60, 75),
        xytext=(61.5, 82),
        fontsize=7.5,
        color="#444",
        arrowprops=dict(arrowstyle="->", color="#444", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#aaa", lw=0.6, alpha=0.85),
    )

    ax.set_xlabel(r"$\sigma_{\rm yield}$ calibration percentile $q$")
    ax.set_ylabel("Problems passing all gate checks (%)")
    ax.set_xticks(pcts)
    ax.set_xticklabels([f"q={p}\nσ={s:.0f}" for p, s in zip(pcts, sigmas)], fontsize=7)
    ax.set_ylim(55, 95)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()

    out_path = out_dir / "fig1_sensitivity.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig11(out_dir: Path, combined):
    pcts = combined["percentiles"]
    sigmas = combined["sigmas"]
    probs = sorted(combined["cross_pct"], key=lambda p: -combined["delta_pct50"].get(p, 0.0))

    rel = []
    abs_vals = []
    for prob in probs:
        q50 = combined["cross_pct"][prob][50]["llm"]
        row = []
        abs_row = []
        for pct in pcts:
            value = combined["cross_pct"][prob][pct]["llm"]
            abs_row.append(value)
            row.append((value / max(q50, 1e-12) - 1.0) * 100.0)
        rel.append(row)
        abs_vals.append(abs_row)

    max_abs = max(abs(v) for row in rel for v in row)
    vmax = max(5.0, max_abs)
    norm = colors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r")

    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    im = ax.imshow(rel, cmap="RdBu_r", norm=norm, aspect="auto")

    ax.set_xticks(range(len(pcts)))
    ax.set_xticklabels([f"q={p}\n{sigmas[i]:.1f}" for i, p in enumerate(pcts)], fontsize=8)
    ax.set_yticks(range(len(probs)))
    ax.set_yticklabels([PROB_LABEL.get(prob, prob) for prob in probs], fontsize=8)
    ax.set_xlabel(r"Calibration percentile $q$ and $\sigma_{\rm yield}$", fontsize=9)
    ax.set_ylabel("Benchmark problem", fontsize=9)
    ax.tick_params(length=0)

    for row_idx, row in enumerate(rel):
        for col_idx, val in enumerate(row):
            txt = "0" if abs(val) < 0.05 else f"{val:+.0f}"
            r, g, b, _ = cmap(norm(val))
            luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
            txt_color = "white" if luminance < 0.48 else "#111"
            ax.text(col_idx, row_idx, txt, ha="center", va="center", fontsize=6.8, color=txt_color)

    # Mark the primary q=50 calibration column without adding a brittle legend.
    primary_col = pcts.index(50)
    ax.add_patch(
        plt.Rectangle(
            (primary_col - 0.5, -0.5),
            1,
            len(probs),
            fill=False,
            edgecolor="#222",
            linewidth=1.6,
        )
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label(r"$\Delta C_{\rm rep}$ vs. $q=50$ (%)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7)

    fig.text(
        0.51,
        0.015,
        "Calibration study and matched rule study coincide; values are row-wise changes from the primary q=50 setting.",
        ha="center",
        fontsize=7.5,
        color="#555",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))

    out_path = out_dir / "fig11_cross_pct.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-summary", type=Path, default=DEFAULT_LLM)
    ap.add_argument("--rule-summary", type=Path, default=DEFAULT_RULE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    llm = build_dataset(args.llm_summary)
    rule = build_dataset(args.rule_summary)
    combined = build_combined(llm, rule)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_summary(args.out_dir / "current_sensitivity_summary.json", combined)
    make_fig1(args.out_dir, combined)
    make_fig11(args.out_dir, combined)


if __name__ == "__main__":
    main()
