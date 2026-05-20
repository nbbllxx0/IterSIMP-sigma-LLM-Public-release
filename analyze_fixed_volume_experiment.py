"""Analyze fixed-volume decisive experiment results.

This script consumes result trees produced by run_revision_experiments.py, for
example:

    python run_revision_experiments.py --suite 2d \
      --conditions llm hotspot rule random density stress numeric global \
      --fixed-volume --repeat-2d 3 --seeds-2d 42 123 7 \
      --stress-percentile-2d 50 --results-dir results/fixed_volume_decisive_20260503_full \
      --execute

It writes compact JSON/LaTeX summaries and manuscript-ready figures under
paper_outputs/ by default. Missing conditions are allowed so deterministic controls
can be analyzed before API-backed LLM runs are available.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent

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

LABEL_MAP = {
    "asymmetric_low_vf": "Asymmetric low-volume\ncantilever",
    "bridge_sparse": "Sparse\nbridge",
    "bridge_with_hole": "Bridge with circular\nvoid",
    "cantilever_15pct": "Low-volume\ncantilever",
    "cantilever_basic": "Basic\ncantilever",
    "cantilever_two_holes": "Cantilever with\ntwo voids",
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

CONDITIONS = {
    "llm": {
        "label": "Soft-seed LLM",
        "dir": "v2_llm_soft_seed",
        "patterns": ["repeat_summary_LLM.json", "repeat_summary_*LLM*.json"],
        "color": "#185FA5",
    },
    "hotspot": {
        "label": "Exact hotspot",
        "dir": "exact_hotspot_spatial",
        "patterns": ["repeat_summary_hotspot_spatial.json", "repeat_summary_*hotspot*.json"],
        "color": "#C06A2B",
    },
    "rule": {
        "label": "Rule-based controller",
        "dir": "rule_based",
        "patterns": ["repeat_summary_rule_based.json", "repeat_summary_*rule*.json"],
        "color": "#777777",
    },
    "random": {
        "label": "Random stress region",
        "dir": "random_spatial_matched",
        "patterns": ["repeat_summary_random_spatial.json", "repeat_summary_*random*.json"],
        "color": "#6A8E3F",
    },
    "density": {
        "label": "Density-only LLM",
        "dir": "density_only_llm",
        "patterns": [
            "repeat_summary_density_only_llm.json",
            "repeat_summary_LLM.json",
            "repeat_summary_*llm*.json",
            "repeat_summary_*LLM*.json",
        ],
        "color": "#4D83B8",
    },
    "stress": {
        "label": "Stress-only LLM",
        "dir": "stress_only_llm",
        "patterns": [
            "repeat_summary_stress_only_llm.json",
            "repeat_summary_LLM.json",
            "repeat_summary_*llm*.json",
            "repeat_summary_*LLM*.json",
        ],
        "color": "#7A5FA8",
    },
    "numeric": {
        "label": "Numeric-only LLM",
        "dir": "numeric_only_llm",
        "patterns": [
            "repeat_summary_numeric_only_llm.json",
            "repeat_summary_LLM.json",
            "repeat_summary_*llm*.json",
            "repeat_summary_*LLM*.json",
        ],
        "color": "#9A7B34",
    },
    "global": {
        "label": "Global-only LLM",
        "dir": "global_action_only_llm",
        "patterns": [
            "repeat_summary_global_only_llm.json",
            "repeat_summary_LLM.json",
            "repeat_summary_*llm*.json",
            "repeat_summary_*LLM*.json",
        ],
        "color": "#A65D84",
    },
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_summary(results_dir: Path, cond_key: str) -> Path | None:
    spec = CONDITIONS[cond_key]
    condition_dir = results_dir / "2d" / spec["dir"]
    if not condition_dir.exists():
        condition_dir = results_dir / spec["dir"]
    if not condition_dir.exists():
        return None
    for pattern in spec["patterns"]:
        matches = sorted(condition_dir.glob(pattern))
        if matches:
            return matches[-1]
    matches = sorted(condition_dir.glob("repeat_summary_*.json"))
    return matches[-1] if matches else None


def _mean_std(vals: list[float]) -> dict:
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"mean": None, "std": None, "n": 0, "all": []}
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
    return {"mean": m, "std": s, "n": len(vals), "all": vals}


def _trace_path(record: dict, problem: str) -> Path | None:
    result_dir = record.get("result_dir")
    if not result_dir:
        return None
    path = Path(result_dir) / problem / "iteration_trace.json"
    return path if path.exists() else None


def _trace_localization(records: list[dict], problem: str) -> dict:
    distances: list[float] = []
    overlaps = {1: [], 5: [], 10: []}
    stress_reductions: list[float] = []
    n_actions = 0
    n_trace_records = 0
    for record in records:
        trace_file = _trace_path(record, problem)
        if trace_file is None:
            continue
        try:
            trace = _load_json(trace_file)
        except Exception:
            continue
        n_trace_records += 1
        for diag in trace.get("eval_summary", {}).get("action_diagnostics", []):
            if not isinstance(diag, dict):
                continue
            d = diag.get("distance_to_true_max_stress_normalized")
            if d is not None:
                distances.append(float(d))
            reduction = diag.get("next_step_stress_reduction_pct")
            if reduction is not None:
                stress_reductions.append(float(reduction))
            region_overlaps = diag.get("overlap_with_top_stress_regions") or {}
            for k in overlaps:
                val = diag.get(f"overlap_with_top{k}pct_stress")
                if val is None:
                    val = region_overlaps.get(str(k))
                if val is not None:
                    overlaps[k].append(float(val))
            n_actions += 1
    return {
        "n_completed_records": len(records),
        "n_trace_records": n_trace_records,
        "n_missing_trace_records": max(len(records) - n_trace_records, 0),
        "n_spatial_actions": n_actions,
        "distance_to_hotspot": _mean_std(distances),
        "overlap_top1": _mean_std(overlaps[1]),
        "overlap_top5": _mean_std(overlaps[5]),
        "overlap_top10": _mean_std(overlaps[10]),
        "next_step_stress_reduction_pct": _mean_std(stress_reductions),
    }


def _trace_action_counts(summary: dict) -> dict:
    counts = {
        "completed_records": 0,
        "trace_records": 0,
        "trace_missing_records": 0,
        "steps": 0,
        "accepted_modifications": 0,
        "invalid_modifications": 0,
        "spatial_actions": 0,
        "llm_steps": 0,
        "interpreter_errors": 0,
    }
    for problem, rec in summary.get("per_problem", {}).items():
        for repeat in rec.get("per_repeat_records", []):
            counts["completed_records"] += 1
            trace_file = _trace_path(repeat, problem)
            if trace_file is None or not trace_file.exists():
                counts["trace_missing_records"] += 1
                continue
            try:
                trace = _load_json(trace_file)
            except Exception:
                counts["trace_missing_records"] += 1
                continue
            counts["trace_records"] += 1
            for step in trace.get("steps", []):
                counts["steps"] += 1
                if step.get("interpreter_llm_used"):
                    counts["llm_steps"] += 1
                if step.get("interpreter_error"):
                    counts["interpreter_errors"] += 1
                action = step.get("applied_action")
                if action and action != "none":
                    if step.get("modification_valid") is True:
                        counts["accepted_modifications"] += 1
                    elif step.get("modification_valid") is False:
                        counts["invalid_modifications"] += 1
                diag = step.get("action_diagnostics") or {}
                if diag.get("distance_to_true_max_stress_normalized") is not None:
                    counts["spatial_actions"] += 1
    return counts


def _initial_volfrac(records: list[dict], problem: str) -> float | None:
    for record in records:
        trace_file = _trace_path(record, problem)
        if trace_file is None:
            continue
        try:
            trace = _load_json(trace_file)
        except Exception:
            continue
        initial = trace.get("initial_spec", {})
        if initial.get("volfrac") is not None:
            return float(initial["volfrac"])
    return None


def _problem_metrics(summary: dict, problem: str) -> dict | None:
    rec = summary.get("per_problem", {}).get(problem)
    if not rec:
        return None
    records = rec.get("per_repeat_records", [])
    attempted_records = int(summary.get("n_repeats") or rec.get("n_repeats") or 3)
    completed_records = len(records)
    final_feasible = [
        float(r["final_compliance"])
        for r in records
        if r.get("pass") and r.get("final_compliance") is not None
    ]
    final_vols = [
        float(r["volume_fraction"])
        for r in records
        if r.get("volume_fraction") is not None
    ]
    init_vf = _initial_volfrac(records, problem)
    return {
        "feasible_retained": _mean_std(
            rec.get("primary_compliance_all")
            or rec.get("best_feasible_compliance_all")
            or []
        ),
        "final_feasible": _mean_std(final_feasible),
        "retained_any": _mean_std(rec.get("compliance_all") or []),
        "infeasible_repeats": rec.get("infeasible_repeats"),
        "feasible_rate": rec.get("feasible_rate"),
        "attempted_records": attempted_records,
        "completed_records": completed_records,
        "missing_execution_records": max(attempted_records - completed_records, 0),
        "checks_mean": rec.get("checks_mean"),
        "checks_all": rec.get("checks_all", []),
        "wall_time_mean_s": rec.get("wall_time_mean_s"),
        "final_volume_fraction": _mean_std(final_vols),
        "initial_volume_fraction": init_vf,
        "delta_vf_mean": (
            (sum(final_vols) / len(final_vols) - init_vf)
            if final_vols and init_vf is not None else None
        ),
        "localization": _trace_localization(records, problem),
    }


def _paired_counts(analysis: dict, cond_a: str, cond_b: str, metric: str) -> dict:
    counts = {
        f"{cond_a}_lower": 0,
        f"{cond_b}_lower": 0,
        "equal": 0,
        "incomplete": 0,
        "n_complete": 0,
    }
    for problem in PROBLEM_ORDER_2D:
        a = analysis["conditions"].get(cond_a, {}).get("per_problem", {}).get(problem)
        b = analysis["conditions"].get(cond_b, {}).get("per_problem", {}).get(problem)
        av = ((a or {}).get(metric) or {}).get("mean")
        bv = ((b or {}).get(metric) or {}).get("mean")
        if av is None or bv is None:
            counts["incomplete"] += 1
            continue
        counts["n_complete"] += 1
        if abs(av - bv) <= 1e-9:
            counts["equal"] += 1
        elif av < bv:
            counts[f"{cond_a}_lower"] += 1
        else:
            counts[f"{cond_b}_lower"] += 1
    return counts


def _safe_fmt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def _geomean(values: list[float]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v)) and v > 0]
    if not finite:
        return None
    return math.exp(sum(math.log(v) for v in finite) / len(finite))


def _ratio_summary(analysis: dict, cond: str, metric: str) -> tuple[float | None, int]:
    if cond == "rule":
        return 1.0, len([
            p for p in PROBLEM_ORDER_2D
            if ((analysis["conditions"]["rule"]["per_problem"].get(p) or {}).get(metric) or {}).get("mean") is not None
        ])
    ratios: list[float] = []
    rule = analysis["conditions"].get("rule", {}).get("per_problem", {})
    pp = analysis["conditions"].get(cond, {}).get("per_problem", {})
    for problem in PROBLEM_ORDER_2D:
        base = ((rule.get(problem) or {}).get(metric) or {}).get("mean")
        val = ((pp.get(problem) or {}).get(metric) or {}).get("mean")
        if base is not None and val is not None and base > 0 and val > 0:
            ratios.append(val / base)
    return _geomean(ratios), len(ratios)


def _feasible_repeat_rate(analysis: dict, cond: str, metric: str) -> float | None:
    pp = analysis["conditions"].get(cond, {}).get("per_problem", {})
    total = len(PROBLEM_ORDER_2D) * 3
    feasible = 0
    for rec in pp.values():
        feasible += (rec.get(metric) or {}).get("n") or 0
    return feasible / total if total else None


def _condition_status_counts(analysis: dict, cond: str, metric: str = "feasible_retained") -> dict:
    pp = analysis["conditions"].get(cond, {}).get("per_problem", {})
    attempted = completed = feasible = missing = trace_records = 0
    for rec in pp.values():
        attempted += int(rec.get("attempted_records") or 0)
        completed += int(rec.get("completed_records") or 0)
        missing += int(rec.get("missing_execution_records") or 0)
        feasible += int(((rec.get(metric) or {}).get("n")) or 0)
        loc = rec.get("localization") or {}
        trace_records += int(loc.get("n_trace_records") or 0)
    return {
        "attempted": attempted,
        "completed": completed,
        "feasible": feasible,
        "completed_not_feasible": max(completed - feasible, 0),
        "missing_execution": max(missing, 0),
        "trace_records": trace_records,
    }


def _completed_feasible_rate(analysis: dict, cond: str, metric: str) -> float | None:
    counts = _condition_status_counts(analysis, cond, metric)
    return counts["feasible"] / counts["completed"] if counts["completed"] else None


def _table_env(double_column: bool) -> tuple[str, str]:
    return ("table*", "t") if double_column else ("table", "htbp")


def _write_tex_table(analysis: dict, out_path: Path, double_column: bool = False) -> None:
    conds = analysis["condition_order"]
    cols = [c for c in ["llm", "hotspot", "rule", "random"] if c in conds]
    env, placement = _table_env(double_column)
    lines = [
        rf"\begin{{{env}}}[{placement}]",
        r"  \centering",
        r"  \footnotesize",
        r"  \caption{Fixed-volume 2D experiment scored by feasibility-conditioned retained compliance. Entries are means over feasible retained repeats. Parentheses report feasible/completed/attempted repeats, so attempted slots that ended before evaluation are separated from completed but infeasible designs. The final column reports the maximum absolute mean final-volume drift from the initial target across the displayed conditions.}",
        r"  \label{tab:fixed_volume_core}",
        r"  \begin{adjustbox}{max width=\linewidth}",
        r"  \begin{tabular}{l" + "r" * len(cols) + "r}",
        r"    \toprule",
        "    Problem & "
        + " & ".join(CONDITIONS[c]["label"] for c in cols)
        + r" & Max $|\overline{\Delta v_f}|$ \\",
        r"    \midrule",
    ]
    for problem in PROBLEM_ORDER_2D:
        row = [LABEL_MAP.get(problem, problem).replace("\n", " ")]
        for cond in cols:
            rec = analysis["conditions"].get(cond, {}).get("per_problem", {}).get(problem)
            feas = ((rec or {}).get("feasible_retained") or {}).get("mean")
            n_feas = ((rec or {}).get("feasible_retained") or {}).get("n")
            txt = _safe_fmt(feas, 2)
            completed = (rec or {}).get("completed_records", 0)
            attempted = (rec or {}).get("attempted_records", 3)
            txt += f" ({n_feas}/{completed}/{attempted})"
            row.append(txt)
        # Report the largest absolute mean volume drift across displayed conditions.
        delta_vals = []
        for cond in cols:
            rec = analysis["conditions"].get(cond, {}).get("per_problem", {}).get(problem)
            if rec and rec.get("delta_vf_mean") is not None:
                delta_vals.append(abs(float(rec.get("delta_vf_mean"))))
        delta = max(delta_vals) if delta_vals else None
        row.append(_safe_fmt(delta, 3))
        lines.append("    " + " & ".join(row) + r" \\")
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \end{adjustbox}",
        rf"\end{{{env}}}",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_ablation_tex_table(analysis: dict, out_path: Path, double_column: bool = False) -> None:
    cols = [c for c in analysis["condition_order"] if c in analysis["conditions"]]
    env, placement = _table_env(double_column)
    trace_reference = (
        r"reported in Table~\ref{tab:supp_trace_action_counts}"
        if double_column
        else r"reported in Appendix~\ref{app:repro_map}"
    )
    lines = [
        rf"\begin{{{env}}}[{placement}]",
        r"  \centering",
        r"  \footnotesize",
        rf"  \caption{{Fixed-volume 2D ablation summary. Completion reports completed evaluations out of attempted condition/problem/repeat slots. Feasibility counts are feasible/completed evaluations, not feasible/all-attempted slots; missing executions are reported separately. Ratios are geometric means versus fixed-volume rule-based control over complete problem pairs. Trace/action counts used for localization diagnostics are {trace_reference}.}}",
        r"  \label{tab:fixed_volume_ablation_summary}",
        r"  \begin{adjustbox}{max width=\linewidth}",
        r"  \begin{tabular}{lrrrrrrrr}",
        r"    \toprule",
        r"    Condition & Completed & Feas. retained & Feas. final & Missing exec. & $C_{\mathrm{feas}}/$rule & $C_{\mathrm{final,feas}}/$rule & $C_{\mathrm{any}}/$rule & Paired problems \\",
        r"    \midrule",
    ]
    for cond in cols:
        label = CONDITIONS[cond]["label"]
        fr_counts = _condition_status_counts(analysis, cond, "feasible_retained")
        ff_counts = _condition_status_counts(analysis, cond, "final_feasible")
        fr_ratio, fr_n = _ratio_summary(analysis, cond, "feasible_retained")
        ff_ratio, ff_n = _ratio_summary(analysis, cond, "final_feasible")
        any_ratio, _ = _ratio_summary(analysis, cond, "retained_any")
        lines.append(
            "    "
            + " & ".join([
                label,
                f"{fr_counts['completed']}/{fr_counts['attempted']}",
                f"{fr_counts['feasible']}/{fr_counts['completed']}",
                f"{ff_counts['feasible']}/{ff_counts['completed']}",
                str(fr_counts["missing_execution"]),
                _safe_fmt(fr_ratio, 3),
                _safe_fmt(ff_ratio, 3),
                _safe_fmt(any_ratio, 3),
                f"{fr_n}/{len(PROBLEM_ORDER_2D)}",
            ])
            + r" \\"
        )
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \end{adjustbox}",
        rf"\end{{{env}}}",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_ratios(analysis: dict, out_path: Path, vertical_panels: bool = False) -> None:
    rule = analysis["conditions"].get("rule", {}).get("per_problem", {})
    available = [
        c for c in ["llm", "hotspot", "random", "density", "stress", "numeric", "global"]
        if c in analysis["conditions"] and c != "rule"
    ]
    if not rule or not available:
        return

    conditions = ["llm", "hotspot", "rule", "random", "density", "stress", "numeric", "global"]
    conditions = [c for c in conditions if c in analysis["conditions"]]
    labels = [CONDITIONS[c]["label"] for c in conditions]
    colors = [CONDITIONS[c]["color"] for c in conditions]
    x = np.arange(len(conditions))
    if vertical_panels:
        fig, axes = plt.subplots(4, 1, figsize=(6.8, 11.6))
        tick_font = 8.2
        legend_font = 7.4
        value_font = 7.3
    else:
        fig, axes_grid = plt.subplots(2, 2, figsize=(8.2, 5.6))
        axes = axes_grid.ravel()
        tick_font = 7.0
        legend_font = 6.3
        value_font = 6.5

    status = [_condition_status_counts(analysis, c, "feasible_retained") for c in conditions]
    attempted = np.array([max(s["attempted"], 1) for s in status], dtype=float)
    feasible = np.array([s["feasible"] for s in status], dtype=float) / attempted
    completed_not_feasible = np.array([s["completed_not_feasible"] for s in status], dtype=float) / attempted
    missing_execution = np.array([s["missing_execution"] for s in status], dtype=float) / attempted
    axes[0].bar(x, feasible, color=colors, edgecolor="#222222", linewidth=0.4, label="feasible")
    axes[0].bar(x, completed_not_feasible, bottom=feasible, color="#D8D8D8",
                edgecolor="#222222", linewidth=0.4, label="completed, not feasible")
    axes[0].bar(x, missing_execution, bottom=feasible + completed_not_feasible,
                color="#FFFFFF", edgecolor="#222222", linewidth=0.4, hatch="///",
                label="execution missing")
    axes[0].set_ylabel("Attempted-slot fraction")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("A. Attempt status")
    axes[0].legend(fontsize=legend_font, frameon=False)

    for ax, metric, title in [
        (axes[1], "feasible_retained", r"B. $C_{\mathrm{feas}}$"),
        (axes[2], "final_feasible", r"C. $C_{\mathrm{final,feas}}$"),
        (axes[3], "retained_any", r"D. $C_{\mathrm{any}}$"),
    ]:
        ratios = [_ratio_summary(analysis, c, metric)[0] for c in conditions]
        ns = [_ratio_summary(analysis, c, metric)[1] for c in conditions]
        ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0)
        ax.bar(x, ratios, color=colors, edgecolor="#222222", linewidth=0.4)
        for xi, val, n in zip(x, ratios, ns):
            if val is not None:
                ax.text(xi, val + 0.012, f"n={n}", ha="center", va="bottom", fontsize=value_font)
        ax.set_ylim(0.72, 1.08)
        ax.set_title(title)
        ax.set_ylabel("Geomean ratio to rule")
        ax.grid(axis="y", alpha=0.25)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=tick_font)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_localization(analysis: dict, out_path: Path, vertical_panels: bool = False) -> None:
    rows = []
    for cond in analysis["condition_order"]:
        distances = []
        overlaps = {1: [], 5: [], 10: []}
        reductions = []
        for rec in analysis["conditions"][cond]["per_problem"].values():
            loc = rec.get("localization") or {}
            dvals = (loc.get("distance_to_hotspot") or {}).get("all") or []
            rvals = (loc.get("next_step_stress_reduction_pct") or {}).get("all") or []
            distances.extend(dvals)
            reductions.extend(rvals)
            for k in overlaps:
                overlaps[k].extend((loc.get(f"overlap_top{k}") or {}).get("all") or [])
        if distances or any(overlaps.values()):
            rows.append((cond, distances, overlaps, reductions))
    if not rows:
        return

    if vertical_panels:
        fig, axes = plt.subplots(3, 1, figsize=(6.8, 9.8))
        tick_font = 8.2
        legend_font = 7.5
    else:
        fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0))
        tick_font = 7.0
        legend_font = 6.8
    labels = [CONDITIONS[c]["label"] for c, _, _, _ in rows]
    colors = [CONDITIONS[c]["color"] for c, _, _, _ in rows]
    rng = np.random.default_rng(123)
    for i, (cond, distances, _, _) in enumerate(rows):
        if not distances:
            continue
        jitter = rng.normal(0, 0.035, len(distances))
        axes[0].scatter(np.full(len(distances), i) + jitter, distances, s=12,
                        color=CONDITIONS[cond]["color"], alpha=0.65,
                        edgecolor="#222222", linewidth=0.2)
        axes[0].plot([i - 0.22, i + 0.22], [mean(distances), mean(distances)],
                     color="#111111", linewidth=1.1)
    axes[0].set_title("A. Seed-to-hotspot distance")
    axes[0].set_ylabel("Normalized distance")
    axes[0].set_xticks(range(len(rows)))
    axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=tick_font)

    width = 0.22
    for offset, k, hatch in [(-width, 1, ""), (0.0, 5, "//"), (width, 10, "..")]:
        vals = [mean(overlaps[k]) if overlaps[k] else np.nan for _, _, overlaps, _ in rows]
        axes[1].bar(np.arange(len(rows)) + offset, vals, width=width,
                    color=colors, edgecolor="#222222", linewidth=0.4, hatch=hatch,
                    label=f"top {k}%")
    axes[1].set_title("B. Seed/stress overlap")
    axes[1].set_ylabel("Overlap fraction")
    axes[1].set_ylim(0, 0.75)
    axes[1].set_xticks(range(len(rows)))
    axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=tick_font)
    axes[1].legend(fontsize=legend_font, frameon=False)

    for cond, distances, _, reductions in rows:
        n = min(len(distances), len(reductions))
        if n == 0:
            continue
        axes[2].scatter(distances[:n], reductions[:n], s=14,
                        color=CONDITIONS[cond]["color"], alpha=0.6,
                        edgecolor="#222222", linewidth=0.2,
                        label=CONDITIONS[cond]["label"])
    axes[2].axhline(0.0, color="#222222", linestyle="--", linewidth=0.8)
    axes[2].set_title("C. Next-step stress change")
    axes[2].set_xlabel("Normalized distance")
    axes[2].set_ylabel("Signed stress reduction (%)")
    axes[2].legend(fontsize=legend_font, frameon=False, loc="lower left")

    fig.suptitle("Fixed-volume spatial-action localization analysis", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze(results_dir: Path) -> dict:
    loaded: dict[str, dict] = {}
    for cond in CONDITIONS:
        path = _find_summary(results_dir, cond)
        if path is None:
            continue
        summary = _load_json(path)
        loaded[cond] = {
            "summary_path": str(path),
            "label": CONDITIONS[cond]["label"],
            "per_problem": {},
            "action_counts": _trace_action_counts(summary),
        }
        for problem in PROBLEM_ORDER_2D:
            rec = _problem_metrics(summary, problem)
            if rec is not None:
                loaded[cond]["per_problem"][problem] = rec

    analysis = {
        "results_dir": str(results_dir),
        "condition_order": list(loaded),
        "conditions": loaded,
        "pairwise_counts": {},
    }
    for a, b in [
        ("llm", "rule"),
        ("llm", "hotspot"),
        ("hotspot", "rule"),
        ("random", "rule"),
    ]:
        if a in loaded and b in loaded:
            analysis["pairwise_counts"][f"{a}_vs_{b}"] = {
                "feasible_retained": _paired_counts(analysis, a, b, "feasible_retained"),
                "final_feasible": _paired_counts(analysis, a, b, "final_feasible"),
                "retained_any": _paired_counts(analysis, a, b, "retained_any"),
            }
    return analysis


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path,
                        default=ROOT / "results" / "fixed_volume_decisive_20260503_full")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper_outputs")
    parser.add_argument("--jmd-layout", action="store_true",
                        help="Emit double-column fixed-volume tables and vertical panel figures for ASME/JMD.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    analysis = analyze(args.results_dir)
    json_path = args.out_dir / "fixed_volume_decisive_summary.json"
    tex_path = args.out_dir / "fixed_volume_decisive_table.tex"
    ablation_tex_path = args.out_dir / "fixed_volume_ablation_summary_table.tex"
    ratio_path = args.out_dir / "fig_fixed_volume_feasible_ratios.png"
    loc_path = args.out_dir / "fig_fixed_volume_localization.png"

    json_path.write_text(json.dumps(analysis, indent=2, default=str), encoding="utf-8")
    _write_tex_table(analysis, tex_path, double_column=args.jmd_layout)
    _write_ablation_tex_table(analysis, ablation_tex_path, double_column=args.jmd_layout)
    _plot_ratios(analysis, ratio_path, vertical_panels=args.jmd_layout)
    _plot_localization(analysis, loc_path, vertical_panels=args.jmd_layout)

    print(f"Wrote {json_path}")
    print(f"Wrote {tex_path}")
    print(f"Wrote {ablation_tex_path}")
    if ratio_path.exists():
        print(f"Wrote {ratio_path}")
    if loc_path.exists():
        print(f"Wrote {loc_path}")
    if not analysis["conditions"]:
        print("No repeat summaries found.")
        return 1
    for name, counts in analysis["pairwise_counts"].items():
        print(name, counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
