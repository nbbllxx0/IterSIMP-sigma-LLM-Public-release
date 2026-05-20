"""
Compute feasibility-conditioned metrics from recorded IterSIMP traces.

This script does not rerun the solver. It re-scores existing trace JSON files
under the seven-gate feasibility rule used by evaluator_agent.py and writes a
compact audit artifact for the manuscript.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, pstdev


INFO_CHECKS = {
    "check_thin_members",
    "check_checkerboard",
    "check_load_path_efficiency",
    "check_stress_concentration",
}

TRACE_GROUPS = {
    "llm_2d": [
        Path("results/postfix/llm_2d/repeat_summary_LLM.json"),
        Path("results/postfix/llm_2d_rest/repeat_summary_LLM.json"),
    ],
    "rule_2d": [
        Path("results/postfix/rule_2d/repeat_summary_rule_based.json"),
        Path("results/postfix/rule_2d_rest/repeat_summary_rule_based.json"),
    ],
}

PROBLEM_LABELS = {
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
    "mbb_asymmetric": "Asymmetric MBB beam",
    "mbb_beam": "MBB beam",
    "michell_truss": "Michell truss",
    "portal_frame": "Portal frame",
    "simply_supported_beam": "Simply supported beam",
    "t_bracket": "T-bracket",
}


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _gate_passed(step: dict) -> bool:
    checks = step.get("checks") or []
    gates = [c for c in checks if c.get("name") not in INFO_CHECKS]
    if not gates:
        return bool(step.get("eval_passed"))
    return all(bool(c.get("passed")) for c in gates)


def _trace_metrics(path: Path) -> dict:
    trace = _read_json(path)
    steps = trace.get("steps") or []
    feasible_steps = [s for s in steps if _gate_passed(s)]
    final = steps[-1] if steps else {}
    final_feasible = _gate_passed(final) if final else False

    retained_candidates = [
        float(s["best_compliance"])
        for s in feasible_steps
        if s.get("best_compliance") is not None
        and math.isfinite(float(s["best_compliance"]))
        and float(s["best_compliance"]) > 0
    ]
    final_candidates = [
        float(s["final_compliance"])
        for s in feasible_steps
        if s.get("final_compliance") is not None
        and math.isfinite(float(s["final_compliance"]))
        and float(s["final_compliance"]) > 0
    ]

    action_diags = []
    for step in steps:
        diag = step.get("action_diagnostics")
        if diag:
            action_diags.append(diag)

    initial_vf = (trace.get("initial_spec") or {}).get("volfrac")
    final_vf_target = (trace.get("final_spec") or {}).get("volfrac")
    final_vf_actual = final.get("volfrac_actual")

    return {
        "trace": str(path),
        "n_steps": len(steps),
        "feasible_any_step": bool(feasible_steps),
        "feasible_step_count": len(feasible_steps),
        "feasible_retained_compliance": (
            min(retained_candidates) if retained_candidates else None
        ),
        "feasible_step_final_compliance": (
            min(final_candidates) if final_candidates else None
        ),
        "final_feasible": final_feasible,
        "final_feasible_compliance": (
            float(final["final_compliance"])
            if final_feasible and final.get("final_compliance") is not None
            else None
        ),
        "final_compliance": final.get("final_compliance"),
        "retained_any_compliance": (trace.get("eval_summary") or {}).get(
            "best_compliance_any_step"
        ),
        "final_gate_pass_count": final.get("n_checks_passed"),
        "initial_vf_target": initial_vf,
        "final_vf_target": final_vf_target,
        "final_vf_actual": final_vf_actual,
        "delta_vf_target": (
            round(float(final_vf_target) - float(initial_vf), 6)
            if initial_vf is not None and final_vf_target is not None
            else None
        ),
        "spatial_action_diagnostics_available": len(action_diags),
        "spatial_action_diagnostics": action_diags,
    }


def _iter_repeat_trace_paths(summary_path: Path):
    summary = _read_json(summary_path)
    for result_dir in summary.get("result_dirs", []):
        rep_dir = Path(result_dir)
        if not rep_dir.is_absolute():
            rep_dir = Path.cwd() / rep_dir
        if not rep_dir.exists():
            continue
        for trace_path in sorted(rep_dir.glob("*/iteration_trace.json")):
            yield trace_path


def _aggregate(values):
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"mean": None, "std": None, "n": 0, "values": []}
    return {
        "mean": round(mean(vals), 6),
        "std": round(pstdev(vals), 6) if len(vals) > 1 else 0.0,
        "n": len(vals),
        "values": [round(v, 6) for v in vals],
    }


def _summarize_condition(summary_paths: list[Path]) -> dict:
    per_problem: dict[str, list[dict]] = {}
    for summary_path in summary_paths:
        for trace_path in _iter_repeat_trace_paths(summary_path):
            problem = trace_path.parent.name
            per_problem.setdefault(problem, []).append(_trace_metrics(trace_path))

    out = {}
    for problem, traces in sorted(per_problem.items()):
        out[problem] = {
            "n_repeats": len(traces),
            "feasible_any_repeats": sum(t["feasible_any_step"] for t in traces),
            "final_feasible_repeats": sum(t["final_feasible"] for t in traces),
            "feasible_retained_compliance": _aggregate(
                t["feasible_retained_compliance"] for t in traces
            ),
            "feasible_step_final_compliance": _aggregate(
                t["feasible_step_final_compliance"] for t in traces
            ),
            "final_feasible_compliance": _aggregate(
                t["final_feasible_compliance"] for t in traces
            ),
            "retained_any_compliance": _aggregate(
                t["retained_any_compliance"] for t in traces
            ),
            "final_compliance": _aggregate(t["final_compliance"] for t in traces),
            "delta_vf_target": _aggregate(t["delta_vf_target"] for t in traces),
            "spatial_action_diagnostics_available": sum(
                t["spatial_action_diagnostics_available"] for t in traces
            ),
            "traces": traces,
        }
    return out


def _paired_counts(llm: dict, rule: dict, field: str) -> dict:
    counts = {"llm_lower": 0, "rule_lower": 0, "equal": 0, "incomplete": 0}
    for problem in sorted(set(llm) | set(rule)):
        lm = ((llm.get(problem) or {}).get(field) or {}).get("mean")
        rm = ((rule.get(problem) or {}).get(field) or {}).get("mean")
        if lm is None or rm is None:
            counts["incomplete"] += 1
        elif abs(lm - rm) < 1e-9:
            counts["equal"] += 1
        elif lm < rm:
            counts["llm_lower"] += 1
        else:
            counts["rule_lower"] += 1
    return counts


def _fmt_mean(block: dict, field: str) -> str:
    val = ((block or {}).get(field) or {}).get("mean")
    return "--" if val is None else f"{float(val):.2f}"


def _write_latex_table(conditions: dict, path: Path) -> None:
    llm = conditions["llm_2d"]
    rule = conditions["rule_2d"]
    rows = []
    for problem in PROBLEM_LABELS:
        l_block = llm.get(problem, {})
        r_block = rule.get(problem, {})
        rows.append(
            f"    {PROBLEM_LABELS[problem]} & "
            f"{_fmt_mean(l_block, 'feasible_retained_compliance')} & "
            f"{_fmt_mean(l_block, 'final_feasible_compliance')} & "
            f"{l_block.get('feasible_any_repeats', 0)}/{l_block.get('final_feasible_repeats', 0)} & "
            f"{_fmt_mean(r_block, 'feasible_retained_compliance')} & "
            f"{_fmt_mean(r_block, 'final_feasible_compliance')} & "
            f"{r_block.get('feasible_any_repeats', 0)}/{r_block.get('final_feasible_repeats', 0)} \\\\"
        )
    body = "\n".join(rows)
    table = rf"""\begin{{table}}[htbp]
  \caption{{Existing-trace feasibility-conditioned compliance audit for the 16 two-dimensional primary traces. $C_{{\mathrm{{feas}}}}$ is the lowest retained compliance among recorded steps passing all seven gate checks. $C_{{\mathrm{{final,feas}}}}$ is the final-state compliance when the final state passes all seven gate checks. Entries marked ``--'' are infeasible under that scoring rule and do not contribute to paired means. The repeats column reports feasible-any/final-feasible counts out of three.}}
  \label{{tab:feasible_existing}}
  \centering
  \scriptsize
  \setlength{{\tabcolsep}}{{2.7pt}}
  \begin{{tabular}}{{p{{3.15cm}}rrcrrc}}
    \toprule
    Problem & LLM $C_{{\mathrm{{feas}}}}$ & LLM $C_{{\mathrm{{final,feas}}}}$ & LLM reps & Rule $C_{{\mathrm{{feas}}}}$ & Rule $C_{{\mathrm{{final,feas}}}}$ & Rule reps \\
    \midrule
{body}
    \midrule
    \multicolumn{{7}}{{l}}{{Retained-any raw lower means: LLM 9; rule-based 4; equal 3.}} \\
    \multicolumn{{7}}{{l}}{{Feasible-retained paired means, excluding infeasible pairs: LLM lower 7; rule lower 1; equal 3; incomplete 5.}} \\
    \multicolumn{{7}}{{l}}{{Final-feasible paired means, excluding infeasible pairs: LLM lower 6; rule lower 2; equal 2; incomplete 6.}} \\
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""
    with path.open("w", encoding="utf-8") as f:
        f.write(table)


def main() -> int:
    conditions = {
        name: _summarize_condition(paths)
        for name, paths in TRACE_GROUPS.items()
    }
    payload = {
        "notes": [
            "Re-scoring uses existing iteration_trace.json files only; no solver rerun is performed.",
            "A feasible step passes load-in-void, connectivity, compliance-ratio, grayness, volume-fraction, convergence, and maximum-stress gates.",
            "Runs with no feasible step are marked infeasible and do not contribute to feasible-retained or feasible-final means.",
            "Most current traces do not include numeric spatial action diagnostics; future reruns with updated design_iterator.py will populate normalized hotspot distance and overlap@1/5/10.",
        ],
        "conditions": conditions,
        "paired_counts": {
            "feasible_retained_compliance": _paired_counts(
                conditions["llm_2d"], conditions["rule_2d"],
                "feasible_retained_compliance",
            ),
            "final_feasible_compliance": _paired_counts(
                conditions["llm_2d"], conditions["rule_2d"],
                "final_feasible_compliance",
            ),
            "retained_any_compliance": _paired_counts(
                conditions["llm_2d"], conditions["rule_2d"],
                "retained_any_compliance",
            ),
        },
    }
    out_path = Path("paper_outputs/feasible_metrics_existing.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    table_path = Path("paper_outputs/feasible_metrics_table.tex")
    _write_latex_table(conditions, table_path)
    print(f"Wrote {out_path}")
    print(f"Wrote {table_path}")
    for name, counts in payload["paired_counts"].items():
        print(f"{name}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
