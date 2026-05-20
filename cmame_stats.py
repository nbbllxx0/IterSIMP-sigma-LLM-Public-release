"""
cmame_stats.py
--------------
CMAME statistical analysis for IterSIMP-σ Paper 4.

Reads repeat_summary_*.json files produced by run_benchmark.py --repeat N
and produces:
  - Wilcoxon signed-rank test on per-problem compliance pairs (LLM vs Rule)
  - Compliance mean ± std table (Table 2 expanded for CMAME)
  - Runtime / computational cost table (Table 3)
  - Convergence curve data extracted from iteration_trace.json files
  - Three-way ablation table: v2-LLM vs Rule vs v1-LLM (Table 4)
  - Temperature sensitivity summary (if llm_temp runs exist)

All outputs written to results/cmame_analysis/ as JSON + plain-text tables
ready to paste into the LaTeX manuscript.

Usage
-----
    # After running repeated benchmarks:
    python run_benchmark.py --stress --skip-3d --solver-iters 120 --repeat 3
    python run_benchmark.py --stress --skip-3d --solver-iters 120 --repeat 3 --no-llm
    python run_benchmark.py --stress --skip-3d --solver-iters 120 --v1-ablation --no-llm

    # Then analyse:
    python cmame_stats.py
    python cmame_stats.py --results-dir results --out-dir results/cmame_analysis
    python cmame_stats.py --llm-summary results/repeat_summary_LLM.json \\
                          --rule-summary results/repeat_summary_rule_based.json \\
                          --v1-summary   results/repeat_summary_v1_ablation.json
"""

from __future__ import annotations

from utf8_console import ensure_utf8_stdout

ensure_utf8_stdout()

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional


# ── Statistical helpers (no scipy required — pure Python fallback) ────────────

def _wilcoxon_signed_rank(
    x: list[float], y: list[float], alternative: str = "two-sided"
) -> tuple[float, float, str]:
    """
    One-sided Wilcoxon signed-rank test on paired samples x vs y.
    Tests H0: median(x - y) = 0 against the alternative x < y.
    Returns (W_statistic, p_value, interpretation).

    Uses normal approximation (valid for n >= 10; conservative for n < 10).
    Falls back to scipy.stats.wilcoxon when available.
    """
    try:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(x, y, alternative=alternative, zero_method="wilcox")
        interp = _interpret_p(p)
        return float(stat), float(p), interp
    except ImportError:
        pass

    diffs = [xi - yi for xi, yi in zip(x, y)]
    non_zero = [(abs(d), d) for d in diffs if abs(d) > 1e-10]
    if not non_zero:
        return 0.0, 1.0, "ns (all ties)"

    n = len(non_zero)
    ranked = sorted(non_zero, key=lambda t: t[0])
    ranks = list(range(1, n + 1))

    # Handle ties: average ranks
    i = 0
    while i < n:
        j = i
        while j < n and abs(ranked[j][0] - ranked[i][0]) < 1e-10:
            j += 1
        avg_rank = (i + j + 1) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j

    W_plus  = sum(r for r, (_, d) in zip(ranks, ranked) if d > 0)
    W_minus = sum(r for r, (_, d) in zip(ranks, ranked) if d < 0)
    W = W_plus

    # Normal approximation.
    mean_W = n * (n + 1) / 4.0
    var_W  = n * (n + 1) * (2 * n + 1) / 24.0
    z = (W - mean_W) / math.sqrt(var_W) if var_W > 0 else 0.0
    cdf = 1.0 - _normal_sf(z)
    sf = _normal_sf(z)
    if alternative == "less":
        p = cdf
    elif alternative == "greater":
        p = sf
    else:
        p = min(1.0, 2.0 * min(cdf, sf))
    return W, p, _interpret_p(p)


def _normal_sf(z: float) -> float:
    """Survival function of the standard normal (1 - CDF), pure Python."""
    # Abramowitz & Stegun approximation
    t = 1.0 / (1.0 + 0.2316419 * z)
    poly = t * (0.319381530
                + t * (-0.356563782
                       + t * (1.781477937
                              + t * (-1.821255978
                                     + t * 1.330274429))))
    return poly * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def _interpret_p(p: float) -> str:
    if p < 0.001: return "***  (p<0.001)"
    if p < 0.01:  return "**   (p<0.01)"
    if p < 0.05:  return "*    (p<0.05)"
    if p < 0.10:  return ".    (p<0.10, marginal)"
    return "ns   (p≥0.10)"


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
    return m, s


def _primary_mean_std(d: dict) -> tuple[float, float]:
    """Prefer best-feasible compliance; fall back to legacy compliance fields."""
    mean = d.get("primary_compliance_mean")
    std = d.get("primary_compliance_std")
    if mean is None:
        mean = d.get("best_feasible_compliance_mean")
        vals = d.get("best_feasible_compliance_all", [])
        if std is None and vals:
            _, std = _mean_std([float(v) for v in vals])
    if mean is None:
        mean = d.get("compliance_mean", 0)
        std = d.get("compliance_std", 0)
    return float(mean or 0), float(std or 0)


def _primary_all(d: dict) -> list[float]:
    vals = d.get("primary_compliance_all") or d.get("best_feasible_compliance_all")
    if vals:
        return [float(v) for v in vals]
    return [float(v) for v in d.get("compliance_all", [])]


# ── Load repeat summaries ─────────────────────────────────────────────────────

def _load_summary(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _find_summary(results_dir: str, tag: str) -> Optional[dict]:
    """Search results_dir for repeat_summary_{tag}.json (case-insensitive glob)."""
    candidates = glob.glob(os.path.join(results_dir, f"repeat_summary*{tag}*.json"),
                           recursive=False)
    if candidates:
        return _load_summary(sorted(candidates)[-1])
    return None


# ── Runtime cost extraction ────────────────────────────────────────────────────

def _extract_runtime_from_traces(results_dirs: list[str]) -> dict[str, list[float]]:
    """
    Walk result directories and extract total_wall_time_s per problem
    from iteration_trace.json files.
    Returns {problem_name: [wall_time_s, ...]} across all directories.
    """
    times: dict[str, list[float]] = defaultdict(list)
    for rdir in results_dirs:
        for trace_path in Path(rdir).rglob("iteration_trace.json"):
            prob_name = trace_path.parent.name
            try:
                with open(trace_path) as f:
                    trace = json.load(f)
                t = trace.get("total_wall_time_s")
                if t is not None:
                    times[prob_name].append(float(t))
            except Exception:
                pass
    return dict(times)


# ── Convergence curve extraction ───────────────────────────────────────────────

def _extract_convergence_curves(results_dirs: list[str]) -> dict[str, list[list[float]]]:
    """
    Extract per-step best_compliance trajectories from iteration_trace.json files.
    Returns {problem_name: [[c_step1, c_step2, ...], ...]} (one list per run).
    """
    curves: dict[str, list[list[float]]] = defaultdict(list)
    for rdir in results_dirs:
        for trace_path in Path(rdir).rglob("iteration_trace.json"):
            prob_name = trace_path.parent.name
            try:
                with open(trace_path) as f:
                    trace = json.load(f)
                steps = trace.get("steps", [])
                traj = [s.get("best_compliance") for s in steps
                        if s.get("best_compliance") is not None]
                if traj:
                    curves[prob_name].append(traj)
            except Exception:
                pass
    return dict(curves)


# ── Main analysis ─────────────────────────────────────────────────────────────

def analyse(
    llm_summary:  Optional[dict],
    rule_summary: Optional[dict],
    v1_summary:   Optional[dict],
    llm_dirs:     list[str],
    rule_dirs:    list[str],
    out_dir:      str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    lines: list[str] = []   # accumulate all text output

    def p(s: str = "") -> None:
        print(s)
        lines.append(s)

    p("=" * 72)
    p("  IterSIMP-σ  —  CMAME Statistical Analysis")
    p("=" * 72)

    # ── Resolve problem list ─────────────────────────────────────────────────
    probs: list[str] = []
    for s in [llm_summary, rule_summary, v1_summary]:
        if s and "per_problem" in s:
            probs = sorted(s["per_problem"].keys())
            break
    if not probs:
        p("ERROR: no per_problem data found in any summary file.")
        return

    n_reps_llm  = llm_summary.get("n_repeats",  1) if llm_summary else 0
    n_reps_rule = rule_summary.get("n_repeats", 1) if rule_summary else 0
    n_reps_v1   = v1_summary.get("n_repeats",   1) if v1_summary  else 0
    sigma_yield = (llm_summary or rule_summary or {}).get("sigma_yield", "N/A")

    p(f"\n  σ_yield   = {sigma_yield}")
    p(f"  Problems  = {len(probs)}")
    p(f"  LLM runs  = {n_reps_llm}  |  Rule runs = {n_reps_rule}  |  v1 runs = {n_reps_v1}")
    p("  Primary metric = best feasible compliance (legacy compliance used only as fallback)")

    # ── TABLE 2 EXPANDED: mean ± std per problem ─────────────────────────────
    p("\n\n" + "=" * 72)
    p("  TABLE 2 (expanded): Per-problem compliance mean ± std")
    p("=" * 72)
    hdr = (f"  {'Problem':<26}  {'LLM mean':>9} {'±std':>7}  "
           f"{'Rule mean':>9} {'±std':>7}  {'Δ%':>7}  {'Better'}")
    p(hdr)
    p(f"  {chr(9472)*68}")

    llm_C_all:  list[float] = []
    rule_C_all: list[float] = []
    t2_rows = []

    for prob in probs:
        llm_d  = (llm_summary  or {}).get("per_problem", {}).get(prob, {})
        rule_d = (rule_summary or {}).get("per_problem", {}).get(prob, {})

        lm, ls = _primary_mean_std(llm_d)
        rm, rs = _primary_mean_std(rule_d)

        delta = (lm - rm) / rm * 100 if rm > 0 else 0.0
        better = "LLM" if lm < rm * 0.95 else ("Rule" if rm < lm * 0.95 else "tie")

        if lm > 0: llm_C_all.append(lm)
        if rm > 0: rule_C_all.append(rm)
        t2_rows.append({
            "problem": prob, "llm_mean": lm, "llm_std": ls,
            "rule_mean": rm, "rule_std": rs, "delta_pct": round(delta, 1),
            "better": better,
        })
        p(f"  {prob:<26}  {lm:>9.3f} {ls:>7.3f}  "
          f"{rm:>9.3f} {rs:>7.3f}  {delta:>+7.1f}%  {better}")

    # Geometric mean compliance ratio
    if llm_C_all and rule_C_all and len(llm_C_all) == len(rule_C_all):
        ratios = [l / r for l, r in zip(llm_C_all, rule_C_all) if r > 0]
        gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        p(f"\n  Geometric mean C_LLM / C_Rule = {gm:.4f}  "
          f"({(1 - gm) * 100:.1f}% LLM lower)")

    # ── TABLE 3: WILCOXON SIGNED-RANK TEST ───────────────────────────────────
    p("\n\n" + "=" * 72)
    p("  TABLE 3: Wilcoxon signed-rank test  (LLM vs Rule, per-problem pairs)")
    p("=" * 72)

    if llm_summary and rule_summary:
        # Collect paired compliance means (one pair per problem)
        llm_means  = [_primary_mean_std(llm_summary ["per_problem"].get(p_, {}))[0]
                      for p_ in probs]
        rule_means = [_primary_mean_std(rule_summary["per_problem"].get(p_, {}))[0]
                      for p_ in probs]

        # Remove zeros (missing data)
        pairs = [(l, r) for l, r in zip(llm_means, rule_means) if l > 0 and r > 0]
        lx = [p_[0] for p_ in pairs]
        rx = [p_[1] for p_ in pairs]

        W, pval, interp = _wilcoxon_signed_rank(lx, rx, alternative="two-sided")
        p(f"\n  N pairs   = {len(pairs)}")
        p(f"  W stat    = {W:.1f}")
        p(f"  p-value   = {pval:.4f}  {interp}")
        p(f"\n  Interpretation: two-sided paired test on best-feasible compliance")
        p(f"  (reject H0 if p < 0.05; direction is read from the paired means)")

        # Also test within each repeat independently if we have all_compliance data
        if n_reps_llm > 1 and n_reps_rule > 1:
            p(f"\n  Per-repeat Wilcoxon (all {n_reps_llm} LLM repeats vs "
              f"{n_reps_rule} rule repeats):")
            n_rep = min(n_reps_llm, n_reps_rule)
            for ri in range(n_rep):
                lx_r, rx_r = [], []
                for prob in probs:
                    lall = _primary_all(llm_summary["per_problem"].get(prob, {}))
                    rall = _primary_all(rule_summary["per_problem"].get(prob, {}))
                    if ri < len(lall) and ri < len(rall):
                        lx_r.append(lall[ri])
                        rx_r.append(rall[ri])
                if lx_r and rx_r:
                    Wr, pr, ir = _wilcoxon_signed_rank(lx_r, rx_r, alternative="two-sided")
                    seed_l = (llm_summary.get("seeds", []) or [f"s{ri}"])[ri]
                    seed_r = (rule_summary.get("seeds", []) or [f"s{ri}"])[ri]
                    p(f"    repeat {ri+1}  seed_LLM={seed_l}  seed_Rule={seed_r}  "
                      f"W={Wr:.0f}  p={pr:.4f}  {ir}")
    else:
        p("\n  Skipped: need both llm_summary and rule_summary.")

    # ── TABLE 4: RUNTIME / COST ──────────────────────────────────────────────
    p("\n\n" + "=" * 72)
    p("  TABLE 4: Computational cost  (wall-time in seconds)")
    p("=" * 72)
    p(f"  {'Problem':<26}  {'LLM mean(s)':>11}  {'Rule mean(s)':>12}  "
      f"{'LLM steps':>9}  {'Rule steps':>10}")
    p(f"  {chr(9472)*72}")

    cost_rows = []
    total_llm_t = total_rule_t = 0.0
    for prob in probs:
        lp  = (llm_summary  or {}).get("per_problem", {}).get(prob, {})
        rp  = (rule_summary or {}).get("per_problem", {}).get(prob, {})
        lt  = lp.get("wall_time_mean_s", 0)
        rt  = rp.get("wall_time_mean_s", 0)
        ls  = lp.get("steps_mean", 0)
        rs  = rp.get("steps_mean", 0)
        total_llm_t  += lt
        total_rule_t += rt
        cost_rows.append({"problem": prob, "llm_t": lt, "rule_t": rt,
                          "llm_steps": ls, "rule_steps": rs})
        p(f"  {prob:<26}  {lt:>11.1f}  {rt:>12.1f}  {ls:>9.1f}  {rs:>10.1f}")

    p(f"  {chr(9472)*72}")
    overhead = (total_llm_t / total_rule_t - 1) * 100 if total_rule_t > 0 else 0
    p(f"  {'TOTAL':<26}  {total_llm_t:>11.1f}  {total_rule_t:>12.1f}  "
      f"  LLM overhead: +{overhead:.1f}%")

    # ── TABLE 5: THREE-WAY ABLATION (v2-LLM vs Rule vs v1-LLM) ─────────────
    if v1_summary:
        p("\n\n" + "=" * 72)
        p("  TABLE 5: Three-way ablation  (v2-LLM vs Rule vs v1-LLM)")
        p("=" * 72)
        p(f"  {'Problem':<26}  {'v2-LLM':>9}  {'Rule':>9}  "
          f"{'v1-LLM':>9}  {'Δ v2vRule':>10}  {'Δ v2vv1':>9}")
        p(f"  {chr(9472)*72}")

        v2_wins = rule_wins = v1_wins = 0
        for prob in probs:
            lp  = (llm_summary  or {}).get("per_problem", {}).get(prob, {})
            rp  = (rule_summary or {}).get("per_problem", {}).get(prob, {})
            vp  = v1_summary.get("per_problem", {}).get(prob, {})
            lm, _ = _primary_mean_std(lp)
            rm, _ = _primary_mean_std(rp)
            vm, _ = _primary_mean_std(vp)
            dv2r = (lm - rm) / rm * 100 if rm > 0 else 0
            dv2v = (lm - vm) / vm * 100 if vm > 0 else 0
            best = min([(lm, "v2"), (rm, "rule"), (vm, "v1")], key=lambda t: t[0])[1]
            if best == "v2":   v2_wins   += 1
            elif best == "rule": rule_wins += 1
            else:              v1_wins   += 1
            p(f"  {prob:<26}  {lm:>9.3f}  {rm:>9.3f}  "
              f"{vm:>9.3f}  {dv2r:>+10.1f}%  {dv2v:>+9.1f}%")
        p(f"\n  Wins: v2-LLM={v2_wins}  Rule={rule_wins}  v1-LLM={v1_wins}")
        p(f"  Key result: v2 soft-seed improves over v1 passive-solid in "
          f"{v2_wins - v1_wins:+d} problems")

    # ── CONVERGENCE CURVE SUMMARY ────────────────────────────────────────────
    p("\n\n" + "=" * 72)
    p("  CONVERGENCE CURVES: step-by-step compliance drop")
    p("=" * 72)

    llm_curves  = _extract_convergence_curves(llm_dirs)
    rule_curves = _extract_convergence_curves(rule_dirs)
    common = sorted(set(llm_curves) & set(rule_curves))

    conv_data = {}
    for prob in common:
        lc_all = llm_curves[prob]
        rc_all = rule_curves[prob]
        # Compute mean trajectory (pad shorter sequences with last value)
        max_steps = max(max(len(t) for t in lc_all), max(len(t) for t in rc_all))
        def pad(traj, n):
            return traj + [traj[-1]] * (n - len(traj)) if traj else [0] * n
        lc_padded = [pad(t, max_steps) for t in lc_all]
        rc_padded = [pad(t, max_steps) for t in rc_all]
        lc_mean = [sum(t[i] for t in lc_padded) / len(lc_padded)
                   for i in range(max_steps)]
        rc_mean = [sum(t[i] for t in rc_padded) / len(rc_padded)
                   for i in range(max_steps)]
        conv_data[prob] = {
            "llm_mean_trajectory": [round(v, 4) for v in lc_mean],
            "rule_mean_trajectory": [round(v, 4) for v in rc_mean],
            "n_llm_runs": len(lc_all),
            "n_rule_runs": len(rc_all),
        }
        # Print first 3 steps for representative problems
        if prob in ["michell_truss", "l_bracket", "frame_structure", "portal_frame"]:
            p(f"\n  {prob}:")
            p(f"    LLM  steps: {[f'{v:.3f}' for v in lc_mean[:5]]}")
            p(f"    Rule steps: {[f'{v:.3f}' for v in rc_mean[:5]]}")

    # ── SAVE ALL OUTPUTS ─────────────────────────────────────────────────────
    output = {
        "sigma_yield": sigma_yield,
        "n_problems": len(probs),
        "n_reps": {"llm": n_reps_llm, "rule": n_reps_rule, "v1": n_reps_v1},
        "primary_metric": "best_feasible_compliance",
        "delta_convention": "delta_pct is stored as (C_LLM - C_rule) / C_rule; the paper tables negate this sign so that positive Δ means improvement",
        "table2_compliance": t2_rows,
        "table4_cost": cost_rows,
        "convergence_curves": conv_data,
    }

    if llm_summary and rule_summary:
        lx = [_primary_mean_std(llm_summary ["per_problem"].get(p_, {}))[0] for p_ in probs]
        rx = [_primary_mean_std(rule_summary["per_problem"].get(p_, {}))[0] for p_ in probs]
        pairs = [(l, r) for l, r in zip(lx, rx) if l > 0 and r > 0]
        W, pval, interp = _wilcoxon_signed_rank([p_[0] for p_ in pairs],
                                                 [p_[1] for p_ in pairs],
                                                 alternative="two-sided")
        output["wilcoxon"] = {
            "n_pairs": len(pairs), "W": W, "p_value": pval, "interpretation": interp,
        }

    json_path = os.path.join(out_dir, "cmame_analysis.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    p(f"\n\n  Full analysis → {json_path}")

    txt_path = os.path.join(out_dir, "cmame_tables.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    p(f"  Plain-text tables → {txt_path}")

    # Convergence JSON (for matplotlib figure generation)
    conv_path = os.path.join(out_dir, "convergence_curves.json")
    with open(conv_path, "w") as f:
        json.dump(conv_data, f, indent=2)
    p(f"  Convergence data → {conv_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="CMAME statistical analysis for IterSIMP-σ Paper 4")
    ap.add_argument("--results-dir", default="results",
                    help="Root results directory to search for repeat_summary_*.json")
    ap.add_argument("--out-dir", default="results/cmame_analysis",
                    help="Output directory for analysis files")
    ap.add_argument("--llm-summary",  default=None,
                    help="Path to repeat_summary_LLM.json (auto-detected if not given)")
    ap.add_argument("--rule-summary", default=None,
                    help="Path to repeat_summary_rule_based.json")
    ap.add_argument("--v1-summary",   default=None,
                    help="Path to repeat_summary_v1_ablation.json (optional)")
    ap.add_argument("--llm-dirs",  nargs="*", default=None,
                    help="Explicit list of LLM result directories for convergence curves")
    ap.add_argument("--rule-dirs", nargs="*", default=None,
                    help="Explicit list of rule result directories for convergence curves")
    args = ap.parse_args()

    rdir = args.results_dir

    # Auto-discover summaries
    llm_summary = (_load_summary(args.llm_summary) if args.llm_summary
                   else _find_summary(rdir, "LLM"))
    rule_summary = (_load_summary(args.rule_summary) if args.rule_summary
                    else _find_summary(rdir, "rule"))
    v1_summary   = (_load_summary(args.v1_summary)  if args.v1_summary
                    else _find_summary(rdir, "v1"))

    if not llm_summary and not rule_summary:
        print("ERROR: could not find any repeat_summary_*.json files.")
        print(f"  Searched: {rdir}/repeat_summary_*.json")
        print("  Run: python run_benchmark.py --stress --skip-3d --repeat 3")
        print("  And: python run_benchmark.py --stress --skip-3d --repeat 3 --no-llm")
        sys.exit(1)

    # Auto-discover result directories for convergence extraction
    llm_dirs  = args.llm_dirs  or (llm_summary or {}).get("result_dirs",  [])
    rule_dirs = args.rule_dirs or (rule_summary or {}).get("result_dirs", [])

    analyse(llm_summary, rule_summary, v1_summary, llm_dirs, rule_dirs, args.out_dir)


if __name__ == "__main__":
    main()
