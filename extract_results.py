"""
extract_results.py  (CMAME edition)
------------------------------------
Reads all results/ subfolders and produces:
  - paper4_results.json          — per-problem metrics (backward compat)
  - paper4_trajectories.json     — step-by-step compliance trajectories
  - Console output: Table 1 (sensitivity), Table 2 (pct=50 detail),
                    Table 3 (runtime cost), case study

Handles both single runs and repeated runs (--repeat N).
When repeats exist for a condition+pct, compliance is reported as mean ± std.

Run from project root:
    python extract_results.py
    python extract_results.py --results-dir results --out-dir .
"""
from __future__ import annotations
import os, json, math
from collections import defaultdict

RESULTS_DIR = "results"


def load_trace(trace_path: str) -> dict | None:
    try:
        with open(trace_path, encoding="utf-8") as f:
            t = json.load(f)
    except Exception:
        return None
    steps = t.get("steps", [])
    if not steps:
        return None
    final = steps[-1]
    best_c = min((s.get("best_compliance") or float("inf")) for s in steps)
    stress_pass = None
    for chk in final.get("checks", []):
        if chk.get("name") == "check_max_stress":
            stress_pass = chk.get("passed")
            break
    actions = [s.get("applied_action") for s in steps if s.get("applied_action")]
    trajectory = [s.get("best_compliance") for s in steps
                  if s.get("best_compliance") is not None]
    return {
        "n_steps": len(steps),
        "converged": t.get("converged", False),
        "best_compliance": round(best_c, 4),
        "final_checks": final.get("n_checks_passed", 0),
        "stress_passed": stress_pass,
        "actions": actions,
        "sigma_yield": t.get("sigma_yield"),
        "topology_descriptions": [
            s.get("topology_description", "")[:200] for s in steps],
        "wall_time": t.get("total_wall_time_s", 0),
        "trajectory": trajectory,
    }


def scan_results(results_dir: str) -> dict:
    """
    Returns {tag: {problem: metrics}} where metrics is aggregated over repeats.
    Tags: llm_p50, rule_p50, v1_p50, llm_p40, etc.
    """
    raw: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))

    for folder in sorted(os.listdir(results_dir)):
        folder_path = os.path.join(results_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        parts = folder.split("_")

        if "nollm" in folder and "v1" in folder:
            cond = "v1"
        elif "nollm" in folder:
            cond = "rule"
        else:
            cond = "llm"

        pct = None
        for p in parts:
            if p.startswith("p") and p[1:].isdigit():
                pct = int(p[1:])
                break
        if pct is None:
            continue

        for prob_folder in os.listdir(folder_path):
            trace_path = os.path.join(folder_path, prob_folder, "iteration_trace.json")
            if os.path.exists(trace_path):
                m = load_trace(trace_path)
                if m:
                    raw[f"{cond}_p{pct}"][prob_folder].append(m)

    # Aggregate
    agg: dict[str, dict] = {}
    for tag, prob_dict in raw.items():
        agg[tag] = {}
        for prob, mlist in prob_dict.items():
            if len(mlist) == 1:
                agg[tag][prob] = mlist[0]
            else:
                cvals = [m["best_compliance"] for m in mlist]
                mean_c = sum(cvals) / len(cvals)
                std_c = math.sqrt(sum((v - mean_c)**2 for v in cvals) / len(cvals))
                base = mlist[-1].copy()
                base["best_compliance"] = round(mean_c, 4)
                base["compliance_std"] = round(std_c, 4)
                base["n_repeats"] = len(cvals)
                base["compliance_all"] = [round(v, 4) for v in cvals]
                agg[tag][prob] = base
    return agg


def determine_winner(lm: dict, rm: dict) -> str:
    if lm["final_checks"] > rm["final_checks"]:  return "LLM"
    if rm["final_checks"] > lm["final_checks"]:  return "Rule"
    if lm["best_compliance"] < rm["best_compliance"] * 0.95: return "LLM"
    if rm["best_compliance"] < lm["best_compliance"] * 0.95: return "Rule"
    return "tie"


def geometric_mean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 0.0


def main(results_dir: str = RESULTS_DIR, out_dir: str = ".") -> None:
    runs = scan_results(results_dir)

    print(f"Loaded {len(runs)} run tags:")
    for tag in sorted(runs):
        n = len(runs[tag])
        reps = max((v.get("n_repeats", 1) for v in runs[tag].values()), default=1)
        print(f"  {tag}: {n} problems  (n_repeats={reps})")

    # ── TABLE 1 ──────────────────────────────────────────────────────────────
    print("\n\n" + "="*70)
    print("  TABLE 1: Stress satisfaction rate vs σ_yield")
    print("="*70)
    print(f"  {'Pct':>4}  {'σ_yield':>8}  {'LLM gate':>11}  "
          f"{'Rule gate':>11}  {'v1 gate':>10}  Winner")
    print(f"  {'-'*62}")
    t1_rows = []
    for pct in [40, 45, 50, 55, 60, 70]:
        ld = runs.get(f"llm_p{pct}", {})
        rd = runs.get(f"rule_p{pct}", {})
        vd = runs.get(f"v1_p{pct}", {})
        if not ld and not rd:
            continue
        sy = next((v["sigma_yield"] for v in (ld or rd).values()
                   if v.get("sigma_yield")), None)
        n = 16
        l11  = sum(1 for v in ld.values() if v["final_checks"] >= 11)
        r11  = sum(1 for v in rd.values() if v["final_checks"] >= 11)
        v11  = sum(1 for v in vd.values() if v["final_checks"] >= 11) if vd else None
        winner = "LLM" if l11 > r11 else ("RULE" if r11 > l11 else "TIE")
        sy_s = f"{sy:.1f}" if sy else "N/A"
        v_s  = f"{v11:>3}/{n}" if v11 is not None else "    n/a"
        print(f"  {pct:>4}  {sy_s:>8}  {l11:>3}/{n} ({100*l11//n:>2}%)  "
              f"{r11:>3}/{n} ({100*r11//n:>2}%)  {v_s}  {winner}")
        t1_rows.append({"pct": pct, "sy": sy, "llm_11": l11,
                        "rule_11": r11, "v1_11": v11, "n": n})

    # ── TABLE 2 ──────────────────────────────────────────────────────────────
    print("\n\n" + "="*70)
    print("  TABLE 2: Per-problem @ pct=50")
    print("="*70)
    llm50  = runs.get("llm_p50",  {})
    rule50 = runs.get("rule_p50", {})
    v1_50  = runs.get("v1_p50",   {})
    probs  = sorted(set(llm50) | set(rule50))
    n_reps = max((v.get("n_repeats", 1) for v in llm50.values()), default=1)
    has_std = n_reps > 1

    if has_std:
        print(f"  Repeated runs n={n_reps}")
        print(f"  {'Problem':<26} {'LLM C':>8} {'±':>2} {'std':>6}  "
              f"{'Rule C':>8} {'±':>2} {'std':>6}  {'Δ%':>7}  Winner")
    else:
        print(f"  {'Problem':<26} {'LLM chk':>7} {'LLM C':>8}  "
              f"{'Rule chk':>8} {'Rule C':>8}  {'Δ%':>7}  Winner")
    print(f"  {'-'*76}")

    llm_wins = rule_wins = ties = 0
    ratios: list[float] = []
    t2_rows = []
    for prob in probs:
        lm = llm50.get(prob)
        rm = rule50.get(prob)
        vm = v1_50.get(prob)
        if not lm or not rm:
            continue
        winner = determine_winner(lm, rm)
        if winner == "LLM":    llm_wins  += 1
        elif winner == "Rule":  rule_wins += 1
        else:                   ties      += 1
        delta = (lm["best_compliance"] - rm["best_compliance"]) / rm["best_compliance"] * 100
        if rm["best_compliance"] > 0:
            ratios.append(lm["best_compliance"] / rm["best_compliance"])
        if has_std:
            ls = lm.get("compliance_std", 0)
            rs = rm.get("compliance_std", 0)
            print(f"  {prob:<26} {lm['best_compliance']:>8.3f}  {ls:>6.3f}  "
                  f"{rm['best_compliance']:>8.3f}  {rs:>6.3f}  {delta:>+7.1f}%  {winner}")
        else:
            print(f"  {prob:<26} {lm['final_checks']:>4}/11 {lm['best_compliance']:>8.3f}  "
                  f"{rm['final_checks']:>5}/11 {rm['best_compliance']:>8.3f}  "
                  f"{delta:>+7.1f}%  {winner}")
        t2_rows.append({"problem": prob, "llm": lm, "rule": rm, "v1": vm,
                        "winner": winner, "delta_pct": round(delta, 1)})

    print(f"\n  LLM wins: {llm_wins}  Rule wins: {rule_wins}  Ties: {ties}")
    if ratios:
        gm = geometric_mean(ratios)
        print(f"  Geometric mean C_LLM/C_Rule = {gm:.4f}  ({(1-gm)*100:.1f}% LLM lower)")

    # ── TABLE 3: Runtime ─────────────────────────────────────────────────────
    print("\n\n" + "="*70)
    print("  TABLE 3: Computational cost @ pct=50")
    print("="*70)
    print(f"  {'Problem':<26}  {'LLM t(s)':>9}  {'Rule t(s)':>10}  "
          f"{'LLM steps':>10}  {'Rule steps':>11}")
    print(f"  {'-'*68}")
    tl_total = tr_total = 0.0
    for prob in probs:
        lm = llm50.get(prob, {})
        rm = rule50.get(prob, {})
        lt = lm.get("wall_time", 0)
        rt = rm.get("wall_time", 0)
        tl_total += lt; tr_total += rt
        print(f"  {prob:<26}  {lt:>9.1f}  {rt:>10.1f}  "
              f"{lm.get('n_steps',0):>10}  {rm.get('n_steps',0):>11}")
    print(f"  {'-'*68}")
    ov = (tl_total / tr_total - 1)*100 if tr_total > 0 else 0
    print(f"  {'TOTAL':<26}  {tl_total:>9.1f}  {tr_total:>10.1f}  overhead: +{ov:.1f}%")

    # ── CASE STUDY ───────────────────────────────────────────────────────────
    print("\n\n" + "="*70)
    print("  CASE STUDY: michell_truss @ pct=50")
    print("="*70)
    for label, src in [("LLM", llm50), ("Rule", rule50), ("v1", v1_50)]:
        mt = src.get("michell_truss")
        if mt:
            print(f"\n  {label}: {mt['n_steps']} steps  "
                  f"C_best={mt['best_compliance']}  checks={mt['final_checks']}/11")
            print(f"  Actions: {mt['actions']}")

    # ── Save ─────────────────────────────────────────────────────────────────
    output = {
        "delta_convention": "delta_pct is stored as (C_LLM - C_rule) / C_rule; the paper tables negate this sign so that positive Δ means improvement",
        "table1_sensitivity": t1_rows,
        "table2_pct50": {
            row["problem"]: {
                "llm": row["llm"], "rule": row["rule"], "v1": row["v1"],
                "winner": row["winner"], "delta_pct": row["delta_pct"],
            }
            for row in t2_rows
        },
        "all_runs": {
            tag: {prob: {k: v for k, v in m.items()
                         if k not in ("topology_descriptions", "trajectory")}
                  for prob, m in probs_.items()}
            for tag, probs_ in runs.items()
        },
    }
    p4 = os.path.join(out_dir, "paper4_results.json")
    with open(p4, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n\nSaved: {p4}")

    traj = {tag: {prob: m.get("trajectory", [])
                  for prob, m in probs_.items()}
            for tag, probs_ in runs.items()}
    tp = os.path.join(out_dir, "paper4_trajectories.json")
    with open(tp, "w") as f:
        json.dump(traj, f, indent=2)
    print(f"Saved: {tp}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    ap.add_argument("--out-dir",     default=".")
    args = ap.parse_args()
    main(args.results_dir, args.out_dir)
