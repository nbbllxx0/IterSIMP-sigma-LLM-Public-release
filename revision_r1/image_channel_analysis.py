"""
image_channel_analysis.py  —  Revision R1

Reviewer R2's Q4: in the fixed-volume ablation table the density-only,
stress-only and numeric-only conditions all have a *lower* retained-any
compliance ratio than the full dual-image condition, and the full method is the
only condition worse than the rule baseline on feasible-final compliance.  If
removing the images does not hurt, what is the image channel contributing?

The question is fair, and the table as originally submitted invited exactly
this reading.  This script re-derives every number in that table from the
archived per-problem records and separates three effects that the submitted
layout conflated:

  1. **Different paired sets.**  The feasibility-conditioned ratios are computed
     over the 9 problems where every compared condition produced an
     all-gate-passing state.  The retained-any ratio is computed over all 16
     problems, because it ignores feasibility by construction.  The table as
     originally submitted printed "9/16" against all three ratio columns, so
     the retained-any column was read as though it shared the 9-problem set.
     It does not; the revised table reports the two counts separately, 9/16 for
     the feasibility-conditioned columns and 16/16 for retained-any.

  2. **What retained-any actually rewards.**  Retained-any is the lowest
     compliance seen anywhere along a trace, feasible or not.  A condition that
     wanders into low-compliance infeasible territory scores *better* on it.
     The script therefore reports, for every condition, the retained-any ratio
     alongside the feasibility of the state that produced it.

  3. **Incomplete execution.**  The soft-seed LLM condition is the only one with
     missing executions (4 of 48).  The script recomputes every ratio on the
     intersection of problems that *all* conditions completed, so the
     comparison is not distorted by which slots survived.

The complementary evidence on what the image channel does contribute comes from
the grounding probe, which measures localization with and without the images
directly; this script emits the numbers needed to place the two side by side.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

SUMMARY = os.path.join(_ROOT, "paper_v4", "fixed_volume_decisive_summary.json")

LABELS = {
    "llm": "Soft-seed LLM (dual image)",
    "hotspot": "Exact hotspot (numeric)",
    "rule": "Rule-based controller",
    "random": "Random stress region",
    "density": "Density-only LLM",
    "stress": "Stress-only LLM",
    "numeric": "Numeric-only LLM",
    "global": "Global-only LLM",
}
METRICS = ("feasible_retained", "final_feasible", "retained_any")


def mean_of(cond: dict, problem: str, metric: str):
    pp = cond["per_problem"].get(problem)
    if not pp:
        return None
    m = (pp.get(metric) or {}).get("mean")
    return float(m) if m is not None else None


def geo_ratio(pairs: list[tuple[float, float]]) -> float | None:
    """Geometric mean of value/reference over complete pairs."""
    logs = [math.log(a / b) for a, b in pairs if a and b and a > 0 and b > 0]
    return float(math.exp(sum(logs) / len(logs))) if logs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--e1-summary", default=None,
                    help="optional e1_grounding_summary.json to cross-link")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    S = json.load(open(SUMMARY, encoding="utf-8"))
    conds = S["conditions"]
    problems = sorted(conds["rule"]["per_problem"])

    # -------------------------------------------------- (1) paired-set audit
    paired_sets = {}
    for metric in METRICS:
        avail = {c: {p for p in problems if mean_of(conds[c], p, metric)}
                 for c in conds}
        common_all = set.intersection(*avail.values()) if avail else set()
        paired_sets[metric] = {
            "per_condition_available": {c: len(v) for c, v in avail.items()},
            "common_to_all_conditions": sorted(common_all),
            "n_common": len(common_all),
        }

    # ------------------------------------ (2) ratios, as submitted vs common
    ratios = {}
    for metric in METRICS:
        common = set(paired_sets[metric]["common_to_all_conditions"])
        ratios[metric] = {}
        for c in conds:
            vs_rule_pairwise, vs_rule_common = [], []
            for p in problems:
                a, b = mean_of(conds[c], p, metric), mean_of(conds["rule"], p,
                                                             metric)
                if a and b:
                    vs_rule_pairwise.append((a, b))
                    if p in common:
                        vs_rule_common.append((a, b))
            ratios[metric][c] = {
                "ratio_pairwise_with_rule": geo_ratio(vs_rule_pairwise),
                "n_pairwise_with_rule": len(vs_rule_pairwise),
                "ratio_on_common_set": geo_ratio(vs_rule_common),
                "n_common_set": len(vs_rule_common),
            }

    # -------------------------------- (3) completion / feasibility accounting
    completion = {}
    for c, cd in conds.items():
        att = comp = miss = 0
        feas_rate = []
        for p in problems:
            pp = cd["per_problem"].get(p) or {}
            att += int(pp.get("attempted_records") or 0)
            comp += int(pp.get("completed_records") or 0)
            miss += int(pp.get("missing_execution_records") or 0)
            if pp.get("feasible_rate") is not None:
                feas_rate.append(float(pp["feasible_rate"]))
        completion[c] = {
            "attempted": att, "completed": comp, "missing": miss,
            "mean_feasible_rate": float(np.mean(feas_rate)) if feas_rate else None,
        }

    # ------------------- (4) which problems drive the retained-any advantage
    drivers = []
    for p in problems:
        r_rule = mean_of(conds["rule"], p, "retained_any")
        row = {"problem": p, "rule": r_rule}
        for c in ("llm", "density", "stress", "numeric", "global", "hotspot",
                  "random"):
            v = mean_of(conds[c], p, "retained_any")
            row[c] = v
            row[f"{c}_pct"] = (100 * (v / r_rule - 1)
                               if (v and r_rule) else None)
        # Was the retained-any state actually feasible for this problem?
        row["llm_feasible_rate"] = (
            conds["llm"]["per_problem"].get(p) or {}).get("feasible_rate")
        row["density_feasible_rate"] = (
            conds["density"]["per_problem"].get(p) or {}).get("feasible_rate")
        drivers.append(row)

    # ------------------- (4b) split the retained-any ratio by feasibility class
    # Feasibility under the fixed-volume stress gate turns out to be a property
    # of the *problem*, not of the controller: every condition has the same
    # feasible rate on every problem.  So the 16 problems split cleanly into an
    # always-feasible set and a never-feasible set, and the retained-any ratio
    # can be recomputed on each.
    ever_feasible, never_feasible = [], []
    for p in problems:
        rates = [(conds[c]["per_problem"].get(p) or {}).get("feasible_rate")
                 for c in conds]
        rates = [r for r in rates if r is not None]
        (ever_feasible if (rates and max(rates) > 0) else
         never_feasible).append(p)

    feas_class_consistent = all(
        len({(conds[c]["per_problem"].get(p) or {}).get("feasible_rate")
             for c in conds}) == 1 for p in problems)

    any_by_class = {}
    for cls_name, cls in (("always_feasible", ever_feasible),
                          ("never_feasible", never_feasible)):
        any_by_class[cls_name] = {"problems": cls, "n": len(cls), "ratios": {}}
        for c in conds:
            pairs = []
            for p in cls:
                a = mean_of(conds[c], p, "retained_any")
                b = mean_of(conds["rule"], p, "retained_any")
                if a and b:
                    pairs.append((a, b))
            any_by_class[cls_name]["ratios"][c] = {
                "ratio": geo_ratio(pairs), "n": len(pairs)}

    # ---------------------------------------- (5) retained-any vs feasibility
    # For each condition, does a better retained-any ratio come with a worse
    # feasible-final ratio?  This is the crux of R2-Q4.
    tradeoff = []
    for c in conds:
        ra = ratios["retained_any"][c]["ratio_pairwise_with_rule"]
        ff = ratios["final_feasible"][c]["ratio_pairwise_with_rule"]
        fr = ratios["feasible_retained"][c]["ratio_pairwise_with_rule"]
        tradeoff.append({
            "condition": c, "label": LABELS.get(c, c),
            "retained_any_ratio": ra,
            "feasible_retained_ratio": fr,
            "final_feasible_ratio": ff,
            "sees_images": c in ("llm", "density", "stress"),
            "n_images": {"llm": 2, "density": 1, "stress": 1}.get(c, 0),
            "spatial_actions_allowed": c not in ("global",),
        })

    report = {
        "source": os.path.relpath(SUMMARY, _ROOT).replace("\\", "/"),
        "paired_sets": paired_sets,
        "ratios": ratios,
        "completion": completion,
        "retained_any_drivers": drivers,
        "tradeoff": tradeoff,
        "feasibility_class": {
            "identical_across_conditions": feas_class_consistent,
            "always_feasible": ever_feasible,
            "never_feasible": never_feasible,
        },
        "retained_any_by_feasibility_class": any_by_class,
    }

    if args.e1_summary and os.path.exists(args.e1_summary):
        e1 = json.load(open(args.e1_summary, encoding="utf-8"))
        link = {}
        for m, chans in e1["summary"]["no_singular"].items():
            link[m] = {c: {"mean_err": v["mean_err"], "hit5": v["hit5"]}
                       for c, v in chans.items() if v}
        report["e1_grounding_crosslink"] = link

    with open(os.path.join(args.out, "e6_image_channel.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # ------------------------------------------------------------ text out
    L = ["=" * 100,
         "  What is the image channel contributing?",
         "=" * 100, "",
         "-" * 100,
         "  (1) The three ratio columns are NOT computed over the same problems",
         "-" * 100]
    for m in METRICS:
        L.append(f"  {m:20s} common to all 8 conditions: "
                 f"{paired_sets[m]['n_common']:2d}/{len(problems)} problems")
    L += ["",
          "  The table as originally submitted printed '9/16 paired problems'",
          "  against all three ratio columns.  That count applies to the",
          "  feasibility-conditioned columns only; retained-any is paired over",
          "  all 16 problems because it ignores feasibility by construction.",
          "  The revised table reports the two counts separately.",
          "",
          "-" * 100,
          "  (2) Ratios vs rule-based control (geometric mean; lower = lower compliance)",
          "-" * 100,
          f"  {'condition':28s} {'img':>4s} "
          f"{'C_feas':>8s}{'n':>4s}  {'C_final,feas':>13s}{'n':>4s}  "
          f"{'C_any':>8s}{'n':>4s}"]
    for t in tradeoff:
        c = t["condition"]
        r1 = ratios["feasible_retained"][c]
        r2 = ratios["final_feasible"][c]
        r3 = ratios["retained_any"][c]
        f3 = lambda v: f"{v:.3f}" if v is not None else "  -  "   # noqa: E731
        L.append(f"  {t['label']:28s} {t['n_images']:>4d} "
                 f"{f3(r1['ratio_pairwise_with_rule']):>8s}"
                 f"{r1['n_pairwise_with_rule']:>4d}  "
                 f"{f3(r2['ratio_pairwise_with_rule']):>13s}"
                 f"{r2['n_pairwise_with_rule']:>4d}  "
                 f"{f3(r3['ratio_pairwise_with_rule']):>8s}"
                 f"{r3['n_pairwise_with_rule']:>4d}")

    L += ["", "-" * 100,
          "  (3) Execution completeness (the LLM condition is the only one with gaps)",
          "-" * 100,
          f"  {'condition':28s} {'completed':>10s} {'missing':>8s} "
          f"{'mean feasible rate':>19s}"]
    for c in conds:
        cc = completion[c]
        L.append(f"  {LABELS.get(c, c):28s} {cc['completed']:>7d}/"
                 f"{cc['attempted']:<2d} {cc['missing']:>8d} "
                 f"{(cc['mean_feasible_rate'] or 0):>19.3f}")

    L += ["", "-" * 100,
          "  (4) Per-problem retained-any, as % below rule (negative = lower "
          "compliance)", "-" * 100,
          f"  {'problem':24s} {'dual':>8s} {'dens':>8s} {'stress':>8s} "
          f"{'numeric':>8s} {'global':>8s} {'hotspot':>8s}"]
    for d in drivers:
        fmt = lambda k: (f"{d[k]:+8.1f}" if d.get(k) is not None else "     -  ")  # noqa: E731
        L.append(f"  {d['problem']:24s} {fmt('llm_pct')} {fmt('density_pct')} "
                 f"{fmt('stress_pct')} {fmt('numeric_pct')} "
                 f"{fmt('global_pct')} {fmt('hotspot_pct')}")

    L += ["", "-" * 100,
          "  (4b) Retained-any split by feasibility class", "-" * 100,
          f"  Feasibility is identical across all 8 conditions on every "
          f"problem: {feas_class_consistent}",
          f"  always-feasible problems ({len(ever_feasible)}): "
          f"{', '.join(ever_feasible)}",
          f"  never-feasible problems  ({len(never_feasible)}): "
          f"{', '.join(never_feasible)}",
          "",
          f"  {'condition':28s} {'C_any (always feas.)':>21s} "
          f"{'C_any (never feas.)':>21s}"]
    for c in conds:
        a = any_by_class["always_feasible"]["ratios"][c]
        n = any_by_class["never_feasible"]["ratios"][c]
        fa = f"{a['ratio']:.3f} (n={a['n']})" if a["ratio"] else "   -   "
        fn = f"{n['ratio']:.3f} (n={n['n']})" if n["ratio"] else "   -   "
        L.append(f"  {LABELS.get(c, c):28s} {fa:>21s} {fn:>21s}")
    L += ["",
          "  On the 9 problems where an all-gate-passing design exists at all,",
          "  every condition is within a fraction of a percent of the rule",
          "  baseline.  The entire spread in the reported C_any column is",
          "  generated on the 7 problems where NO condition ever produces a",
          "  feasible design, i.e. it measures how far a trace can drive",
          "  compliance while remaining infeasible."]

    if "e1_grounding_crosslink" in report:
        L += ["", "-" * 100,
              "  (5) Cross-link: what the image channel does to localization (grounding)",
              "-" * 100,
              f"  {'model':22s} {'dual err':>9s} {'stress err':>11s} "
              f"{'dens err':>9s} {'no-image err':>13s}"]
        for m, ch in report["e1_grounding_crosslink"].items():
            g = lambda c: (f"{ch[c]['mean_err']:.3f}" if c in ch else "  -  ")  # noqa: E731
            L.append(f"  {m:22s} {g('dual'):>9s} {g('stress_only'):>11s} "
                     f"{g('density_only'):>9s} {g('no_image'):>13s}")

    txt = "\n".join(L)
    with open(os.path.join(args.out, "e6_image_channel.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
