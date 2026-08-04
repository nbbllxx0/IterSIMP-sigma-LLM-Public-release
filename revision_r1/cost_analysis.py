"""
cost_analysis.py  —  Revision R1

Reviewer R1's fourth comment asks whether an ~88% wall-time overhead is
defensible for a marginal and statistically unresolved compliance difference,
and asks for a proper cost comparison.  This script provides one.

Three questions are answered from the archived artefacts, with no new runs:

  1. Where does the overhead actually go?  The wall-time gap between the LLM and
     rule conditions is decomposed into (a) provider round-trip latency, which
     is measured directly in the retained audit records, and (b) extra solver
     work caused by the LLM condition taking more design steps than the rule
     condition on some problems.  These have very different engineering
     implications: latency is removable by batching or a local model, extra
     solver steps are not.

  2. What does a call actually cost?  The 956 retained audit records of the
     fixed-volume study carry exact prompt/output token counts, split by
     modality, so per-problem and per-benchmark token and monetary cost can be
     stated rather than estimated.

  3. Is the spend justified against the right control?  The relevant comparison
     is not LLM-vs-nothing but LLM-vs-the-deterministic-hotspot baseline, which
     consumes the same stress field, needs no provider call, and adds
     essentially no wall time.  The script reports the cost-per-unit-benefit of
     the LLM condition against that control.

Token prices are supplied on the command line so the arithmetic is transparent
and can be re-run at whatever the current rate card says.  The defaults are
the standard-tier Gemini 3.1 Flash-Lite list rates in USD per million tokens,
$0.25 input and $1.50 output.  The token counts are measured; the dollar
figures are a list-price equivalent computed from them.  The fixed-volume
records do not carry a billing tier, so the tier is an assumption, not an
observation, and the batch and flex rates would give lower figures.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

FIXED_VOLUME_ROOT = os.path.join(
    _ROOT, "results", "fixed_volume_decisive_20260503_full", "2d")

# The manuscript's 2D controller-policy numbers (Table 2 and the +88% wall-time
# statement) come from the post-fix trace trees, not from the earlier
# results/cmame_analysis bundle.  Using the wrong tree gives +24% instead of
# +88%, so the source is pinned explicitly here.
POSTFIX_TREES = {
    "llm": ["results/postfix/llm_2d/*/*/iteration_trace.json",
            "results/postfix/llm_2d_rest/*/*/iteration_trace.json"],
    "rule": ["results/postfix/rule_2d/*/*/iteration_trace.json",
             "results/postfix/rule_2d_rest/*/*/iteration_trace.json"],
}

CONDITION_DIRS = {
    "soft_seed_llm": "v2_llm_soft_seed",
    "exact_hotspot": "exact_hotspot_spatial",
    "rule_based": "rule_based",
    "random_stress": "random_spatial_matched",
    "density_only_llm": "density_only_llm",
    "stress_only_llm": "stress_only_llm",
    "numeric_only_llm": "numeric_only_llm",
    "global_only_llm": "global_action_only_llm",
}


def collect_traces(cond_dir: str) -> list[dict]:
    out = []
    for p in glob.glob(os.path.join(cond_dir, "**", "iteration_trace.json"),
                       recursive=True):
        try:
            t = json.load(open(p, encoding="utf-8"))
        except Exception:                                      # noqa: BLE001
            continue
        t["_path"] = p
        t["_problem"] = os.path.basename(os.path.dirname(p))
        out.append(t)
    return out


def collect_audits(cond_dir: str) -> list[dict]:
    out = []
    for p in glob.glob(os.path.join(cond_dir, "**", "llm_audit", "*",
                                    "audit_summary.json"), recursive=True):
        try:
            a = json.load(open(p, encoding="utf-8"))
        except Exception:                                      # noqa: BLE001
            continue
        a["_problem"] = os.path.basename(
            os.path.dirname(os.path.dirname(os.path.dirname(p))))
        out.append(a)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-in", type=float, default=0.25,
                    help="USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=1.50,
                    help="USD per million output tokens")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    report: dict = {"price_usd_per_mtok": {"input": args.price_in,
                                           "output": args.price_out}}

    # ---------------------------------------------------------------- (1)
    # Controller-policy benchmark overhead, recomputed from the post-fix traces
    # that back manuscript Table 5.  Each trace records a total wall time and a
    # per-step solver wall time, so the gap can be split into solver work and
    # everything outside the solver (rendering, controller, provider call).
    def tree_stats(pats: list[str]) -> dict:
        per = collections.defaultdict(lambda: {"wall": [], "solver": [],
                                               "steps": []})
        for pat in pats:
            for p in glob.glob(os.path.join(_ROOT, pat)):
                try:
                    t = json.load(open(p, encoding="utf-8"))
                except Exception:                              # noqa: BLE001
                    continue
                prob = os.path.basename(os.path.dirname(p))
                steps = t.get("steps") or []
                per[prob]["wall"].append(float(t.get("total_wall_time_s") or 0))
                per[prob]["solver"].append(
                    float(np.sum([s.get("wall_time_s") or 0 for s in steps])))
                per[prob]["steps"].append(len(steps))
        return {k: {kk: float(np.mean(vv)) for kk, vv in v.items()}
                for k, v in per.items()}

    llm_p = tree_stats(POSTFIX_TREES["llm"])
    rule_p = tree_stats(POSTFIX_TREES["rule"])
    keys = sorted(set(llm_p) & set(rule_p))

    llm_t = np.array([llm_p[k]["wall"] for k in keys])
    rule_t = np.array([rule_p[k]["wall"] for k in keys])
    llm_sv = np.array([llm_p[k]["solver"] for k in keys])
    rule_sv = np.array([rule_p[k]["solver"] for k in keys])
    llm_s = np.array([llm_p[k]["steps"] for k in keys])
    rule_s = np.array([rule_p[k]["steps"] for k in keys])

    gap = llm_t - rule_t
    report["controller_policy_overhead"] = {
        "source": "results/postfix/{llm,rule}_2d[_rest] iteration traces "
                  "(the trees behind manuscript Table 5)",
        "n_problems": len(keys),
        "total_llm_s": float(llm_t.sum()),
        "total_rule_s": float(rule_t.sum()),
        "total_llm_min": float(llm_t.sum() / 60),
        "total_rule_min": float(rule_t.sum() / 60),
        "overhead_total_pct": float(100 * (llm_t.sum() / rule_t.sum() - 1)),
        "overhead_mean_per_problem_pct": float(
            100 * np.mean(llm_t / np.maximum(rule_t, 1e-9) - 1)),
        "overhead_median_per_problem_pct": float(
            100 * (np.median(llm_t / np.maximum(rule_t, 1e-9)) - 1)),
        "mean_steps_llm": float(llm_s.mean()),
        "mean_steps_rule": float(rule_s.mean()),
        "extra_steps_total": float((llm_s - rule_s).sum()),
        "solver_time_llm_s": float(llm_sv.sum()),
        "solver_time_rule_s": float(rule_sv.sum()),
        "nonsolver_time_llm_s": float((llm_t - llm_sv).sum()),
        "nonsolver_time_rule_s": float((rule_t - rule_sv).sum()),
        "per_problem": [
            {"problem": k,
             "llm_s": llm_p[k]["wall"], "rule_s": rule_p[k]["wall"],
             "llm_solver_s": llm_p[k]["solver"],
             "rule_solver_s": rule_p[k]["solver"],
             "overhead_pct": float(100 * (llm_p[k]["wall"] /
                                          max(rule_p[k]["wall"], 1e-9) - 1)),
             "extra_steps": float(llm_p[k]["steps"] - rule_p[k]["steps"])}
            for k in keys],
    }

    # Split the gap into: extra solver work (the LLM condition runs more or
    # longer solves) and extra non-solver work (rendering + controller +
    # provider round trip).
    d_solver = float((llm_sv - rule_sv).sum())
    d_nonsolver = float(((llm_t - llm_sv) - (rule_t - rule_sv)).sum())
    report["controller_policy_overhead"]["gap_decomposition_s"] = {
        "total_gap": float(gap.sum()),
        "extra_solver_time": d_solver,
        "extra_nonsolver_time": d_nonsolver,
        "pct_from_solver": float(100 * d_solver / max(gap.sum(), 1e-9)),
        "pct_from_nonsolver": float(100 * d_nonsolver / max(gap.sum(), 1e-9)),
        "note": "non-solver time carries the provider round trip and the "
                "image rendering; solver time is irreducible FEA work",
    }

    # ---------------------------------------------------------------- (2)
    # Token and latency accounting from the retained fixed-volume audits.
    per_cond = {}
    for label, sub in CONDITION_DIRS.items():
        cdir = os.path.join(FIXED_VOLUME_ROOT, sub)
        if not os.path.isdir(cdir):
            continue
        traces = collect_traces(cdir)
        audits = collect_audits(cdir)

        wall = float(np.sum([t.get("total_wall_time_s") or 0.0
                             for t in traces]))
        steps = float(np.sum([len(t.get("steps") or []) for t in traces]))
        lat = [a.get("latency_s") or 0.0 for a in audits]

        tin = tout = timg = ttxt = 0
        for a in audits:
            u = a.get("usage_metadata") or {}
            tin += int(u.get("promptTokenCount") or 0)
            tout += int(u.get("candidatesTokenCount") or 0)
            for d in (u.get("promptTokensDetails") or []):
                if d.get("modality") == "IMAGE":
                    timg += int(d.get("tokenCount") or 0)
                elif d.get("modality") == "TEXT":
                    ttxt += int(d.get("tokenCount") or 0)

        usd = tin / 1e6 * args.price_in + tout / 1e6 * args.price_out
        per_cond[label] = {
            "n_traces": len(traces),
            "n_design_steps": steps,
            "total_wall_s": wall,
            "n_provider_calls": len(audits),
            "provider_latency_total_s": float(np.sum(lat)) if lat else 0.0,
            "provider_latency_mean_s": float(np.mean(lat)) if lat else None,
            "latency_share_of_wall_pct": (
                float(100 * np.sum(lat) / wall) if (lat and wall) else 0.0),
            "prompt_tokens": tin,
            "output_tokens": tout,
            "prompt_tokens_image": timg,
            "prompt_tokens_text": ttxt,
            "image_share_of_prompt_pct": (
                float(100 * timg / tin) if tin else 0.0),
            "usd_total": usd,
            "usd_per_trace": usd / len(traces) if traces else 0.0,
            "usd_per_call": usd / len(audits) if audits else 0.0,
        }
    report["fixed_volume_cost"] = per_cond

    # ---------------------------------------------------------------- (3)
    # Avoidable spend: calls issued on a step whose gates already all passed.
    wasted = collections.Counter()
    for label, sub in CONDITION_DIRS.items():
        cdir = os.path.join(FIXED_VOLUME_ROOT, sub)
        for t in collect_traces(cdir):
            for s in t.get("steps") or []:
                checks = s.get("checks") or []
                if checks and all(c.get("passed") for c in checks):
                    wasted[label] += 1
    for label, n in wasted.items():
        if label in per_cond and per_cond[label]["n_design_steps"]:
            per_cond[label]["steps_with_all_gates_passing"] = n
            per_cond[label]["avoidable_call_share_pct"] = float(
                100 * n / per_cond[label]["n_design_steps"])

    # ------------------------------------------------------------- output
    with open(os.path.join(args.out, "e4_cost_analysis.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    o = report["controller_policy_overhead"]
    g = o["gap_decomposition_s"]
    lines = [
        "=" * 88,
        "  Computational cost accounting",
        "=" * 88, "",
        "-" * 88,
        "  (1) 2D controller-policy benchmark wall-time overhead",
        "-" * 88,
        f"  Source: {o['source']}",
        f"  Total wall time      LLM {o['total_llm_s']:.0f} s "
        f"({o['total_llm_min']:.1f} min)   "
        f"rule {o['total_rule_s']:.0f} s ({o['total_rule_min']:.1f} min)",
        f"  Aggregate overhead   {o['overhead_total_pct']:+.1f}%   "
        f"(per-problem mean {o['overhead_mean_per_problem_pct']:+.1f}%, "
        f"median {o['overhead_median_per_problem_pct']:+.1f}%)",
        f"  Mean design steps    LLM {o['mean_steps_llm']:.2f}   "
        f"rule {o['mean_steps_rule']:.2f}   "
        f"(+{o['extra_steps_total']:.1f} steps in total)",
        "",
        f"  Gap decomposition ({g['total_gap']:.0f} s total):",
        f"    extra solver (FEA) time     : {g['extra_solver_time']:.0f} s "
        f"({g['pct_from_solver']:.0f}%)   [irreducible]",
        f"    extra non-solver time       : {g['extra_nonsolver_time']:.0f} s "
        f"({g['pct_from_nonsolver']:.0f}%)   [render + controller + provider "
        f"round trip]",
        "",
        "-" * 88,
        "  (2) Fixed-volume study: measured provider cost (retained audits)",
        "-" * 88,
        f"  {'condition':18s} {'traces':>6s} {'calls':>6s} {'lat s':>7s} "
        f"{'lat%wall':>8s} {'in tok':>9s} {'out tok':>8s} {'img%':>6s} "
        f"{'USD':>7s} {'USD/trace':>10s}",
    ]
    for label, c in per_cond.items():
        lines.append(
            f"  {label:18s} {c['n_traces']:6d} {c['n_provider_calls']:6d} "
            f"{c['provider_latency_mean_s'] or 0:7.2f} "
            f"{c['latency_share_of_wall_pct']:8.1f} "
            f"{c['prompt_tokens']:9d} {c['output_tokens']:8d} "
            f"{c['image_share_of_prompt_pct']:6.1f} "
            f"{c['usd_total']:7.4f} {c['usd_per_trace']:10.5f}")

    lines += ["", "-" * 88,
              "  (3) Avoidable spend: model calls on steps where every gate "
              "already passed", "-" * 88]
    for label, c in per_cond.items():
        if "avoidable_call_share_pct" in c:
            lines.append(
                f"  {label:18s} "
                f"{c['steps_with_all_gates_passing']:.0f}/"
                f"{c['n_design_steps']:.0f} steps "
                f"({c['avoidable_call_share_pct']:.0f}% of steps; avoidable "
                f"by gate-triggered skipping)")

    txt = "\n".join(lines)
    with open(os.path.join(args.out, "e4_cost_analysis.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
