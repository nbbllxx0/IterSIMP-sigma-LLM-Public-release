"""
power_analysis.py  —  Revision R1

Resolution analysis for the 16-problem paired 2D benchmark.

Reviewer R1's first comment is correct and important: with n = 16 and
per-problem differences spanning -26.8% to +28.0%, a two-sided Wilcoxon that
returns p = 0.382 carries essentially no information about whether a 1.9%
aggregate effect is real.  Reporting it as though it were evidence for a null
is a misuse of the test.

This script replaces that framing with an explicit resolution analysis:

  1. Bootstrap confidence interval on the geometric-mean ratio (the actual
     estimate the manuscript reports), by resampling problems.
  2. Observed dispersion of the per-problem log-ratios, which sets the noise
     floor of the design.
  3. Minimum detectable effect (MDE) at n = 16 for 80% power, alpha = 0.05.
  4. Post-hoc power to detect the observed 1.9% effect at n = 16.
  5. Sample size required to resolve the observed effect at 80% power.
  6. TOST equivalence test: the tightest equivalence margin the data can
     actually support, which is the honest positive statement available here.
  7. Heterogeneity diagnostics and leave-one-out sensitivity of the aggregate.
  8. Distribution-free sign test as a secondary diagnostic.

Input is the published aggregate artefact ``results/postfix/final_table4_agg.json``
(the exact file behind manuscript Table 2), read read-only.  Nothing outside
the revision folder is written.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

# The 16 two-dimensional benchmark problems, in manuscript Table 2 order.
PROBLEMS_2D = [
    "asymmetric_low_vf", "bridge_sparse", "bridge_with_hole", "cantilever_15pct",
    "cantilever_basic", "cantilever_two_holes", "deep_beam", "dual_load",
    "frame_structure", "l_bracket", "mbb_asymmetric", "mbb_beam",
    "michell_truss", "portal_frame", "simply_supported_beam", "t_bracket",
]

LABELS = {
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

RNG_SEED = 20260727       # fixed so the bootstrap is exactly reproducible
N_BOOT = 100_000


def load_pairs(path: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    with open(path, encoding="utf-8") as f:
        agg = json.load(f)
    pp = agg["per_problem"]
    names, llm, rule = [], [], []
    for k in PROBLEMS_2D:
        names.append(k)
        llm.append(float(pp[k]["llm"]))
        rule.append(float(pp[k]["rule"]))
    return names, np.asarray(llm), np.asarray(rule)


def geo_mean_ratio(llm: np.ndarray, rule: np.ndarray) -> float:
    return float(np.exp(np.mean(np.log(llm / rule))))


def bootstrap_ci(llm: np.ndarray, rule: np.ndarray,
                 n_boot: int = N_BOOT, alpha: float = 0.05) -> dict:
    """Percentile and BCa bootstrap CI for the geometric-mean ratio.

    Resampling is over *problems*, which is the unit of generalization: the
    question is whether the aggregate would hold on a new draw of benchmark
    problems from the same pool.
    """
    rng = np.random.default_rng(RNG_SEED)
    n = len(llm)
    logs = np.log(llm / rule)
    theta_hat = float(np.mean(logs))

    idx = rng.integers(0, n, size=(n_boot, n))
    boots = logs[idx].mean(axis=1)

    lo_p, hi_p = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    # BCa correction
    z0 = stats.norm.ppf((boots < theta_hat).mean()) if 0 < (boots < theta_hat).mean() < 1 else 0.0
    jack = np.array([np.mean(np.delete(logs, i)) for i in range(n)])
    jbar = jack.mean()
    num = np.sum((jbar - jack) ** 3)
    den = 6.0 * (np.sum((jbar - jack) ** 2) ** 1.5)
    a = num / den if den != 0 else 0.0

    def bca_q(q: float) -> float:
        zq = stats.norm.ppf(q)
        adj = z0 + (z0 + zq) / (1 - a * (z0 + zq))
        return float(np.percentile(boots, 100 * stats.norm.cdf(adj)))

    lo_b, hi_b = bca_q(alpha / 2), bca_q(1 - alpha / 2)

    return {
        "point_ratio": float(np.exp(theta_hat)),
        "point_pct": float((np.exp(theta_hat) - 1.0) * 100.0),
        "percentile_ci_ratio": [float(np.exp(lo_p)), float(np.exp(hi_p))],
        "percentile_ci_pct": [float((np.exp(lo_p) - 1) * 100),
                              float((np.exp(hi_p) - 1) * 100)],
        "bca_ci_ratio": [float(np.exp(lo_b)), float(np.exp(hi_b))],
        "bca_ci_pct": [float((np.exp(lo_b) - 1) * 100),
                       float((np.exp(hi_b) - 1) * 100)],
        "n_boot": n_boot,
        "seed": RNG_SEED,
    }


def power_analysis(logs: np.ndarray, alpha: float = 0.05,
                   target_power: float = 0.80) -> dict:
    """Resolution of the paired design, on the log-ratio scale.

    A paired t-test on log-ratios is used as the power reference model.  It is
    the *most* favourable standard test here (the Wilcoxon has ~95% asymptotic
    relative efficiency at best and less under heavy tails), so the numbers
    below are optimistic bounds on what the benchmark can resolve.
    """
    n = len(logs)
    sd = float(np.std(logs, ddof=1))
    obs = float(np.mean(logs))
    df = n - 1
    tcrit = stats.t.ppf(1 - alpha / 2, df)

    # Minimum detectable effect: solve for delta giving target power.
    def power_at(delta: float) -> float:
        ncp = delta / (sd / math.sqrt(n))
        return float(stats.nct.sf(tcrit, df, ncp) + stats.nct.cdf(-tcrit, df, ncp))

    lo, hi = 0.0, 5.0 * sd
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if power_at(mid) < target_power:
            lo = mid
        else:
            hi = mid
    mde_log = 0.5 * (lo + hi)

    # Sample size needed to resolve the observed effect.
    n_needed = None
    if abs(obs) > 1e-12:
        for m in range(4, 100_001):
            ncp = abs(obs) / (sd / math.sqrt(m))
            dfm = m - 1
            tc = stats.t.ppf(1 - alpha / 2, dfm)
            pw = stats.nct.sf(tc, dfm, ncp) + stats.nct.cdf(-tc, dfm, ncp)
            if pw >= target_power:
                n_needed = m
                break

    return {
        "n": n,
        "sd_log_ratio": sd,
        "sd_equivalent_pct": float((math.exp(sd) - 1) * 100),
        "observed_effect_pct": float((math.exp(obs) - 1) * 100),
        "alpha": alpha,
        "target_power": target_power,
        "mde_log": mde_log,
        "mde_pct": float((math.exp(mde_log) - 1) * 100),
        "post_hoc_power_at_observed": power_at(abs(obs)),
        "n_required_for_observed_effect": n_needed,
        "reference_test": "paired t on log-ratios (optimistic bound)",
    }


def tost(logs: np.ndarray, alpha: float = 0.05) -> dict:
    """Tightest symmetric equivalence margin supported at level alpha.

    TOST at margin m rejects non-equivalence iff the (1-2*alpha) CI for the
    mean log-ratio lies inside +/- m.  The smallest such m is therefore the
    larger absolute CI bound.
    """
    n = len(logs)
    sd = float(np.std(logs, ddof=1))
    se = sd / math.sqrt(n)
    mean = float(np.mean(logs))
    tcrit = stats.t.ppf(1 - alpha, n - 1)          # 90% CI for alpha = 0.05
    lo, hi = mean - tcrit * se, mean + tcrit * se
    m = max(abs(lo), abs(hi))

    # Does the data support equivalence at a conventional 5% margin?
    m5 = math.log(1.05)
    p_lo = stats.t.sf((mean + m5) / se, n - 1)
    p_hi = stats.t.cdf((mean - m5) / se, n - 1)
    return {
        "ci90_log": [lo, hi],
        "ci90_pct": [float((math.exp(lo) - 1) * 100),
                     float((math.exp(hi) - 1) * 100)],
        "smallest_supported_margin_log": m,
        "smallest_supported_margin_pct": float((math.exp(m) - 1) * 100),
        "tost_at_5pct_margin_p": float(max(p_lo, p_hi)),
        "tost_at_5pct_margin_equivalent": bool(max(p_lo, p_hi) < alpha),
    }


def heterogeneity(names: list[str], logs: np.ndarray) -> dict:
    pct = (np.exp(logs) - 1) * 100
    order = np.argsort(pct)
    loo = []
    for i in range(len(logs)):
        keep = np.delete(logs, i)
        loo.append({
            "excluded": names[i],
            "geo_mean_pct": float((math.exp(float(np.mean(keep))) - 1) * 100),
        })
    loo_vals = [d["geo_mean_pct"] for d in loo]

    # 10% trimmed mean on the log scale (drops the most extreme problem at
    # each end), as a robustness check on the headline aggregate.
    srt = np.sort(logs)
    trimmed = srt[1:-1]

    return {
        "per_problem_pct": {names[i]: float(pct[i]) for i in range(len(names))},
        "range_pct": [float(pct[order[0]]), float(pct[order[-1]])],
        "iqr_pct": float(np.percentile(pct, 75) - np.percentile(pct, 25)),
        "n_favouring_llm": int(np.sum(logs < -1e-9)),
        "n_favouring_rule": int(np.sum(logs > 1e-9)),
        "n_exact_ties": int(np.sum(np.abs(logs) <= 1e-9)),
        "leave_one_out_geo_mean_pct": loo,
        "leave_one_out_span_pct": [float(min(loo_vals)), float(max(loo_vals))],
        "trimmed_geo_mean_pct": float((math.exp(float(trimmed.mean())) - 1) * 100),
        "sign_flips_under_loo": bool(min(loo_vals) < 0 < max(loo_vals)),
    }


def nonparametric(llm: np.ndarray, rule: np.ndarray) -> dict:
    diff = llm - rule
    nz = diff[np.abs(diff) > 1e-9]
    W, p_two = stats.wilcoxon(llm, rule, alternative="two-sided",
                              zero_method="wilcox")
    n_neg = int(np.sum(nz < 0))
    p_sign = float(stats.binomtest(n_neg, len(nz), 0.5).pvalue)
    return {
        "wilcoxon_W": float(W),
        "wilcoxon_p_two_sided": float(p_two),
        "n_nonzero_pairs": int(len(nz)),
        "sign_test_n_llm_lower": n_neg,
        "sign_test_p": p_sign,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", default=os.path.join(
        _ROOT, "results", "postfix", "final_table4_agg.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    names, llm, rule = load_pairs(args.agg)
    logs = np.log(llm / rule)

    report = {
        "source_artifact": os.path.abspath(args.agg),
        "n_problems": len(names),
        "bootstrap": bootstrap_ci(llm, rule),
        "power": power_analysis(logs),
        "equivalence": tost(logs),
        "heterogeneity": heterogeneity(names, logs),
        "nonparametric": nonparametric(llm, rule),
    }

    with open(os.path.join(args.out, "e3_power_analysis.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    b, p, e, h, np_ = (report["bootstrap"], report["power"],
                       report["equivalence"], report["heterogeneity"],
                       report["nonparametric"])
    lines = [
        "=" * 74,
        "  Resolution analysis of the 16-problem paired 2D benchmark",
        "=" * 74,
        "",
        f"  Geometric-mean ratio C_LLM/C_rule = {b['point_ratio']:.4f} "
        f"({b['point_pct']:+.2f}%)",
        f"  Bootstrap 95% CI (percentile) : "
        f"[{b['percentile_ci_pct'][0]:+.2f}%, {b['percentile_ci_pct'][1]:+.2f}%]",
        f"  Bootstrap 95% CI (BCa)        : "
        f"[{b['bca_ci_pct'][0]:+.2f}%, {b['bca_ci_pct'][1]:+.2f}%]",
        f"  ({b['n_boot']:,} resamples over problems, seed {b['seed']})",
        "",
        "-" * 74,
        "  Design resolution",
        "-" * 74,
        f"  SD of per-problem log-ratios          : {p['sd_log_ratio']:.4f} "
        f"(~{p['sd_equivalent_pct']:.1f}% multiplicative)",
        f"  Minimum detectable effect at n=16     : "
        f"{p['mde_pct']:.2f}%  (alpha=0.05, power=0.80)",
        f"  Observed effect                       : "
        f"{p['observed_effect_pct']:+.2f}%",
        f"  Post-hoc power at observed effect     : "
        f"{p['post_hoc_power_at_observed']:.3f}",
        f"  Problems needed to resolve it (80%)   : "
        f"{p['n_required_for_observed_effect']}",
        "",
        f"  => The benchmark can only resolve effects larger than about "
        f"{p['mde_pct']:.0f}%.",
        f"     The reported {abs(p['observed_effect_pct']):.1f}% effect is roughly "
        f"{p['mde_pct']/max(abs(p['observed_effect_pct']),1e-9):.0f}x below that floor,",
        "     so the non-significant Wilcoxon is uninformative, not evidence of a null.",
        "",
        "-" * 74,
        "  Equivalence (TOST)",
        "-" * 74,
        f"  90% CI on mean log-ratio  : "
        f"[{e['ci90_pct'][0]:+.2f}%, {e['ci90_pct'][1]:+.2f}%]",
        f"  Smallest supported margin : +/-{e['smallest_supported_margin_pct']:.2f}%",
        f"  Equivalence at +/-5% margin: "
        f"{'SUPPORTED' if e['tost_at_5pct_margin_equivalent'] else 'NOT supported'} "
        f"(p={e['tost_at_5pct_margin_p']:.3f})",
        "",
        "-" * 74,
        "  Heterogeneity",
        "-" * 74,
        f"  Per-problem range : {h['range_pct'][0]:+.1f}% to {h['range_pct'][1]:+.1f}%"
        f"   IQR = {h['iqr_pct']:.1f}%",
        f"  Direction counts  : LLM lower {h['n_favouring_llm']}, "
        f"rule lower {h['n_favouring_rule']}, exact ties {h['n_exact_ties']}",
        f"  Leave-one-out aggregate spans "
        f"{h['leave_one_out_span_pct'][0]:+.2f}% to "
        f"{h['leave_one_out_span_pct'][1]:+.2f}%"
        f"  (sign flips: {h['sign_flips_under_loo']})",
        f"  Trimmed (drop extremes) aggregate: {h['trimmed_geo_mean_pct']:+.2f}%",
        "",
        "-" * 74,
        "  Non-parametric diagnostics",
        "-" * 74,
        f"  Wilcoxon W = {np_['wilcoxon_W']:.0f}, two-sided p = "
        f"{np_['wilcoxon_p_two_sided']:.4f}  (n_nonzero = {np_['n_nonzero_pairs']})",
        f"  Sign test  : LLM lower in {np_['sign_test_n_llm_lower']}/"
        f"{np_['n_nonzero_pairs']} non-tied pairs, p = {np_['sign_test_p']:.4f}",
        "",
    ]
    txt = "\n".join(lines)
    with open(os.path.join(args.out, "e3_power_analysis.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
