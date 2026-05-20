"""
compose_convergence_figures.py
-------------------------------
Reads iteration_trace.json files from benchmark result folders and plots
convergence histories for selected problems across conditions.

Usage:
    python compose_convergence_figures.py --results-dir results --out-dir figures

Generates:
    fig_convergence_representative.pdf/png  — 6 representative problems
    fig_convergence_mbb.pdf/png             — MBB beam deep-dive
"""
from __future__ import annotations
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COND_COLORS = {
    "A": "#7f8c8d", "B": "#3498db", "C": "#e74c3c",
    "D": "#e67e22", "E": "#2ecc71",
}
COND_LABELS = {
    "A": "A: Rule", "B": "B: LLM-2img", "C": "C: AL-Rule",
    "D": "D: AL-LLM-2img", "E": "E: AL-LLM-3img",
}
COND_STYLES = {
    "A": "-", "B": "--", "C": "-", "D": "--", "E": ":",
}


def _find_trace(results_dir: str, condition: str, problem: str,
                seed: int = None) -> str | None:
    """Find iteration_trace.json for a condition/problem combo."""
    patterns = [
        f"*cond{condition}*rep*{f's{seed}' if seed else ''}*/{problem}/iteration_trace.json",
        f"*cond{condition}*/{problem}/iteration_trace.json",
        f"validate*/*cond{condition}*/{problem}/iteration_trace.json",
    ]
    for pattern in patterns:
        matches = glob.glob(os.path.join(results_dir, pattern))
        if matches:
            return matches[0]
    
    # Recursive fallback
    matches = glob.glob(os.path.join(results_dir, f"**/{problem}/iteration_trace.json"),
                        recursive=True)
    cond_matches = [m for m in matches if f"cond{condition}" in m]
    return cond_matches[0] if cond_matches else None


def _load_compliance_history(trace_path: str) -> list[float]:
    """Extract per-step best compliance from a trace file."""
    try:
        with open(trace_path) as f:
            data = json.load(f)
        steps = data.get("steps", [])
        return [s.get("best_compliance", float("inf")) for s in steps]
    except Exception:
        return []


def fig_convergence_representative(results_dir: str, out_dir: str, seed: int = 42):
    """
    6-panel figure showing convergence curves for representative problems.
    Each panel: compliance vs design step, one line per condition.
    """
    problems = ["l_bracket", "frame_structure", "portal_frame",
                "cantilever_15pct", "mbb_beam", "deep_beam"]
    titles = ["L-bracket (−86%)", "Frame structure (−66%)",
              "Portal frame (−50%)", "Cantilever 15% (−35%)",
              "MBB beam (+52% outlier)", "Deep beam (−27%)"]
    
    conds = ["A", "B", "C", "D", "E"]
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.ravel()
    
    found_any = False
    
    for idx, (prob, title) in enumerate(zip(problems, titles)):
        ax = axes_flat[idx]
        
        for c in conds:
            path = _find_trace(results_dir, c, prob, seed=seed)
            if path is None:
                continue
            found_any = True
            history = _load_compliance_history(path)
            if not history:
                continue
            
            steps = list(range(1, len(history) + 1))
            ax.plot(steps, history, color=COND_COLORS[c],
                    linestyle=COND_STYLES[c], linewidth=1.5,
                    marker="o", markersize=4, label=COND_LABELS[c])
        
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Design step", fontsize=9)
        ax.set_ylabel("Best compliance", fontsize=9)
        ax.tick_params(labelsize=8)
        
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")
    
    fig.suptitle("Convergence history across conditions (seed=42)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    
    for ext in ["pdf", "png"]:
        path = os.path.join(out_dir, f"fig_convergence_representative.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    
    if found_any:
        print(f"  fig_convergence_representative → {out_dir}/")
    else:
        print(f"  fig_convergence_representative — NO TRACE FILES FOUND")
        print(f"    Searched: {results_dir}/*_condX_*/<problem>/iteration_trace.json")


def fig_convergence_mbb_detail(results_dir: str, out_dir: str):
    """
    MBB beam deep-dive: show all 3 seeds for conditions A and C
    to demonstrate the consistency of the outlier effect.
    """
    seeds = [42, 123, 7]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    found_any = False
    
    for j, c in enumerate(["A", "C"]):
        ax = axes[j]
        for seed in seeds:
            path = _find_trace(results_dir, c, "mbb_beam", seed=seed)
            if path is None:
                continue
            found_any = True
            history = _load_compliance_history(path)
            if not history:
                continue
            
            steps = list(range(1, len(history) + 1))
            alpha = 0.8 if seed == 42 else 0.5
            ax.plot(steps, history, color=COND_COLORS[c],
                    linewidth=1.5, marker="o", markersize=4,
                    alpha=alpha, label=f"seed={seed}")
        
        ax.set_title(f"MBB beam — {COND_LABELS[c]}", fontsize=11)
        ax.set_xlabel("Design step", fontsize=10)
        ax.set_ylabel("Best compliance", fontsize=10)
        ax.legend(fontsize=8)
    
    fig.suptitle("MBB beam convergence: A (compliance-only) vs C (AL-stress)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    for ext in ["pdf", "png"]:
        path = os.path.join(out_dir, f"fig_convergence_mbb_detail.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    
    if found_any:
        print(f"  fig_convergence_mbb_detail → {out_dir}/")
    else:
        print(f"  fig_convergence_mbb_detail — NO TRACE FILES FOUND")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"\nComposing convergence figures from {args.results_dir}/ → {args.out_dir}/")
    print(f"{'='*50}")
    
    fig_convergence_representative(args.results_dir, args.out_dir, seed=args.seed)
    fig_convergence_mbb_detail(args.results_dir, args.out_dir)
    
    print(f"\n{'='*50}")
    print(f"Done.")


if __name__ == "__main__":
    main()
