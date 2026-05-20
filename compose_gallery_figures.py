"""
compose_gallery_figures.py
--------------------------
Reads existing density/stress/sensitivity PNGs from benchmark result folders
and composes them into multi-panel gallery figures for the paper.

Requires: matplotlib, Pillow (PIL)
Does NOT require GPU, solver, or any re-computation.

Usage:
    python compose_gallery_figures.py --results-dir results --out-dir figures

Generates:
    fig_gallery_l_bracket.pdf/png   — L-bracket: A vs C density + stress
    fig_gallery_dramatic.pdf/png    — 4-problem gallery of biggest AL wins
    fig_gallery_mbb.pdf/png         — MBB beam: A vs C showing topology disruption
    fig_gallery_sensitivity.pdf/png — Sensitivity field example (condition E)
"""
from __future__ import annotations
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np


def _find_image(results_dir: str, condition: str, problem: str,
                image_type: str, step: int = 1, seed: int = None) -> str | None:
    """
    Find a specific image file in the results directory tree.
    
    Searches patterns like:
        results/*_cond{X}_*/{problem}/density_step{N}.png
        results/*_cond{X}_*_rep*s{seed}/{problem}/density_step{N}.png
    """
    patterns = [
        # Repeated runs: *_condX_si120_rep1s42/problem/type_step1.png
        f"*cond{condition}*rep*{f's{seed}' if seed else ''}*/{problem}/{image_type}_step{step}.png",
        # Single runs: *_condX_*/{problem}/type_step1.png
        f"*cond{condition}*/{problem}/{image_type}_step{step}.png",
        # Validation runs
        f"validate*/*cond{condition}*/{problem}/{image_type}_step{step}.png",
    ]
    
    for pattern in patterns:
        full_pattern = os.path.join(results_dir, pattern)
        matches = glob.glob(full_pattern, recursive=False)
        if matches:
            return matches[0]
    
    # Try recursive search as fallback
    pattern = f"**/{problem}/{image_type}_step{step}.png"
    matches = glob.glob(os.path.join(results_dir, pattern), recursive=True)
    # Filter for the right condition
    cond_matches = [m for m in matches if f"cond{condition}" in m]
    if cond_matches:
        return cond_matches[0]
    
    return None


def _load_image(path: str | None) -> np.ndarray | None:
    """Load image, return as numpy array or None."""
    if path is None or not os.path.exists(path):
        return None
    try:
        return mpimg.imread(path)
    except Exception:
        return None


def _make_placeholder(text: str, w: int = 200, h: int = 100) -> np.ndarray:
    """Create a placeholder image with text."""
    fig, ax = plt.subplots(figsize=(w/100, h/100), dpi=100)
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=10,
            color="gray", style="italic", transform=ax.transAxes)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_facecolor("#f5f5f5")
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.canvas.draw()
    data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return data


def fig_gallery_ab(results_dir: str, out_dir: str, problem: str,
                   cond_a: str, cond_b: str,
                   title: str, filename: str,
                   seed: int = 42):
    """
    Side-by-side gallery: density + stress for two conditions on one problem.
    
    Layout (2 rows × 2 cols):
        [A density] [B density]
        [A stress]  [B stress]
    """
    cond_labels = {
        "A": "A: Rule (compliance-only)",
        "B": "B: LLM-2img",
        "C": "C: AL-Rule",
        "D": "D: AL-LLM-2img",
        "E": "E: AL-LLM-3img",
    }
    
    imgs = {}
    for c in [cond_a, cond_b]:
        for t in ["density", "stress"]:
            key = f"{c}_{t}"
            path = _find_image(results_dir, c, problem, t, step=1, seed=seed)
            img = _load_image(path)
            if img is None:
                img = _make_placeholder(f"{cond_labels.get(c, c)}\n{t}\n(not found)")
            imgs[key] = img
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    
    for j, c in enumerate([cond_a, cond_b]):
        axes[0, j].imshow(imgs[f"{c}_density"])
        axes[0, j].set_title(f"{cond_labels.get(c, c)} — Density", fontsize=10)
        axes[0, j].axis("off")
        
        axes[1, j].imshow(imgs[f"{c}_stress"])
        axes[1, j].set_title(f"{cond_labels.get(c, c)} — Stress", fontsize=10)
        axes[1, j].axis("off")
    
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    for ext in ["pdf", "png"]:
        path = os.path.join(out_dir, f"{filename}.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {filename} → {out_dir}/")


def fig_gallery_dramatic(results_dir: str, out_dir: str, seed: int = 42):
    """
    4-problem gallery of biggest AL wins: l_bracket, frame_structure,
    portal_frame, cantilever_15pct.
    
    Layout (4 rows × 2 cols): each row = [A density] [C density]
    """
    problems = ["l_bracket", "frame_structure", "portal_frame", "cantilever_15pct"]
    deltas = ["-86%", "-66%", "-50%", "-35%"]
    
    fig, axes = plt.subplots(4, 2, figsize=(10, 14))
    
    for i, (prob, delta) in enumerate(zip(problems, deltas)):
        for j, c in enumerate(["A", "C"]):
            path = _find_image(results_dir, c, prob, "density", step=1, seed=seed)
            img = _load_image(path)
            if img is None:
                img = _make_placeholder(f"Condition {c}\n{prob}\n(not found)")
            
            axes[i, j].imshow(img)
            label = "A: Rule" if c == "A" else "C: AL-Rule"
            axes[i, j].set_title(f"{label}", fontsize=9)
            axes[i, j].axis("off")
        
        # Row label on the left
        axes[i, 0].set_ylabel(f"{prob.replace('_', ' ')}\n({delta})",
                              fontsize=10, rotation=0, labelpad=80, va="center")
    
    fig.suptitle("Dramatic AL wins: density topologies (A → C)", 
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    
    for ext in ["pdf", "png"]:
        path = os.path.join(out_dir, f"fig_gallery_dramatic.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig_gallery_dramatic → {out_dir}/")


def fig_gallery_sensitivity(results_dir: str, out_dir: str, 
                            problem: str = "l_bracket", seed: int = 42):
    """
    Triple-image example for condition E: density + stress + sensitivity.
    
    Layout (1 row × 3 cols)
    """
    types = ["density", "stress", "sensitivity"]
    labels = ["Density field", "Von Mises stress", "Sensitivity dσ/dρ"]
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    for j, (t, lab) in enumerate(zip(types, labels)):
        path = _find_image(results_dir, "E", problem, t, step=1, seed=seed)
        img = _load_image(path)
        if img is None:
            img = _make_placeholder(f"Condition E\n{t}\n(not found)")
        
        axes[j].imshow(img)
        axes[j].set_title(lab, fontsize=11)
        axes[j].axis("off")
    
    fig.suptitle(f"Triple-image interpretation — {problem.replace('_', ' ')} (Condition E)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    for ext in ["pdf", "png"]:
        path = os.path.join(out_dir, f"fig_gallery_sensitivity.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig_gallery_sensitivity → {out_dir}/")


def main():
    ap = argparse.ArgumentParser(description="Compose gallery figures from result PNGs")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--seed", type=int, default=42, help="Seed to use for image selection")
    args = ap.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"\nComposing gallery figures from {args.results_dir}/ → {args.out_dir}/")
    print(f"{'='*50}")
    
    # 1. L-bracket A vs C
    fig_gallery_ab(args.results_dir, args.out_dir, "l_bracket", "A", "C",
                   "L-bracket: compliance-only (A) vs AL-stress (C) — 86% improvement",
                   "fig_gallery_l_bracket", seed=args.seed)
    
    # 2. MBB beam A vs C  
    fig_gallery_ab(args.results_dir, args.out_dir, "mbb_beam", "A", "C",
                   "MBB beam: compliance-only (A) vs AL-stress (C) — 52% worse (outlier)",
                   "fig_gallery_mbb", seed=args.seed)
    
    # 3. Dramatic wins gallery
    fig_gallery_dramatic(args.results_dir, args.out_dir, seed=args.seed)
    
    # 4. Sensitivity field example
    fig_gallery_sensitivity(args.results_dir, args.out_dir, 
                           problem="l_bracket", seed=args.seed)
    
    print(f"\n{'='*50}")
    print(f"Done. Gallery figures in {args.out_dir}/")
    print(f"\nNote: If some panels show placeholders, check that your results")
    print(f"directory has the expected folder structure:")
    print(f"  results/*_condX_*/<problem>/density_step1.png")
    print(f"  results/*_condX_*/<problem>/stress_step1.png")
    print(f"  results/*_condE_*/<problem>/sensitivity_step1.png")


if __name__ == "__main__":
    main()
