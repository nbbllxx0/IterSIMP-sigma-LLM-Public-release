"""
compose_paper_figures.py  —  IterSIMP-σ Paper 4 figure composer
================================================================
Run from anywhere on Windows:
    python compose_paper_figures.py

Or specify your results root explicitly:
    python compose_paper_figures.py --results C:\\AI\\LLM4\\results --out C:\\AI\\LLM4\\paper_figures

What this script produces
--------------------------
fig6_seed_mechanism.png   — 2×2 panel: v1 frozen vs v2 soft-seed (density + stress)
                            Uses cantilever_two_holes by default; --fig6-problem to override
fig7_case_study.png       — 2×2 panel: LLM vs Rule density + stress for michell_truss
                            Uses michell_truss by default; --fig7-problem to override
fig8_step_gallery.png     — Step-by-step image strip for one problem (default: l_bracket, LLM)
                            Density row + stress row for each step
all_best_grid.png         — Grid of best_density thumbnails for all 16 problems × 2 conditions
                            (LLM rep1-s42 vs Rule rep1-s42), useful for visual inspection

Dependencies:  pip install Pillow matplotlib
"""

from utf8_console import ensure_utf8_stdout

ensure_utf8_stdout()

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

# ── Try importing dependencies with helpful error ────────────────────────────
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Missing: pip install Pillow")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Rectangle
except ImportError:
    sys.exit("Missing: pip install matplotlib")

import numpy as np


# ── Folder name fragments — edit if your folder names differ ─────────────────
FOLDERS = {
    # v1-LLM: seeds frozen as solid (ablation)
    "v1":        "20260331_121353_llm_stress_2d_si120",

    # v2-LLM: soft-seed (ours) — three repeats
    "llm_s42":   "20260331_105424_llm_stress_p50_si120_rep1s42",
    "llm_s123":  "20260331_111418_llm_stress_p50_si120_rep2s123",
    "llm_s7":    "20260331_113454_llm_stress_p50_si120_rep3s7",

    # Rule — three repeats
    "rule_s42":  "20260331_105459_nollm_stress_p50_si120_rep1s42",
    "rule_s123": "20260331_111146_nollm_stress_p50_si120_rep2s123",
    "rule_s7":   "20260331_112748_nollm_stress_p50_si120_rep3s7",
}

ALL_2D_PROBLEMS = [
    "bridge_sparse", "bridge_with_hole", "cantilever_two_holes",
    "cantilever_15pct", "asymmetric_low_vf", "frame_structure",
    "l_bracket", "t_bracket", "simply_supported_beam", "portal_frame",
    "mbb_asymmetric", "deep_beam", "michell_truss", "cantilever_basic",
    "mbb_beam", "dual_load",
]

# ── Shared style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       9,
    "axes.titlesize":  9,
    "figure.dpi":      150,
})

C_LLM  = "#185FA5"
C_RULE = "#888780"
C_V1   = "#EF9F27"
C_V2   = "#185FA5"

DPI_SAVE = 300


# ── Helpers ──────────────────────────────────────────────────────────────────

def img_path(results: Path, folder_key: str, problem: str, fname: str) -> Optional[Path]:
    """Resolve an image path; return None if missing."""
    p = results / FOLDERS[folder_key] / problem / fname
    return p if p.exists() else None


def load_img(path: Optional[Path]) -> Optional[np.ndarray]:
    if path is None or not path.exists():
        return None
    return np.array(Image.open(path).convert("RGB"))


def placeholder(h: int = 200, w: int = 300, msg: str = "NOT FOUND") -> np.ndarray:
    """Grey placeholder when image is missing."""
    arr = np.full((h, w, 3), 220, dtype=np.uint8)
    return arr


def load_or_placeholder(results: Path, folder_key: str, problem: str,
                         fname: str, h: int = 200, w: int = 300) -> np.ndarray:
    p = img_path(results, folder_key, problem, fname)
    img = load_img(p)
    if img is None:
        print(f"  [WARN] missing: {FOLDERS.get(folder_key,'?')}/{problem}/{fname}")
        return placeholder(h, w, f"{folder_key}/{problem}/{fname}")
    return img


def add_label(ax, text: str, color: str = "white", fontsize: int = 9,
              loc: str = "upper left"):
    """Overlay a text label on an imshow axis."""
    x = 0.02 if "left" in loc else 0.98
    ha = "left" if "left" in loc else "right"
    y = 0.97 if "upper" in loc else 0.03
    va = "top" if "upper" in loc else "bottom"
    ax.text(x, y, text, transform=ax.transAxes,
            color=color, fontsize=fontsize, fontweight="bold",
            ha=ha, va=va,
            bbox=dict(facecolor="black", alpha=0.45, pad=2, linewidth=0))


def make_title_bar(fig, text: str, y: float = 0.99, fontsize: int = 11):
    fig.text(0.5, y, text, ha="center", va="top",
             fontsize=fontsize, fontweight="bold")


# ── Fig 6: Seed mechanism comparison (2×2) ───────────────────────────────────

def make_fig6(results: Path, problem: str, out: Path):
    """
    Layout:
        col 0: v1-LLM (frozen solid seed)
        col 1: v2-LLM (soft density seed, ours)
        row 0: best_density
        row 1: best_stress
    """
    print(f"\n[Fig 6] Seed mechanism comparison — problem: {problem}")

    cells = {
        (0, 0): ("v1",      "best_density.png"),
        (0, 1): ("llm_s42", "best_density.png"),
        (1, 0): ("v1",      "best_stress.png"),
        (1, 1): ("llm_s42", "best_stress.png"),
    }

    col_titles = ["v1-LLM  (frozen solid seed)", "v2-LLM  (soft density seed, ours)"]
    row_labels  = ["Density field", "von Mises stress"]
    col_colors  = [C_V1, C_V2]

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2),
                             gridspec_kw={"hspace": 0.06, "wspace": 0.04})

    for (row, col), (fkey, fname) in cells.items():
        ax = axes[row, col]
        img = load_or_placeholder(results, fkey, problem, fname)
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])

        # Colour border indicating condition
        for spine in ax.spines.values():
            spine.set_edgecolor(col_colors[col])
            spine.set_linewidth(2.5)

        # Row label on left column
        if col == 0:
            ax.set_ylabel(row_labels[row], fontsize=9, labelpad=6)

    # Column headers
    for col, (title, color) in enumerate(zip(col_titles, col_colors)):
        axes[0, col].set_title(title, color=color, fontweight="bold", fontsize=9.5, pad=6)

    # Compliance annotation
    # v1 compliance for cantilever_two_holes = 115.4, v2 = 96.7
    COMP = {"v1": 115.4, "v2": 96.7}
    for col, (ckey, color) in enumerate([("v1", C_V1), ("v2", C_V2)]):
        comp = COMP.get(ckey, "?")
        add_label(axes[0, col],
                  f"C = {comp}",
                  color=color, fontsize=8.5)

    fig.suptitle(
        f"Fig. 6 — Passive-solid seeding (v1) vs. soft density seeding (v2): {problem.replace('_',' ')}",
        fontsize=10, y=1.01, fontweight="bold")

    # Improvement arrow annotation
    fig.text(0.5, -0.02,
             f"Soft-seed mechanism reduces compliance by "
             f"{(COMP['v1']-COMP['v2'])/COMP['v1']*100:.1f}% "
             f"({COMP['v1']:.1f} → {COMP['v2']:.1f}) on this problem",
             ha="center", fontsize=8.5, color=C_V2,
             style="italic")

    outpath = out / "fig6_seed_mechanism.png"
    fig.savefig(outpath, dpi=DPI_SAVE, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {outpath}")


# ── Fig 7: Case study — LLM vs Rule (2×2 + optional step strip) ──────────────

def make_fig7(results: Path, problem: str, out: Path,
              llm_compliance: float = 26.79, rule_compliance: float = 29.64):
    """
    Layout:
        col 0: Rule-based (rep1-s42)
        col 1: v2-LLM   (rep1-s42)
        row 0: best_density
        row 1: best_stress
    """
    print(f"\n[Fig 7] Case study comparison — problem: {problem}")

    cells = {
        (0, 0): ("rule_s42", "best_density.png"),
        (0, 1): ("llm_s42",  "best_density.png"),
        (1, 0): ("rule_s42", "best_stress.png"),
        (1, 1): ("llm_s42",  "best_stress.png"),
    }

    col_titles = ["Rule-based", "LLM (IterSIMP-σ, ours)"]
    row_labels  = ["Density field", "von Mises stress"]
    col_colors  = [C_RULE, C_LLM]
    comp_vals   = [rule_compliance, llm_compliance]

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2),
                             gridspec_kw={"hspace": 0.06, "wspace": 0.04})

    for (row, col), (fkey, fname) in cells.items():
        ax = axes[row, col]
        img = load_or_placeholder(results, fkey, problem, fname)
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(col_colors[col])
            spine.set_linewidth(2.5)
        if col == 0:
            ax.set_ylabel(row_labels[row], fontsize=9, labelpad=6)

    for col, (title, color, comp) in enumerate(
            zip(col_titles, col_colors, comp_vals)):
        axes[0, col].set_title(title, color=color, fontweight="bold", fontsize=9.5, pad=6)
        add_label(axes[0, col], f"C = {comp:.2f}", color=color, fontsize=8.5)

    delta = (rule_compliance - llm_compliance) / rule_compliance * 100
    fig.suptitle(
        f"Fig. 7 — LLM vs. Rule-based topology: {problem.replace('_',' ')}  "
        f"(Δ = −{delta:.1f}%)",
        fontsize=10, y=1.01, fontweight="bold")

    outpath = out / "fig7_case_study.png"
    fig.savefig(outpath, dpi=DPI_SAVE, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {outpath}")


# ── Fig 8: Step-by-step gallery for one problem ───────────────────────────────

def make_fig8_step_gallery(results: Path, problem: str, folder_key: str,
                           out: Path, max_steps: int = 5):
    """
    Produces a 2-row × N-step panel:
        row 0: stepXX_density
        row 1: stepXX_stress
    Also overlays best_density and best_stress as final column.
    """
    print(f"\n[Fig 8] Step gallery — {folder_key}/{problem}")

    base = results / FOLDERS[folder_key] / problem
    if not base.exists():
        print(f"  [SKIP] folder not found: {base}")
        return

    # Discover available steps
    steps = sorted([
        int(f.name[4:6])
        for f in base.glob("step??_density.png")
    ])[:max_steps]

    if not steps:
        print(f"  [SKIP] no step images found in {base}")
        return

    n_cols = len(steps) + 1  # +1 for best

    fig, axes = plt.subplots(2, n_cols,
                             figsize=(2.6 * n_cols, 4.8),
                             gridspec_kw={"hspace": 0.05, "wspace": 0.03})

    row_labels = ["Density", "Stress"]

    for s_idx, step in enumerate(steps):
        for row, suffix in enumerate(["density", "stress"]):
            ax = axes[row, s_idx]
            fname = f"step{step:02d}_{suffix}.png"
            img = load_or_placeholder(results, folder_key, problem, fname)
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"Step {step}", fontsize=8.5)
            if s_idx == 0:
                ax.set_ylabel(row_labels[row], fontsize=9)
            for spine in ax.spines.values():
                spine.set_edgecolor("#cccccc")
                spine.set_linewidth(1)

    # Best column
    for row, suffix in enumerate(["density", "stress"]):
        ax = axes[row, -1]
        img = load_or_placeholder(results, folder_key, problem, f"best_{suffix}.png")
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(C_LLM if "llm" in folder_key else C_RULE)
            spine.set_linewidth(2.5)
        if row == 0:
            ax.set_title("Best", fontsize=8.5, fontweight="bold",
                         color=C_LLM if "llm" in folder_key else C_RULE)

    cond_label = "LLM (IterSIMP-σ)" if "llm" in folder_key else "Rule-based"
    fig.suptitle(
        f"Fig. 8 — Design iteration: {problem.replace('_',' ')} · {cond_label}",
        fontsize=10, y=1.01, fontweight="bold")

    outpath = out / f"fig8_step_gallery_{problem}_{folder_key}.png"
    fig.savefig(outpath, dpi=DPI_SAVE, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {outpath}")


# ── All-best grid (16 problems × LLM vs Rule) ────────────────────────────────

def make_all_best_grid(results: Path, out: Path,
                       problems: list = None, n_cols: int = 4):
    """
    Grid layout:
        Each problem = one column of 2 images (LLM top, Rule bottom)
        Sorted by improvement magnitude (highest first)
    """
    print("\n[Grid] All-best density comparison grid")

    if problems is None:
        problems = ALL_2D_PROBLEMS

    # Sort by known improvement (hardcoded from locked results)
    DELTA = {
        "l_bracket": 86.1, "frame_structure": 59.4, "portal_frame": 41.0,
        "cantilever_15pct": 26.9, "mbb_beam": 25.2, "cantilever_two_holes": 17.6,
        "bridge_sparse": 13.6, "asymmetric_low_vf": 11.0, "michell_truss": 9.6,
        "bridge_with_hole": 7.5, "dual_load": 5.9, "t_bracket": 3.0,
        "mbb_asymmetric": 0.1, "cantilever_basic": 0.0,
        "deep_beam": 0.0, "simply_supported_beam": 0.0,
    }
    problems_sorted = sorted(problems, key=lambda p: -DELTA.get(p, 0))

    n_probs = len(problems_sorted)
    n_rows_blocks = (n_probs + n_cols - 1) // n_cols
    # Each block = 2 image rows (LLM + Rule) + 1 label row → use 2 image rows
    fig_h = n_rows_blocks * 3.8
    fig_w = n_cols * 3.0

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(n_rows_blocks * 2, n_cols,
                           hspace=0.08, wspace=0.05,
                           figure=fig)

    for idx, prob in enumerate(problems_sorted):
        block_row = idx // n_cols
        col       = idx % n_cols

        for row_offset, (fkey, color, label) in enumerate([
            ("llm_s42",  C_LLM,  "LLM"),
            ("rule_s42", C_RULE, "Rule"),
        ]):
            ax = fig.add_subplot(gs[block_row * 2 + row_offset, col])
            img = load_or_placeholder(results, fkey, prob, "best_density.png",
                                      h=100, w=160)
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(1.8)

            # Label top-left
            add_label(ax, label, color=color, fontsize=7)

            # Problem name + delta on first row
            if row_offset == 0:
                delta = DELTA.get(prob, 0)
                delta_str = f"−{delta:.1f}%" if delta > 0 else "tie"
                delta_color = C_LLM if delta >= 5 else "#888"
                ax.set_title(
                    f"{prob.replace('_',' ')}\n{delta_str}",
                    fontsize=7, pad=3,
                    color=delta_color if delta >= 5 else "#444",
                    fontweight="bold" if delta >= 5 else "normal")

    fig.suptitle(
        "All-best density fields: LLM (IterSIMP-σ) vs Rule-based  "
        "— sorted by improvement (rep1, seed 42, q=50, σ=120.3)",
        fontsize=9, y=1.005, fontweight="bold")

    outpath = out / "all_best_grid.png"
    fig.savefig(outpath, dpi=DPI_SAVE, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {outpath}")


# ── Side-by-side comparison for any two arbitrary folders ────────────────────

def make_custom_comparison(results: Path, out: Path,
                            folder_a: str, label_a: str, color_a: str,
                            folder_b: str, label_b: str, color_b: str,
                            problems: list = None,
                            image_type: str = "best_density.png",
                            title: str = "Custom comparison"):
    """
    Generic 2-row grid: folder_a (top) vs folder_b (bottom)
    for a list of problems. Useful for any ad-hoc comparison.
    
    Example:
        make_custom_comparison(results, out,
            "llm_s42", "LLM seed42", C_LLM,
            "llm_s7",  "LLM seed7",  "#2a7a4b",
            problems=["mbb_beam", "michell_truss"],
            image_type="best_stress.png",
            title="Seed sensitivity: stress fields")
    """
    if problems is None:
        problems = ALL_2D_PROBLEMS[:8]

    n = len(problems)
    fig, axes = plt.subplots(2, n, figsize=(2.8 * n, 4.2),
                             gridspec_kw={"hspace": 0.05, "wspace": 0.04})
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, prob in enumerate(problems):
        for row, (fkey, color, label) in enumerate([
            (folder_a, color_a, label_a),
            (folder_b, color_b, label_b),
        ]):
            ax = axes[row, col]
            p = results / FOLDERS.get(fkey, fkey) / prob / image_type
            if not p.exists():
                # Try treating fkey as a literal folder name
                p = results / fkey / prob / image_type
            img = load_img(p) if p.exists() else placeholder(msg=f"{fkey}\n{prob}\nNOT FOUND")
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(1.8)
            add_label(ax, label, color=color, fontsize=7.5)
            if row == 0:
                ax.set_title(prob.replace("_", " "), fontsize=7.5, pad=4)

    fig.suptitle(title, fontsize=9, y=1.01, fontweight="bold")
    safe_title = title[:40].replace(" ", "_").replace("/", "-")
    outpath = out / f"custom_{safe_title}.png"
    fig.savefig(outpath, dpi=DPI_SAVE, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {outpath}")


# ── Seed sensitivity: stress field comparison across 3 LLM seeds ─────────────

def make_seed_sensitivity(results: Path, problem: str, out: Path):
    """
    3-column: seed42 / seed123 / seed7  (both density + stress)
    For high-CV problems: mbb_beam, cantilever_15pct, michell_truss
    """
    print(f"\n[Seed sensitivity] {problem}")

    seeds = [("llm_s42", "seed 42"), ("llm_s123", "seed 123"), ("llm_s7", "seed 7")]
    comp = {
        "mbb_beam":          {"llm_s42": 36.7,  "llm_s123": 154.7, "llm_s7": 154.7},
        "cantilever_15pct":  {"llm_s42": 116.8, "llm_s123": 93.4,  "llm_s7": 93.4},
        "michell_truss":     {"llm_s42": 24.8,  "llm_s123": 27.0,  "llm_s7": 28.6},
    }

    fig, axes = plt.subplots(2, 3, figsize=(10, 4.8),
                             gridspec_kw={"hspace": 0.06, "wspace": 0.04})

    for col, (fkey, seed_label) in enumerate(seeds):
        for row, suffix in enumerate(["density", "stress"]):
            ax = axes[row, col]
            img = load_or_placeholder(results, fkey, problem, f"best_{suffix}.png")
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(C_LLM)
                spine.set_linewidth(1.8)
            if row == 0:
                c = comp.get(problem, {}).get(fkey, "?")
                ax.set_title(f"{seed_label}   C={c}", fontsize=8.5,
                             color=C_LLM, fontweight="bold")
            if col == 0:
                ax.set_ylabel(["Density", "Stress"][row], fontsize=9)

    fig.suptitle(
        f"Seed sensitivity (LLM): {problem.replace('_', ' ')} — bimodal / high-CV case",
        fontsize=10, y=1.01, fontweight="bold")

    outpath = out / f"seed_sensitivity_{problem}.png"
    fig.savefig(outpath, dpi=DPI_SAVE, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {outpath}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Compose paper figures from IterSIMP-σ result folders")
    ap.add_argument("--results", default=r"C:\AI\LLM4\results",
                    help="Root results directory (default: C:\\AI\\LLM4\\results)")
    ap.add_argument("--out", default=r"C:\AI\LLM4\paper_figures",
                    help="Output directory for composed figures")

    # Which figures to generate
    ap.add_argument("--fig6",   action="store_true", help="Generate Fig 6 (seed mechanism)")
    ap.add_argument("--fig7",   action="store_true", help="Generate Fig 7 (case study)")
    ap.add_argument("--fig8",   action="store_true", help="Generate Fig 8 (step gallery)")
    ap.add_argument("--grid",   action="store_true", help="Generate all-best grid")
    ap.add_argument("--seeds",  action="store_true", help="Generate seed sensitivity panels")
    ap.add_argument("--all",    action="store_true", help="Generate ALL figures above")

    # Per-figure overrides
    ap.add_argument("--fig6-problem", default="cantilever_two_holes",
                    help="Problem for Fig 6 (default: cantilever_two_holes)")
    ap.add_argument("--fig7-problem", default="michell_truss",
                    help="Problem for Fig 7 (default: michell_truss)")
    ap.add_argument("--fig8-problem", default="l_bracket",
                    help="Problem for Fig 8 step gallery (default: l_bracket)")
    ap.add_argument("--fig8-condition", default="llm_s42",
                    choices=list(FOLDERS.keys()),
                    help="Condition for Fig 8 (default: llm_s42)")
    ap.add_argument("--fig8-steps", type=int, default=5,
                    help="Max steps to show in Fig 8 (default: 5)")

    args = ap.parse_args()

    results = Path(args.results)
    out     = Path(args.out)

    if not results.exists():
        sys.exit(f"Results directory not found: {results}\n"
                 f"Use --results to specify the correct path.")

    out.mkdir(parents=True, exist_ok=True)
    print(f"Results dir : {results}")
    print(f"Output dir  : {out}")
    print()

    # Verify folders exist and warn about missing ones
    print("Checking result folders:")
    for key, folder in FOLDERS.items():
        p = results / folder
        status = "✓" if p.exists() else "✗ MISSING"
        print(f"  [{status:8s}] {key:12s} → {folder}")
    print()

    do_all = args.all or not any([args.fig6, args.fig7, args.fig8, args.grid, args.seeds])

    if do_all or args.fig6:
        make_fig6(results, args.fig6_problem, out)

    if do_all or args.fig7:
        make_fig7(results, args.fig7_problem, out)

    if do_all or args.fig8:
        make_fig8_step_gallery(results, args.fig8_problem, args.fig8_condition,
                               out, max_steps=args.fig8_steps)
        # Also generate for rule condition for comparison
        make_fig8_step_gallery(results, args.fig8_problem, "rule_s42",
                               out, max_steps=args.fig8_steps)

    if do_all or args.grid:
        make_all_best_grid(results, out)

    if do_all or args.seeds:
        for prob in ["mbb_beam", "cantilever_15pct", "michell_truss"]:
            make_seed_sensitivity(results, prob, out)

    print(f"\nDone. All figures saved to: {out}")
    print("\nQuick usage examples:")
    print(f"  python compose_paper_figures.py --fig6 --fig7          # just figs 6+7")
    print(f"  python compose_paper_figures.py --grid                  # all-best grid")
    print(f"  python compose_paper_figures.py --fig6-problem l_bracket # different problem for fig6")
    print(f"  python compose_paper_figures.py --fig8 --fig8-problem portal_frame")
    print(f"  python compose_paper_figures.py --all                   # everything")


if __name__ == "__main__":
    main()
