"""
compose_paper_figures_v2.py  —  legacy figure composer for Paper 4
===================================================================
This scratchpad is retained for historical reference only.  The
canonical current figure generators for the submission are
regenerate_composite_postfix.py and regenerate_fig3.py.

Run (legacy only):
    pip install Pillow matplotlib
    python compose_paper_figures_v2.py --fig11
"""

from utf8_console import ensure_utf8_stdout

ensure_utf8_stdout()

import argparse
import sys
from pathlib import Path
from typing import Optional

try:
    from PIL import Image
except ImportError:
    sys.exit("Missing: pip install Pillow")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
except ImportError:
    sys.exit("Missing: pip install matplotlib")

import numpy as np

# ── Folder registry ───────────────────────────────────────────────────────────
FOLDERS = {
    "v1":        "20260331_121353_llm_stress_2d_si120",
    "llm_s42":   "20260331_105424_llm_stress_p50_si120_rep1s42",
    "llm_s123":  "20260331_111418_llm_stress_p50_si120_rep2s123",
    "llm_s7":    "20260331_113454_llm_stress_p50_si120_rep3s7",
    "rule_s42":  "20260331_105459_nollm_stress_p50_si120_rep1s42",
    "rule_s123": "20260331_111146_nollm_stress_p50_si120_rep2s123",
    "rule_s7":   "20260331_112748_nollm_stress_p50_si120_rep3s7",
    "llm_3d":       "postfix/llm_3d/20260413_162915_llm_stress_p60_si120_rep1s42",
    "rule_3d":      "postfix/rule_3d/20260413_161523_nollm_stress_p60_si120_rep1s42",
    "bridge_3d_llm":"postfix/bridge_3d_llm/20260414_132620_llm_stress_p60_si120_rep1s42",
}

ALL_2D_PROBLEMS = [
    "bridge_sparse", "bridge_with_hole", "cantilever_two_holes",
    "cantilever_15pct", "asymmetric_low_vf", "frame_structure",
    "l_bracket", "t_bracket", "simply_supported_beam", "portal_frame",
    "mbb_asymmetric", "deep_beam", "michell_truss", "cantilever_basic",
    "mbb_beam", "dual_load",
]

plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      9,
    "axes.titlesize": 9,
    "figure.dpi":     150,
})

C_LLM  = "#185FA5"
C_RULE = "#888780"
C_V1   = "#EF9F27"
DPI    = 300

# ── Image helpers ─────────────────────────────────────────────────────────────

def load_img(results: Path, fkey: str, prob: str, fname: str) -> Optional[np.ndarray]:
    p = results / FOLDERS.get(fkey, fkey) / prob / fname
    if not p.exists():
        print(f"  [WARN] missing: {p}")
        return None
    return np.array(Image.open(p).convert("RGB"))

def placeholder(h=200, w=320) -> np.ndarray:
    return np.full((h, w, 3), 225, dtype=np.uint8)

def get_img(results, fkey, prob, fname):
    img = load_img(results, fkey, prob, fname)
    return img if img is not None else placeholder()

def label_ax(ax, text, color="#D35400", fontsize=9, loc="upper left"):
    """Adds highly visible red/orange text on a white bounding box."""
    x  = 0.02 if "left"  in loc else 0.98
    ha = "left" if "left" in loc else "right"
    y  = 0.97 if "upper" in loc else 0.03
    va = "top"  if "upper" in loc else "bottom"
    ax.text(x, y, text, transform=ax.transAxes, color=color,
            fontsize=fontsize, fontweight="bold", ha=ha, va=va,
            bbox=dict(facecolor="white", alpha=0.9, pad=3, edgecolor=color, linewidth=1.2))

def spine_color(ax, color, lw=2.0):
    for sp in ax.spines.values():
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)

def no_ticks(ax):
    ax.set_xticks([]); ax.set_yticks([])

# ── Fig 6: Seed mechanism (v1 frozen vs v2 soft-seed) ────────────────────────

def make_fig6(results: Path, problem: str, out: Path):
    print(f"\n[Fig 6] Seed mechanism — {problem}")
    COMP = {"v1": 115.4, "v2": 96.7}
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2),
                             gridspec_kw={"hspace": 0.04, "wspace": 0.04})
    cells = {(0,0):("v1","best_density.png"), (0,1):("llm_s42","best_density.png"),
             (1,0):("v1","best_stress.png"),  (1,1):("llm_s42","best_stress.png")}
    col_colors = [C_V1, C_LLM]
    row_labels  = ["Density field", "von Mises stress"]
    col_labels  = ["v1-LLM  (frozen solid seed)", "v2-LLM  (soft density seed, ours)"]
    for (row, col), (fkey, fname) in cells.items():
        ax = axes[row, col]
        ax.imshow(get_img(results, fkey, problem, fname), aspect="auto")
        no_ticks(ax)
        spine_color(ax, col_colors[col], lw=2.5)
        if col == 0:
            ax.set_ylabel(row_labels[row], fontsize=9, labelpad=6)
    for col, (lbl, color) in enumerate(zip(col_labels, col_colors)):
        # Condition label as ylabel on first col, or annotate top
        ax = axes[0, col]
        ax.annotate(lbl, xy=(0.5, 1.0), xycoords="axes fraction",
                    xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9.5,
                    fontweight="bold", color=color, annotation_clip=False)
        comp = COMP["v1"] if col == 0 else COMP["v2"]
        label_ax(ax, f"C = {comp}", fontsize=8.5)
    p = out / "fig6_seed_mechanism.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {p}")


# ── Fig 7: Case study (Rule vs LLM, one problem) ─────────────────────────────

def make_fig7(results: Path, problem: str, out: Path, llm_c=26.05, rule_c=29.64):
    print(f"\n[Fig 7] Case study — {problem}")
    cells = {(0,0):("rule_s42","best_density.png"),(0,1):("llm_s42","best_density.png"),
             (1,0):("rule_s42","best_stress.png"), (1,1):("llm_s42","best_stress.png")}
    col_colors = [C_RULE, C_LLM]
    col_labels  = ["Rule-based", "LLM (IterSIMP-σ, ours)"]
    row_labels  = ["Density field", "von Mises stress"]
    comp_vals   = [rule_c, llm_c]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2),
                             gridspec_kw={"hspace": 0.04, "wspace": 0.04})
    for (row, col), (fkey, fname) in cells.items():
        ax = axes[row, col]
        ax.imshow(get_img(results, fkey, problem, fname), aspect="auto")
        no_ticks(ax)
        spine_color(ax, col_colors[col], lw=2.5)
        if col == 0:
            ax.set_ylabel(row_labels[row], fontsize=9, labelpad=6)
    for col, (lbl, color, comp) in enumerate(zip(col_labels, col_colors, comp_vals)):
        ax = axes[0, col]
        ax.annotate(lbl, xy=(0.5, 1.0), xycoords="axes fraction",
                    xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9.5,
                    fontweight="bold", color=color, annotation_clip=False)
        label_ax(ax, f"C = {comp:.2f}", fontsize=8.5)
    p = out / "fig7_case_study.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {p}")


# ── Fig 8: Step gallery ───────────────────────────────────────────────────────

def make_fig8_step_gallery(results: Path, problem: str, folder_key: str,
                           out: Path, max_steps: int = 5):
    print(f"\n[Fig 8] Step gallery — {folder_key}/{problem}")
    base = results / FOLDERS.get(folder_key, folder_key) / problem
    if not base.exists():
        print(f"  [SKIP] {base}"); return
    steps = sorted([int(f.name[4:6]) for f in base.glob("step??_density.png")])[:max_steps]
    if not steps:
        print(f"  [SKIP] no steps in {base}"); return
    n_cols = len(steps) + 1
    fig, axes = plt.subplots(2, n_cols, figsize=(2.6*n_cols, 4.8),
                             gridspec_kw={"hspace": 0.04, "wspace": 0.03})
    color = C_LLM if "llm" in folder_key else C_RULE
    for s_idx, step in enumerate(steps):
        for row, suffix in enumerate(["density", "stress"]):
            ax = axes[row, s_idx]
            ax.imshow(get_img(results, folder_key, problem,
                              f"step{step:02d}_{suffix}.png"), aspect="auto")
            no_ticks(ax)
            # Step number label directly on image
            if row == 0:
                label_ax(ax, f"Step {step}", fontsize=8, loc="upper right")
            if s_idx == 0:
                ax.set_ylabel(["Density", "Stress"][row], fontsize=9)
            spine_color(ax, "#cccccc", lw=1)
    for row, suffix in enumerate(["density", "stress"]):
        ax = axes[row, -1]
        ax.imshow(get_img(results, folder_key, problem, f"best_{suffix}.png"),
                  aspect="auto")
        no_ticks(ax)
        spine_color(ax, color, lw=2.5)
        if row == 0:
            label_ax(ax, "Best", fontsize=8, loc="upper right")
    p = out / f"fig8_step_gallery_{problem}_{folder_key}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {p}")


# ── Fig 9: Seed sensitivity — HORIZONTAL (original layout) ───────────────────
#
# Layout per problem: 2 rows × 3 cols
#   row 0: density   for seed42 | seed123 | seed7
#   row 1: stress    for seed42 | seed123 | seed7
#
# Three separate PNGs (one per problem) — tex stacks them as subfigures.

SEED_COMPLIANCE = {
    "mbb_beam":         {"llm_s42": 36.7,  "llm_s123": 154.7, "llm_s7": 154.7},
    "cantilever_15pct": {"llm_s42": 105.83, "llm_s123": 95.18, "llm_s7": 98.02},
    "michell_truss":    {"llm_s42": 29.80,  "llm_s123": 26.25, "llm_s7": 22.08},
}

def make_seed_panel(results: Path, problem: str, out: Path):
    """
    Horizontal 2×3 panel (row=density/stress, col=seed42/123/7).
    No figure-level title — tex caption handles it.
    """
    print(f"\n[Fig 9] Seed panel — {problem}")
    seeds = [("llm_s42","Seed 42"), ("llm_s123","Seed 123"), ("llm_s7","Seed 7")]
    comps = SEED_COMPLIANCE.get(problem, {})

    fig, axes = plt.subplots(2, 3, figsize=(11, 4.2),
                             gridspec_kw={"hspace": 0.04, "wspace": 0.04})

    for col, (fkey, seed_label) in enumerate(seeds):
        comp = comps.get(fkey, "?")
        for row, suffix in enumerate(["density", "stress"]):
            ax = axes[row, col]
            ax.imshow(get_img(results, fkey, problem, f"best_{suffix}.png"),
                      aspect="auto")
            no_ticks(ax)
            spine_color(ax, C_LLM, lw=1.8)
            # Seed + compliance label on density row only, top-left
            if row == 0:
                label_ax(ax, f"{seed_label}  C={comp}", fontsize=8.5, loc="upper left")
            if col == 0:
                ax.set_ylabel(["Density", "Stress"][row], fontsize=9)

    outpath = out / f"seed_sensitivity_{problem}.png"
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {outpath}")


# ── Fig 10: 3D isosurface gallery ────────────────────────────────────────────

D3_ALL = [
    # (problem, llm_C_mean, rule_C_mean, delta_pct, winner)
    # delta = (C_rule - C_LLM) / C_rule * 100  — positive means LLM better (matches Table 6)
    # LLM images for bridge_3d come from "bridge_3d_llm" key (postfix corrected run)
    ("cantilever_3d",  4.884,  5.916, +17.4, "LLM"),
    ("mbb_3d",        30.431, 38.349, +20.7, "LLM"),
    ("bridge_3d",      3.058,  3.201,  +4.4, "LLM"),
    ("michell_3d",     3.341,  4.400, +24.1, "LLM"),
    ("l_bracket_3d",  11.859, 11.859,   0.0, "Tie"),
    ("torsion_3d",     4.887,  4.887,   0.0, "Tie"),
]


def _find_3d_img(results: Path, fkey: str, prob: str,
                 img_type: str) -> Optional[np.ndarray]:
    folder = results / FOLDERS.get(fkey, fkey) / prob
    direct = folder / f"{img_type}.png"
    if direct.exists():
        return np.array(Image.open(direct).convert("RGB"))
    if "best_3d_" in img_type:
        suffix = img_type.replace("best_3d_", "")
        for step in range(1, 6):
            p = folder / f"step{step:02d}_3d_{suffix}.png"
            if p.exists():
                return np.array(Image.open(p).convert("RGB"))
    for fallback in ["best_density.png", "best_stress.png"]:
        p = folder / fallback
        if p.exists():
            print(f"  [FALLBACK] {fkey}/{prob}/{img_type} → {fallback}")
            return np.array(Image.open(p).convert("RGB"))
    print(f"  [WARN] no image: {fkey}/{prob}/{img_type}")
    return None


def _fix_iso_bg(img: np.ndarray) -> np.ndarray:
    """Replace isosurface background using corner-pixel colour detection."""
    h, w = img.shape[:2]
    corners = [img[0,0], img[0,-1], img[-1,0], img[-1,-1]]
    bg = np.median(corners, axis=0).astype(np.uint8)
    mask = np.all(np.abs(img.astype(int) - bg.astype(int)) < 25, axis=2)
    img = img.copy()
    img[mask] = [255, 255, 255]
    return img


def make_fig10_3d_gallery(results: Path, out: Path):
    """
    Fig 10: 3D gallery — ALL 6 problems.
    6 rows × 4 cols:
    col 0: LLM iso  col 1: LLM stress  col 2: Rule iso  col 3: Rule stress
    """
    print("\n[Fig 10] 3D gallery — all 6 problems (iso + stress)")
    W = [1.0, 1.0, 1.0, 1.0]
    col_labels = ["LLM — isosurface (ρ=0.5)",
                  "LLM — von Mises stress",
                  "Rule — isosurface (ρ=0.5)",
                  "Rule — von Mises stress"]
    col_colors = [C_LLM, C_LLM, C_RULE, C_RULE]

    fig = plt.figure(figsize=(14, 3.2 * len(D3_ALL)), facecolor="white")
    gs  = gridspec.GridSpec(len(D3_ALL), 4, figure=fig,
                            hspace=0.06, wspace=0.04, width_ratios=W)

    for row, (prob, llm_c, rule_c, delta, winner) in enumerate(D3_ALL):
        llm_key = "bridge_3d_llm" if prob == "bridge_3d" else "llm_3d"
        specs = [(llm_key,"best_3d_iso"), (llm_key,"best_stress"),
                 ("rule_3d","best_3d_iso"),("rule_3d","best_stress")]
        borders = [C_LLM, C_LLM, C_RULE, C_RULE]
        lw = 2.2 if winner != "Tie" else 1.2

        for col, ((fkey, itype), border) in enumerate(zip(specs, borders)):
            ax = fig.add_subplot(gs[row, col])
            ax.set_facecolor("white")
            img = _find_3d_img(results, fkey, prob, itype)
            if img is not None:
                if "iso" in itype:
                    img = _fix_iso_bg(img)
                ax.imshow(img, aspect="auto")
            else:
                ax.imshow(placeholder(300, 400), aspect="auto")
            no_ticks(ax)
            spine_color(ax, border, lw=lw)

            # Column headers on first row only
            if row == 0:
                ax.annotate(col_labels[col], xy=(0.5, 1.0),
                            xycoords="axes fraction", xytext=(0, 6),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=8.5, fontweight="bold", color=col_colors[col],
                            annotation_clip=False)

        # Row label
        win_color = C_LLM if winner == "LLM" else (C_RULE if winner == "Rule" else "#777")
        delta_str = f"Δ = {delta:+.1f}%" if delta != 0 else "Tie"
        winner_str = f"({winner})" if winner != "Tie" else "(Tie)"
        fig.axes[row * 4].set_ylabel(
            f"{prob.replace('_',' ')}\n{delta_str}  {winner_str}",
            fontsize=9, fontweight="bold", color=win_color, labelpad=8)

    p = out / "fig10_3d_gallery.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {p}")


def make_fig10_3d_slices(results: Path, out: Path):
    """
    6 rows (all 3D problems) × 4 cols:
    col 0: LLM slices  col 1: LLM stress  col 2: Rule slices  col 3: Rule stress
    Width ratios: slices=1.9, stress=1.0
    No figure title.
    """
    print("\n[Fig 10b] 3D slices — all 6 problems (density + slices)")
    W = [1.0, 1.9, 1.0, 1.9]
    col_labels = ["LLM — best density",
                  "LLM — density slices (X/Y/Z mid-planes)",
                  "Rule — best density",
                  "Rule — density slices (X/Y/Z mid-planes)"]
    col_colors = [C_LLM, C_LLM, C_RULE, C_RULE]

    fig = plt.figure(figsize=(15, 2.9 * len(D3_ALL)), facecolor="white")
    gs  = gridspec.GridSpec(len(D3_ALL), 4, figure=fig,
                            hspace=0.04, wspace=0.04, width_ratios=W)

    for row, (prob, llm_c, rule_c, delta, winner) in enumerate(D3_ALL):
        llm_key = "bridge_3d_llm" if prob == "bridge_3d" else "llm_3d"
        specs   = [(llm_key,"best_density"), (llm_key,"best_3d_slices"),
                   ("rule_3d","best_density"),("rule_3d","best_3d_slices")]
        borders = [C_LLM, C_LLM, C_RULE, C_RULE]
        lw = 2.2 if winner != "Tie" else 1.2

        for col, ((fkey, itype), border) in enumerate(zip(specs, borders)):
            ax = fig.add_subplot(gs[row, col])
            ax.set_facecolor("white")
            img = _find_3d_img(results, fkey, prob, itype)
            ax.imshow(img if img is not None else placeholder(200, 380), aspect="auto")
            no_ticks(ax)
            spine_color(ax, border, lw=lw)
            if row == 0:
                ax.annotate(col_labels[col], xy=(0.5, 1.0),
                            xycoords="axes fraction", xytext=(0, 5),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=8.5, fontweight="bold", color=col_colors[col],
                            annotation_clip=False)

        win_color = C_LLM if winner == "LLM" else (C_RULE if winner == "Rule" else "#777")
        delta_str = f"Δ={delta:+.1f}%" if delta != 0 else "Tie"
        fig.axes[row * 4].set_ylabel(
            f"{prob.replace('_',' ')}\nLLM={llm_c:.3f}  Rule={rule_c:.3f}\n{delta_str}",
            fontsize=8, color=win_color, fontweight="bold", labelpad=6)

    p = out / "fig10b_3d_slices_all.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {p}")


# ── Fig 11: Per-problem compliance across all pct levels ─────────────────────
#
# Data from extract_results.py / all.txt logs.
# Each subplot = one problem; x-axis = pct level; two lines = LLM vs Rule.
# Sorted by q=50 LLM improvement (largest first).
# Problems that tie at all pct levels shown with lighter style.

# Per-problem compliance at each pct level — read from logs
# Format: {problem: {pct: (llm_C, rule_C)}}
CROSS_PCT_DATA = {
    # ── LLM wins at q=50 ────────────────────────────────────────────────────
    "l_bracket": {
        40: (93.99, 93.99), 45: (93.99, 93.99), 50: (13.09, 93.99),
        55: (13.09, 93.99), 60: (93.99, 93.99), 70: (93.99, 93.99),
    },
    "frame_structure": {
        40: (7.30, 17.99), 45: (7.30, 17.99), 50: (7.30, 17.99),
        55: (6.64, 17.97), 60: (7.13, 17.94), 70: (6.64, 17.94),
    },
    "portal_frame": {
        40: (62.63, 81.55), 45: (62.63, 81.55), 50: (48.08, 81.55),
        55: (48.08, 81.55), 60: (62.63, 81.55), 70: (81.55, 81.55),
    },
    "cantilever_15pct": {
        40: (101.20, 138.48), 45: (101.20, 138.48), 50: (101.20, 138.48),
        55: (93.38, 138.48),  60: (100.77, 138.48), 70: (94.77, 94.77),
    },
    "mbb_beam": {
        40: (154.18, 154.18), 45: (154.18, 154.18), 50: (115.39, 154.18),
        55: (115.39, 154.18), 60: (154.18, 154.18), 70: (278.52, 278.52),
    },
    "cantilever_two_holes": {
        40: (96.55, 117.19), 45: (96.55, 117.19), 50: (96.55, 117.19),
        55: (96.55, 117.19), 60: (96.55, 117.19), 70: (94.77, 94.77),
    },
    "bridge_sparse": {
        40: (253.38, 293.40), 45: (253.38, 293.40), 50: (253.38, 293.40),
        55: (253.38, 293.40), 60: (253.38, 293.40), 70: (253.38, 293.40),
    },
    "asymmetric_low_vf": {
        40: (165.25, 185.78), 45: (165.25, 185.78), 50: (165.25, 185.78),
        55: (165.25, 185.78), 60: (164.05, 185.78), 70: (165.25, 185.78),
    },
    "michell_truss": {
        40: (26.05, 29.64), 45: (26.05, 29.64), 50: (26.05, 29.64),
        55: (23.07, 29.64), 60: (24.78, 29.64), 70: (38.39, 38.39),
    },
    "bridge_with_hole": {
        40: (232.24, 251.08), 45: (232.24, 251.08), 50: (232.24, 251.08),
        55: (220.99, 251.08), 60: (229.47, 250.83), 70: (232.24, 251.08),
    },
    # ── Ties at q=50 ────────────────────────────────────────────────────────
    "dual_load": {
        40: (273.71, 291.02), 45: (273.71, 291.02), 50: (273.71, 291.02),
        55: (277.54, 291.05), 60: (277.54, 291.02), 70: (560.76, 560.76),
    },
    "t_bracket": {
        40: (11.59, 11.95), 45: (11.59, 11.95), 50: (11.59, 11.95),
        55: (11.59, 11.95), 60: (11.59, 11.95), 70: (11.59, 11.95),
    },
    "mbb_asymmetric": {
        40: (114.46, 114.30), 45: (114.46, 114.30), 50: (114.46, 114.30),
        55: (114.18, 114.30), 60: (114.18, 114.30), 70: (170.72, 170.72),
    },
    "cantilever_basic": {
        40: (94.77, 94.77), 45: (94.77, 94.77), 50: (94.77, 94.77),
        55: (94.77, 94.77), 60: (94.77, 94.77), 70: (94.77, 94.77),
    },
    "deep_beam": {
        40: (35.08, 35.08), 45: (35.08, 35.08), 50: (35.08, 35.08),
        55: (35.08, 35.08), 60: (35.08, 35.08), 70: (35.08, 35.08),
    },
    "simply_supported_beam": {
        40: (66.26, 66.26), 45: (66.26, 66.26), 50: (66.26, 66.26),
        55: (66.26, 66.26), 60: (66.26, 66.26), 70: (66.26, 66.26),
    },
}

DELTA_PCT50 = {
    "l_bracket": 86.1, "frame_structure": 59.4, "portal_frame": 41.0,
    "cantilever_15pct": 26.9, "mbb_beam": 25.2, "cantilever_two_holes": 17.6,
    "bridge_sparse": 13.6, "asymmetric_low_vf": 11.0, "michell_truss": 9.6,
    "bridge_with_hole": 7.5, "dual_load": 5.9, "t_bracket": 3.0,
    "mbb_asymmetric": 0.1, "cantilever_basic": 0.0,
    "deep_beam": 0.0, "simply_supported_beam": 0.0,
}

PROB_LABEL = {
    "l_bracket": "l-bracket", "frame_structure": "frame", "portal_frame": "portal frame",
    "cantilever_15pct": "cant. 15%", "mbb_beam": "MBB beam",
    "cantilever_two_holes": "cant. 2-holes", "bridge_sparse": "bridge",
    "asymmetric_low_vf": "asym. low-vf", "michell_truss": "Michell truss",
    "bridge_with_hole": "bridge+hole", "dual_load": "dual load",
    "t_bracket": "t-bracket", "mbb_asymmetric": "MBB asym.",
    "cantilever_basic": "cant. basic", "deep_beam": "deep beam",
    "simply_supported_beam": "simply supp.",
}

def make_fig11_cross_pct(out: Path):
    """
    Fig 11 — Per-problem LLM vs Rule compliance across all 6 pct levels.
    4×4 grid of subplots, sorted by q=50 improvement descending.
    Sweet-spot column (q=50) highlighted with a vertical band.
    No figure-level title.
    """
    print("\n[Fig 11] Cross-pct per-problem comparison")

    pcts   = [40, 45, 50, 55, 60, 70]
    sigmas = [110.4, 112.8, 120.3, 148.5, 213.3, 272.7]
    x      = list(range(len(pcts)))

    # Sort problems by q=50 improvement
    probs = sorted(ALL_2D_PROBLEMS, key=lambda p: -DELTA_PCT50.get(p, 0))

    n_cols, n_rows = 4, 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 11),
                             gridspec_kw={"hspace": 0.45, "wspace": 0.35})
    axes = axes.flatten()

    for idx, prob in enumerate(probs):
        ax = axes[idx]
        data = CROSS_PCT_DATA.get(prob, {})
        llm_vals  = [data.get(p, (None, None))[0] for p in pcts]
        rule_vals = [data.get(p, (None, None))[1] for p in pcts]

        is_win = DELTA_PCT50.get(prob, 0) >= 5

        # Highlight sweet-spot column (q=50, index 2)
        ax.axvspan(1.5, 2.5, color=C_LLM, alpha=0.06, zorder=0)

        # Plot LLM and Rule lines
        lw = 1.6 if is_win else 1.1
        alpha = 1.0 if is_win else 0.6
        ax.plot(x, llm_vals,  "o-", color=C_LLM,  lw=lw, ms=4, alpha=alpha,
                label="LLM", markerfacecolor="white", markeredgewidth=1.2)
        ax.plot(x, rule_vals, "s--", color=C_RULE, lw=lw, ms=4, alpha=alpha,
                label="Rule", markerfacecolor="white", markeredgewidth=1.2)

        # Fill the gap where LLM < Rule
        ax.fill_between(x, llm_vals, rule_vals,
                        where=[l < r for l, r in zip(llm_vals, rule_vals)],
                        alpha=0.12, color=C_LLM, zorder=1)
        ax.fill_between(x, llm_vals, rule_vals,
                        where=[l > r for l, r in zip(llm_vals, rule_vals)],
                        alpha=0.10, color=C_RULE, zorder=1)

        delta = DELTA_PCT50.get(prob, 0)
        delta_str = f"−{delta:.1f}%" if delta >= 5 else ("tie" if delta < 1 else f"−{delta:.1f}%")
        title_color = C_LLM if delta >= 5 else "#666"
        ax.set_title(f"{PROB_LABEL.get(prob, prob)}  [{delta_str}]",
                     fontsize=8.5, color=title_color,
                     fontweight="bold" if is_win else "normal", pad=3)

        ax.set_xticks(x)
        ax.set_xticklabels([f"{p}" for p in pcts], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlabel("Calibration percentile", fontsize=7, labelpad=2)
        ax.set_ylabel("Best compliance", fontsize=7, labelpad=3)
        ax.grid(True, alpha=0.2, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Shared legend in last panel if any space
    handles = [
        plt.Line2D([0],[0], color=C_LLM,  marker="o", lw=1.5, ms=4,
                   markerfacecolor="white", label="LLM (IterSIMP-σ)"),
        plt.Line2D([0],[0], color=C_RULE, marker="s", lw=1.5, ms=4,
                   markerfacecolor="white", linestyle="--", label="Rule-based"),
    ]
    fig.legend(handles=handles, loc="lower right",
               bbox_to_anchor=(0.98, 0.01), fontsize=8.5, framealpha=0.9)

    # x-axis annotation below figure
    fig.text(0.5, -0.01,
             "σ_yield calibration percentiles  (40=110.4 · 45=112.8 · "
             "50=120.3 · 55=148.5 · 60=213.3 · 70=272.7)",
             ha="center", fontsize=7.5, color="#666")

    p = out / "fig11_cross_pct.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {p}")


# ── All-best grid ─────────────────────────────────────────────────────────────

def make_all_best_grid(results: Path, out: Path):
    print("\n[Grid] All-best density grid")
    probs = sorted(ALL_2D_PROBLEMS, key=lambda p: -DELTA_PCT50.get(p,0))
    n_cols = 4
    n_blocks = (len(probs) + n_cols - 1) // n_cols
    fig = plt.figure(figsize=(n_cols*3.0, n_blocks*3.8))
    gs  = gridspec.GridSpec(n_blocks*2, n_cols, hspace=0.08, wspace=0.05, figure=fig)
    for idx, prob in enumerate(probs):
        br = idx // n_cols; col = idx % n_cols
        d = DELTA_PCT50.get(prob, 0)
        for ro, (fkey, color, lbl) in enumerate([("llm_s42",C_LLM,"LLM"),
                                                 ("rule_s42",C_RULE,"Rule")]):
            ax = fig.add_subplot(gs[br*2+ro, col])
            ax.imshow(get_img(results, fkey, prob, "best_density.png"), aspect="auto")
            no_ticks(ax)
            spine_color(ax, color, lw=1.8)
            label_ax(ax, lbl, fontsize=7)
            if ro == 0:
                ax.set_title(
                    f"{PROB_LABEL.get(prob,prob)}\n{'−'+str(d)+'%' if d>0 else 'tie'}",
                    fontsize=7, pad=3,
                    color="#D35400",
                    fontweight="bold")
    p = out / "all_best_grid.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {p}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=r"C:\AI\LLM4\results")
    ap.add_argument("--out",     default=r"C:\AI\LLM4\paper_figures")
    ap.add_argument("--fig6",    action="store_true")
    ap.add_argument("--fig7",    action="store_true")
    ap.add_argument("--fig8",    action="store_true")
    ap.add_argument("--fig10",   action="store_true")
    ap.add_argument("--fig11",   action="store_true", help="Cross-pct per-problem chart")
    ap.add_argument("--grid",    action="store_true")
    ap.add_argument("--seeds",   action="store_true")
    ap.add_argument("--all",     action="store_true")
    ap.add_argument("--fig6-problem",   default="cantilever_two_holes")
    ap.add_argument("--fig7-problem",   default="michell_truss")
    ap.add_argument("--fig8-problem",   default="l_bracket")
    ap.add_argument("--fig8-condition", default="llm_s42", choices=list(FOLDERS.keys()))
    ap.add_argument("--fig8-steps",     type=int, default=5)
    args = ap.parse_args()

    results = Path(args.results)
    out     = Path(args.out)

    if not results.exists():
        sys.exit(f"Results not found: {results}")
    out.mkdir(parents=True, exist_ok=True)

    print(f"Results : {results}\nOutput  : {out}\n")
    print("Folder check:")
    for k, v in FOLDERS.items():
        s = "✓" if (results/v).exists() else "✗ MISSING"
        print(f"  [{s:8s}] {k:12s} → {v}")
    print()

    do_all = args.all or not any(
        [args.fig6, args.fig7, args.fig8, args.fig10, args.fig11,
         args.grid, args.seeds])

    if do_all or args.fig6:
        make_fig6(results, args.fig6_problem, out)

    if do_all or args.fig7:
        make_fig7(results, args.fig7_problem, out)

    if do_all or args.fig8:
        make_fig8_step_gallery(results, args.fig8_problem,
                               args.fig8_condition, out, args.fig8_steps)
        make_fig8_step_gallery(results, args.fig8_problem,
                               "rule_s42", out, args.fig8_steps)

    if do_all or args.seeds:
        for prob in ["mbb_beam", "cantilever_15pct", "michell_truss"]:
            make_seed_panel(results, prob, out)

    if do_all or args.fig10:
        make_fig10_3d_gallery(results, out)
        make_fig10_3d_slices(results, out)

    if do_all or args.fig11:
        make_fig11_cross_pct(out)

    if do_all or args.grid:
        make_all_best_grid(results, out)

    print(f"\nDone → {out}")
    print("\nQuick examples:")
    print("  python compose_paper_figures_v2.py --fig11")
    print("  python regenerate_composite_postfix.py")
    print("  python regenerate_fig3.py")


if __name__ == "__main__":
    main()
