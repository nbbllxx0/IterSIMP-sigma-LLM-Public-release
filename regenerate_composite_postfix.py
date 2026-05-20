"""
regenerate_composite_postfix.py
--------------------------------
Recompose fig7, fig10, fig10b, all_best_grid, seed_sensitivity_*
from the post-fix three-seed runs under the configured results directory.

Unlike compose_paper_figures_v2.py (which hardcodes a flat FOLDERS map of
pre-fix paths) this script selects the correct rep directory per problem
from the split {llm_2d, llm_2d_rest, rule_2d, rule_2d_rest, llm_3d, rule_3d}
postfix layout.

All compliance annotations use the final_table4_agg.json three-seed means.
"""
import os
import json
import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Regenerate composite paper figures from post-fix results.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "postfix")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper_outputs")
    return parser.parse_args()


ARGS = parse_args()
BASE = ARGS.results_dir
OUT = ARGS.out_dir
OUT.mkdir(parents=True, exist_ok=True)

# ── Palette ──────────────────────────────────────────────────────────────────
C_LLM  = "#185FA5"
C_RULE = "#888780"
C_V1   = "#EF9F27"
DPI    = 300
plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      9,
    "axes.titlesize": 9,
    "figure.dpi":     150,
})

# ── Post-fix directory registry ──────────────────────────────────────────────
# Rep directories per condition.
REPS_2D = {
    ("llm", "42"):  {"main": BASE/"llm_2d/20260413_154658_llm_stress_p60_si120_rep1s42",
                     "rest": BASE/"llm_2d_rest/20260413_160421_llm_stress_p60_si120_rep1s42"},
    ("llm", "123"): {"main": BASE/"llm_2d/20260413_155100_llm_stress_p60_si120_rep2s123",
                     "rest": BASE/"llm_2d_rest/20260413_161117_llm_stress_p60_si120_rep2s123"},
    ("llm", "7"):   {"main": BASE/"llm_2d/20260413_155605_llm_stress_p60_si120_rep3s7",
                     "rest": BASE/"llm_2d_rest/20260413_161724_llm_stress_p60_si120_rep3s7"},
    ("rule", "42"): {"main": BASE/"rule_2d/20260413_154705_nollm_stress_p60_si120_rep1s42",
                     "rest": BASE/"rule_2d_rest/20260413_160429_nollm_stress_p60_si120_rep1s42"},
    ("rule", "123"):{"main": BASE/"rule_2d/20260413_154902_nollm_stress_p60_si120_rep2s123",
                     "rest": BASE/"rule_2d_rest/20260413_160813_nollm_stress_p60_si120_rep2s123"},
    ("rule", "7"):  {"main": BASE/"rule_2d/20260413_155112_nollm_stress_p60_si120_rep3s7",
                     "rest": BASE/"rule_2d_rest/20260413_161235_nollm_stress_p60_si120_rep3s7"},
}

REPS_3D = {
    ("llm",  "42"): BASE/"llm_3d/20260413_162915_llm_stress_p60_si120_rep1s42",
    ("rule", "42"): BASE/"rule_3d/20260413_161523_nollm_stress_p60_si120_rep1s42",
}

# Bridge_3d has a dedicated rerun bundle in the paper archive.
BRIDGE_3D_LLM_REP42 = BASE/"bridge_3d_llm/20260414_132620_llm_stress_p60_si120_rep1s42"

MAIN_PROBLEMS = {"bridge_with_hole", "cantilever_two_holes", "frame_structure",
                 "l_bracket", "portal_frame", "t_bracket"}

ALL_2D_PROBLEMS = [
    "bridge_sparse", "bridge_with_hole", "cantilever_two_holes",
    "cantilever_15pct", "asymmetric_low_vf", "frame_structure",
    "l_bracket", "t_bracket", "simply_supported_beam", "portal_frame",
    "mbb_asymmetric", "deep_beam", "michell_truss", "cantilever_basic",
    "mbb_beam", "dual_load",
]

def rep_dir_2d(cond: str, seed: str, problem: str) -> Path:
    slot = "main" if problem in MAIN_PROBLEMS else "rest"
    return REPS_2D[(cond, seed)][slot] / problem


def rep_dir_3d(cond: str, problem: str) -> Path:
    if cond == "llm" and problem == "bridge_3d":
        return BRIDGE_3D_LLM_REP42 / problem
    return REPS_3D[(cond, "42")] / problem


# ── Post-fix three-seed means ────────────────────────────────────────────────
# Fallback values are retained only so the script fails gracefully if the
# aggregate file is absent during local drafting. Normal paper regeneration
# overwrites this mapping from final_table4_agg.json immediately below.
COMP = {
    "bridge_with_hole":     (230.87, 250.82),
    "cantilever_two_holes": (115.17, 117.19),
    "frame_structure":      ( 17.61,  18.26),
    "l_bracket":            ( 93.92,  93.99),
    "portal_frame":         ( 89.81,  81.54),
    "t_bracket":            ( 11.88,  11.95),
    "asymmetric_low_vf":    (173.63, 185.77),
    "bridge_sparse":        (371.89, 293.40),
    "cantilever_15pct":     ( 99.68, 138.48),
    "cantilever_basic":     ( 94.76,  94.76),
    "deep_beam":            ( 35.08,  35.08),
    "dual_load":            (288.18, 291.13),
    "mbb_asymmetric":       (117.96, 114.30),
    "mbb_beam":             (154.49, 154.18),
    "michell_truss":        ( 26.05,  29.64),
    "simply_supported_beam":( 66.26,  66.26),
    # 3D
    "bridge_3d":            (  3.058,   3.201),
    "cantilever_3d":        (  4.884,   5.916),
    "l_bracket_3d":         ( 11.859,  11.859),
    "mbb_3d":               ( 30.431,  38.349),
    "michell_3d":           (  3.341,   4.400),
    "torsion_3d":           (  4.887,   4.887),
}

DELTA_PCT = {p: (rl - llm) / rl * 100 if rl else 0.0
             for p, (llm, rl) in COMP.items()}


def _load_compliance_means():
    path = BASE / "final_table4_agg.json"
    if not path.exists():
        print(f"  [WARN] using fallback compliance labels; missing {path}")
        return COMP
    data = json.load(open(path, encoding="utf-8"))["per_problem"]
    return {p: (float(rec["llm"]), float(rec["rule"])) for p, rec in data.items()}


COMP = _load_compliance_means()
DELTA_PCT = {p: (rl - llm) / rl * 100 if rl else 0.0
             for p, (llm, rl) in COMP.items()}

PROB_LABEL = {
    "l_bracket": "L-bracket", "frame_structure": "Central-void frame", "portal_frame": "Portal frame",
    "cantilever_15pct": "Low-volume cantilever", "mbb_beam": "MBB beam",
    "cantilever_two_holes": "Cantilever with two voids", "bridge_sparse": "Sparse bridge",
    "asymmetric_low_vf": "Asymmetric low-volume cantilever", "michell_truss": "Michell truss",
    "bridge_with_hole": "Bridge with circular void", "dual_load": "Dual-load cantilever",
    "t_bracket": "T-bracket", "mbb_asymmetric": "Asymmetric MBB beam",
    "cantilever_basic": "Basic cantilever", "deep_beam": "Deep beam",
    "simply_supported_beam": "Simply supported beam",
    "cantilever_3d": "3D cantilever", "mbb_3d": "3D MBB beam",
    "bridge_3d": "3D bridge", "l_bracket_3d": "3D L-bracket",
    "michell_3d": "3D Michell truss", "torsion_3d": "3D torsion block",
}

# ── Image helpers ────────────────────────────────────────────────────────────

def placeholder(h=200, w=320) -> np.ndarray:
    return np.full((h, w, 3), 225, dtype=np.uint8)


def load_rgb(p: Path) -> Optional[np.ndarray]:
    if not p.exists():
        print(f"  [WARN] missing: {p}")
        return None
    return np.array(Image.open(p).convert("RGB"))


def label_ax(ax, text, color="#D35400", fontsize=9, loc="upper left"):
    x = 0.02 if "left" in loc else 0.98
    ha = "left" if "left" in loc else "right"
    y = 0.97 if "upper" in loc else 0.03
    va = "top" if "upper" in loc else "bottom"
    ax.text(x, y, text, transform=ax.transAxes, color=color,
            fontsize=fontsize, fontweight="bold", ha=ha, va=va,
            bbox=dict(facecolor="white", alpha=0.9, pad=3,
                      edgecolor=color, linewidth=1.2))


def spine_color(ax, color, lw=2.0):
    for sp in ax.spines.values():
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)


def no_ticks(ax):
    ax.set_xticks([]); ax.set_yticks([])


def _fix_iso_bg(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    corners = [img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]]
    bg = np.median(corners, axis=0).astype(np.uint8)
    mask = np.all(np.abs(img.astype(int) - bg.astype(int)) < 25, axis=2)
    img = img.copy()
    img[mask] = [255, 255, 255]
    return img


# ── Fig 7: michell_truss case study ──────────────────────────────────────────

def make_fig7(problem: str = "michell_truss"):
    print(f"\n[Fig 7] Case study - {problem}")
    llm_dir  = rep_dir_2d("llm",  "42", problem)
    rule_dir = rep_dir_2d("rule", "42", problem)
    llm_c, rule_c = COMP[problem]

    cells = {(0, 0): rule_dir/"best_density.png",
             (0, 1): llm_dir/"best_density.png",
             (1, 0): rule_dir/"best_stress.png",
             (1, 1): llm_dir/"best_stress.png"}
    col_colors = [C_RULE, C_LLM]
    col_labels = ["Rule-based", "LLM-controlled IterSIMP-$\\sigma$"]
    row_labels = ["Density field", "von Mises stress"]
    comp_vals  = [rule_c, llm_c]

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2),
                             gridspec_kw={"hspace": 0.04, "wspace": 0.04})
    for (row, col), path in cells.items():
        ax = axes[row, col]
        img = load_rgb(path)
        ax.imshow(img if img is not None else placeholder(), aspect="auto")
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
        label_ax(ax, f"Mean retained compliance = {comp:.2f}", fontsize=8.5)

    p = OUT / "fig7_case_study.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {p}")


def make_fig6(problem: str = "cantilever_two_holes"):
    print(f"\n[Fig 6] Seed mechanism - {problem}")
    summary = json.load(open(BASE / "v1_ablation_agg.json"))
    if problem not in summary:
        raise KeyError(f"{problem} not found in v1_ablation_agg.json")

    v1_root = next((p for p in (BASE / "v1_ablation").glob("*_v1_rep1s42")), None)
    if v1_root is None:
        raise FileNotFoundError("Could not locate current v1 rep1s42 directory")

    v1_dir = v1_root / problem
    v2_dir = rep_dir_2d("llm", "42", problem)

    comp_vals = [summary[problem]["v1_mean"], summary[problem]["v2_mean"]]
    cells = {(0, 0): v1_dir / "best_density.png",
             (0, 1): v2_dir / "best_density.png",
             (1, 0): v1_dir / "best_stress.png",
             (1, 1): v2_dir / "best_stress.png"}
    col_colors = [C_V1, C_LLM]
    col_labels = ["Passive-solid LLM", "Soft-seed LLM"]
    row_labels = ["Density field", "von Mises stress"]

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2),
                             gridspec_kw={"hspace": 0.04, "wspace": 0.04})
    for (row, col), path in cells.items():
        ax = axes[row, col]
        img = load_rgb(path)
        ax.imshow(img if img is not None else placeholder(), aspect="auto")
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
        label_ax(ax, f"Mean retained compliance = {comp:.2f}", fontsize=8.5)

    p = OUT / "fig6_seed_mechanism.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {p}")


# All-best grids: 16 2D problems (density, LLM over Rule per problem)

def _make_density_grid(probs, out_name, title, n_cols=2):
    n_blocks = (len(probs) + n_cols - 1) // n_cols
    fig_w = 9.0 if n_cols <= 2 else 11.8
    fig = plt.figure(figsize=(fig_w, max(3.8, n_blocks * 3.55)), facecolor="white")
    top = 0.84 if n_blocks == 1 else 0.92
    title_size = 10 if n_blocks == 1 else 11
    fig.suptitle(title, fontsize=title_size, fontweight="bold", y=0.985)
    gs = gridspec.GridSpec(n_blocks * 2, n_cols,
                           hspace=0.54, wspace=0.18, figure=fig,
                           top=top, bottom=0.03)
    for idx, prob in enumerate(probs):
        br = idx // n_cols
        col = idx % n_cols
        d = DELTA_PCT.get(prob, 0)
        if d > 3:
            tag = f"LLM lower by {d:.1f}%"
            tag_color = C_LLM
        elif d < -3:
            tag = f"Rule lower by {-d:.1f}%"
            tag_color = C_RULE
        else:
            tag = "practical tie"
            tag_color = "#555555"
        for ro, (cond, color, lbl) in enumerate([("llm", C_LLM, "LLM"),
                                                 ("rule", C_RULE, "Rule-based")]):
            ax = fig.add_subplot(gs[br * 2 + ro, col])
            img = load_rgb(rep_dir_2d(cond, "42", prob) / "best_density.png")
            ax.imshow(img if img is not None else placeholder(), aspect="auto")
            no_ticks(ax)
            spine_color(ax, color, lw=1.8)
            label_ax(ax, lbl, fontsize=7.5)
            if ro == 0:
                ax.set_title(f"{PROB_LABEL.get(prob, prob)}\n{tag}",
                             fontsize=7.4 if n_cols > 2 else 7.8,
                             pad=5, color=tag_color,
                             fontweight="bold")
    p = OUT / out_name
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved -> {p}")


def make_all_best_grid():
    print("\n[Grid] Split density grids - 16 2D problems")
    probs = sorted(ALL_2D_PROBLEMS, key=lambda p: -DELTA_PCT.get(p, 0))
    wins = [p for p in probs if DELTA_PCT.get(p, 0) > 3]
    practical_ties = [p for p in probs if p not in wins and abs(DELTA_PCT.get(p, 0)) <= 3]
    rule_favouring = [p for p in probs if p not in wins and DELTA_PCT.get(p, 0) < -3]
    _make_density_grid(
        wins,
        "fig_all_topologies_wins.png",
        "2D density fields: lower LLM policy retained compliance",
        n_cols=2,
    )
    _make_density_grid(
        practical_ties,
        "fig_all_topologies_ties.png",
        "2D density fields: practical ties",
        n_cols=4,
    )
    _make_density_grid(
        rule_favouring,
        "fig_all_topologies_rule_favouring.png",
        "2D density fields: rule-based lower means within the variability guard",
        n_cols=3,
    )


# ── Fig 10: 3D isosurface gallery ────────────────────────────────────────────

def load_d3_rows() -> list[tuple[str, float, float, float, str]]:
    """Read 3D scalar labels from the canonical aggregate table."""
    data = json.load(open(BASE / "final_table4_agg.json", encoding="utf-8"))
    rows = []
    for prob in ["cantilever_3d", "mbb_3d", "bridge_3d", "l_bracket_3d", "michell_3d", "torsion_3d"]:
        rec = data["per_problem"][prob]
        llm_c = float(rec["llm"])
        rule_c = float(rec["rule"])
        delta = (rule_c - llm_c) / rule_c * 100.0 if rule_c else 0.0
        winner = "LLM" if delta > 3.0 else ("Rule-based" if delta < -3.0 else "Tie")
        rows.append((prob, llm_c, rule_c, delta, winner))
    return rows


def _find_3d_img(cond: str, prob: str, img_type: str) -> Optional[np.ndarray]:
    folder = rep_dir_3d(cond, prob)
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
            return np.array(Image.open(p).convert("RGB"))
    print(f"  [WARN] no image: {cond}/{prob}/{img_type}")
    return None


def make_fig10_3d_gallery():
    print("\n[Fig 10] 3D gallery - non-tie problems (iso + stress)")
    rows = [row for row in load_d3_rows() if row[4] != "Tie"]
    W = [1.0, 1.0, 1.0, 1.0]
    col_labels = ["LLM - isosurface ($\\rho$=0.5)",
                  "LLM - von Mises stress",
                  "Rule-based - isosurface ($\\rho$=0.5)",
                  "Rule-based - von Mises stress"]
    col_colors = [C_LLM, C_LLM, C_RULE, C_RULE]

    fig = plt.figure(figsize=(15, 3.6 * len(rows)), facecolor="white")
    gs = gridspec.GridSpec(len(rows), 4, figure=fig,
                           hspace=0.06, wspace=0.04, width_ratios=W)

    for row, (prob, llm_c, rule_c, delta, winner) in enumerate(rows):
        specs = [("llm",  "best_3d_iso"), ("llm",  "best_stress"),
                 ("rule", "best_3d_iso"), ("rule", "best_stress")]
        borders = [C_LLM, C_LLM, C_RULE, C_RULE]
        lw = 2.2 if winner != "Tie" else 1.2

        for col, ((cond, itype), border) in enumerate(zip(specs, borders)):
            ax = fig.add_subplot(gs[row, col])
            ax.set_facecolor("white")
            img = _find_3d_img(cond, prob, itype)
            if img is not None:
                if "iso" in itype:
                    img = _fix_iso_bg(img)
                ax.imshow(img, aspect="auto")
            else:
                ax.imshow(placeholder(300, 400), aspect="auto")
            no_ticks(ax)
            spine_color(ax, border, lw=lw)
            if row == 0:
                ax.annotate(col_labels[col], xy=(0.5, 1.0),
                            xycoords="axes fraction", xytext=(0, 6),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=8.5, fontweight="bold",
                            color=col_colors[col], annotation_clip=False)

        win_color = C_LLM if winner == "LLM" else ("#777" if winner == "Tie" else C_RULE)
        delta_str = f"$\\Delta$ = $+${delta:.1f}%" if delta > 0 else "Tie"
        winner_str = f"({winner})"
        fig.axes[row * 4].set_ylabel(
            f"{PROB_LABEL.get(prob, prob)}\n{delta_str}  {winner_str}",
            fontsize=9, fontweight="bold", color=win_color, labelpad=8)

    p = OUT / "fig10_3d_gallery.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved -> {p}")


def make_fig10_3d_slices():
    print("\n[Fig 10b] 3D slices - non-tie problems (density + slices)")
    rows = [row for row in load_d3_rows() if row[4] != "Tie"]
    W = [1.0, 1.9, 1.0, 1.9]
    col_labels = ["LLM - best density",
                  "LLM - density slices (X/Y/Z mid-planes)",
                  "Rule-based - best density",
                  "Rule-based - density slices (X/Y/Z mid-planes)"]
    col_colors = [C_LLM, C_LLM, C_RULE, C_RULE]

    fig = plt.figure(figsize=(15, 3.6 * len(rows)), facecolor="white")
    gs = gridspec.GridSpec(len(rows), 4, figure=fig,
                           hspace=0.04, wspace=0.04, width_ratios=W)

    for row, (prob, llm_c, rule_c, delta, winner) in enumerate(rows):
        specs = [("llm",  "best_density"), ("llm",  "best_3d_slices"),
                 ("rule", "best_density"), ("rule", "best_3d_slices")]
        borders = [C_LLM, C_LLM, C_RULE, C_RULE]
        lw = 2.2 if winner != "Tie" else 1.2

        for col, ((cond, itype), border) in enumerate(zip(specs, borders)):
            ax = fig.add_subplot(gs[row, col])
            ax.set_facecolor("white")
            img = _find_3d_img(cond, prob, itype)
            ax.imshow(img if img is not None else placeholder(200, 380),
                      aspect="auto")
            no_ticks(ax)
            spine_color(ax, border, lw=lw)
            if row == 0:
                ax.annotate(col_labels[col], xy=(0.5, 1.0),
                            xycoords="axes fraction", xytext=(0, 5),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=8.5, fontweight="bold",
                            color=col_colors[col], annotation_clip=False)

        win_color = C_LLM if winner == "LLM" else ("#777" if winner == "Tie" else C_RULE)
        delta_str = f"$\\Delta$=$+${delta:.1f}%" if delta > 0 else "Tie"
        fig.axes[row * 4].set_ylabel(
            f"{PROB_LABEL.get(prob, prob)}\nLLM={llm_c:.3f}  Rule={rule_c:.3f}\n{delta_str}",
            fontsize=8, color=win_color, fontweight="bold", labelpad=6)

    p = OUT / "fig10b_3d_slices_nontie.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved -> {p}")


# ── Seed sensitivity panels ──────────────────────────────────────────────────

# Three-seed per-run LLM compliance is loaded from the repeat summaries.
def load_seed_llm_compliance() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for summary_path in [
        BASE / "llm_2d" / "repeat_summary_LLM.json",
        BASE / "llm_2d_rest" / "repeat_summary_LLM.json",
    ]:
        if not summary_path.exists():
            continue
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        seeds = [str(s) for s in summary.get("seeds", [])]
        for problem, row in summary.get("per_problem", {}).items():
            vals = row.get("compliance_all", [])
            if len(seeds) == len(vals):
                out[problem] = {seed: float(vals[i]) for i, seed in enumerate(seeds)}
    return out


SEED_LLM_COMPLIANCE = load_seed_llm_compliance()


def make_seed_panel(problem: str):
    print(f"\n[Seed panel] {problem}")
    seeds = [("42", "Seed 42"), ("123", "Seed 123"), ("7", "Seed 7")]
    comps = SEED_LLM_COMPLIANCE.get(problem, {})
    fig, axes = plt.subplots(2, 3, figsize=(11, 4.2),
                             gridspec_kw={"hspace": 0.04, "wspace": 0.04})
    fig.suptitle(f"{PROB_LABEL.get(problem, problem)} seed sensitivity",
                 fontsize=10, y=0.995)
    for col, (seed, seed_label) in enumerate(seeds):
        comp = comps.get(seed, "?")
        for row, suffix in enumerate(["density", "stress"]):
            ax = axes[row, col]
            path = rep_dir_2d("llm", seed, problem) / f"best_{suffix}.png"
            img = load_rgb(path)
            ax.imshow(img if img is not None else placeholder(), aspect="auto")
            no_ticks(ax)
            spine_color(ax, C_LLM, lw=1.8)
            if row == 0:
                label_ax(ax, f"{seed_label}  retained compliance = {comp}", fontsize=8.5,
                         loc="upper left")
            if col == 0:
                ax.set_ylabel(["Density", "Stress"][row], fontsize=9)
    fig.subplots_adjust(top=0.90, bottom=0.02, left=0.04, right=0.99,
                        hspace=0.04, wspace=0.04)
    p = OUT / f"seed_sensitivity_{problem}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {p}")


# ── Run all ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Regenerating composite figures from post-fix three-seed data...")
    make_fig6("cantilever_two_holes")
    make_fig7("michell_truss")
    make_all_best_grid()
    make_fig10_3d_gallery()
    make_fig10_3d_slices()
    for prob in ["cantilever_15pct", "michell_truss", "mbb_beam"]:
        make_seed_panel(prob)
    print("\nDone. Figures saved to", OUT)
