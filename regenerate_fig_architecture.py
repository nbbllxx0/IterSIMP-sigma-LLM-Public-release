"""Regenerate the method-overview diagram for the paper."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_outputs" / "fig_architecture.png"


COLORS = {
    "solve": "#EAF1F8",
    "stress": "#E9F6F4",
    "eval": "#F5F5F5",
    "interp": "#E9F4E5",
    "mod": "#F9F1E5",
    "stop": "#F6EAEA",
    "line": "#35507C",
    "edge": "#555555",
    "text": "#111111",
}


def add_box(ax, x, y, w, h, title, body, face):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=1.1,
        edgecolor=COLORS["edge"],
        facecolor=face,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.62,
        title,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=COLORS["text"],
    )
    ax.text(
        x + w / 2,
        y + h * 0.36,
        body,
        ha="center",
        va="center",
        fontsize=8.7,
        color=COLORS["text"],
        linespacing=1.15,
    )


def arrow(ax, start, end, label="", curve=0.0, label_xy=None):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.5,
        color=COLORS["line"],
        connectionstyle=f"arc3,rad={curve}",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(patch)
    if label:
        x = (start[0] + end[0]) / 2
        y = (start[1] + end[1]) / 2
        if label_xy is not None:
            x, y = label_xy
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=8.2,
            color=COLORS["line"],
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.92),
        )


def main():
    fig, ax = plt.subplots(figsize=(7.4, 3.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    w, h = 0.205, 0.245
    y_top = 0.58
    y_bot = 0.18

    solve = (0.055, y_top, w, h)
    stress = (0.315, y_top, w, h)
    eval_box = (0.575, y_top, w, h)
    stop = (0.825, y_top, 0.145, h)
    mod = (0.315, y_bot, w, h)
    interp = (0.575, y_bot, w, h)

    add_box(ax, *solve, "1  SIMP solve", "compliance OC\ncurrent density", COLORS["solve"])
    add_box(ax, *stress, "2  Stress pass", "forward FEA\nvon Mises field", COLORS["stress"])
    add_box(ax, *eval_box, "3  Evaluator", "seven gates\nplus diagnostics", COLORS["eval"])
    add_box(ax, *interp, "4  Interpreter", "density + stress\nranked actions", COLORS["interp"])
    add_box(ax, *mod, "5  Modifier", "soft seed / frozen solid\nupdated specification", COLORS["mod"])
    add_box(ax, *stop, "Stop", "all gates pass\nor budget ends", COLORS["stop"])

    ax.text(
        solve[0] + solve[2] / 2,
        0.90,
        "predefined benchmark specification",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#333333",
    )
    arrow(
        ax,
        (solve[0] + solve[2] / 2, 0.875),
        (solve[0] + solve[2] / 2, solve[1] + solve[3]),
    )

    arrow(
        ax,
        (solve[0] + solve[2], solve[1] + solve[3] / 2),
        (stress[0], stress[1] + stress[3] / 2),
        "density",
    )
    arrow(
        ax,
        (stress[0] + stress[2], stress[1] + stress[3] / 2),
        (eval_box[0], eval_box[1] + eval_box[3] / 2),
        "stress",
    )
    arrow(
        ax,
        (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3] / 2),
        (stop[0], stop[1] + stop[3] / 2),
        "pass",
    )
    arrow(
        ax,
        (eval_box[0] + eval_box[2] / 2, eval_box[1]),
        (interp[0] + interp[2] / 2, interp[1] + interp[3]),
        "fail + images",
        label_xy=(0.70, 0.50),
    )
    arrow(
        ax,
        (interp[0], interp[1] + interp[3] / 2),
        (mod[0] + mod[2], mod[1] + mod[3] / 2),
        "action",
    )
    arrow(
        ax,
        (mod[0], mod[1] + mod[3] / 2),
        (solve[0] + solve[2] * 0.30, solve[1]),
        "updated spec",
        curve=-0.32,
        label_xy=(0.18, 0.37),
    )

    ax.text(
        0.055,
        0.065,
        "Inner solve is compliance-only; stress enters through the outer evaluator and interpreter.",
        ha="left",
        va="center",
        fontsize=8.4,
        color="#333333",
    )

    fig.tight_layout(pad=0.25)
    fig.savefig(OUT, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
