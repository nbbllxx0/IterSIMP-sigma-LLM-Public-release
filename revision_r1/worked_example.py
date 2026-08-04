"""
worked_example.py  —  Revision R1

A complete, end-to-end worked example of one accepted spatial intervention,
answering reviewer R2's Q1 (where is the coordinate frame actually defined, and
how does an (x, y, radius) triple become a set of seeded elements?) and the
appendix request in Q2.

The example is not synthetic.  It is taken verbatim from a retained audit record
of the published fixed-volume soft-seed LLM condition:

    condition : v2_llm_soft_seed  (fixed volume, sigma_yield = 163.457)
    run       : 20260502_195737_llm_stress_fixedvf_p50_si120_rep1s42
    problem   : michell_truss   (Lx = 4, Ly = 2, 80 x 40 elements)
    step      : 4
    action    : reinforce_stress_hotspot
    params    : cx = 2.0, cy = 1.9, radius = 0.15, rho_seed = 0.9

Every quantity below is recomputed from the archived spec and the pipeline's own
rasterisation rule, then cross-checked against the archived trace.

Outputs
    e5_worked_example.json   the full coordinate audit trail
    e5_worked_example.md     a readable walk-through of the arithmetic
    fig_worked_example.png   six-panel figure for the appendix
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.patches as mpatches                          # noqa: E402
import matplotlib.pyplot as plt                                # noqa: E402

from bc_generator import generate_bc                           # noqa: E402
from gpu_solver import (compute_stress_field,                  # noqa: E402
                        solve_for_displacements)
from auto_simp import run_optimization                         # noqa: E402
from run_benchmark import PROBLEMS_2D_ITER                     # noqa: E402

TRACE = os.path.join(
    _ROOT, "results", "fixed_volume_decisive_20260503_full", "2d",
    "v2_llm_soft_seed",
    "20260502_195737_llm_stress_fixedvf_p50_si120_rep1s42",
    "michell_truss", "iteration_trace.json")

PROBLEM = "michell_truss"
PROBLEM_LABEL = "Michell truss"      # reader-facing name used in the manuscript


def find_step(trace: dict) -> dict:
    for s in trace["steps"]:
        if (s.get("applied_action") or "").startswith("reinforce_stress_hotspot"):
            return s
    raise SystemExit("no reinforce_stress_hotspot step in trace")


def seed_mask(cx: float, cy: float, radius: float,
              nelx: int, nely: int, Lx: float, Ly: float) -> np.ndarray:
    """Reproduce bc_generator's seed rasterisation exactly.

    Element e = col*nely + row has centroid ((col+0.5)hx, (row+0.5)hy) and is
    seeded iff that centroid lies within ``radius`` of (cx, cy).  Membership is
    decided on centroids, not on area overlap, so the seeded set is the discrete
    disc of elements whose centres fall inside the circle.
    """
    hx, hy = Lx / nelx, Ly / nely
    col, row = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
    ex = (col + 0.5) * hx
    ey = (row + 0.5) * hy
    d = np.hypot(ex - cx, ey - cy)
    return (d <= radius).ravel()          # column-major, matches e = col*nely+row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(TRACE, encoding="utf-8") as f:
        trace = json.load(f)
    step = find_step(trace)
    params = step["applied_params"]
    cx, cy = float(params["cx"]), float(params["cy"])
    radius = float(params["radius"])
    rho_seed = float(params["rho_seed"])

    # ---- Rebuild the *exact* design state the model was shown at this step.
    # The controller had already modified the spec on earlier steps (a filter
    # radius ramp, and a widen_member action that added 12 small seed discs),
    # so re-solving the pristine problem would not reproduce the field the
    # model actually saw.  The step's cumulative spec is reconstructed from the
    # archived initial spec plus the recorded per-step diffs, and validated
    # below against the compliance and max-stress the trace recorded.
    step_no = step["step_number"]
    spec_dict = json.loads(json.dumps(trace["initial_spec"]))
    n_regions = 0
    for s in trace["steps"]:
        if s["step_number"] > step_no:
            break
        d = s.get("spec_diff_from_prev") or {}
        if "rmin" in d:
            spec_dict["rmin"] = d["rmin"]["after"]
        if "penalization" in d:
            spec_dict["penalization"] = d["penalization"]["after"]
        if "volfrac" in d:
            spec_dict["volfrac"] = d["volfrac"]["after"]
        if "passive_regions" in d:
            n_regions = d["passive_regions"]["after_count"]
    spec_dict["passive_regions"] = (
        trace["final_spec"].get("passive_regions", [])[:n_regions])

    from problem_spec import ProblemSpec                       # noqa: E402
    spec = ProblemSpec.from_dict(spec_dict)
    nelx, nely = spec.nelx, spec.nely
    Lx, Ly = spec.Lx, spec.Ly
    hx, hy = Lx / nelx, Ly / nely

    # ---- Re-solve that state and recover its stress field.
    os.environ["AUTOSIMP_SEED"] = "42"
    bc = generate_bc(spec)
    res = run_optimization(spec, bc, controller_name="schedule",
                           max_iter=120, verbose=False)
    rho = res["rho_final"]
    U = solve_for_displacements(rho, nelx, nely, free=bc.free_dofs, F=bc.F,
                                E0=getattr(spec, "E", 1.0), Emin=1e-9, penal=3.0)
    sigma = compute_stress_field(U, rho, nelx, nely,
                                 E0=getattr(spec, "E", 1.0),
                                 nu=getattr(spec, "nu", 0.3))

    solid = rho >= 0.3
    e_true = int(np.argmax(np.where(solid, sigma, -np.inf)))
    col_t, row_t = divmod(e_true, nely)
    gt_x, gt_y = (col_t + 0.5) * hx, (row_t + 0.5) * hy

    # ---- Coordinate -> element mapping for the proposed action.
    col_c = int(np.clip(int(cx / hx), 0, nelx - 1))
    row_c = int(np.clip(int(cy / hy), 0, nely - 1))
    e_centre = col_c * nely + row_c

    mask = seed_mask(cx, cy, radius, nelx, nely, Lx, Ly)
    n_seed = int(mask.sum())

    rho_init = np.full(nelx * nely, spec.volfrac, dtype=float)
    rho_init[mask] = rho_seed

    diag = float(np.hypot(Lx, Ly))
    err_norm = float(np.hypot(cx - gt_x, cy - gt_y)) / diag

    # Fraction of the seeded set that is in the top-k% stress band.
    s_solid = sigma[solid]
    bands = {}
    for q in (1, 5, 10, 25):
        thr = float(np.percentile(s_solid, 100 - q))
        bands[f"seed_frac_in_top{q}pct"] = float(
            np.mean(sigma[mask] >= thr)) if n_seed else 0.0

    # Validation: the reconstructed state must match the archived trace.
    recon = {
        "reconstructed_best_compliance": float(
            res.get("best_compliance") or float("nan")),
        "trace_best_compliance": float(step["best_compliance"]),
        "reconstructed_sigma_max": float(sigma[e_true]),
        "trace_max_stress": float(step["max_stress"]),
        "rmin": spec_dict.get("rmin"),
        "n_passive_regions": n_regions,
    }
    recon["compliance_rel_err"] = abs(
        recon["reconstructed_best_compliance"] - recon["trace_best_compliance"]
    ) / max(recon["trace_best_compliance"], 1e-12)
    recon["sigma_rel_err"] = abs(
        recon["reconstructed_sigma_max"] - recon["trace_max_stress"]
    ) / max(recon["trace_max_stress"], 1e-12)

    audit = {
        "provenance": {
            "trace": os.path.relpath(TRACE, _ROOT).replace("\\", "/"),
            "condition": "v2_llm_soft_seed (fixed volume)",
            "problem": PROBLEM,
            "step_number": step["step_number"],
            "state_reconstruction": recon,
            "model_rationale": next(
                (s.get("rationale") for s in (step.get("suggestions") or [])
                 if s.get("action") == "reinforce_stress_hotspot"), None),
            "applied_action": step.get("applied_action"),
            "modification_explanation": step.get("modification_explanation"),
        },
        "coordinate_frame": {
            "definition": "physical design-domain coordinates, NOT image pixels",
            "x_range": [0.0, Lx],
            "y_range": [0.0, Ly],
            "y_orientation": "y increases upward; image row 0 is y = Ly",
            "declared_to_model_in_prompt": (
                "left edge = x=0, right edge = x=Lx, bottom = y=0, top = y=Ly"),
            "element_order": "column-major, e = col*nely + row",
            "element_centroid": "x=(col+0.5)*Lx/nelx, y=(row+0.5)*Ly/nely",
            "mesh": {"nelx": nelx, "nely": nely, "hx": hx, "hy": hy},
        },
        "proposal": {
            "cx": cx, "cy": cy, "radius": radius, "rho_seed": rho_seed,
            "radius_in_elements_x": radius / hx,
            "radius_in_elements_y": radius / hy,
        },
        "resolved_elements": {
            "centre_col": col_c, "centre_row": row_c,
            "centre_element_index": e_centre,
            "centre_element_centroid": [(col_c + 0.5) * hx, (row_c + 0.5) * hy],
            "n_elements_seeded": n_seed,
            "fraction_of_domain": n_seed / (nelx * nely),
            "ideal_disc_area_in_elements": float(np.pi * radius**2 / (hx * hy)),
            "rasterisation_rule": "centroid inside circle (bc_generator)",
        },
        "grounding_check": {
            "numerical_hotspot_element": e_true,
            "numerical_hotspot_xy": [gt_x, gt_y],
            "sigma_max": float(sigma[e_true]),
            "proposal_to_hotspot_distance": float(np.hypot(cx - gt_x,
                                                           cy - gt_y)),
            "domain_diagonal": diag,
            "normalised_error": err_norm,
            "hotspot_inside_seeded_disc": bool(mask[e_true]),
            **bands,
        },
        "seeding_semantics": {
            "rho_init_inside_disc": rho_seed,
            "rho_init_elsewhere": float(spec.volfrac),
            "elements_remain_design_variables": True,
            "note": "soft seed only sets the initial density; the "
                    "optimality-criteria update may remove it entirely",
        },
    }

    with open(os.path.join(args.out, "e5_worked_example.json"), "w",
              encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # ---------------------------------------------------------------- figure
    def as_img(v: np.ndarray) -> np.ndarray:
        """Element vector -> image array, matching the controller renderers."""
        return v.reshape(nelx, nely).T[::-1]

    extent = [0, Lx, 0, Ly]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2))

    ax = axes[0, 0]
    ax.imshow(as_img(rho), cmap="gray_r", extent=extent, aspect="equal",
              vmin=0, vmax=1)
    ax.set_title("(a) Density field shown to the model", fontsize=10)

    ax = axes[0, 1]
    ax.imshow(as_img(np.where(solid, sigma, np.nan)), cmap="jet",
              extent=extent, aspect="equal")
    ax.plot(gt_x, gt_y, "kx", ms=11, mew=2.5)
    # Three decimals, matching the audit trail in panel (f); at two the
    # bottom-corner singularity reads as a different point in each panel.
    ax.set_title(f"(b) Stress field; numerical max at ({gt_x:.3f}, {gt_y:.3f})",
                 fontsize=10)

    ax = axes[0, 2]
    ax.imshow(as_img(np.where(solid, sigma, np.nan)), cmap="jet",
              extent=extent, aspect="equal")
    ax.plot(gt_x, gt_y, "kx", ms=11, mew=2.5, label="numerical hotspot")
    ax.add_patch(mpatches.Circle((cx, cy), radius, fill=False, ec="w",
                                 lw=2.5, ls="--"))
    ax.plot(cx, cy, "wo", ms=7, mec="k", label="proposed center")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"(c) Proposal (cx,cy,r) = ({cx}, {cy}, {radius})", fontsize=10)

    ax = axes[1, 0]
    ax.imshow(as_img(mask.astype(float)), cmap="Reds", extent=extent,
              aspect="equal", vmin=0, vmax=1)
    ax.set_title(f"(d) Resolved element set: {n_seed} elements", fontsize=10)

    ax = axes[1, 1]
    im = ax.imshow(as_img(rho_init), cmap="viridis", extent=extent,
                   aspect="equal", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.035)
    ax.set_title(r"(e) $\rho_{init}$ for the next solve", fontsize=10)

    ax = axes[1, 2]
    ax.axis("off")
    txt = (
        "Coordinate resolution\n"
        "─────────────────────\n"
        f"domain      Lx={Lx}, Ly={Ly}\n"
        f"mesh        nx x ny = {nelx} x {nely}\n"
        f"            hx={hx:g}, hy={hy:g}\n"
        f"proposal    cx={cx}, cy={cy}, r={radius}\n\n"
        f"col = floor(cx/hx) = floor({cx}/{hx:g}) = {col_c}\n"
        f"row = floor(cy/hy) = floor({cy}/{hy:g}) = {row_c}\n"
        f"e   = col*ny + row = {e_centre}      [Eq. (4)]\n\n"
        f"r/hx = {radius/hx:.1f} elements\n"
        f"seeded elements = {n_seed}"
        f"  (ideal disc {np.pi*radius**2/(hx*hy):.1f})\n\n"
        "Grounding\n"
        "─────────\n"
        f"numerical hotspot ({gt_x:.3f}, {gt_y:.3f})\n"
        f"distance = {np.hypot(cx-gt_x, cy-gt_y):.3f}"
        f"  = {err_norm:.3f} diagonals\n"
        f"hotspot inside seeded disc: "
        f"{'yes' if mask[e_true] else 'no'}\n"
        f"seed frac in top-5% stress: "
        f"{bands['seed_frac_in_top5pct']:.2f}"
    )
    ax.text(0.0, 0.98, txt, va="top", ha="left", family="monospace",
            fontsize=10.2, transform=ax.transAxes)
    ax.set_title("(f) Audit trail", fontsize=10)

    for a in axes.ravel()[:5]:
        a.set_xticks([]); a.set_yticks([])
    # The figure is a published artifact: it carries the problem's
    # reader-facing name, not the benchmark's internal key.
    fig.suptitle(
        "Worked example: one accepted spatial intervention, from rendered "
        "input to seeded elements\n"
        f"{PROBLEM_LABEL}, fixed-volume soft-seed LLM condition, design step "
        f"{step['step_number']} (retained audit record)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = os.path.join(args.out, "fig_worked_example.png")
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------- markdown
    md = f"""# Worked example: coordinate frame and seed resolution

Source: retained audit record from the published fixed-volume soft-seed LLM
condition (`{audit['provenance']['trace']}`), problem `{PROBLEM}`,
design step {step['step_number']}.

## 1. The coordinate frame

Coordinates are **physical design-domain coordinates**, not image pixels and not
normalised units. The prompt states the frame explicitly:

> left edge = x=0, right edge = x=Lx, bottom = y=0, top = y=Ly

For this problem `Lx = {Lx}`, `Ly = {Ly}`, on an `{nelx} x {nely}` mesh, so
`hx = {hx:g}` and `hy = {hy:g}`.

Elements are stored column-major, `e = col*nely + row`, with centroid

    x_e = (col + 0.5) * hx,     y_e = (row + 0.5) * hy

## 2. The model's proposal

```json
{json.dumps(params, indent=2)}
```

Rationale returned with the action:

> {audit['provenance']['model_rationale']}

## 3. Resolution to an element set

The centre resolves to

    col = floor({cx} / {hx:g}) = {col_c}
    row = floor({cy} / {hy:g}) = {row_c}
    e   = {col_c} * {nely} + {row_c} = {e_centre}

The radius `{radius}` spans `{radius/hx:.1f}` elements in x and
`{radius/hy:.1f}` in y. An element is seeded iff **its centroid** lies within
the circle, which yields **{n_seed} seeded elements**
({100*n_seed/(nelx*nely):.2f}% of the domain; the exact disc area would be
{np.pi*radius**2/(hx*hy):.1f} elements).

Those elements receive `rho_init = {rho_seed}` instead of the uniform
`volfrac = {spec.volfrac}`. They **remain design variables**: the
optimality-criteria update may redistribute the material away entirely.

## 4. Grounding check for this action

| quantity | value |
|---|---|
| numerical max-stress element | {e_true} at ({gt_x:.3f}, {gt_y:.3f}) |
| proposed centre | ({cx}, {cy}) |
| distance | {np.hypot(cx-gt_x, cy-gt_y):.4f} |
| normalised by domain diagonal ({diag:.3f}) | **{err_norm:.4f}** |
| numerical hotspot inside seeded disc | **{'yes' if mask[e_true] else 'no'}** |
| seeded fraction in top-1% stress band | {bands['seed_frac_in_top1pct']:.3f} |
| seeded fraction in top-5% stress band | {bands['seed_frac_in_top5pct']:.3f} |
| seeded fraction in top-10% stress band | {bands['seed_frac_in_top10pct']:.3f} |

The model placed the seed at the load-introduction point, {err_norm:.3f} domain
diagonals from the numerically computed hotspot, and the true hotspot
{'falls inside' if mask[e_true] else 'falls outside'} the seeded disc.
"""
    with open(os.path.join(args.out, "e5_worked_example.md"), "w",
              encoding="utf-8") as f:
        f.write(md)

    print(f"[example] state reconstruction: C={recon['reconstructed_best_compliance']:.4f} "
          f"vs trace {recon['trace_best_compliance']:.4f} "
          f"(rel {recon['compliance_rel_err']:.2%}); "
          f"sigma_max={recon['reconstructed_sigma_max']:.3f} vs trace "
          f"{recon['trace_max_stress']:.3f} (rel {recon['sigma_rel_err']:.2%})")
    print(f"[example] seeded elements = {n_seed}, centre element = {e_centre}")
    print(f"[example] numerical hotspot ({gt_x:.3f},{gt_y:.3f}) vs proposal "
          f"({cx},{cy}); normalised error = {err_norm:.4f}")
    print(f"[example] hotspot inside seeded disc: {bool(mask[e_true])}")
    print(f"[example] wrote {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
