"""
gen_grounding_fields.py  —  Revision R1

Generate the *exact* controller input artefacts (density image, von Mises stress
image, numerical field arrays) for every 2D benchmark problem, at the first
accepted design state.

These are the same renderers the IterSIMP-sigma controller uses at run time
(``interpreter_agent._rho_to_png_bytes`` / ``gpu_solver.render_stress_field``),
so the grounding probe in ``grounding_probe.py`` interrogates precisely the
images the deployed controller would have shown the model.

Ground truth for the probe is the *numerical* argmax of the element von Mises
stress field, expressed in physical domain coordinates using the same
element-centroid convention as ``bc_generator._elem_centroids_2d``:

    element index   e   = col * nely + row          (column-major)
    centroid        x_e = (col + 0.5) * Lx / nelx
                    y_e = (row + 0.5) * Ly / nely

Outputs (per problem) into --out:
    <problem>_density.png   controller density image
    <problem>_stress.png    controller stress image
    <problem>_fields.npz    rho, sigma_vm, mesh + domain metadata
    fields_index.json       ground-truth table for all problems

This script writes only inside the revision folder and never mutates the
original code base.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

# The revision code lives in _revision_R1_20260727/10_code; the pipeline modules
# live at the workspace root two levels up.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bc_generator import generate_bc                      # noqa: E402
from gpu_solver import (compute_stress_field,             # noqa: E402
                        render_stress_field,
                        solve_for_displacements)
from interpreter_agent import _rho_to_png_bytes           # noqa: E402
from auto_simp import run_optimization                    # noqa: E402
from run_benchmark import PROBLEMS_2D_CONTROL, PROBLEMS_2D_ITER  # noqa: E402


def all_2d_problems() -> dict:
    """The 16-problem 2D benchmark, in a stable order."""
    merged = {}
    merged.update(PROBLEMS_2D_ITER)
    merged.update(PROBLEMS_2D_CONTROL)
    return {k: merged[k] for k in sorted(merged)}


def hotspot_ground_truth(sigma_vm: np.ndarray, rho: np.ndarray,
                         nelx: int, nely: int, Lx: float, Ly: float,
                         void_threshold: float = 0.3) -> dict:
    """Numerical max-stress element, in physical domain coordinates.

    Stress in near-void elements is not physically meaningful (it is the
    SIMP-penalised remnant of an element the optimiser has already removed),
    and the rendered stress image paints those elements white.  The ground
    truth therefore uses the max over *solid* elements, matching what a reader
    of the image is being asked to find.
    """
    solid = rho >= void_threshold
    if not np.any(solid):
        solid = np.ones_like(rho, dtype=bool)

    masked = np.where(solid, sigma_vm, -np.inf)
    e = int(np.argmax(masked))
    col, row = divmod(e, nely)

    hx, hy = Lx / nelx, Ly / nely
    cx = (col + 0.5) * hx
    cy = (row + 0.5) * hy

    # Percentile thresholds over solid elements, for top-k hit-rate scoring.
    s_solid = sigma_vm[solid]
    pct = {f"p{q}": float(np.percentile(s_solid, 100.0 - q))
           for q in (1, 5, 10, 25)}

    return {
        "elem_index": e,
        "col": col,
        "row": row,
        "cx": float(cx),
        "cy": float(cy),
        "sigma_max": float(sigma_vm[e]),
        "sigma_solid_mean": float(s_solid.mean()),
        "n_solid": int(solid.sum()),
        "stress_percentiles": pct,
        "domain_diagonal": float(np.hypot(Lx, Ly)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True,
                    help="output directory for fields + images")
    ap.add_argument("--solver-iters", type=int, default=120,
                    help="matches run_benchmark.py default (120)")
    ap.add_argument("--problems", nargs="+", default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    problems = all_2d_problems()
    if args.problems:
        problems = {k: v for k, v in problems.items() if k in set(args.problems)}

    index = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "solver_iters": args.solver_iters,
        "controller": "schedule (deterministic baseline continuation)",
        "element_order": "column-major, e = col*nely + row",
        "centroid_rule": "x=(col+0.5)*Lx/nelx, y=(row+0.5)*Ly/nely",
        "problems": {},
    }

    for name, spec in problems.items():
        t0 = time.time()
        print(f"[grounding-fields] {name} ...", flush=True)

        bc = generate_bc(spec)
        res = run_optimization(spec, bc, controller_name="schedule",
                              max_iter=args.solver_iters, verbose=False)

        rho = res["rho_final"]
        nelx, nely = res["nelx"], res["nely"]

        U = solve_for_displacements(rho, nelx, nely,
                                    free=bc.free_dofs, F=bc.F,
                                    E0=getattr(spec, "E", 1.0),
                                    Emin=1e-9, penal=3.0)
        sigma_vm = compute_stress_field(U, rho, nelx, nely,
                                        E0=getattr(spec, "E", 1.0),
                                        nu=getattr(spec, "nu", 0.3))

        dens_png = _rho_to_png_bytes(rho, nelx, nely)
        strs_png = render_stress_field(sigma_vm, rho, nelx, nely)

        with open(os.path.join(args.out, f"{name}_density.png"), "wb") as f:
            f.write(dens_png)
        with open(os.path.join(args.out, f"{name}_stress.png"), "wb") as f:
            f.write(strs_png)

        np.savez_compressed(
            os.path.join(args.out, f"{name}_fields.npz"),
            rho=rho, sigma_vm=sigma_vm,
            nelx=nelx, nely=nely, Lx=spec.Lx, Ly=spec.Ly)

        gt = hotspot_ground_truth(sigma_vm, rho, nelx, nely, spec.Lx, spec.Ly)
        index["problems"][name] = {
            "nelx": nelx, "nely": nely,
            "Lx": float(spec.Lx), "Ly": float(spec.Ly),
            "volfrac": float(spec.volfrac),
            "compliance": float(res.get("best_compliance") or
                                res.get("final_compliance") or float("nan")),
            "wall_time_s": round(time.time() - t0, 2),
            "ground_truth": gt,
        }
        print(f"    hotspot=({gt['cx']:.3f},{gt['cy']:.3f}) "
              f"sigma_max={gt['sigma_max']:.2f}  "
              f"{index['problems'][name]['wall_time_s']}s", flush=True)

    with open(os.path.join(args.out, "fields_index.json"), "w",
              encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    print(f"[grounding-fields] wrote {len(index['problems'])} problems to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
