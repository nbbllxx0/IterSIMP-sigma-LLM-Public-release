"""
design_iterator.py
------------------
The outer design iteration loop for Paper 3.

Implements:
    NL brief → configure → solve → interpret → modify → re-solve → repeat

This is the module that fills the research gap identified in the handoff doc:
"the interpret-decide-modify loop is entirely manual. No system automates it."

Architecture:
    design_iterate(brief, ...) -> IterationTrace

    Each "step" in the trace is one full solve + interpret + modify cycle.
    The loop terminates when:
      - interpreter says should_continue=False (all checks pass, converged)
      - max_design_iters is reached
      - two consecutive specs are identical (stagnation)

Usage:
    python design_iterator.py "bracket with 1kN load, bolt holes at 4 corners"
    python design_iterator.py --spec my_spec.json --max-iters 5

Evaluation interface (for the paper's Table):
    The IterationTrace.to_eval_dict() method returns the metrics needed for the
    paper: iterations_to_convergence, final_compliance, constraint_satisfaction,
    n_checks_passed_at_each_step.
"""

from __future__ import annotations

from utf8_console import ensure_utf8_stdout

ensure_utf8_stdout()

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

from problem_spec import ProblemSpec
from configurator_agent import configure
from interpreter_agent import interpret, checks_from_flat_dict
from modifier_agent import modify_top_n, spec_diff, ModificationResult

# These imports mirror auto_simp.py — solver and controller stay untouched.
try:
    from pub_simp_solver import SIMPParams, run_simp
    from bc_generator import generate_bc, spec_to_simp_params
    from auto_simp import run_optimization, save_density_image
except ImportError as e:
    raise ImportError(
        f"Could not import solver modules: {e}. "
        "Ensure pub_simp_solver.py, bc_generator.py, auto_simp.py are on sys.path."
    )

try:
    from evaluator_agent import evaluate
except ImportError:
    evaluate = None  # allow running without evaluator (metrics still collected)

# Paper 4: stress field computation + visualisation (optional — graceful fallback)
try:
    from gpu_solver import (compute_stress_field, save_stress_field_png,
                             solve_for_displacements,
                             compute_stress_field_3d, solve_for_displacements_3d,
                             render_stress_field_3d)
    _STRESS_AVAILABLE = True
except ImportError:
    _STRESS_AVAILABLE = False
    def compute_stress_field(*a, **kw): return None         # type: ignore[misc]
    def save_stress_field_png(*a, **kw): return False       # type: ignore[misc]
    def solve_for_displacements(*a, **kw): return None      # type: ignore[misc]
    def compute_stress_field_3d(*a, **kw): return None      # type: ignore[misc]
    def solve_for_displacements_3d(*a, **kw): return None   # type: ignore[misc]
    def render_stress_field_3d(*a, **kw): return b""        # type: ignore[misc]


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DesignStep:
    """One complete solve → interpret → modify cycle."""
    step_number: int                  # 1-indexed
    spec: dict                        # ProblemSpec.to_dict() at this step
    spec_diff_from_prev: dict         # what changed vs. previous step

    # Solver output
    final_compliance: Optional[float]
    best_compliance: Optional[float]
    final_grayness: Optional[float]
    n_iter: Optional[int]
    wall_time_s: float

    # Evaluator output
    eval_passed: bool
    checks: list[dict]                # list of {name, passed, value, threshold}
    n_checks_passed: int

    # Interpreter output
    topology_description: str
    structural_assessment: str
    should_continue: bool
    stopping_reason: Optional[str]
    suggestions: list[dict]           # [{action, rationale, priority, params}]

    # Modifier output
    applied_action: Optional[str]
    applied_params: Optional[dict]
    modification_explanation: str
    modification_valid: bool

    # Image paths (if saved)
    density_image: Optional[str]
    stress_image: Optional[str]    # Paper 4: von Mises stress field PNG

    # Paper 4: stress metrics (None when stress mode disabled)
    max_stress: Optional[float]
    stress_scf: Optional[float]    # stress concentration factor (max/mean)
    stress_check_passed: Optional[bool]
    volfrac_actual: Optional[float] = None
    stress_ratio: Optional[float] = None
    passive_solid_fraction: float = 0.0
    seeded_fraction: float = 0.0
    action_diagnostics: Optional[dict] = None
    interpreter_llm_used: Optional[bool] = None
    interpreter_error: Optional[str] = None


@dataclass
class IterationTrace:
    """Full trace of a design iteration session."""
    brief: Optional[str]              # original NL brief (if provided)
    initial_spec: dict                # spec at step 0
    steps: list[DesignStep]
    final_spec: dict                  # spec at last step
    converged: bool
    termination_reason: str
    total_wall_time_s: float
    fixed_volume: bool = False

    def to_eval_dict(self) -> dict:
        """
        Return the evaluation metrics needed for the paper's results table.
        Matches the format of pipeline_results.json for easy comparison.
        """
        if not self.steps:
            return {}
        final = self.steps[-1]
        best_step = min(self.steps, key=lambda s: s.best_compliance or float("inf"))
        feasible_steps = [
            s for s in self.steps
            if s.eval_passed and s.best_compliance is not None
        ]
        best_feasible_step = (
            min(feasible_steps, key=lambda s: s.best_compliance)
            if feasible_steps else None
        )
        return {
            "brief": self.brief,
            "n_design_steps": len(self.steps),
            "converged": self.converged,
            "termination_reason": self.termination_reason,
            "fixed_volume": self.fixed_volume,
            "total_wall_time_s": round(self.total_wall_time_s, 2),
            "final_compliance": final.final_compliance,
            "best_compliance_any_step": best_step.best_compliance,
            "best_at_step": best_step.step_number,
            "best_feasible_compliance": (
                best_feasible_step.best_compliance if best_feasible_step else None
            ),
            "best_feasible_at_step": (
                best_feasible_step.step_number if best_feasible_step else None
            ),
            "feasible_any_step": best_feasible_step is not None,
            "final_grayness": final.final_grayness,
            "final_volume_fraction": final.volfrac_actual,
            "final_max_stress": final.max_stress,
            "final_stress_ratio": final.stress_ratio,
            "passive_solid_fraction_final": final.passive_solid_fraction,
            "seeded_fraction_final": final.seeded_fraction,
            "eval_passed": final.eval_passed,
            "n_checks_passed_final": final.n_checks_passed,
            "n_checks_passed_per_step": [s.n_checks_passed for s in self.steps],
            "final_checks": final.checks,
            "applied_actions": [s.applied_action for s in self.steps
                                 if s.applied_action],
            # Paper 4: stress metrics (None if stress mode not active)
            "stress_mode": any(s.max_stress is not None for s in self.steps),
            "max_stress_per_step": [s.max_stress for s in self.steps],
            "stress_check_passed_per_step": [s.stress_check_passed
                                              for s in self.steps],
            "action_diagnostics": [
                s.action_diagnostics for s in self.steps
                if s.action_diagnostics is not None
            ],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Utility: run one solve + evaluate cycle
# ─────────────────────────────────────────────────────────────────────────────

def _spatial_action_diagnostics(
    action: Optional[str],
    params: Optional[dict],
    stress_vm: Optional[np.ndarray],
    rho: Optional[np.ndarray],
    spec_dict: dict,
) -> Optional[dict]:
    """Quantify where a spatial action lands relative to the numeric stress field."""
    if not action or not params or stress_vm is None:
        return None
    spatial_actions = {
        "reinforce_stress_hotspot", "redistribute_material", "widen_member",
    }
    if not any(part in spatial_actions for part in str(action).split("+")):
        return None

    nelx = int(spec_dict.get("nelx", 1))
    nely = int(spec_dict.get("nely", 1))
    nelz = int(spec_dict.get("nelz", 0) or 0)
    is_3d = nelz > 0
    n_elem = nelx * nely * (nelz if is_3d else 1)
    if len(stress_vm) != n_elem:
        return None

    solid_mask = np.ones(n_elem, dtype=bool)
    if rho is not None and len(rho) == n_elem:
        solid_mask = np.asarray(rho) > 0.5
        if not solid_mask.any():
            solid_mask = np.ones(n_elem, dtype=bool)
    eligible = np.where(solid_mask)[0]
    if eligible.size == 0:
        return None

    stress_arr = np.asarray(stress_vm, dtype=float)
    peak_idx = int(eligible[int(np.argmax(stress_arr[eligible]))])
    Lx = float(spec_dict.get("Lx", 1.0))
    Ly = float(spec_dict.get("Ly", 1.0))
    Lz = float(spec_dict.get("Lz", 0.0) or 0.0)
    hx = Lx / max(nelx, 1)
    hy = Ly / max(nely, 1)
    hz = Lz / max(nelz, 1) if is_3d else 0.0

    if is_3d:
        ix = peak_idx // (nely * nelz)
        rem = peak_idx % (nely * nelz)
        iy = rem // nelz
        iz = rem % nelz
        peak_center = np.array([(ix + 0.5) * hx, (iy + 0.5) * hy, (iz + 0.5) * hz])
    else:
        ix = peak_idx // nely
        iy = peak_idx % nely
        peak_center = np.array([(ix + 0.5) * hx, (iy + 0.5) * hy])

    cx = params.get("to_cx", params.get("cx"))
    cy = params.get("to_cy", params.get("cy"))
    if cx is None or cy is None:
        x0, y0 = params.get("x0"), params.get("y0")
        x1, y1 = params.get("x1"), params.get("y1")
        if None in (x0, y0, x1, y1):
            return None
        cx = 0.5 * (float(x0) + float(x1))
        cy = 0.5 * (float(y0) + float(y1))
    if is_3d:
        cz = float(params.get("to_cz", params.get("cz", Lz / 2.0)))
        action_center = np.array([float(cx), float(cy), cz])
    else:
        action_center = np.array([float(cx), float(cy)])

    radius = float(params.get("radius", params.get("width_increase", max(hx, hy))) or max(hx, hy))
    distance = float(np.linalg.norm(action_center - peak_center))
    domain_diag = float(np.linalg.norm(
        np.array([Lx, Ly, Lz] if is_3d else [Lx, Ly], dtype=float)))
    normalized_distance = distance / domain_diag if domain_diag > 0 else None
    if is_3d:
        coord_arr = np.array([
            (
                ((e // (nely * nelz)) + 0.5) * hx,
                (((e % (nely * nelz)) // nelz) + 0.5) * hy,
                (((e % (nely * nelz)) % nelz) + 0.5) * hz,
            )
            for e in range(n_elem)
        ])
    else:
        coord_arr = np.array([
            (((e // nely) + 0.5) * hx, ((e % nely) + 0.5) * hy)
            for e in range(n_elem)
        ])
    inside_action = np.linalg.norm(coord_arr - action_center[None, :], axis=1) <= radius
    action_count = int(inside_action.sum())
    overlap_at = {}
    for pct in (1, 5, 10):
        threshold = float(np.percentile(stress_arr[eligible], 100.0 - pct))
        top_mask = solid_mask & (stress_arr >= threshold)
        overlap_at[str(pct)] = (
            round(float((inside_action & top_mask).sum() / action_count), 6)
            if action_count else 0.0
        )

    return {
        "action": action,
        "action_center": [round(float(v), 6) for v in action_center],
        "true_max_stress_center": [round(float(v), 6) for v in peak_center],
        "distance_to_true_max_stress": round(distance, 6),
        "distance_to_true_max_stress_normalized": (
            round(float(normalized_distance), 6)
            if normalized_distance is not None else None
        ),
        "action_radius": round(radius, 6),
        "action_element_fraction": round(float(inside_action.sum() / n_elem), 6),
        "overlap_with_top1pct_stress": overlap_at["1"],
        "overlap_with_top5pct_stress": overlap_at["5"],
        "overlap_with_top10pct_stress": overlap_at["10"],
        "overlap_with_top_stress_regions": overlap_at,
        "true_max_inside_action": bool(inside_action[peak_idx]),
        "true_max_stress": round(float(stress_arr[peak_idx]), 6),
    }


def _run_one(
    spec: ProblemSpec,
    controller: str,
    max_iter: int,
    output_dir: str,
    step_number: int,
    verbose: bool,
    sigma_yield: Optional[float] = None,   # Paper 4
) -> tuple[dict, list[dict], Optional[str], Optional[str],
           Optional[float], Optional[float], Optional[np.ndarray]]:
    """
    Run the solver + evaluator for one design step.
    Uses spec.max_iter if set, otherwise falls back to max_iter argument.

    Returns
    -------
    (solver_result_dict, eval_checks_list, density_image_path,
     stress_image_path, max_stress, stress_scf)

    stress_image_path, max_stress, stress_scf are None when sigma_yield is None
    (i.e. Paper 3 mode).
    """
    # spec.max_iter takes precedence — this is how increase_max_iter works
    effective_max_iter = spec.max_iter if spec.max_iter else max_iter

    bc = generate_bc(spec)
    t0 = time.time()
    solver_result = run_optimization(
        spec, bc,
        controller_name=controller,
        max_iter=effective_max_iter,
        verbose=verbose,
    )
    solver_result["wall_time_s"] = round(time.time() - t0, 2)
    # Stash BC vectors so stress computation can re-solve for U later
    # (pub_simp_solver does not return U; we need one extra FEA pass)
    solver_result["_bc_free"] = bc.free_dofs   # free DOF indices
    solver_result["_bc_F"]    = bc.F           # global force vector

    # Save density image (2D only — 3D gets a z-projection via interpreter)
    image_path = None
    rho = solver_result.get("rho_final")
    is_3d = solver_result.get("is_3d", False)
    if rho is not None and not is_3d:
        os.makedirs(output_dir, exist_ok=True)
        _img_path = os.path.join(output_dir, f"step{step_number:02d}_density.png")
        saved = save_density_image(rho, solver_result["nelx"], solver_result["nely"],
                                   _img_path)
        if saved and os.path.exists(_img_path):
            image_path = _img_path
        elif verbose:
            print(f"[Iterator] WARNING: density image save failed for {_img_path}")
    elif rho is not None and is_3d:
        # 3D: save .npy + isosurface render + 3-axis slices automatically
        import numpy as _np
        nelx = solver_result["nelx"]
        nely = solver_result["nely"]
        nelz = solver_result.get("nelz", 1)
        os.makedirs(output_dir, exist_ok=True)
        stem = os.path.join(output_dir, f"step{step_number:02d}")

        try:
            grid = rho.reshape(nelx, nely, nelz)
            _np.save(f"{stem}_rho.npy", rho)
            rho_proj = grid.max(axis=2)
            image_path = f"{stem}_density.png"
            save_density_image(rho_proj.ravel(), nelx, nely, image_path)
            _save_3d_renders(grid, nelx, nely, nelz, stem, verbose=verbose)
        except Exception as _e:
            if verbose:
                print(f"[Iterator] 3D render warning: {_e}")

    # ── Paper 4 / CMAME: compute stress field (2D and 3D) ───────────────────
    stress_image_path: Optional[str] = None
    max_stress_val: Optional[float] = None
    stress_scf_val: Optional[float] = None
    stress_vm = None

    if sigma_yield is not None and rho is not None and _STRESS_AVAILABLE:
        free_dofs = solver_result.get("_bc_free")
        F_vec     = solver_result.get("_bc_F")
        if free_dofs is not None and F_vec is not None:
            nelx_s = solver_result.get("nelx", spec.nelx)
            nely_s = solver_result.get("nely", spec.nely)
            nelz_s = solver_result.get("nelz", spec.nelz) if is_3d else 0
            try:
                if is_3d and nelz_s:
                    # ── 3D stress path ───────────────────────────────────────
                    U = solve_for_displacements_3d(
                        rho, nelx_s, nely_s, nelz_s,
                        free=free_dofs, F=F_vec,
                        E0=getattr(spec, "E", 1.0),
                    )
                    stress_vm = compute_stress_field_3d(
                        U, rho, nelx_s, nely_s, nelz_s,
                        E0=getattr(spec, "E", 1.0),
                        nu=getattr(spec, "nu", 0.3),
                    )
                    # Visualise mid-z slice for the stress image
                    os.makedirs(output_dir, exist_ok=True)
                    stress_image_path = os.path.join(
                        output_dir, f"step{step_number:02d}_stress.png")
                    png_bytes = render_stress_field_3d(
                        stress_vm, rho, nelx_s, nely_s, nelz_s,
                        slice_axis="z", slice_idx=-1)
                    if png_bytes:
                        with open(stress_image_path, "wb") as _f:
                            _f.write(png_bytes)
                    else:
                        stress_image_path = None
                else:
                    # ── 2D stress path (original) ────────────────────────────
                    U = solve_for_displacements(
                        rho, nelx_s, nely_s,
                        free=free_dofs, F=F_vec,
                        E0=getattr(spec, "E", 1.0),
                        Emin=1e-9,
                        penal=3.0,
                    )
                    stress_vm = compute_stress_field(
                        U, rho, nelx_s, nely_s,
                        E0=getattr(spec, "E", 1.0),
                        nu=getattr(spec, "nu", 0.3),
                    )
                    os.makedirs(output_dir, exist_ok=True)
                    stress_image_path = os.path.join(
                        output_dir, f"step{step_number:02d}_stress.png")
                    ok = save_stress_field_png(
                        stress_vm, rho, nelx_s, nely_s, stress_image_path)
                    if not ok:
                        stress_image_path = None

                # Common post-processing for 2D and 3D
                if stress_vm is not None:
                    solid_mask = rho > 0.5
                    if solid_mask.any():
                        solid_stress = stress_vm[solid_mask]
                        max_stress_val = float(solid_stress.max())
                        mean_stress = float(solid_stress.mean())
                        stress_scf_val = (max_stress_val / mean_stress
                                          if mean_stress > 1e-12 else 0.0)
                if verbose:
                    dim_tag = "3D" if is_3d else "2D"
                    print(f"[Iterator] Stress({dim_tag}): "
                          f"max σ_vm={max_stress_val:.4f}  "
                          f"SCF={stress_scf_val:.2f}  "
                          f"σ_yield={sigma_yield:.4f}  "
                          f"{'FAIL' if (max_stress_val or 0) > sigma_yield else 'PASS'}")
            except Exception as _se:
                if verbose:
                    print(f"[Iterator] Stress computation warning: {_se}")
        elif verbose:
            print("[Iterator] Stress: BC vectors not available — skipping")

    # ── Evaluate ─────────────────────────────────────────────────────────────
    eval_checks: list[dict] = []
    eval_passed = False
    if evaluate is not None:
        try:
            eval_result = evaluate(
                solver_result, spec,
                max_iter=effective_max_iter,
                use_llm=False,
                verbose=False,
                # Paper 4: pass stress data when available
                stress_vm=stress_vm,
                sigma_yield=sigma_yield,
            )
            eval_passed = eval_result.passed
            eval_checks = [
                {
                    "name": c.name, "passed": c.passed,
                    "value": c.value, "threshold": c.threshold,
                    "message": c.message or "",
                }
                for c in eval_result.checks
            ]
        except Exception as exc:
            if verbose:
                print(f"[Iterator] Evaluator error: {exc}")
            eval_checks = checks_from_flat_dict(solver_result)
    else:
        eval_checks = checks_from_flat_dict(solver_result)

    solver_result["eval_passed"] = eval_passed
    return (solver_result, eval_checks, image_path,
            stress_image_path, max_stress_val, stress_scf_val, stress_vm)


# ─────────────────────────────────────────────────────────────────────────────
# 3D auto-visualisation
# ─────────────────────────────────────────────────────────────────────────────

def _save_3d_renders(
    grid: "np.ndarray",   # shape (nelx, nely, nelz), values in [0,1]
    nelx: int, nely: int, nelz: int,
    stem: str,            # base path without extension, e.g. "results/.../step01"
    threshold: float = 0.5,
    elev: float = 25.0,
    azim: float = -50.0,
    dpi: int = 150,
    verbose: bool = False,
) -> None:
    """
    Save three publication-ready 3D images for one design step.

    Outputs (all PNG):
        <stem>_3d_iso.png      — marching-cubes isosurface (primary figure)
        <stem>_3d_slices.png   — mid-plane density slices along X, Y, Z axes
        <stem>_3d_proj.png     — max-projection along all three axes (3-panel)

    Called automatically from _run_one() for every 3D problem step.
    Requires matplotlib (always available). scikit-image used for marching
    cubes if installed; falls back to voxel render otherwise.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    import numpy as np

    COLOR  = "#4F78A3"  # steel blue — readable on white background
    CMAP   = "viridis"

    # ── Figure 1: Isosurface (marching cubes or voxel fallback) ─────────────
    try:
        fig = plt.figure(figsize=(6, 4.5), dpi=dpi)
        ax  = fig.add_subplot(111, projection="3d")

        surface_drawn = False
        try:
            from skimage.measure import marching_cubes
            padded = np.pad(grid, 1, mode="constant", constant_values=0)
            verts, faces, normals, _ = marching_cubes(
                padded, level=threshold, spacing=(1.0, 1.0, 1.0))
            verts -= 1.0
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection

            # Compute per-face shading from face normals for depth perception
            # Average vertex normals to face normals
            face_normals = normals[faces].mean(axis=1)
            # Lighting direction: top-right-front
            light = np.array([0.5, 0.3, 0.8])
            light = light / np.linalg.norm(light)
            diffuse = np.clip(face_normals @ light, 0.2, 1.0)

            # Base colour RGB (steel blue, readable)
            base_rgb = np.array([0.31, 0.47, 0.64])  # #4F78A3
            face_colors = np.outer(diffuse, base_rgb)
            face_colors = np.clip(face_colors, 0, 1)
            # Add alpha column
            face_colors_rgba = np.hstack([
                face_colors,
                np.full((len(face_colors), 1), 0.92)
            ])

            mesh = Poly3DCollection(verts[faces], alpha=None,
                                     edgecolor="none")
            mesh.set_facecolor(face_colors_rgba)
            ax.add_collection3d(mesh)
            surface_drawn = True
        except ImportError:
            pass
        except Exception:
            pass

        if not surface_drawn:
            # Voxel fallback — lighter colour
            filled = grid > threshold
            ax.voxels(filled, facecolors="#5B8DB8", edgecolors="#3A6088",
                      alpha=0.85, linewidth=0.05)

        ax.set_xlim(0, nelx); ax.set_ylim(0, nely); ax.set_zlim(0, nelz)
        ax.set_box_aspect([nelx, nely, nelz])
        ax.set_xlabel("x", fontsize=8, labelpad=1)
        ax.set_ylabel("y", fontsize=8, labelpad=1)
        ax.set_zlabel("z", fontsize=8, labelpad=1)
        ax.tick_params(labelsize=6)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"Isosurface (ρ={threshold})", fontsize=9)
        plt.tight_layout()
        fig.savefig(f"{stem}_3d_iso.png", bbox_inches="tight", dpi=dpi)
        plt.close(fig)
    except Exception as e:
        if verbose:
            print(f"[Iterator]   iso render failed: {e}")

    # ── Figure 2: Three axis-aligned mid-plane density slices ────────────────
    try:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), dpi=dpi)
        mid = [nelx // 2, nely // 2, nelz // 2]

        panels = [
            (grid[mid[0], :, :].T,  f"X-slice  x={mid[0]}",  "y", "z"),
            (grid[:, mid[1], :].T,  f"Y-slice  y={mid[1]}",  "x", "z"),
            (grid[:, :, mid[2]].T,  f"Z-slice  z={mid[2]}",  "x", "y"),
        ]
        for ax, (data, title, xl, yl) in zip(axes, panels):
            im = ax.imshow(data, origin="lower", cmap=CMAP,
                           vmin=0, vmax=1, aspect="auto")
            ax.set_title(title, fontsize=8)
            ax.set_xlabel(xl, fontsize=7)
            ax.set_ylabel(yl, fontsize=7)
            ax.tick_params(labelsize=6)
            plt.colorbar(im, ax=ax, shrink=0.75, label="ρ")

        fig.suptitle("Density slices through mid-planes", fontsize=9)
        plt.tight_layout()
        fig.savefig(f"{stem}_3d_slices.png", bbox_inches="tight", dpi=dpi)
        plt.close(fig)
    except Exception as e:
        if verbose:
            print(f"[Iterator]   slice render failed: {e}")

    # ── Figure 3: Max-projection along all three axes ────────────────────────
    try:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), dpi=dpi)
        projs = [
            (grid.max(axis=0).T, "X-projection (max)",  "y", "z"),
            (grid.max(axis=1).T, "Y-projection (max)",  "x", "z"),
            (grid.max(axis=2).T, "Z-projection (max)",  "x", "y"),
        ]
        for ax, (data, title, xl, yl) in zip(axes, projs):
            ax.imshow(data, origin="lower", cmap="gray_r",
                      vmin=0, vmax=1, aspect="auto")
            ax.set_title(title, fontsize=8)
            ax.set_xlabel(xl, fontsize=7)
            ax.set_ylabel(yl, fontsize=7)
            ax.tick_params(labelsize=6)
            ax.axis("off")

        fig.suptitle("Max-density projections along each axis", fontsize=9)
        plt.tight_layout()
        fig.savefig(f"{stem}_3d_proj.png", bbox_inches="tight", dpi=dpi)
        plt.close(fig)
    except Exception as e:
        if verbose:
            print(f"[Iterator]   projection render failed: {e}")

    if verbose:
        print(f"[Iterator] 3D renders saved: {stem}_3d_{{iso,slices,proj}}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

def design_iterate(
    brief: Optional[str] = None,
    spec: Optional[ProblemSpec] = None,
    max_design_iters: int = 5,
    controller: str = "schedule",     # schedule = 100% pass rate, recommended
    max_solver_iter: int = 300,
    model: str = "gemini-3.1-flash-lite-preview",
    api_key: Optional[str] = None,
    output_dir: str = "design_iter_output",
    verbose: bool = False,
    sigma_yield: Optional[float] = None,   # Paper 4: yield stress constraint
    interpreter_mode: str = "llm",
    fixed_volume: bool = False,
    require_llm_success: bool = False,
) -> IterationTrace:
    """
    Full design iteration loop.

    Provide either `brief` (NL → LLM configurator) or `spec` (pre-built).
    The loop runs up to `max_design_iters` design cycles.

    Parameters
    ----------
    brief : str or None
        Natural-language design brief. Used by LLM configurator.
    spec : ProblemSpec or None
        Pre-built spec. Skips configurator.
    max_design_iters : int
        Maximum number of solve→interpret→modify cycles.
    controller : str
        Solver controller ("schedule" recommended for reliability).
    max_solver_iter : int
        Max solver iterations per design step.
    model : str
        Gemini model for interpreter and modifier.
    api_key : str or None
        Gemini API key.
    output_dir : str
        Where to save images and the trace JSON.
    verbose : bool
    sigma_yield : float or None
        [Paper 4] Yield stress threshold. When provided:
        - Computes von Mises stress after each solve
        - Saves a stress field PNG alongside the density PNG
        - Passes stress data to evaluator (adds check_max_stress gate check)
        - Passes stress image to interpreter (dual-image LLM input)
        - Forces continuation when stress constraint is violated
        When None: identical to Paper 3 behaviour.
    fixed_volume : bool
        If True, remove change_volfrac suggestions and disable implicit
        low-volume material-budget increases in spatial seed handlers.
    require_llm_success : bool
        If True, LLM interpreter modes raise an error instead of falling back
        when the provider call fails.

    Returns
    -------
    IterationTrace
    """
    os.makedirs(output_dir, exist_ok=True)
    t_total = time.time()

    # Resolve API key — treat empty string as "disabled" (--no-llm passes key="")
    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()

    # ── Step 0: Configure ────────────────────────────────────────────────────
    if spec is None:
        if brief is None:
            raise ValueError("Provide either `brief` or `spec`.")
        if verbose:
            print(f"[Iterator] Configuring from brief: {brief[:80]}...")
        config_result = configure(brief, api_key=key, verbose=verbose)
        spec = config_result.spec
        if verbose:
            print(f"[Iterator] Initial spec: {spec.nelx}×{spec.nely} "
                  f"vf={spec.volfrac}")
    else:
        if verbose:
            print(f"[Iterator] Using provided spec: {spec.nelx}×{spec.nely}")

    initial_spec_dict = spec.to_dict()
    current_spec = spec
    steps: list[DesignStep] = []
    prev_spec_dict = initial_spec_dict
    converged = False
    termination_reason = "max_design_iters reached"
    action_history: list[str] = []   # all actions applied so far, oldest first

    # ── Rollback tracking ────────────────────────────────────────────────────
    # Track the best-performing spec and compliance across all steps.
    # If a modification causes regression, rollback to the best spec and
    # try a different action — this prevents the "wandering upward" failure
    # mode visible in Frame, Portal frame, Michell truss trajectories.
    best_spec = spec
    best_compliance = float("inf")
    best_step_num = 0
    compliance_history: list[float] = []  # best_compliance at each step
    consecutive_regressions = 0
    failed_action_types: set[str] = set()  # actions that caused catastrophic regression
    # BUG-9 FIX: Track (action_name, hashable_params) tuples that have triggered a
    # rollback on this problem.  The controller+solver combination is deterministic
    # for the rule-based schedule: identical spec → identical trajectory → identical
    # bad action re-emitted -> infinite replay.  By blocking the specific
    # action+params tuple that just caused a rollback we break the replay.
    failed_action_tuples: set[tuple] = set()
    # Hard cap on rollbacks per problem — a controller that has already rolled back
    # twice is almost certainly unable to recover within the remaining step budget.
    n_rollbacks = 0
    MAX_ROLLBACKS_PER_PROBLEM = 1

    def _action_key(action_name, params):
        """Hashable representation of an (action, params) pair for blocking."""
        try:
            import json as _json
            return (action_name or "", _json.dumps(params or {}, sort_keys=True))
        except Exception:
            return (action_name or "", str(params))

    for step_num in range(1, max_design_iters + 1):
        if verbose:
            dim_str = f"{current_spec.nelx}×{current_spec.nely}"
            if current_spec.is_3d:
                dim_str += f"×{current_spec.nelz}"
            print(f"\n[Iterator] ══ Design step {step_num}/{max_design_iters} ══")
            print(f"[Iterator] Spec: {dim_str} vf={current_spec.volfrac:.3f}"
                  + (f"  max_iter={current_spec.max_iter}" if current_spec.max_iter else ""))

        # ── Solve + Evaluate ─────────────────────────────────────────────────
        (solver_result, eval_checks, image_path,
         stress_image_path, max_stress_val, stress_scf_val, stress_vm) = _run_one(
            current_spec, controller, max_solver_iter,
            output_dir, step_num, verbose,
            sigma_yield=sigma_yield,
        )

        n_pass = sum(1 for c in eval_checks if c.get("passed"))
        eval_passed = solver_result.get("eval_passed", False)

        # Track compliance trajectory for regression detection
        step_best_c = solver_result.get("best_compliance") or float("inf")
        compliance_history.append(step_best_c)

        if step_best_c < best_compliance:
            best_compliance = step_best_c
            best_spec = current_spec
            best_step_num = step_num
            consecutive_regressions = 0
        else:
            consecutive_regressions += 1

        # Detect catastrophic regression (>5× spike) — immediate rollback
        # This catches bad geometry suggestions from the LLM that place
        # material/voids in destructive locations
        catastrophic = (step_num > 1 and best_compliance > 0 and
                        step_best_c > best_compliance * 5.0)
        if catastrophic and action_history:
            last_action = action_history[-1]
            # Track which action types cause catastrophic failures
            failed_action_types.add(last_action.split("+")[0])  # primary action
            if verbose:
                print(f"[Iterator] CATASTROPHIC regression ({step_best_c/best_compliance:.0f}x) "
                      f"caused by '{last_action}'; blocking and rolling back")

        if verbose:
            fc = solver_result.get("final_compliance", 0)
            gray = solver_result.get("final_grayness", 0)
            n_gate = 11 if sigma_yield is not None else 9
            regr_tag = ""
            if step_num > 1 and step_best_c > best_compliance * 1.05:
                regr_tag = f"  ⚠ REGRESSION (best was {best_compliance:.4f} at step {best_step_num})"
            stress_tag = ""
            if sigma_yield is not None and max_stress_val is not None:
                ok = "✓" if max_stress_val <= sigma_yield else "✗"
                stress_tag = f"  σ_vm={max_stress_val:.4f}{ok}"
            print(f"[Iterator] Solve: C={fc:.4f} gray={gray:.4f} "
                  f"checks={n_pass}/{n_gate} {'PASS' if eval_passed else 'FAIL'}"
                  f"{stress_tag}{regr_tag}")

        # ── Interpret ────────────────────────────────────────────────────────
        rho = solver_result.get("rho_final")
        old_audit_dir = os.environ.get("AUTOSIMP_AUDIT_DIR")
        os.environ["AUTOSIMP_AUDIT_DIR"] = os.path.join(output_dir, "llm_audit")
        try:
            interp = interpret(
                solver_result=solver_result,
                eval_checks=eval_checks,
                spec_dict=current_spec.to_dict(),
                iteration_number=step_num,
                image_path=image_path,
                rho=rho,
                model=model,
                api_key=key,
                verbose=verbose,
                recent_actions=action_history[-4:],
                compliance_history=compliance_history,
                best_compliance_global=best_compliance,
                # Paper 4: dual-image input and stress context
                stress_image_path=stress_image_path,
                sigma_yield=sigma_yield,
                max_stress=max_stress_val,
                stress_scf=stress_scf_val,
                stress_vm=stress_vm,
                interpreter_mode=interpreter_mode,
            )
        finally:
            if old_audit_dir is None:
                os.environ.pop("AUTOSIMP_AUDIT_DIR", None)
            else:
                os.environ["AUTOSIMP_AUDIT_DIR"] = old_audit_dir

        llm_modes = {
            "llm",
            "density_only_llm",
            "stress_only_llm",
            "numeric_only_llm",
            "global_only_llm",
        }
        if require_llm_success and interpreter_mode in llm_modes and not interp.llm_used:
            raise RuntimeError(
                "LLM interpreter was required but the provider call did not succeed: "
                f"{interp.error or 'no provider response'}"
            )

        if fixed_volume:
            before = len(interp.modification_suggestions)
            interp.modification_suggestions = [
                s for s in interp.modification_suggestions
                if s.action != "change_volfrac"
            ]
            if verbose and len(interp.modification_suggestions) != before:
                print("[Iterator] Fixed-volume mode: removed change_volfrac suggestion(s).")

        if verbose:
            print(f"[Iterator] Interp: should_continue={interp.should_continue} "
                  f"suggestions={len(interp.modification_suggestions)}")
            if interp.stopping_reason:
                print(f"[Iterator] Stop reason: {interp.stopping_reason}")

        # Compute spec diff vs. previous step
        current_spec_dict = current_spec.to_dict()
        diff = spec_diff(
            ProblemSpec.from_dict(prev_spec_dict),
            ProblemSpec.from_dict(current_spec_dict),
        )

        # ── Decide whether to modify ─────────────────────────────────────────
        applied_action = None
        applied_params = None
        mod_explanation = "No modification applied."
        mod_valid = True
        next_spec = current_spec

        if not interp.should_continue:
            converged = True
            termination_reason = interp.stopping_reason or "interpreter: converged"

        elif not interp.modification_suggestions:
            termination_reason = "no modification suggestions from interpreter"
            converged = eval_passed

        else:
            # ── Rollback on regression ───────────────────────────────────────
            # Immediate rollback on catastrophic spike OR 2+ consecutive regressions
            should_rollback = (
                (catastrophic and best_step_num < step_num) or
                (consecutive_regressions >= 2 and best_step_num < step_num)
            )
            if should_rollback:
                if verbose:
                    reason = "catastrophic spike" if catastrophic else f"{consecutive_regressions} consecutive regressions"
                    print(f"[Iterator] ROLLBACK ({reason}) — reverting to step "
                          f"{best_step_num} spec (C={best_compliance:.4f})")
                current_spec = best_spec
                current_spec_dict = current_spec.to_dict()
                consecutive_regressions = 0
                # BUG-9 FIX: capture the (action, params) that just caused the
                # regression so an identical deterministic schedule cannot
                # re-emit it on the next pass.
                if steps:
                    prev_applied_action = steps[-1].applied_action
                    prev_applied_params = steps[-1].applied_params
                    if prev_applied_action:
                        failed_action_tuples.add(
                            _action_key(prev_applied_action, prev_applied_params))
                        if verbose:
                            print(f"[Iterator] Blacklisted action tuple: "
                                  f"{prev_applied_action}({prev_applied_params})")
                # BUG-9 FIX: hard cap on rollbacks. A controller that has already
                # rolled back once is almost certainly unable to recover within
                # the remaining step budget under a deterministic schedule.
                n_rollbacks += 1
                if n_rollbacks > MAX_ROLLBACKS_PER_PROBLEM:
                    termination_reason = (
                        f"rollback cap reached ({n_rollbacks} rollbacks; "
                        f"deterministic replay likely)")
                    converged = eval_passed
                    if verbose:
                        print(f"[Iterator] Stopping — {termination_reason}")
                    # Record this step (no modification applied) and break
                    applied_action = None
                    applied_params = None
                    mod_explanation = "Stopped: rollback cap reached."
                    mod_valid = True
                    next_spec = current_spec
                    step = DesignStep(
                        step_number=step_num,
                        spec=current_spec_dict,
                        spec_diff_from_prev=diff,
                        final_compliance=solver_result.get("final_compliance"),
                        best_compliance=solver_result.get("best_compliance"),
                        final_grayness=solver_result.get("final_grayness"),
                        n_iter=solver_result.get("n_iter"),
                        wall_time_s=solver_result.get("wall_time_s", 0.0),
                        eval_passed=eval_passed,
                        checks=eval_checks,
                        n_checks_passed=n_pass,
                        topology_description=interp.topology_description,
                        structural_assessment=interp.structural_assessment,
                        should_continue=interp.should_continue,
                        stopping_reason=termination_reason,
                        suggestions=[
                            {"action": s.action, "rationale": s.rationale,
                             "priority": s.priority, "params": s.params}
                            for s in interp.modification_suggestions
                        ],
                        applied_action=None,
                        applied_params=None,
                        modification_explanation=mod_explanation,
                        modification_valid=True,
                        density_image=image_path,
                        stress_image=stress_image_path,
                        max_stress=max_stress_val,
                        stress_scf=stress_scf_val,
                        stress_check_passed=(
                            max_stress_val is not None
                            and sigma_yield is not None
                            and max_stress_val <= sigma_yield
                        ) if sigma_yield is not None else None,
                        volfrac_actual=solver_result.get("volfrac_actual"),
                        stress_ratio=(
                            max_stress_val / sigma_yield
                            if max_stress_val is not None and sigma_yield else None
                        ),
                        passive_solid_fraction=solver_result.get("passive_solid_fraction", 0.0),
                        seeded_fraction=solver_result.get("seeded_fraction", 0.0),
                    )
                    steps.append(step)
                    break

            # Filter out blocked action types from suggestions
            if failed_action_types:
                filtered = [s for s in interp.modification_suggestions
                            if s.action not in failed_action_types]
                if filtered:
                    interp.modification_suggestions = filtered
                    if verbose:
                        print(f"[Iterator] Filtered out blocked actions: {failed_action_types}")

            # BUG-9 FIX: Filter out specific (action, params) tuples that have
            # already triggered a rollback. Without this, a deterministic
            # controller will re-emit the same bad action on the next pass.
            if failed_action_tuples:
                filtered_t = [s for s in interp.modification_suggestions
                              if _action_key(s.action, s.params)
                              not in failed_action_tuples]
                if len(filtered_t) < len(interp.modification_suggestions):
                    if verbose:
                        n_removed = (len(interp.modification_suggestions)
                                     - len(filtered_t))
                        print(f"[Iterator] Filtered {n_removed} blocked "
                              f"action tuples ({len(failed_action_tuples)} "
                              f"total blocked).")
                    interp.modification_suggestions = filtered_t
                # If all suggestions got filtered out, the controller can only
                # propose actions we've already tried and rolled back from. Stop.
                if not interp.modification_suggestions:
                    termination_reason = (
                        "all suggestions blocked by prior rollbacks "
                        "(deterministic replay prevented)")
                    converged = eval_passed
                    if verbose:
                        print(f"[Iterator] Stopping - {termination_reason}")
                    applied_action = None
                    applied_params = None
                    mod_explanation = "Stopped: all suggestions blocked."
                    mod_valid = True
                    next_spec = current_spec
                    step = DesignStep(
                        step_number=step_num,
                        spec=current_spec_dict,
                        spec_diff_from_prev=diff,
                        final_compliance=solver_result.get("final_compliance"),
                        best_compliance=solver_result.get("best_compliance"),
                        final_grayness=solver_result.get("final_grayness"),
                        n_iter=solver_result.get("n_iter"),
                        wall_time_s=solver_result.get("wall_time_s", 0.0),
                        eval_passed=eval_passed,
                        checks=eval_checks,
                        n_checks_passed=n_pass,
                        topology_description=interp.topology_description,
                        structural_assessment=interp.structural_assessment,
                        should_continue=interp.should_continue,
                        stopping_reason=termination_reason,
                        suggestions=[],
                        applied_action=None,
                        applied_params=None,
                        modification_explanation=mod_explanation,
                        modification_valid=True,
                        density_image=image_path,
                        stress_image=stress_image_path,
                        max_stress=max_stress_val,
                        stress_scf=stress_scf_val,
                        stress_check_passed=(
                            max_stress_val is not None
                            and sigma_yield is not None
                            and max_stress_val <= sigma_yield
                        ) if sigma_yield is not None else None,
                        volfrac_actual=solver_result.get("volfrac_actual"),
                        stress_ratio=(
                            max_stress_val / sigma_yield
                            if max_stress_val is not None and sigma_yield else None
                        ),
                        passive_solid_fraction=solver_result.get("passive_solid_fraction", 0.0),
                        seeded_fraction=solver_result.get("seeded_fraction", 0.0),
                    )
                    steps.append(step)
                    break

            # Apply best valid suggestion — try compound actions when possible
            old_fixed_volume = os.environ.get("AUTOSIMP_FIXED_VOLUME")
            if fixed_volume:
                os.environ["AUTOSIMP_FIXED_VOLUME"] = "1"
            try:
                mod_result: ModificationResult = modify_top_n(
                    current_spec, interp, n=3,
                    model=model, api_key=key, verbose=verbose,
                    fixed_volume=fixed_volume)
            finally:
                if fixed_volume:
                    if old_fixed_volume is None:
                        os.environ.pop("AUTOSIMP_FIXED_VOLUME", None)
                    else:
                        os.environ["AUTOSIMP_FIXED_VOLUME"] = old_fixed_volume

            applied_action = mod_result.applied_action
            applied_params = mod_result.applied_params
            mod_explanation = mod_result.explanation
            mod_valid = mod_result.is_valid

            if mod_valid:
                next_spec = mod_result.new_spec
                if verbose:
                    print(f"[Iterator] Modified: {applied_action} — {mod_explanation}")
            else:
                if verbose:
                    print(f"[Iterator] Modification invalid: "
                          f"{mod_result.validation_errors} — keeping current spec.")
                next_spec = current_spec
                termination_reason = (
                    f"modifier produced invalid spec: {mod_result.validation_errors}")
                converged = False

            # Stagnation check: if spec didn't actually change, stop
            if next_spec.to_dict() == current_spec.to_dict() and step_num > 1:
                converged = eval_passed
                termination_reason = "stagnation: modification produced no spec change"
                if verbose:
                    print("[Iterator] Stagnation detected — stopping.")

        # ── Record step ──────────────────────────────────────────────────────
        step = DesignStep(
            step_number=step_num,
            spec=current_spec_dict,
            spec_diff_from_prev=diff,
            final_compliance=solver_result.get("final_compliance"),
            best_compliance=solver_result.get("best_compliance"),
            final_grayness=solver_result.get("final_grayness"),
            n_iter=solver_result.get("n_iter"),
            wall_time_s=solver_result.get("wall_time_s", 0.0),
            eval_passed=eval_passed,
            checks=eval_checks,
            n_checks_passed=n_pass,
            topology_description=interp.topology_description,
            structural_assessment=interp.structural_assessment,
            should_continue=interp.should_continue,
            stopping_reason=interp.stopping_reason,
            suggestions=[
                {"action": s.action, "rationale": s.rationale,
                 "priority": s.priority, "params": s.params}
                for s in interp.modification_suggestions
            ],
            applied_action=applied_action,
            applied_params=applied_params,
            modification_explanation=mod_explanation,
            modification_valid=mod_valid,
            density_image=image_path,
            # Paper 4: stress fields
            stress_image=stress_image_path,
            max_stress=max_stress_val,
            stress_scf=stress_scf_val,
            stress_check_passed=(
                max_stress_val is not None and sigma_yield is not None
                and max_stress_val <= sigma_yield
            ) if sigma_yield is not None else None,
            volfrac_actual=solver_result.get("volfrac_actual"),
            stress_ratio=(
                max_stress_val / sigma_yield
                if max_stress_val is not None and sigma_yield else None
            ),
            passive_solid_fraction=solver_result.get("passive_solid_fraction", 0.0),
            seeded_fraction=solver_result.get("seeded_fraction", 0.0),
            action_diagnostics=_spatial_action_diagnostics(
                applied_action, applied_params, stress_vm, rho, current_spec_dict),
            interpreter_llm_used=interp.llm_used,
            interpreter_error=interp.error,
        )
        steps.append(step)
        prev_spec_dict = current_spec_dict
        current_spec = next_spec
        if applied_action:
            action_history.append(applied_action)

        if converged:
            break

    total_time = round(time.time() - t_total, 2)

    for i, step in enumerate(steps[:-1]):
        diag = step.action_diagnostics
        if not diag:
            continue
        next_stress = steps[i + 1].max_stress
        curr_stress = step.max_stress
        if next_stress is None or curr_stress is None:
            continue
        diag["next_step_max_stress"] = round(float(next_stress), 6)
        diag["next_step_stress_delta"] = round(float(next_stress - curr_stress), 6)
        diag["next_step_stress_reduction_pct"] = (
            round(float((curr_stress - next_stress) / curr_stress * 100.0), 3)
            if curr_stress else None
        )

    # ── Save best-step density + stress images ────────────────────────────
    # Copy both images from the best-performing step to clearly named files.
    if steps:
        best_step_obj = min(steps, key=lambda s: s.best_compliance or float("inf"))
        import shutil
        if best_step_obj.density_image and os.path.exists(best_step_obj.density_image):
            best_img_path = os.path.join(output_dir, "best_density.png")
            shutil.copy2(best_step_obj.density_image, best_img_path)
            if verbose:
                print(f"[Iterator] Best density saved: {best_img_path} "
                      f"(step {best_step_obj.step_number}, "
                      f"C={best_step_obj.best_compliance:.4f})")
        # Paper 4: also copy best stress image
        if (best_step_obj.stress_image
                and os.path.exists(best_step_obj.stress_image)):
            best_stress_path = os.path.join(output_dir, "best_stress.png")
            shutil.copy2(best_step_obj.stress_image, best_stress_path)
            if verbose:
                print(f"[Iterator] Best stress field saved: {best_stress_path}")

        # Paper 4 / CMAME: render best-step 3D isosurface, slices, projections
        # For 3D problems, load the best step's rho.npy and produce
        # best_3d_iso.png, best_3d_slices.png, best_3d_proj.png
        if current_spec.is_3d:
            import numpy as _np
            best_sn = best_step_obj.step_number
            best_rho_path = os.path.join(
                output_dir, f"step{best_sn:02d}_rho.npy")
            if os.path.exists(best_rho_path):
                try:
                    rho_best = _np.load(best_rho_path)
                    nelx_b = current_spec.nelx
                    nely_b = current_spec.nely
                    nelz_b = current_spec.nelz
                    grid_best = rho_best.reshape(nelx_b, nely_b, nelz_b)
                    best_stem = os.path.join(output_dir, "best")
                    _save_3d_renders(grid_best, nelx_b, nely_b, nelz_b,
                                     best_stem, verbose=verbose)
                    if verbose:
                        print(f"[Iterator] Best 3D renders saved: "
                              f"{best_stem}_3d_iso.png, "
                              f"{best_stem}_3d_slices.png, "
                              f"{best_stem}_3d_proj.png "
                              f"(step {best_sn})")
                except Exception as _e3d:
                    if verbose:
                        print(f"[Iterator] Best 3D render failed: {_e3d}")
            elif verbose:
                print(f"[Iterator] Best rho.npy not found: {best_rho_path}")

    trace = IterationTrace(
        brief=brief,
        initial_spec=initial_spec_dict,
        steps=steps,
        final_spec=current_spec.to_dict(),
        converged=converged,
        termination_reason=termination_reason,
        total_wall_time_s=total_time,
        fixed_volume=fixed_volume,
    )

    # Save trace
    trace_path = os.path.join(output_dir, "iteration_trace.json")
    with open(trace_path, "w") as f:
        json.dump(
            {
                "brief": trace.brief,
                "initial_spec": trace.initial_spec,
                "final_spec": trace.final_spec,
                "converged": trace.converged,
                "termination_reason": trace.termination_reason,
                "total_wall_time_s": trace.total_wall_time_s,
                # Paper 4: stress mode metadata
                "stress_mode": sigma_yield is not None,
                "sigma_yield": sigma_yield,
                "fixed_volume": fixed_volume,
                "steps": [
                    {k: (v if not isinstance(v, np.floating) else float(v))
                     for k, v in vars(s).items()
                     if k != "spec"}  # omit full spec per step (verbose)
                    for s in steps
                ],
                "eval_summary": trace.to_eval_dict(),
            },
            f, indent=2, default=str)

    if verbose:
        print(f"\n[Iterator] Trace saved: {trace_path}")
        print(f"[Iterator] Steps: {len(steps)}, converged: {converged}")
        print(f"[Iterator] Reason: {termination_reason}")
        print(f"[Iterator] Total time: {total_time:.1f}s")

    return trace


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="AutoSIMP Design Iterator — LLM-driven iterative TO")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("brief", nargs="?", default=None,
                       help="Natural-language design brief")
    group.add_argument("--spec", type=str, default=None,
                       help="Path to a ProblemSpec JSON file")

    parser.add_argument("--max-iters", type=int, default=5,
                        help="Max design iteration cycles (default 5)")
    parser.add_argument("--controller", type=str, default="schedule",
                        choices=["schedule", "llm", "none"],
                        help="Solver controller (default: schedule)")
    parser.add_argument("--solver-iters", type=int, default=300,
                        help="Max solver iterations per step (default 300)")
    parser.add_argument("--model", type=str, default="gemini-3.1-flash-lite-preview",
                        help="Gemini model for interpreter/modifier")
    parser.add_argument("--interpreter-mode", type=str, default="llm",
                        choices=[
                            "llm", "rule", "hotspot_spatial", "random_spatial",
                            "density_only_llm", "stress_only_llm",
                            "numeric_only_llm", "global_only_llm",
                        ],
                        help="Outer-loop interpreter condition.")
    parser.add_argument("--fixed-volume", action="store_true",
                        help="Disable change_volfrac actions and implicit spatial-seed volume increases.")
    parser.add_argument("--require-llm-success", action="store_true",
                        help="Fail instead of falling back when an LLM interpreter mode cannot call the provider.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: results/<name>_<timestamp>)")
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    spec = None
    if args.spec:
        with open(args.spec) as f:
            spec = ProblemSpec.from_dict(json.load(f))

    # Auto-generate output dir if not specified — avoids overwriting previous runs
    if args.output_dir is None:
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if args.spec:
            base = os.path.splitext(os.path.basename(args.spec))[0]
            # strip trailing _spec suffix if present
            base = base.replace("_spec", "")
        else:
            base = "brief"
        output_dir = os.path.join("results", f"{base}_{ts}")
    else:
        output_dir = args.output_dir

    trace = design_iterate(
        brief=args.brief,
        spec=spec,
        max_design_iters=args.max_iters,
        controller=args.controller,
        max_solver_iter=args.solver_iters,
        model=args.model,
        output_dir=output_dir,
        verbose=args.verbose,
        interpreter_mode=args.interpreter_mode,
        fixed_volume=args.fixed_volume,
        require_llm_success=args.require_llm_success,
    )

    print(f"\n{'='*60}")
    print("Design Iteration Complete")
    print(f"{'='*60}")
    eval_d = trace.to_eval_dict()
    n_checks_label = "11" if eval_d.get("stress_mode") else "9"
    print(f"  Steps:          {eval_d['n_design_steps']}")
    print(f"  Converged:      {eval_d['converged']}")
    print(f"  Termination:    {eval_d['termination_reason']}")
    print(f"  Final C:        {eval_d.get('final_compliance', 'N/A')}")
    print(f"  Best C (any):   {eval_d.get('best_compliance_any_step', 'N/A')}")
    print(f"  Recorded check status: {eval_d.get('n_checks_passed_final', 'N/A')}/{n_checks_label}")
    if eval_d.get("stress_mode"):
        stress_passed = eval_d.get("stress_check_passed_per_step", [])
        final_stress = stress_passed[-1] if stress_passed else None
        print(f"  Stress check:   {'PASS' if final_stress else 'FAIL' if final_stress is False else 'N/A'} (final step)")
    print(f"  Actions taken:  {eval_d.get('applied_actions', [])}")
    print(f"  Total time:     {eval_d['total_wall_time_s']}s")
    print(f"  Trace:          {output_dir}/iteration_trace.json")


if __name__ == "__main__":
    main()
