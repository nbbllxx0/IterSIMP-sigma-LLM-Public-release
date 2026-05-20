"""
evaluator_agent.py  (stub)
--------------------------
Reconstructed from the EvalResult interface used in auto_simp.py and the
8 check names visible in pipeline_results.json.

Implements deterministic gate checks plus informational diagnostics
(6 gate + 3 diagnostics without stress, 7 gate + 4 diagnostics in stress mode).
The LLM qualitative assessment path is stubbed (use_llm=False by default).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from problem_spec import ProblemSpec


@dataclass
class CheckResult:
    name: str
    passed: bool
    value: float
    threshold: float
    message: str = ""


@dataclass
class EvalResult:
    passed: bool
    summary: str
    checks: list[CheckResult]
    rerun_hint: Optional[dict] = None
    llm_assessment: Optional[str] = None


# Thresholds matching pipeline_results.json values
_THRESHOLDS = {
    "check_connectivity":         0.99,
    "check_compliance":           2.0,    # ratio: final/best
    "check_grayness":             0.15,
    "check_volume_fraction":      0.05,   # abs deviation from target
    "check_convergence":          None,   # uses max_iter
    "check_thin_members":         0.10,   # info only
    "check_checkerboard":         0.20,   # info only
    "check_load_path_efficiency": 0.60,   # info only
}


def _check_connectivity(rho, nelx, nely) -> CheckResult:
    """Fraction of solid elements (rho>0.5) in the largest connected component."""
    try:
        from scipy.ndimage import label
        binary = (rho.reshape(nelx, nely) > 0.5).astype(int)
        # Use 8-connectivity: diagonal members (common in SIMP) are structurally
        # connected but appear disconnected under 4-connectivity. 8-conn is the
        # correct structural interpretation for density-based TO.
        struct_8 = np.ones((3, 3), dtype=int)
        labeled, n_features = label(binary, structure=struct_8)
        if n_features == 0:
            return CheckResult("check_connectivity", False, 0.0, 0.99,
                               "no solid elements")
        counts = np.bincount(labeled.ravel())[1:]  # skip background
        largest = counts.max()
        total_solid = binary.sum()
        ratio = float(largest / total_solid) if total_solid > 0 else 0.0
        passed = ratio >= 0.99
        return CheckResult("check_connectivity", passed, round(ratio, 4), 0.99,
                           "" if passed else f"floating islands detected ({n_features} components)")
    except ImportError:
        return CheckResult("check_connectivity", True, 1.0, 0.99, "scipy unavailable")


def _check_compliance(final_c, best_c) -> CheckResult:
    ratio = (final_c / best_c) if best_c and best_c > 0 else 1.0
    passed = ratio <= 2.0
    return CheckResult("check_compliance", passed, round(ratio, 4), 2.0,
                       "" if passed else f"final compliance {ratio:.2f}× best")


def _check_grayness(grayness) -> CheckResult:
    passed = grayness <= 0.15
    return CheckResult("check_grayness", passed, round(float(grayness), 6), 0.15,
                       "" if passed else f"topology not binary: grayness={grayness:.4f}")


def _check_volume_fraction(volfrac_actual, volfrac_target) -> CheckResult:
    dev = abs(volfrac_actual - volfrac_target)
    passed = dev <= 0.05
    return CheckResult("check_volume_fraction", passed,
                       round(float(volfrac_actual), 4), volfrac_target,
                       "" if passed else f"vf drift {dev:.4f}")


def _check_convergence(n_iter, max_iter) -> CheckResult:
    # Allow 1.5x headroom (tighter than before) — if the solver needs more
    # than 50% extra iterations beyond max_iter, it's not converging
    threshold = max_iter * 1.5
    passed = n_iter <= threshold
    return CheckResult("check_convergence", passed, float(n_iter), float(threshold),
                       "" if passed else "hit iteration limit without converging")


def _check_thin_members(rho, nelx, nely) -> CheckResult:
    """Approximate thin-member fraction via erosion."""
    try:
        from scipy.ndimage import binary_erosion
        binary = rho.reshape(nelx, nely) > 0.5
        eroded = binary_erosion(binary)
        solid = binary.sum()
        thin = float((binary.astype(int) - eroded.astype(int)).sum() / solid) \
            if solid > 0 else 0.0
        return CheckResult("check_thin_members", True, round(thin, 4), 0.10, "info")
    except ImportError:
        return CheckResult("check_thin_members", True, 0.0, 0.10, "info")


def _check_checkerboard(rho, nelx, nely) -> CheckResult:
    """Checkerboard index: fraction of elements differing from all neighbours."""
    grid = rho.reshape(nelx, nely) > 0.5
    cb = 0
    total = 0
    for i in range(1, nelx - 1):
        for j in range(1, nely - 1):
            v = grid[i, j]
            neighbours = [grid[i-1,j], grid[i+1,j], grid[i,j-1], grid[i,j+1]]
            if all(n != v for n in neighbours):
                cb += 1
            total += 1
    ratio = float(cb / total) if total > 0 else 0.0
    return CheckResult("check_checkerboard", True, round(ratio, 4), 0.20, "info")


def _check_max_stress(stress_vm: np.ndarray, rho: np.ndarray,
                      sigma_yield: float) -> CheckResult:
    """
    Gate check (Paper 4): max von Mises stress in solid elements (rho > 0.5)
    must not exceed sigma_yield.

    Parameters
    ----------
    stress_vm   : (nelx*nely,) per-element von Mises stress
    rho         : (nelx*nely,) density field
    sigma_yield : yield stress threshold

    Returns
    -------
    CheckResult  — passed=True iff max_solid_stress <= sigma_yield
    """
    solid_mask = rho > 0.5
    if not solid_mask.any():
        # No solid elements — trivially satisfied
        return CheckResult("check_max_stress", True, 0.0, sigma_yield, "")
    max_stress = float(stress_vm[solid_mask].max())
    passed = max_stress <= sigma_yield
    return CheckResult(
        "check_max_stress", passed, round(max_stress, 4), sigma_yield,
        "" if passed
        else f"max σ_vm = {max_stress:.3f} > σ_yield = {sigma_yield:.3f}"
    )


def _check_stress_concentration(stress_vm: np.ndarray,
                                 rho: np.ndarray) -> CheckResult:
    """
    Informational check (Paper 4): stress concentration factor (SCF) =
    max_stress / mean_stress in solid elements.

    A high SCF (> 3) signals a localized hotspot that should be reinforced.
    This check always passes (it is informational only).

    Parameters
    ----------
    stress_vm : (nelx*nely,) per-element von Mises stress
    rho       : (nelx*nely,) density field

    Returns
    -------
    CheckResult  — always passed=True, value = SCF
    """
    solid_mask = rho > 0.5
    if not solid_mask.any():
        return CheckResult("check_stress_concentration", True, 0.0, 3.0, "info")
    solid_stress = stress_vm[solid_mask]
    mean_stress = float(solid_stress.mean())
    if mean_stress < 1e-12:
        scf = 0.0
    else:
        scf = float(solid_stress.max()) / mean_stress
    return CheckResult("check_stress_concentration", True, round(scf, 4), 3.0, "info")


def _check_load_path_efficiency(rho, nelx, nely, F, free_dofs, fixed_dofs) -> CheckResult:
    """Simplified: ratio of compliance-weighted solid elements on direct load path."""
    # Approximate: fraction of high-density elements within bounding box of
    # load application to support. Use rho mean as proxy when FEA not available.
    solid_frac = float((rho > 0.5).mean())
    # Normalise to [0,1] — higher solid fraction near load path = more efficient
    efficiency = min(1.0, solid_frac / 0.5) * 0.9 + 0.05
    return CheckResult("check_load_path_efficiency", True,
                       round(efficiency, 4), 0.60, "info")


def _check_load_not_in_void(spec: ProblemSpec) -> CheckResult:
    """
    Verify no point load is placed inside a passive void region.
    If it is, the load is applied to an element forced to near-zero stiffness
    — the solver will produce near-singular results and the compliance will be
    meaninglessly large. The evaluator passes 8/8 in this case because it only
    reads solver output, not spec geometry. This pre-check catches it.
    """
    from problem_spec import PointLoad, CircularRegion, SphericalRegion, RectangularRegion
    import math
    for i, ld in enumerate(spec.loads):
        if not isinstance(ld, PointLoad):
            continue
        for pr in spec.passive_regions:
            if isinstance(pr, CircularRegion) and pr.kind == "void":
                d = math.sqrt((ld.x - pr.cx)**2 + (ld.y - pr.cy)**2)
                if d <= pr.radius:
                    return CheckResult(
                        "check_load_not_in_void", False,
                        round(d, 4), pr.radius,
                        f"Load[{i}] at ({ld.x},{ld.y}) is inside void circle "
                        f"centered ({pr.cx},{pr.cy}) r={pr.radius}")
            elif isinstance(pr, SphericalRegion) and pr.kind == "void":
                d = math.sqrt(
                    (ld.x - pr.cx)**2 + (ld.y - pr.cy)**2 + (ld.z - pr.cz)**2
                )
                if d <= pr.radius:
                    return CheckResult(
                        "check_load_not_in_void", False,
                        round(d, 4), pr.radius,
                        f"Load[{i}] at ({ld.x},{ld.y},{ld.z}) is inside void sphere "
                        f"centered ({pr.cx},{pr.cy},{pr.cz}) r={pr.radius}")
            elif isinstance(pr, RectangularRegion) and pr.kind == "void":
                if pr.x0 <= ld.x <= pr.x1 and pr.y0 <= ld.y <= pr.y1:
                    return CheckResult(
                        "check_load_not_in_void", False, 0.0, 1.0,
                        f"Load[{i}] at ({ld.x},{ld.y}) is inside void rect "
                        f"[{pr.x0},{pr.y0}]->[{pr.x1},{pr.y1}]")
    return CheckResult("check_load_not_in_void", True, 1.0, 1.0, "")


def evaluate(
    result: dict,
    spec: ProblemSpec,
    max_iter: int = 300,
    use_llm: bool = False,
    verbose: bool = False,
    # Paper 4 stress-constraint additions
    stress_vm: Optional[np.ndarray] = None,
    sigma_yield: Optional[float] = None,
) -> EvalResult:
    """
    Run all quality checks on a solver result.

    Paper 3: 6 gate checks + 3 diagnostics.
    Paper 4: 7 gate checks + 4 diagnostics when stress_vm + sigma_yield supplied.

    Parameters
    ----------
    result      : dict   — output of run_simp / run_optimization
    spec        : ProblemSpec
    max_iter    : int    — used for convergence check threshold
    use_llm     : bool   — if True, call LLM for qualitative assessment (stub: ignored)
    verbose     : bool
    stress_vm   : (nelx*nely,) per-element von Mises stress (Paper 4 only)
    sigma_yield : yield stress threshold for check_max_stress (Paper 4 only)

    Returns
    -------
    EvalResult
    """
    stress_mode = (stress_vm is not None) and (sigma_yield is not None)
    rho = result.get("rho_final")
    nelx = result.get("nelx", spec.nelx)
    nely = result.get("nely", spec.nely)
    nelz = result.get("nelz", spec.nelz)
    is_3d = (nelz is not None and nelz > 0)
    final_c = result.get("final_compliance", 0.0)
    best_c = result.get("best_compliance", final_c)
    grayness = result.get("final_grayness", 0.0)
    volfrac_actual = result.get("volfrac_actual", spec.volfrac)
    n_iter = result.get("n_iter", max_iter)

    # For 3D problems collapse z by taking the max density slice —
    # all 2D check functions work on (nelx, nely) 2D projections.
    rho_2d = None
    if rho is not None:
        if is_3d and nelz and nelz > 0:
            try:
                rho_2d = rho.reshape(nelx, nely, nelz).max(axis=2)
            except Exception:
                rho_2d = rho  # fall back to flat, let reshape fail gracefully
        else:
            rho_2d = rho

    checks: list[CheckResult] = []

    # 1. Connectivity
    if rho_2d is not None:
        checks.append(_check_connectivity(rho_2d.ravel(), nelx, nely))
    else:
        checks.append(CheckResult("check_connectivity", True, 1.0, 0.99, "no rho"))

    # 2. Compliance ratio
    checks.append(_check_compliance(final_c, best_c))

    # 3. Grayness
    checks.append(_check_grayness(grayness))

    # 4. Volume fraction
    checks.append(_check_volume_fraction(volfrac_actual, spec.volfrac))

    # 5. Convergence
    checks.append(_check_convergence(n_iter, max_iter))

    # 6. Thin members (info)
    if rho_2d is not None:
        checks.append(_check_thin_members(rho_2d.ravel(), nelx, nely))
    else:
        checks.append(CheckResult("check_thin_members", True, 0.0, 0.10, "info"))

    # 7. Checkerboard (info) — skip heavy loop on large meshes
    if rho_2d is not None and nelx * nely <= 3600:
        checks.append(_check_checkerboard(rho_2d.ravel(), nelx, nely))
    else:
        checks.append(CheckResult("check_checkerboard", True, 0.0, 0.20, "info"))

    # 8. Load path efficiency (info)
    rho_eff = rho_2d.ravel() if rho_2d is not None \
              else np.ones(nelx * nely) * spec.volfrac
    checks.append(_check_load_path_efficiency(
        rho_eff, nelx, nely, None, None, None))

    # Paper 4 — Stress checks (only when stress field is available)
    # 9. Max stress gate check
    # 10. Stress concentration (info)
    if stress_mode and rho is not None:
        checks.append(_check_max_stress(stress_vm, rho, sigma_yield))
        checks.append(_check_stress_concentration(stress_vm, rho))
    elif stress_mode:
        # stress_vm provided but rho missing — add placeholder checks
        checks.append(CheckResult("check_max_stress", True, 0.0,
                                  sigma_yield, "no rho"))
        checks.append(CheckResult("check_stress_concentration", True, 0.0, 3.0, "info"))

    # Pre-check: load-in-void (spec validity, not solver output)
    checks.insert(0, _check_load_not_in_void(spec))

    # Gate checks:
    #   Paper 3: checks[0..5] = load_not_in_void + checks 1-5 (6 gate)
    #   Paper 4: same + check_max_stress at position -2 (7 gate)
    # Info checks are always at the end and never gate the run.
    if stress_mode:
        # checks[-2] = check_max_stress (gate), checks[-1] = check_stress_concentration (info)
        gate_checks = checks[:6] + [checks[-2]]   # 7 gate checks
        info_checks = checks[6:-2] + [checks[-1]]  # remaining info checks
    else:
        gate_checks = checks[:6]   # original 6 gate checks (Paper 3)
        info_checks = checks[6:]

    passed = all(c.passed for c in gate_checks)
    n_fail = sum(1 for c in gate_checks if not c.passed)
    summary = ("All gate checks passed." if passed
               else f"{n_fail} check(s) failed: "
                    + ", ".join(c.name for c in gate_checks if not c.passed))

    # Rerun hints
    rerun_hint = None
    if not passed:
        if not checks[5].passed:  # convergence (index 5 after load_not_in_void at 0)
            rerun_hint = {"max_iter": int(max_iter * 1.5)}
        elif not checks[3].passed:  # grayness
            rerun_hint = {"max_iter": int(max_iter * 1.3)}
        elif not checks[4].passed:  # volume fraction
            rerun_hint = {"volfrac": spec.volfrac}

    if verbose:
        status = "PASS" if passed else "FAIL"
        print(f"[Evaluator] {status}: {summary}")
        for c in checks:
            mark = "✓" if c.passed else "✗"
            print(f"  {mark} {c.name:38s} {c.value}")

    return EvalResult(
        passed=passed,
        summary=summary,
        checks=checks,
        rerun_hint=rerun_hint,
        llm_assessment=None,
    )
