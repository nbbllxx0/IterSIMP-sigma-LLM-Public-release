"""
run_benchmark.py
----------------
Benchmark runner for Paper 3 — 22 problems (16 2D + 6 3D).
Every run saves to its own timestamped directory. Nothing overwrites.

Usage:
    python run_benchmark.py                   # all 22 problems
    python run_benchmark.py --skip-3d         # 16 2D only  (~1-2 hr)
    python run_benchmark.py --only-3d         # 6 3D only   (~3 hr)
    python run_benchmark.py --only-2d-iter    # 13 iter-expected 2D
    python run_benchmark.py --only-control    # 3 control problems
    python run_benchmark.py --no-llm          # rule-based ablation
    python run_benchmark.py --problems bridge_sparse mbb_3d
    python run_benchmark.py --max-iters 3 --solver-iters 80  # quick test

Problems (22):
    2D iteration-expected (13): bridge_sparse, bridge_with_hole,
        cantilever_two_holes, cantilever_15pct, asymmetric_low_vf,
        frame_structure, l_bracket, t_bracket, simply_supported_beam,
        portal_frame, mbb_asymmetric, deep_beam, michell_truss
    2D control (3): cantilever_basic, mbb_beam, dual_load
    3D (6): cantilever_3d, mbb_3d, bridge_3d, l_bracket_3d,
            michell_3d, torsion_3d
"""

from __future__ import annotations

from utf8_console import ensure_utf8_stdout

ensure_utf8_stdout()

import argparse, json, os, subprocess, sys, time
import traceback
import numpy as np
from datetime import datetime
from api_key_loader import load_gemini_api_key
from problem_spec import (ProblemSpec, EdgeSupport, PointSupport,
                          PointLoad, DistributedLoad,
                          CircularRegion, SphericalRegion, RectangularRegion)

# ─── 2D iteration-expected (17: original 7 + 4 reclassified from ctrl + 6 new)
# Reclassified: t_bracket, portal_frame, deep_beam, michell_truss all
# took 2-5 design steps in experiments → they genuinely benefit from iteration.
# ─────────────────────────────────────────────────────────────────────────────
PROBLEMS_2D_ITER = {
    # original 7 — volfrac reduced ~30% to force multi-step iteration
    "bridge_sparse": ProblemSpec(
        Lx=4.0, Ly=1.0, nelx=80, nely=20, volfrac=0.18,
        supports=[PointSupport(x=0.0, y=0.0, constraint="fixed"),
                  PointSupport(x=4.0, y=0.0, constraint="roller_x")],
        loads=[DistributedLoad(edge="top", magnitude=-1.0)]),
    "bridge_with_hole": ProblemSpec(
        Lx=4.0, Ly=1.0, nelx=80, nely=20, volfrac=0.25,
        supports=[PointSupport(x=0.0, y=0.0, constraint="fixed"),
                  PointSupport(x=4.0, y=0.0, constraint="roller_x")],
        loads=[DistributedLoad(edge="top", magnitude=-1.0)],
        passive_regions=[CircularRegion(cx=2.0, cy=0.5, radius=0.18, kind="void")]),
    "cantilever_two_holes": ProblemSpec(
        Lx=2.0, Ly=1.0, nelx=80, nely=40, volfrac=0.25,
        supports=[EdgeSupport(edge="left", constraint="fixed")],
        loads=[PointLoad(x=2.0, y=0.5, fy=-1.0)],
        passive_regions=[CircularRegion(cx=0.7, cy=0.5, radius=0.15, kind="void"),
                         CircularRegion(cx=1.4, cy=0.5, radius=0.15, kind="void")]),
    "cantilever_15pct": ProblemSpec(
        Lx=2.0, Ly=1.0, nelx=60, nely=30, volfrac=0.12,
        supports=[EdgeSupport(edge="left", constraint="fixed")],
        loads=[PointLoad(x=2.0, y=0.5, fy=-1.0)]),
    "asymmetric_low_vf": ProblemSpec(
        Lx=3.0, Ly=1.0, nelx=90, nely=30, volfrac=0.18,
        supports=[EdgeSupport(edge="left", constraint="fixed")],
        loads=[PointLoad(x=3.0, y=0.2, fy=-1.0)]),
    "frame_structure": ProblemSpec(
        Lx=2.0, Ly=2.0, nelx=60, nely=60, volfrac=0.22,
        supports=[EdgeSupport(edge="bottom", constraint="fixed")],
        loads=[PointLoad(x=1.0, y=2.0, fy=-1.0)],
        passive_regions=[RectangularRegion(x0=0.4, y0=0.4, x1=1.6, y1=1.6, kind="void")]),
    "l_bracket": ProblemSpec(
        Lx=2.0, Ly=2.0, nelx=40, nely=40, volfrac=0.30,
        supports=[EdgeSupport(edge="top", constraint="fixed")],
        loads=[PointLoad(x=2.0, y=0.0, fy=-1.0)],
        passive_regions=[RectangularRegion(x0=1.0, y0=1.0, x1=2.0, y1=2.0, kind="void")]),
    # new 6 — volfrac reduced ~30%
    "t_bracket": ProblemSpec(
        Lx=2.0, Ly=3.0, nelx=40, nely=60, volfrac=0.25,
        supports=[EdgeSupport(edge="bottom", constraint="fixed")],
        loads=[PointLoad(x=2.0, y=2.5, fy=-1.0)],
        passive_regions=[RectangularRegion(x0=0.0, y0=1.5, x1=0.8, y1=3.0, kind="void")]),
    "simply_supported_beam": ProblemSpec(
        Lx=4.0, Ly=1.0, nelx=80, nely=20, volfrac=0.30,
        supports=[PointSupport(x=0.0, y=0.0, constraint="pin_y"),
                  PointSupport(x=4.0, y=0.0, constraint="pin_y")],
        loads=[PointLoad(x=2.0, y=1.0, fy=-1.0)]),
    "portal_frame": ProblemSpec(
        Lx=3.0, Ly=2.0, nelx=60, nely=40, volfrac=0.22,
        supports=[PointSupport(x=0.0, y=0.0, constraint="fixed"),
                  PointSupport(x=3.0, y=0.0, constraint="fixed")],
        loads=[DistributedLoad(edge="top", magnitude=-1.0)],
        passive_regions=[RectangularRegion(x0=0.5, y0=0.2, x1=2.5, y1=1.6, kind="void")]),
    "mbb_asymmetric": ProblemSpec(
        Lx=3.0, Ly=1.0, nelx=90, nely=30, volfrac=0.30,
        supports=[EdgeSupport(edge="left", constraint="pin_x"),
                  PointSupport(x=3.0, y=0.0, constraint="pin_y")],
        loads=[PointLoad(x=1.0, y=1.0, fy=-1.0)]),
    "deep_beam": ProblemSpec(
        Lx=2.0, Ly=1.0, nelx=60, nely=30, volfrac=0.35,
        supports=[PointSupport(x=0.0, y=0.0, constraint="fixed"),
                  PointSupport(x=2.0, y=0.0, constraint="roller_x")],
        loads=[DistributedLoad(edge="top", magnitude=-1.0)]),
    "michell_truss": ProblemSpec(
        Lx=4.0, Ly=2.0, nelx=80, nely=40, volfrac=0.15,
        supports=[PointSupport(x=0.0, y=0.0, constraint="fixed"),
                  PointSupport(x=4.0, y=0.0, constraint="roller_x")],
        loads=[PointLoad(x=2.0, y=2.0, fy=-1.0)]),
}

# ─── 2D control (3) — volfrac reduced ~30% ────────────────────────────
PROBLEMS_2D_CONTROL = {
    "cantilever_basic": ProblemSpec(
        Lx=2.0, Ly=1.0, nelx=60, nely=30, volfrac=0.35,
        supports=[EdgeSupport(edge="left", constraint="fixed")],
        loads=[PointLoad(x=2.0, y=0.5, fy=-1.0)]),
    "mbb_beam": ProblemSpec(
        Lx=3.0, Ly=1.0, nelx=90, nely=30, volfrac=0.35,
        supports=[EdgeSupport(edge="left", constraint="pin_x"),
                  PointSupport(x=3.0, y=0.0, constraint="pin_y")],
        loads=[PointLoad(x=0.0, y=1.0, fy=-1.0)]),
    "dual_load": ProblemSpec(
        Lx=2.0, Ly=1.0, nelx=60, nely=30, volfrac=0.30,
        supports=[EdgeSupport(edge="left", constraint="fixed")],
        loads=[PointLoad(x=2.0, y=0.75, fy=-1.0),
               PointLoad(x=2.0, y=0.25, fy=-1.0)]),
}

# ─── 3D problems (6) ────────────────────────────────────────────────────────
PROBLEMS_3D = {
    # ── 3D problems — volfrac reduced ~35-40% to force multi-step iteration ──
    # At original vf, all converge in 1 step. Lower vf creates thinner members
    # that challenge the Heaviside schedule, requiring design iteration.
    "cantilever_3d": ProblemSpec(
        Lx=2.0, Ly=1.0, Lz=0.5, nelx=40, nely=20, nelz=10, volfrac=0.25,
        supports=[EdgeSupport(edge="left", constraint="fixed")],
        loads=[PointLoad(x=2.0, y=0.5, z=0.25, fy=-1.0)]),
    "mbb_3d": ProblemSpec(
        Lx=3.0, Ly=1.0, Lz=0.5, nelx=40, nely=14, nelz=6, volfrac=0.18,
        supports=[EdgeSupport(edge="left", constraint="pin_x"),
                  PointSupport(x=3.0, y=0.0, z=0.25, constraint="pin_y")],
        loads=[PointLoad(x=0.0, y=1.0, z=0.25, fy=-1.0)]),
    "bridge_3d": ProblemSpec(
        Lx=4.0, Ly=1.0, Lz=0.3, nelx=30, nely=10, nelz=6, volfrac=0.18,
        supports=[PointSupport(x=0.0, y=0.0, z=0.15, constraint="fixed"),
                  PointSupport(x=4.0, y=0.0, z=0.15, constraint="roller_x")],
        loads=[DistributedLoad(edge="top", magnitude=-1.0)]),
    "l_bracket_3d": ProblemSpec(
        Lx=2.0, Ly=2.0, Lz=0.3, nelx=20, nely=20, nelz=5, volfrac=0.25,
        supports=[EdgeSupport(edge="top", constraint="fixed")],
        loads=[PointLoad(x=2.0, y=0.0, z=0.15, fy=-1.0)],
        passive_regions=[RectangularRegion(x0=1.0, y0=1.0, x1=2.0, y1=2.0, kind="void")]),
    "michell_3d": ProblemSpec(
        Lx=4.0, Ly=2.0, Lz=0.3, nelx=24, nely=12, nelz=6, volfrac=0.12,
        supports=[PointSupport(x=0.0, y=0.0, z=0.15, constraint="fixed"),
                  PointSupport(x=4.0, y=0.0, z=0.15, constraint="roller_x")],
        loads=[PointLoad(x=2.0, y=2.0, z=0.15, fy=-1.0)]),
    "torsion_3d": ProblemSpec(
        Lx=3.0, Ly=1.0, Lz=0.6, nelx=20, nely=10, nelz=8, volfrac=0.18,
        supports=[EdgeSupport(edge="left", constraint="fixed")],
        loads=[PointLoad(x=3.0, y=0.8, z=0.12, fy=-1.0),
               PointLoad(x=3.0, y=0.2, z=0.48, fy=+1.0)]),
}

ALL_2D_ITER    = list(PROBLEMS_2D_ITER.keys())
ALL_2D_CONTROL = list(PROBLEMS_2D_CONTROL.keys())
ALL_3D         = list(PROBLEMS_3D.keys())

# For figure generation: which problems are expected to iterate vs 1-shot
# Updated based on experimental results (n=3 seeds)
ITER_EXPECTED  = [
    # 2D — clearly iterate
    "bridge_sparse", "bridge_with_hole", "cantilever_two_holes",
    "cantilever_15pct", "asymmetric_low_vf", "frame_structure", "l_bracket",
    "t_bracket", "portal_frame", "deep_beam", "michell_truss",
    # 3D — all iterate (2-3 steps typical)
    "cantilever_3d", "mbb_3d", "bridge_3d", "l_bracket_3d",
    "michell_3d", "torsion_3d",
]
CTRL_EXPECTED  = [
    # Genuine 1-shot: converge in exactly 1 step, std≈0
    "cantilever_basic", "mbb_beam", "dual_load",
    "simply_supported_beam", "mbb_asymmetric",
]

# ─── Paper 4: per-problem sigma_yield overrides ────────────────────────────
# Set to None to trigger auto-calibration (50th-percentile of compliance-only
# max stresses across the 2D suite). Override individual problems here if
# manual calibration reveals pathological cases.
# Format: problem_name → sigma_yield value (in solver stress units)
SIGMA_YIELD_OVERRIDES: dict[str, float] = {
    # Example: "l_bracket": 0.35,   # L-bracket corner is especially sharp
}

# Global fallback if calibration is skipped (--skip-calibration flag)
# Chosen to be ~0.5× the typical compliance-only max stress for this benchmark
SIGMA_YIELD_DEFAULT = 0.5


def _read_tail(path: str, max_chars: int = 4000) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()[-max_chars:]


def _terminate_process_tree(proc: subprocess.Popen, timeout_s: float = 2.0) -> dict:
    """
    Terminate a worker and its descendants.

    On Windows, Popen.kill() only kills the immediate child.  A native solver
    can leave descendants alive, so use taskkill /T /F and bound every wait.
    """
    info = {"pid": proc.pid, "method": None, "returncode": proc.poll()}
    if info["returncode"] is not None:
        info["method"] = "already_exited"
        return info

    if os.name == "nt":
        info["method"] = "taskkill_tree"
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
        except Exception as exc:
            info["taskkill_error"] = str(exc)
            try:
                proc.kill()
            except Exception as kill_exc:
                info["kill_error"] = str(kill_exc)
        if proc.poll() is None:
            try:
                proc.kill()
                info["direct_kill_after_taskkill"] = True
            except Exception as kill_exc:
                info["direct_kill_error"] = str(kill_exc)
    else:
        info["method"] = "kill"
        try:
            proc.kill()
        except Exception as exc:
            info["kill_error"] = str(exc)

    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        info["wait_after_kill_timeout"] = True
    info["returncode"] = proc.poll()
    return info


def _run_design_iterate_observed(payload: dict, timeout_s: int | None) -> dict:
    """
    Execute design_iterate with a hard wall-time observer.

    A timeout kills the child problem process tree and returns an error record,
    so one stuck solve cannot block an entire experiment matrix.
    """
    if timeout_s is None or timeout_s <= 0:
        from design_iterator import design_iterate
        trace = design_iterate(**payload)
        return {"ok": True, "eval": trace.to_eval_dict()}

    output_dir = payload["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    spec_path = os.path.join(output_dir, "_observer_spec.json")
    result_path = os.path.join(output_dir, "_observed_eval.json")
    stdout_path = os.path.join(output_dir, "_observer_stdout.log")
    stderr_path = os.path.join(output_dir, "_observer_stderr.log")
    status_path = os.path.join(output_dir, "_observer_status.json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(payload["spec"].to_dict(), f, indent=2)
    if os.path.exists(result_path):
        os.remove(result_path)
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump({
            "state": "launching",
            "timeout_s": timeout_s,
            "time": time.time(),
        }, f, indent=2)

    worker = os.path.join(os.path.dirname(__file__), "observed_problem_worker.py")
    cmd = [
        sys.executable, "-B", worker,
        "--spec-json", spec_path,
        "--output-dir", output_dir,
        "--max-design-iters", str(payload["max_design_iters"]),
        "--controller", payload["controller"],
        "--max-solver-iter", str(payload["max_solver_iter"]),
        "--model", payload["model"],
        "--interpreter-mode", payload.get("interpreter_mode", "llm"),
    ]
    if payload.get("sigma_yield") is not None:
        cmd.extend(["--sigma-yield", str(payload["sigma_yield"])])
    if payload.get("fixed_volume"):
        cmd.append("--fixed-volume")
    if payload.get("require_llm_success"):
        cmd.append("--require-llm-success")
    if payload.get("verbose"):
        cmd.append("--verbose")

    env = os.environ.copy()
    if payload.get("api_key") is not None:
        env["AUTOSIMP_WORKER_API_KEY"] = payload["api_key"]

    with open(stdout_path, "w", encoding="utf-8", errors="replace") as out, \
            open(stderr_path, "w", encoding="utf-8", errors="replace") as err:
        popen_kwargs = {
            "cwd": os.path.dirname(__file__) or None,
            "stdout": out,
            "stderr": err,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **popen_kwargs)
        with open(status_path, "w", encoding="utf-8") as f:
            json.dump({
                "state": "running",
                "pid": proc.pid,
                "timeout_s": timeout_s,
                "command": cmd,
                "time": time.time(),
            }, f, indent=2)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            kill_info = _terminate_process_tree(proc, timeout_s=2.0)
            with open(status_path, "w", encoding="utf-8") as f:
                json.dump({
                    "state": "timed_out",
                    "pid": proc.pid,
                    "timeout_s": timeout_s,
                    "kill_info": kill_info,
                    "time": time.time(),
                }, f, indent=2)
            return {
                "ok": False,
                "error": f"problem timed out after {timeout_s}s",
                "timeout_s": timeout_s,
                "kill_info": kill_info,
                "stdout_log": stdout_path,
                "stderr_log": stderr_path,
                "status_log": status_path,
                "stdout_tail": _read_tail(stdout_path),
                "stderr_tail": _read_tail(stderr_path),
            }

    if proc.returncode != 0:
        err_tail = _read_tail(stderr_path, 2000)
        return {
            "ok": False,
            "error": f"child exited with code {proc.returncode}: {err_tail}".strip(),
            "stdout_log": stdout_path,
            "stderr_log": stderr_path,
            "status_log": status_path,
            "stdout_tail": _read_tail(stdout_path),
            "stderr_tail": err_tail,
        }
    if not os.path.exists(result_path):
        return {
            "ok": False,
            "error": "child exited without _observed_eval.json",
            "stdout_log": stdout_path,
            "stderr_log": stderr_path,
            "status_log": status_path,
            "stdout_tail": _read_tail(stdout_path),
            "stderr_tail": _read_tail(stderr_path),
        }
    with open(result_path, "r", encoding="utf-8") as f:
        return {"ok": True, "eval": json.load(f)}


def calibrate_sigma_yield(
    problems: dict,
    percentile: float = 50.0,
    verbose: bool = False,
    calibration_dim: str = "2d",
) -> float:
    """
    Phase 3: Run compliance-only SIMP on all 2D problems, measure peak von
    Mises stress in solid elements, and return the sigma_yield threshold at
    the given percentile.
    """
    try:
        from bc_generator import generate_bc
        from auto_simp import run_optimization
        from gpu_solver import (
            compute_stress_field, solve_for_displacements,
            compute_stress_field_3d, solve_for_displacements_3d,
        )
    except ImportError as e:
        print(f"[calibrate] Import failed: {e} — using default σ_yield={SIGMA_YIELD_DEFAULT}")
        return SIGMA_YIELD_DEFAULT

    calibration_dim = (calibration_dim or "2d").lower()
    if calibration_dim == "3d":
        calib_probs = [(name, spec) for name, spec in problems.items() if spec.is_3d]
    elif calibration_dim == "selected":
        calib_probs = list(problems.items())
    else:
        calib_probs = [(name, spec) for name, spec in problems.items() if not spec.is_3d]
    n = len(calib_probs)
    bar_width = 40

    print(f"\n[Calibration] σ_yield calibration — {n} problems, "
          f"{percentile:.0f}th percentile")
    print(f"  {'Problem':<28}  {'Elements':>8}  {'Peak σ_vm':>10}  Progress")
    print(f"  {chr(9472)*70}")

    max_stresses: list[float] = []

    for idx, (name, spec) in enumerate(calib_probs, 1):
        # Inline progress bar: [=====>    ] 3/16
        filled  = int(bar_width * idx / max(n, 1))
        bar     = "=" * max(0, filled - 1) + (">" if filled < bar_width else "=") + " " * (bar_width - filled)
        n_elem  = spec.nelx * spec.nely * (spec.nelz if spec.is_3d else 1)

        # Print problem line immediately (so user sees it start)
        print(f"  {name:<28}  {n_elem:>8,}  {'solving...':>10}", end="\r", flush=True)

        try:
            bc     = generate_bc(spec)
            result = run_optimization(
                spec, bc, controller_name="schedule",
                max_iter=(80 if spec.is_3d else 100),
                verbose=False,
            )
            rho = result.get("rho_final")
            if rho is None:
                status = "skip (no rho)"
                print(f"  {name:<28}  {n_elem:>8,}  {status:>10}")
                continue

            if spec.is_3d:
                U = solve_for_displacements_3d(
                    rho, spec.nelx, spec.nely, spec.nelz,
                    free=bc.free_dofs, F=bc.F,
                    E0=getattr(spec, "E", 1.0),
                )
                stress_vm = compute_stress_field_3d(
                    U, rho, spec.nelx, spec.nely, spec.nelz,
                    E0=getattr(spec, "E", 1.0),
                    nu=getattr(spec, "nu", 0.3),
                )
            else:
                U = solve_for_displacements(
                    rho, spec.nelx, spec.nely,
                    free=bc.free_dofs, F=bc.F,
                    E0=getattr(spec, "E", 1.0),
                )
                stress_vm = compute_stress_field(
                    U, rho, spec.nelx, spec.nely,
                    E0=getattr(spec, "E", 1.0),
                    nu=getattr(spec, "nu", 0.3),
                )
            solid_mask = rho > 0.5
            if not solid_mask.any():
                print(f"  {name:<28}  {n_elem:>8,}  {'skip (void)':>10}")
                continue

            peak = float(stress_vm[solid_mask].max())
            max_stresses.append(peak)
            print(f"  {name:<28}  {n_elem:>8,}  {peak:>10.4f}  [{bar}] {idx}/{n}")

        except Exception as exc:
            print(f"  {name:<28}  {n_elem:>8,}  {'ERROR':>10}  {str(exc)[:40]}")

    print(f"  {chr(9472)*70}")

    if not max_stresses:
        print(f"[Calibration] No stress data collected — using default {SIGMA_YIELD_DEFAULT}")
        return SIGMA_YIELD_DEFAULT

    sigma_yield   = float(np.percentile(max_stresses, percentile))
    n_would_fail  = sum(1 for s in max_stresses if s > sigma_yield)
    pct_fail      = 100.0 * n_would_fail / len(max_stresses)

    print(f"\n[Calibration] Collected {len(max_stresses)}/{n} problems")
    print(f"  min={min(max_stresses):.4f}  "
          f"median={np.median(max_stresses):.4f}  "
          f"max={max(max_stresses):.4f}")
    print(f"  σ_yield = {sigma_yield:.4f}  "
          f"({n_would_fail}/{len(max_stresses)} = {pct_fail:.0f}% would FAIL "
          f"stress check on compliance-only solve)")
    if pct_fail < 50:
        print(f"  ⚠  Only {pct_fail:.0f}% fail — consider "
              f"--stress-percentile {max(20, int(percentile)-20)} for richer ablation.")

    return sigma_yield

def run_all(problems, results_root, max_iters, solver_iters,
            controller, model, api_key, verbose,
            sigma_yield: float | None = None,
            sigma_yield_overrides: dict | None = None,
            interpreter_mode: str = "llm",
            fixed_volume: bool = False,
            require_llm_success: bool = False,
            problem_timeout_s: int | None = 1800):
    results = {}
    n_total = len(problems)
    overrides = sigma_yield_overrides or {}
    t_run_start = time.time()

    for idx, (name, spec) in enumerate(problems.items(), 1):
        output_dir = os.path.join(results_root, name)
        os.makedirs(output_dir, exist_ok=True)
        is3d = spec.is_3d
        dim  = (f"3D {spec.nelx}x{spec.nely}x{spec.nelz}" if is3d
                else f"2D {spec.nelx}x{spec.nely}")
        n_elem = (spec.nelx*spec.nely*spec.nelz if is3d else spec.nelx*spec.nely)
        eff_iters = min(solver_iters, 80) if is3d else solver_iters

        # Resolve per-problem sigma_yield
        prob_sigma_yield = overrides.get(name, sigma_yield)

        # Elapsed / ETA
        elapsed_s  = time.time() - t_run_start
        avg_s      = elapsed_s / max(idx - 1, 1)
        eta_s      = avg_s * (n_total - idx + 1)
        elapsed_str = f"{int(elapsed_s//60)}m{int(elapsed_s%60):02d}s"
        eta_str     = f"{int(eta_s//60)}m{int(eta_s%60):02d}s" if idx > 1 else "?"

        print(f"\n{chr(9472)*66}")
        print(f"  [{idx}/{n_total}] {name}  ({dim}, {n_elem:,} elem, vf={spec.volfrac})"
              + (f"  σ_yield={prob_sigma_yield:.4f}" if prob_sigma_yield else ""))
        print(f"  elapsed={elapsed_str}  ETA≈{eta_str}"
              + ("  [3D: capped at {eff_iters} solver iters/step]" if is3d else ""))
        print(f"{chr(9472)*66}")
        t0 = time.time()
        try:
            if not verbose:
                # Spinner thread: prints elapsed time every 5s while solving
                import threading
                _stop_spinner = threading.Event()

                def _spinner():
                    import sys
                    chars = ["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]
                    i = 0
                    while not _stop_spinner.is_set():
                        elapsed = time.time() - t0
                        m, s = divmod(int(elapsed), 60)
                        line = f"  {chars[i % len(chars)]} solving...  {m}m{s:02d}s elapsed"
                        print(f"\r{line:<55}", end="", flush=True)
                        i += 1
                        _stop_spinner.wait(0.2)
                    print(f"\r{' '*55}\r", end="", flush=True)

                t = threading.Thread(target=_spinner, daemon=True)
                t.start()

            try:
                job = {
                    "spec": spec,
                    "max_design_iters": max_iters,
                    "controller": controller,
                    "max_solver_iter": eff_iters,
                    "model": model,
                    "api_key": api_key,
                    "output_dir": output_dir,
                    "verbose": verbose,
                    "sigma_yield": prob_sigma_yield,
                    "interpreter_mode": interpreter_mode,
                    "fixed_volume": fixed_volume,
                    "require_llm_success": require_llm_success,
                }
                observed = _run_design_iterate_observed(job, problem_timeout_s)
                if not observed.get("ok"):
                    err = observed.get("error", "observed child failure")
                    results[name] = {
                        "name": name, "dim": dim, "n_elem": n_elem,
                        "error": err, "observer": observed,
                        "n_design_steps": 0, "converged": False,
                        "final_compliance": None,
                        "best_compliance_any_step": None,
                        "best_feasible_compliance": None,
                        "feasible_any_step": False,
                        "n_checks_passed_final": 0,
                        "applied_actions": [],
                        "total_wall_time_s": round(time.time() - t0, 1),
                        "sigma_yield": prob_sigma_yield,
                    }
                    print(f"  ERROR: {err}")
                    if observed.get("status_log"):
                        print(f"  observer: {observed.get('status_log')}")
                    continue
            finally:
                if not verbose:
                    _stop_spinner.set()
                    t.join(timeout=1.0)

            ev = observed["eval"]
            ev.update({"name": name, "dim": dim, "n_elem": n_elem, "error": None,
                       "sigma_yield": prob_sigma_yield})
            results[name] = ev
            n_checks = 11 if prob_sigma_yield is not None else 9
            status = "✓ CONVERGED" if ev["converged"] else "✗ not converged"
            wall   = round(time.time() - t0)
            primary_c = ev.get("best_feasible_compliance")
            if primary_c is None:
                primary_c = ev.get("best_compliance_any_step") or 0
            print(f"  {status}  steps={ev['n_design_steps']}  "
                  f"C_feas={primary_c:.3f}  "
                  f"checks={ev['n_checks_passed_final']}/{n_checks}  "
                  f"t={wall}s")
            print(f"  actions: {ev.get('applied_actions', [])}")
        except Exception as exc:
            import traceback as tb
            err = str(exc)
            results[name] = {"name":name,"dim":dim,"n_elem":n_elem,"error":err,
                             "n_design_steps":0,"converged":False,
                             "final_compliance":None,"best_compliance_any_step":None,
                             "n_checks_passed_final":0,"applied_actions":[],
                             "total_wall_time_s":round(time.time()-t0,1),
                             "sigma_yield": prob_sigma_yield}
            print(f"  ERROR: {err}")
            if verbose: tb.print_exc()
    return results

def print_summary(results, stress_mode: bool = False):
    n_checks_label = "11" if stress_mode else "9"
    print(f"\n\n{'='*92}\n{'BENCHMARK SUMMARY':^92}\n{'='*92}")
    print(f"  {'Problem':<26} {'Dim':<14} {'Stps':>4} {'Conv':>5} "
          f"{'C_best':>10} {'C_final':>10} {'Chk':>7}  Actions")
    print(f"  {chr(9472)*88}")
    n_conv = 0
    for name, r in results.items():
        if r.get("error"):
            print(f"  {name:<26}  ERROR: {r['error'][:55]}"); continue
        conv = "Y" if r["converged"] else "N"
        cb   = r.get("best_compliance_any_step") or 0
        cf   = r.get("final_compliance") or 0
        acts = ",".join(r.get("applied_actions") or ["-"])[:24]
        chk  = f"{r.get('n_checks_passed_final', 0)}/{n_checks_label}"
        print(f"  {name:<26} {r.get('dim',''):<14} {r['n_design_steps']:>4} "
              f"{conv:>5} {cb:>10.3f} {cf:>10.3f} {chk:>7}  {acts}")
        if r["converged"]: n_conv += 1
    all_r = [r for r in results.values() if not r.get("error")]
    if all_r:
        t = len(all_r)
        print(f"\n  Total: {t}  Converged: {n_conv}/{t}  "
              f"Avg steps: {sum(r['n_design_steps'] for r in all_r)/t:.1f}  "
              f"Total time: {sum(r['total_wall_time_s'] for r in all_r)/60:.1f} min")

def _print_runtime_table(results: dict, condition: str, seed: int) -> None:
    """
    Print per-problem wall-time and API-call cost table (CMAME Table 3).
    Wall-time is read from total_wall_time_s in each result dict.
    """
    print(f"\n  Runtime cost table — condition={condition}  seed={seed}")
    print(f"  {'Problem':<26}  {'Wall-time(s)':>12}  {'Steps':>5}  {'t/step(s)':>9}")
    print(f"  {chr(9472)*58}")
    total_t = 0.0
    for name, r in results.items():
        if r.get("error"):
            continue
        t = r.get("total_wall_time_s", 0.0)
        steps = r.get("n_design_steps", 1)
        t_per = t / max(steps, 1)
        total_t += t
        print(f"  {name:<26}  {t:>12.1f}  {steps:>5}  {t_per:>9.1f}")
    print(f"  {chr(9472)*58}")
    valid = [r for r in results.values() if not r.get("error")]
    if valid:
        print(f"  {'TOTAL':<26}  {total_t:>12.1f}  "
              f"{'avg steps: ' + str(round(sum(r['n_design_steps'] for r in valid)/len(valid),1)):>14}")


def _write_repeat_summary(
    all_results: list[dict],
    all_dirs: list[str],
    seeds: list[int],
    results_dir: str,
    condition: str,
    sigma_yield,
    stress_mode: bool,
) -> None:
    """
    Aggregate statistics across repeated runs for CMAME statistical analysis.
    Writes repeat_summary_{condition}.json with per-problem mean±std compliance
    and win-rate stability data. Used as input to cmame_stats.py.
    """
    import math

    # Collect per-problem compliance across repeats
    all_probs = sorted({name for r in all_results for name in r if not r[name].get("error")})
    agg: dict[str, dict] = {}

    for prob in all_probs:
        cvals = [r[prob]["best_compliance_any_step"]
                 for r in all_results
                 if prob in r and not r[prob].get("error")
                 and r[prob].get("best_compliance_any_step") is not None]
        feasible_cvals = [r[prob]["best_feasible_compliance"]
                          for r in all_results
                          if prob in r and not r[prob].get("error")
                          and r[prob].get("best_feasible_compliance") is not None]
        feasible_flags = [bool(r[prob].get("feasible_any_step"))
                          for r in all_results
                          if prob in r and not r[prob].get("error")]
        chkvals = [r[prob]["n_checks_passed_final"]
                   for r in all_results
                   if prob in r and not r[prob].get("error")]
        steps_vals = [r[prob]["n_design_steps"]
                      for r in all_results
                      if prob in r and not r[prob].get("error")]
        time_vals = [r[prob]["total_wall_time_s"]
                     for r in all_results
                     if prob in r and not r[prob].get("error")]
        per_repeat_records = []
        for run_idx, run_results in enumerate(all_results):
            if prob not in run_results or run_results[prob].get("error"):
                continue
            rec_src = run_results[prob]
            checks = {
                c.get("name"): c for c in rec_src.get("final_checks", [])
                if isinstance(c, dict)
            }
            per_repeat_records.append({
                "repeat_index": run_idx + 1,
                "seed": seeds[run_idx] if run_idx < len(seeds) else None,
                "result_dir": all_dirs[run_idx] if run_idx < len(all_dirs) else None,
                "final_compliance": rec_src.get("final_compliance"),
                "best_compliance_any_step": rec_src.get("best_compliance_any_step"),
                "best_feasible_compliance": rec_src.get("best_feasible_compliance"),
                "feasible_any_step": rec_src.get("feasible_any_step"),
                "max_stress": rec_src.get("final_max_stress"),
                "max_stress_over_yield": rec_src.get("final_stress_ratio"),
                "volume_fraction": rec_src.get("final_volume_fraction"),
                "grayness": rec_src.get("final_grayness"),
                "connectivity": checks.get("check_connectivity", {}).get("value"),
                "pass": rec_src.get("eval_passed"),
                "n_checks_passed": rec_src.get("n_checks_passed_final"),
                "passive_solid_fraction": rec_src.get("passive_solid_fraction_final"),
                "seeded_fraction": rec_src.get("seeded_fraction_final"),
            })

        n = len(cvals)
        if n == 0:
            continue
        mean_c = sum(cvals) / n
        std_c  = math.sqrt(sum((v - mean_c)**2 for v in cvals) / n) if n > 1 else 0.0
        primary_vals = feasible_cvals
        mean_primary = (
            sum(primary_vals) / len(primary_vals)
            if primary_vals else None
        )
        std_primary = (
            math.sqrt(sum((v - mean_primary)**2 for v in primary_vals) / len(primary_vals))
            if mean_primary is not None and len(primary_vals) > 1 else 0.0
        )
        agg[prob] = {
            "n_repeats":    n,
            "primary_metric": "best_feasible_compliance",
            "primary_compliance_mean": round(mean_primary, 4) if mean_primary is not None else None,
            "primary_compliance_std": round(std_primary, 4) if mean_primary is not None else None,
            "primary_compliance_all": [round(v, 4) for v in primary_vals],
            "infeasible_repeats": max(0, n - len(primary_vals)),
            "compliance_mean":  round(mean_c, 4),
            "compliance_std":   round(std_c, 4),
            "compliance_cv":    round(std_c / mean_c * 100, 2) if mean_c > 0 else 0.0,
            "compliance_all":   [round(v, 4) for v in cvals],
            "best_feasible_compliance_mean": (
                round(sum(feasible_cvals) / len(feasible_cvals), 4)
                if feasible_cvals else None
            ),
            "best_feasible_compliance_all": [round(v, 4) for v in feasible_cvals],
            "feasible_rate": (
                round(sum(1 for v in feasible_flags if v) / len(feasible_flags), 4)
                if feasible_flags else 0.0
            ),
            "checks_mean":      round(sum(chkvals) / len(chkvals), 2) if chkvals else 0,
            "checks_all":       chkvals,
            "steps_mean":       round(sum(steps_vals) / len(steps_vals), 2) if steps_vals else 0,
            "wall_time_mean_s": round(sum(time_vals) / len(time_vals), 1) if time_vals else 0,
            "wall_time_all_s":  [round(v, 1) for v in time_vals],
            "per_repeat_records": per_repeat_records,
        }

    summary = {
        "condition": condition,
        "sigma_yield": sigma_yield,
        "stress_mode": stress_mode,
        "primary_metric": "best_feasible_compliance",
        "n_repeats": len(all_results),
        "seeds": seeds,
        "result_dirs": all_dirs,
        "per_problem": agg,
    }

    slug = condition.replace("-", "_").replace(" ", "_")
    out_path = os.path.join(results_dir, f"repeat_summary_{slug}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n[CMAME] Repeat summary ({len(all_results)} runs) → {out_path}")
    print(f"  {'Problem':<26}  {'Mean C':>9}  {'Std C':>8}  {'CV%':>6}  {'Chk (avg)':>10}")
    print(f"  {chr(9472)*64}")
    for prob, d in agg.items():
        print(f"  {prob:<26}  {d['compliance_mean']:>9.3f}  "
              f"{d['compliance_std']:>8.3f}  {d['compliance_cv']:>6.1f}%  "
              f"{d['checks_mean']:>10.1f}/11")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problems", nargs="+", default=None)
    p.add_argument("--skip-3d",      action="store_true")
    p.add_argument("--only-3d",      action="store_true")
    p.add_argument("--only-2d-iter", action="store_true")
    p.add_argument("--only-control", action="store_true")
    p.add_argument("--gpu", action="store_true",
                   help="Activate GPU-accelerated solver via gpu_solver.py "
                        "(requires CuPy + NVIDIA GPU). Falls back to CPU if unavailable.")
    p.add_argument("--no-llm",       action="store_true")
    p.add_argument("--max-iters",    type=int,   default=5)
    p.add_argument("--solver-iters", type=int,   default=120)
    p.add_argument("--controller",   type=str,   default="schedule",
                   choices=["schedule","llm","none"])
    p.add_argument("--interpreter-mode", type=str, default="llm",
                   choices=[
                       "llm", "rule", "hotspot_spatial", "random_spatial",
                       "density_only_llm", "stress_only_llm",
                       "numeric_only_llm", "global_only_llm",
                   ],
                   help="[CMAME] Outer-loop interpreter condition. Use "
                        "hotspot_spatial/random_spatial for non-LLM spatial "
                        "controls; density_only_llm, stress_only_llm, "
                        "numeric_only_llm, and global_only_llm for LLM ablations.")
    p.add_argument("--fixed-volume", action="store_true",
                   help="[Revision] Disable volume-fraction target changes so "
                        "LLM, hotspot, random, and rule policies are compared "
                        "under the initial benchmark volume target.")
    p.add_argument("--require-llm-success", action="store_true",
                   help="[Revision] Fail an LLM condition when the provider call "
                        "fails instead of recording fallback controller output.")
    p.add_argument("--problem-timeout-s", type=int, default=1800,
                   help="Hard wall-time limit per problem in seconds. The "
                        "problem child process is terminated on timeout and "
                        "the benchmark continues. Use 0 to disable.")
    p.add_argument("--model",        type=str,
                   default="gemini-3.1-flash-lite-preview")
    p.add_argument("--results-dir",  type=str,   default="results")
    p.add_argument("-v","--verbose", action="store_true")
    # ── Paper 4: stress-constraint arguments ────────────────────────────────
    p.add_argument("--stress", action="store_true",
                   help="[Paper 4] Enable stress-constrained mode. Runs calibration "
                        "to set σ_yield then uses it as a gate check.")
    p.add_argument("--sigma-yield", type=float, default=None,
                   help="[Paper 4] Manually set σ_yield (skip auto-calibration). "
                        "Applied globally unless SIGMA_YIELD_OVERRIDES has the problem.")
    p.add_argument("--stress-percentile", type=float, default=50.0,
                   help="[Paper 4] Percentile for σ_yield calibration (default: 50).")
    p.add_argument("--stress-calibration-dim", type=str, default="2d",
                   choices=["2d", "3d", "selected"],
                   help="[Revision] Problem subset used for yield-stress calibration. "
                        "Use 3d for 3D-specific stress thresholds.")
    p.add_argument("--skip-calibration", action="store_true",
                   help="[Paper 4] Skip calibration and use SIGMA_YIELD_DEFAULT.")
    # ── Paper 4: sensitivity sweep ───────────────────────────────────────────
    p.add_argument("--sweep", action="store_true",
                   help="[Paper 4] Run σ_yield sensitivity sweep at multiple "
                        "percentiles (40,45,50,55,60,70). Produces one result dir per "
                        "percentile. Use --no-llm to sweep the ablation condition.")
    p.add_argument("--sweep-percentiles", nargs="+", type=float,
                   default=[40.0, 45.0, 50.0, 55.0, 60.0, 70.0],
                   help="[Paper 4] Percentiles to sweep (default: 40 45 50 55 60 70).")
    # ── CMAME: repeated runs + statistical validation ────────────────────────
    p.add_argument("--repeat", type=int, default=1,
                   help="[CMAME] Number of repeated runs with different random seeds "
                        "(default: 1). Use 3 or 5 for Wilcoxon analysis. "
                        "Each repeat is saved to its own timestamped directory. "
                        "A combined repeat_summary.json is written to results_dir.")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="[CMAME] Explicit random seeds for each repeat "
                        "(length must match --repeat). Default: 42, 123, 7, 99, 314.")
    # ── CMAME: v1 passive-solid ablation ────────────────────────────────────
    p.add_argument("--v1-ablation", action="store_true",
                   help="[CMAME] Run v1 passive-solid mode: seed regions are frozen "
                        "as solid (kind='solid') instead of soft-seed (kind='seed'). "
                        "Isolates the architectural contribution of soft seeding. "
                        "Results tagged with _v1 in folder name.")
    args = p.parse_args()

    all_probs: dict = {}
    if args.only_3d:
        all_probs.update(PROBLEMS_3D)
    elif args.only_control:
        all_probs.update(PROBLEMS_2D_CONTROL)
    elif args.only_2d_iter:
        all_probs.update(PROBLEMS_2D_ITER)
    else:
        if not args.skip_3d:   all_probs.update(PROBLEMS_3D)
        if not args.only_3d:
            all_probs.update(PROBLEMS_2D_ITER)
            all_probs.update(PROBLEMS_2D_CONTROL)

    if args.problems:
        avail = {**PROBLEMS_2D_ITER,**PROBLEMS_2D_CONTROL,**PROBLEMS_3D}
        bad = [x for x in args.problems if x not in avail]
        if bad:
            print(f"Unknown: {bad}\nAvailable: {sorted(avail)}")
            sys.exit(1)
        all_probs = {k:v for k,v in avail.items() if k in args.problems}

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Build descriptive tag, e.g.: 20260330_143022_llm_stress_2d_si120
    parts = []
    parts.append("nollm" if args.no_llm else "llm")
    if args.stress or args.sigma_yield is not None:
        parts.append("stress")
    if args.skip_3d:        parts.append("2d")
    elif args.only_3d:      parts.append("3d")
    elif args.problems:     parts.append("custom")
    else:                   parts.append("all")
    if args.fixed_volume:   parts.append("fixedvf")
    parts.append(f"si{args.solver_iters}")
    if args.max_iters != 5: parts.append(f"mi{args.max_iters}")
    tag  = "_" + "_".join(parts)
    root = os.path.join(args.results_dir, f"{ts}{tag}")
    os.makedirs(root, exist_ok=True)
    key = "" if args.no_llm else load_gemini_api_key()

    # GPU acceleration — patch solver before anything imports design_iterate
    if args.gpu:
        try:
            from gpu_solver import patch_solver, backend_info
            patch_solver(verbose=True)
        except ImportError:
            print("  [gpu] gpu_solver.py not found — running on CPU")

    # ── Paper 4: sensitivity sweep ───────────────────────────────────────────
    if args.sweep:
        print(f"\n[Sweep] σ_yield sensitivity sweep — percentiles: {args.sweep_percentiles}")
        print(f"[Sweep] Condition: {'rule-based' if args.no_llm else 'LLM'}")
        sweep_results = {}
        calib_probs = all_probs

        for pct in args.sweep_percentiles:
            print(f"\n{'='*60}")
            print(f"[Sweep] Running percentile={pct:.0f}")
            print(f"{'='*60}")
            sy = calibrate_sigma_yield(
                calib_probs,
                percentile=pct,
                verbose=args.verbose,
                calibration_dim=args.stress_calibration_dim,
            )
            pct_tag = f"p{int(pct)}"
            cond_tag = "nollm" if args.no_llm else "llm"
            ts_sw = datetime.now().strftime("%Y%m%d_%H%M%S")
            sweep_dir = os.path.join(args.results_dir,
                                     f"{ts_sw}_{cond_tag}_stress_{pct_tag}_si{args.solver_iters}")
            os.makedirs(sweep_dir, exist_ok=True)

            res = run_all(
                all_probs, sweep_dir, args.max_iters, args.solver_iters,
                args.controller, args.model, key, args.verbose,
                sigma_yield=sy, sigma_yield_overrides={},
                interpreter_mode=args.interpreter_mode,
                fixed_volume=args.fixed_volume,
                require_llm_success=args.require_llm_success,
                problem_timeout_s=args.problem_timeout_s,
            )
            # Summary stats for this percentile
            n_full = sum(1 for r in res.values() if r.get("n_checks_passed_final", 0) >= 11)
            n_total = sum(1 for r in res.values() if not r.get("error"))
            sweep_results[pct] = {
                "sigma_yield": sy, "n_full_11": n_full,
                "n_total": n_total, "pct_stress_satisfied": 100*n_full//max(n_total,1),
                "results_dir": sweep_dir,
            }
            print(f"[Sweep] pct={pct:.0f}: σ_yield={sy:.3f}  stress_sat={n_full}/{n_total}")

        # Print sweep summary
        print(f"\n{'='*60}")
        print(f"  SENSITIVITY SWEEP SUMMARY ({'rule-based' if args.no_llm else 'LLM'})")
        print(f"{'='*60}")
        print(f"  {'Percentile':>12}  {'σ_yield':>10}  {'Stress gate':>14}")
        print(f"  {'-'*42}")
        for pct, sr in sorted(sweep_results.items()):
            print(f"  {pct:>12.0f}  {sr['sigma_yield']:>10.3f}  "
                  f"{sr['n_full_11']:>5}/{sr['n_total']} = {sr['pct_stress_satisfied']:>3}%")

        sweep_path = os.path.join(args.results_dir, "sweep_summary.json")
        with open(sweep_path, "w") as f:
            json.dump({"condition": "nollm" if args.no_llm else "llm",
                       "sweep": sweep_results}, f, indent=2, default=str)
        print(f"\n  Sweep summary: {sweep_path}")
        return   # skip single-run after sweep

    # ── Single run (standard) ────────────────────────────────────────────────
    stress_mode = args.stress or (args.sigma_yield is not None)
    sigma_yield: float | None = None

    if stress_mode:
        if args.sigma_yield is not None:
            sigma_yield = args.sigma_yield
            print(f"\n[Paper 4] σ_yield = {sigma_yield:.4f} (manually specified)")
        elif args.skip_calibration:
            sigma_yield = SIGMA_YIELD_DEFAULT
            print(f"\n[Paper 4] σ_yield = {sigma_yield:.4f} (default, calibration skipped)")
        else:
            calib_probs = all_probs
            if not calib_probs:
                calib_probs = {k: v for k, v in PROBLEMS_2D_ITER.items()}
            sigma_yield = calibrate_sigma_yield(
                calib_probs,
                percentile=args.stress_percentile,
                verbose=args.verbose,
                calibration_dim=args.stress_calibration_dim,
            )
        calib_path = os.path.join(root, "calibration.json")
        with open(calib_path, "w") as f:
            json.dump({
                "sigma_yield": sigma_yield,
                "stress_percentile": args.stress_percentile,
                "stress_calibration_dim": args.stress_calibration_dim,
                "manual_override": args.sigma_yield is not None,
                "skip_calibration": args.skip_calibration,
                "per_problem_overrides": SIGMA_YIELD_OVERRIDES,
            }, f, indent=2)
        print(f"[Paper 4] Calibration saved to {calib_path}")

    # ── CMAME: resolve seeds ─────────────────────────────────────────────────
    n_repeat = max(1, args.repeat)
    _default_seeds = [42, 123, 7, 99, 314]
    if args.seeds is not None:
        if len(args.seeds) < n_repeat:
            print(f"[CMAME] WARNING: --seeds has {len(args.seeds)} values but "
                  f"--repeat={n_repeat}. Padding with defaults.")
        seeds = (args.seeds + _default_seeds)[:n_repeat]
    else:
        seeds = _default_seeds[:n_repeat]

    # ── CMAME: v1 ablation — patch problem_spec to freeze seed regions ──────
    if args.v1_ablation:
        print("\n[CMAME] v1-ablation mode: converting kind='seed' → kind='solid' "
              "(passive-solid, no optimizer freedom)")
        from problem_spec import CircularRegion, SphericalRegion, RectangularRegion
        patched_probs = {}
        for pname, spec in all_probs.items():
            new_regions = []
            for pr in spec.passive_regions:
                if getattr(pr, "kind", None) == "seed":
                    if isinstance(pr, CircularRegion):
                        new_regions.append(CircularRegion(
                            cx=pr.cx, cy=pr.cy, radius=pr.radius,
                            kind="solid", rho_seed=pr.rho_seed))
                    elif isinstance(pr, SphericalRegion):
                        new_regions.append(SphericalRegion(
                            cx=pr.cx, cy=pr.cy, cz=pr.cz, radius=pr.radius,
                            kind="solid", rho_seed=pr.rho_seed))
                    else:
                        new_regions.append(RectangularRegion(
                            x0=pr.x0, y0=pr.y0, x1=pr.x1, y1=pr.y1,
                            kind="solid", rho_seed=pr.rho_seed))
                else:
                    new_regions.append(pr)
            spec.passive_regions = new_regions
            patched_probs[pname] = spec
        all_probs = patched_probs

    n2 = sum(1 for q in all_probs if q not in PROBLEMS_3D)
    n3 = sum(1 for q in all_probs if q in PROBLEMS_3D)
    cond_str = ("v1-ablation" if args.v1_ablation
                else args.interpreter_mode if args.interpreter_mode != "llm"
                else "rule-based" if args.no_llm else "LLM")
    print(f"\nAutoSIMP Benchmark Runner "
          f"{'[STRESS-CONSTRAINED — Paper 4]' if stress_mode else '[Paper 3]'}"
          f"  [CMAME — {cond_str}]")
    print(f"{chr(9472)*62}")
    print(f"  Problems:      {len(all_probs)} ({n2} 2D, {n3} 3D)")
    print(f"  Est. runtime:  ~{n2*4+n3*25} min (CPU) / ~{n2//5+n3*3} min (GPU)")
    print(f"  Max iters:     {args.max_iters} design cycles")
    print(f"  Solver iters:  {args.solver_iters}/step (3D auto-capped at 80)")
    print(f"  LLM:           {'DISABLED' if args.no_llm else 'enabled'}")
    print(f"  Fixed volume:  {'YES' if args.fixed_volume else 'no'}")
    print(f"  Repeats:       {n_repeat}  seeds={seeds}")
    if args.v1_ablation:
        print(f"  v1-ablation:   ENABLED (seed→solid freeze)")
    if stress_mode:
        print(f"  σ_yield:       {sigma_yield:.4f}  [stress gate check active]")
        print(f"  Checks/run:    11 (7 gate + 4 info)  [was 9 in Paper 3]")
    print(f"  Results root:  {root}")
    print(f"  Problems:      {list(all_probs.keys())}")

    # ── CMAME: repeat loop ───────────────────────────────────────────────────
    all_repeat_results: list[dict] = []          # one entry per repeat
    all_repeat_dirs:    list[str]  = []

    for rep_idx in range(n_repeat):
        seed = seeds[rep_idx]
        np.random.seed(seed)

        if n_repeat > 1:
            rep_ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
            v1_tag  = "_v1" if args.v1_ablation else ""
            rep_dir = os.path.join(
                args.results_dir,
                f"{rep_ts}{'_nollm' if args.no_llm else '_llm'}"
                f"{'_stress' if stress_mode else ''}"
                f"{'_fixedvf' if args.fixed_volume else ''}"
                f"_p{int(args.stress_percentile) if stress_mode else 0}"
                f"_si{args.solver_iters}{v1_tag}_rep{rep_idx+1}s{seed}")
            os.makedirs(rep_dir, exist_ok=True)
            print(f"\n{'='*60}")
            print(f"  Repeat {rep_idx+1}/{n_repeat}  seed={seed}")
            print(f"  Dir: {rep_dir}")
            print(f"{'='*60}")
        else:
            rep_dir = root

        # Inject seed into SIMPParams via env var (picked up in auto_simp)
        os.environ["AUTOSIMP_SEED"] = str(seed)
        if args.v1_ablation:
            os.environ["AUTOSIMP_SEED_KIND"] = "solid"
        else:
            os.environ.pop("AUTOSIMP_SEED_KIND", None)

        results = run_all(
            all_probs, rep_dir, args.max_iters, args.solver_iters,
            args.controller, args.model, key, args.verbose,
            sigma_yield=sigma_yield,
            sigma_yield_overrides=SIGMA_YIELD_OVERRIDES if stress_mode else {},
            interpreter_mode=args.interpreter_mode,
            fixed_volume=args.fixed_volume,
            require_llm_success=args.require_llm_success,
            problem_timeout_s=args.problem_timeout_s,
        )
        print_summary(results, stress_mode=stress_mode)

        # ── Runtime cost table (CMAME Table 3) ──────────────────────────────
        _print_runtime_table(results, cond_str, seed)

        all_repeat_results.append(results)
        all_repeat_dirs.append(rep_dir)

        spath = os.path.join(rep_dir, "benchmark_summary.json")
        with open(spath, "w") as f:
            json.dump({
                "timestamp": ts,
                "paper": 4 if stress_mode else 3,
                "no_llm": args.no_llm,
                "v1_ablation": args.v1_ablation,
                "stress_mode": stress_mode,
                "sigma_yield": sigma_yield,
                "repeat_index": rep_idx + 1,
                "repeat_total": n_repeat,
                "seed": seed,
                "config": {
                    "max_design_iters": args.max_iters,
                    "solver_iters": args.solver_iters,
                    "controller": args.controller,
                    "interpreter_mode": args.interpreter_mode,
                    "fixed_volume": args.fixed_volume,
                    "require_llm_success": args.require_llm_success,
                    "problem_timeout_s": args.problem_timeout_s,
                    "model": args.model,
                    "stress_percentile": args.stress_percentile if stress_mode else None,
                },
                "problem_sets": {
                    "2d_iter":    ALL_2D_ITER,
                    "2d_control": ALL_2D_CONTROL,
                    "3d":         ALL_3D,
                },
                "results": results,
            }, f, indent=2, default=str)
        print(f"\n  Summary: {spath}")

    # ── CMAME: aggregate repeat summary ─────────────────────────────────────
    if n_repeat > 1:
        _write_repeat_summary(
            all_repeat_results, all_repeat_dirs, seeds,
            args.results_dir, cond_str, sigma_yield, stress_mode)

    print(f"\n  Outputs: {root}/")


if __name__ == "__main__":
    main()
