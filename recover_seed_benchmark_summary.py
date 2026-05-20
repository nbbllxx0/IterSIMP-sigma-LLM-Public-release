#!/usr/bin/env python
"""Recover a seed-level benchmark summary from completed problem folders.

The benchmark runner writes ``benchmark_summary.json`` only after every selected
problem finishes. If a Windows session is interrupted mid-seed, the completed
problem folders still contain ``_observed_eval.json``. This script reconstructs
a seed summary once all requested problems have those per-problem files.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from run_benchmark import ALL_2D_CONTROL, ALL_2D_ITER, PROBLEMS_2D_CONTROL, PROBLEMS_2D_ITER


PROBLEM_ORDER_2D = list(ALL_2D_ITER) + list(ALL_2D_CONTROL)


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _problem_meta(problem: str) -> tuple[str, int]:
    specs = {**PROBLEMS_2D_ITER, **PROBLEMS_2D_CONTROL}
    spec = specs[problem]
    dim = f"2D {spec.nelx}x{spec.nely}"
    n_elem = int(spec.nelx * spec.nely)
    return dim, n_elem


def _find_sigma_yield(paths: list[Path]) -> float | None:
    candidates: list[Path] = []
    for root in paths:
        candidates.extend(root.rglob("calibration.json"))
    if not candidates:
        return None
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    data = _load_json(latest)
    return data.get("sigma_yield")


def _collect_records(run_dirs: list[Path], problems: list[str]) -> dict[str, dict]:
    records: dict[str, tuple[Path, dict]] = {}
    for run_dir in run_dirs:
        for problem in problems:
            eval_path = run_dir / problem / "_observed_eval.json"
            if not eval_path.exists():
                continue
            data = _load_json(eval_path)
            dim, n_elem = _problem_meta(problem)
            data.setdefault("name", problem)
            data.setdefault("dim", dim)
            data.setdefault("n_elem", n_elem)
            data.setdefault("error", None)
            previous = records.get(problem)
            if previous is None or eval_path.stat().st_mtime > previous[0].stat().st_mtime:
                records[problem] = (eval_path, data)
    return {problem: records[problem][1] for problem in problems if problem in records}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--condition-dir", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--seed-run-dir", nargs="+", required=True)
    p.add_argument("--problems", nargs="+", default=PROBLEM_ORDER_2D)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--model", default="gemini-3.1-flash-lite-preview")
    args = p.parse_args()

    condition_dir = Path(args.condition_dir)
    run_dirs = [Path(x) for x in args.seed_run_dir]
    problems = list(args.problems)
    missing_dirs = [str(pth) for pth in run_dirs if not pth.exists()]
    if missing_dirs:
        print(f"Missing seed run dirs: {missing_dirs}")
        return 2

    records = _collect_records(run_dirs, problems)
    missing = [problem for problem in problems if problem not in records]
    if missing:
        print("Cannot recover seed summary yet; missing problems:")
        for problem in missing:
            print(f"  {problem}")
        return 2

    sigma_yield = _find_sigma_yield(run_dirs)
    out_dir = Path(args.out_dir) if args.out_dir else condition_dir / f"recovered_seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "benchmark_summary.json"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = {
        "timestamp": timestamp,
        "paper": 4,
        "no_llm": False,
        "v1_ablation": False,
        "stress_mode": True,
        "sigma_yield": sigma_yield,
        "repeat_index": None,
        "repeat_total": 1,
        "seed": args.seed,
        "recovered_from_partial_problem_dirs": [str(p) for p in run_dirs],
        "config": {
            "max_design_iters": 5,
            "solver_iters": 120,
            "controller": "auto",
            "interpreter_mode": "llm",
            "fixed_volume": True,
            "require_llm_success": True,
            "problem_timeout_s": 1800,
            "model": args.model,
            "stress_percentile": 50.0,
        },
        "problem_sets": {
            "2d_iter": ALL_2D_ITER,
            "2d_control": ALL_2D_CONTROL,
            "3d": [],
        },
        "results": records,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"Recovered seed {args.seed} summary with {len(records)} problems:")
    print(f"  {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
