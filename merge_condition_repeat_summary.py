#!/usr/bin/env python
"""Merge completed per-seed benchmark summaries into one repeat summary.

This is used after a resumed experiment where some seeds were completed in a
previous interrupted invocation and missing seeds were completed later.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_benchmark import ALL_2D_CONTROL, ALL_2D_ITER, _write_repeat_summary


DEFAULT_PROBLEMS_2D = list(ALL_2D_ITER) + list(ALL_2D_CONTROL)


def _load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--condition-dir", required=True)
    p.add_argument("--condition", required=True,
                   help="Condition label used for repeat_summary_<label>.json")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--problems", nargs="+", default=DEFAULT_PROBLEMS_2D)
    p.add_argument("--stress-mode", action="store_true")
    args = p.parse_args()

    condition_dir = Path(args.condition_dir)
    summaries = sorted(condition_dir.glob("*/benchmark_summary.json"))
    expected = set(args.problems)
    by_seed: dict[int, tuple[Path, dict]] = {}
    for path in summaries:
        data = _load(path)
        seed = data.get("seed")
        results = data.get("results")
        if seed is None or not isinstance(results, dict):
            continue
        if seed not in args.seeds:
            continue
        missing_problems = sorted(expected - set(results))
        if missing_problems:
            print(f"Skipping incomplete seed {seed} summary {path}: "
                  f"missing {len(missing_problems)} problems")
            continue
        previous = by_seed.get(seed)
        if previous is None or path.stat().st_mtime > previous[0].stat().st_mtime:
            by_seed[int(seed)] = (path, data)

    missing = [seed for seed in args.seeds if seed not in by_seed]
    if missing:
        print(f"Missing completed benchmark summaries for seeds: {missing}")
        return 2

    ordered_paths = [by_seed[seed][0] for seed in args.seeds]
    ordered_data = [by_seed[seed][1] for seed in args.seeds]
    all_results = [data["results"] for data in ordered_data]
    all_dirs = [str(path.parent) for path in ordered_paths]
    sigma_yield = next((data.get("sigma_yield") for data in ordered_data
                        if data.get("sigma_yield") is not None), None)

    print("Merging repeat summaries:")
    for seed, path in zip(args.seeds, ordered_paths):
        print(f"  seed {seed}: {path}")

    _write_repeat_summary(
        all_results=all_results,
        all_dirs=all_dirs,
        seeds=args.seeds,
        results_dir=str(condition_dir),
        condition=args.condition,
        sigma_yield=sigma_yield,
        stress_mode=args.stress_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
