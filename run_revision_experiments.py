"""
run_revision_experiments.py
---------------------------
Revision experiment matrix for the stress-gated IterSIMP paper.

This is an orchestration layer around run_benchmark.py. It does not change
solver behaviour; it makes the revised experiment plan reproducible:

  - feasibility-first 2D repeats with v2, v1, rule, deterministic spatial
    baselines, and LLM input ablations;
  - 3D repeats with 3D-specific sigma_yield calibration;
  - optional sigma_yield sweeps with the actual LLM interpreter.

By default this script prints the commands and writes a manifest. Use
--execute to run the matrix.
"""

from __future__ import annotations

from utf8_console import ensure_utf8_stdout

ensure_utf8_stdout()

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from api_key_loader import load_gemini_api_key


CONDITIONS = {
    "llm": {
        "args": ["--interpreter-mode", "llm"],
        "needs_api": True,
        "label": "v2_llm_soft_seed",
    },
    "v1": {
        "args": ["--interpreter-mode", "llm", "--v1-ablation"],
        "needs_api": True,
        "label": "v1_llm_passive_solid",
    },
    "rule": {
        "args": ["--no-llm", "--interpreter-mode", "rule"],
        "needs_api": False,
        "label": "rule_based",
    },
    "hotspot": {
        "args": ["--no-llm", "--interpreter-mode", "hotspot_spatial"],
        "needs_api": False,
        "label": "exact_hotspot_spatial",
    },
    "hotspot_solid": {
        "args": ["--no-llm", "--interpreter-mode", "hotspot_spatial", "--v1-ablation"],
        "needs_api": False,
        "label": "exact_hotspot_passive_solid",
    },
    "random": {
        "args": ["--no-llm", "--interpreter-mode", "random_spatial"],
        "needs_api": False,
        "label": "random_spatial_matched",
    },
    "random_solid": {
        "args": ["--no-llm", "--interpreter-mode", "random_spatial", "--v1-ablation"],
        "needs_api": False,
        "label": "random_passive_solid_matched",
    },
    "density": {
        "args": ["--interpreter-mode", "density_only_llm"],
        "needs_api": True,
        "label": "density_only_llm",
    },
    "stress": {
        "args": ["--interpreter-mode", "stress_only_llm"],
        "needs_api": True,
        "label": "stress_only_llm",
    },
    "numeric": {
        "args": ["--interpreter-mode", "numeric_only_llm"],
        "needs_api": True,
        "label": "numeric_only_llm",
    },
    "global": {
        "args": ["--interpreter-mode", "global_only_llm"],
        "needs_api": True,
        "label": "global_action_only_llm",
    },
}


DEFAULT_2D_SEEDS = [42, 123, 7, 99, 314, 2718, 1618, 2026, 808, 5150]
DEFAULT_3D_SEEDS = [42, 123, 7, 99, 314]
CORE_CONDITIONS = ["llm", "v1", "rule", "hotspot", "random"]
FULL_CONDITIONS = [
    "llm", "v1", "rule", "hotspot", "random",
    "hotspot_solid", "random_solid",
    "density", "stress", "numeric", "global",
]


def _cmd_to_string(cmd: list[str]) -> str:
    return subprocess.list2cmdline(cmd)


def _kill_process_tree(proc: subprocess.Popen, timeout_s: float = 2.0) -> dict:
    info = {"pid": proc.pid, "returncode": proc.poll(), "method": None}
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
    else:
        info["method"] = "kill"

    if proc.poll() is None:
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


def _run_job(command: list[str], cwd: Path, timeout_s: int) -> None:
    kwargs = {"cwd": cwd}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    proc = subprocess.Popen(command, **kwargs)
    started = time.time()
    try:
        proc.wait(timeout=timeout_s if timeout_s and timeout_s > 0 else None)
    except subprocess.TimeoutExpired as exc:
        kill_info = _kill_process_tree(proc)
        elapsed = time.time() - started
        raise TimeoutError(
            f"job timed out after {elapsed:.1f}s; kill_info={kill_info}"
        ) from exc
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)


def _base_cmd(args: argparse.Namespace, result_dir: Path) -> list[str]:
    cmd = [
        sys.executable,
        "run_benchmark.py",
        "--stress",
        "--max-iters", str(args.max_iters),
        "--solver-iters", str(args.solver_iters),
        "--problem-timeout-s", str(args.problem_timeout_s),
        "--results-dir", str(result_dir),
        "--model", args.model,
    ]
    if args.problems:
        cmd.extend(["--problems", *args.problems])
    if args.fixed_volume:
        cmd.append("--fixed-volume")
    return cmd


def _suite_cmds(args: argparse.Namespace, conditions: list[str]) -> list[dict]:
    jobs: list[dict] = []
    root = Path(args.results_dir)
    py_root = Path.cwd()

    def add_suite(suite: str, repeat: int, seeds: list[int], percentile: float) -> None:
        for condition in conditions:
            meta = CONDITIONS[condition]
            result_dir = root / suite / meta["label"]
            cmd = _base_cmd(args, result_dir)
            cmd.extend(["--repeat", str(repeat), "--seeds", *map(str, seeds[:repeat])])
            cmd.extend(["--stress-percentile", str(percentile)])
            cmd.extend(["--stress-calibration-dim", "3d" if suite == "3d" else "2d"])
            cmd.append("--only-3d" if suite == "3d" else "--skip-3d")
            cmd.extend(meta["args"])
            if meta["needs_api"] and not args.allow_llm_fallback:
                cmd.append("--require-llm-success")
            jobs.append({
                "suite": suite,
                "condition": condition,
                "label": meta["label"],
                "needs_api": meta["needs_api"],
                "cwd": str(py_root),
                "command": cmd,
            })

    if args.suite in {"2d", "all"}:
        add_suite("2d", args.repeat_2d, args.seeds_2d, args.stress_percentile_2d)
    if args.suite in {"3d", "all"}:
        add_suite("3d", args.repeat_3d, args.seeds_3d, args.stress_percentile_3d)

    return jobs


def _sweep_cmds(args: argparse.Namespace) -> list[dict]:
    if not args.include_sweeps:
        return []

    jobs: list[dict] = []
    root = Path(args.results_dir) / "sweeps"
    sweep_percentiles = [str(v) for v in args.sweep_percentiles]
    suites = []
    if args.suite in {"2d", "all"}:
        suites.append(("2d", "--skip-3d", "2d"))
    if args.suite in {"3d", "all"}:
        suites.append(("3d", "--only-3d", "3d"))

    for suite, suite_flag, calibration_dim in suites:
        for condition in ["llm", "rule"]:
            meta = CONDITIONS[condition]
            result_dir = root / suite / meta["label"]
            cmd = _base_cmd(args, result_dir)
            cmd.extend([
                "--sweep",
                "--sweep-percentiles", *sweep_percentiles,
                "--stress-calibration-dim", calibration_dim,
                suite_flag,
            ])
            cmd.extend(meta["args"])
            if meta["needs_api"] and not args.allow_llm_fallback:
                cmd.append("--require-llm-success")
            jobs.append({
                "suite": f"{suite}_sweep",
                "condition": condition,
                "label": meta["label"],
                "needs_api": meta["needs_api"],
                "cwd": str(Path.cwd()),
                "command": cmd,
            })
    return jobs


def _write_manifest(path: Path, args: argparse.Namespace, jobs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "execute": args.execute,
        "suite": args.suite,
        "conditions": args.conditions,
        "fixed_volume": args.fixed_volume,
        "job_timeout_s": args.job_timeout_s,
        "jobs": [
            {**job, "command_text": _cmd_to_string(job["command"])}
            for job in jobs
        ],
        "notes": [
            "classical P-norm/KS/augmented-Lagrangian baseline is not implemented in this repo",
            "fixed-volume mode disables volume-fraction target changes but still allows spatial soft seeds",
            "API-backed conditions include --require-llm-success unless --allow-llm-fallback is set",
            "LLM jobs require GEMINI_API_KEY from the environment or an untracked local secret file",
        ],
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["2d", "3d", "all"], default="all")
    p.add_argument("--conditions", nargs="+", default=CORE_CONDITIONS,
                   choices=sorted(CONDITIONS))
    p.add_argument("--full", action="store_true",
                   help="Run all LLM input ablations in addition to core baselines.")
    p.add_argument("--include-sweeps", action="store_true",
                   help="Add actual LLM/rule sigma_yield sensitivity sweeps.")
    p.add_argument("--sweep-percentiles", nargs="+", type=float,
                   default=[40.0, 50.0, 60.0, 70.0])
    p.add_argument("--repeat-2d", type=int, default=10)
    p.add_argument("--repeat-3d", type=int, default=5)
    p.add_argument("--seeds-2d", nargs="+", type=int, default=DEFAULT_2D_SEEDS)
    p.add_argument("--seeds-3d", nargs="+", type=int, default=DEFAULT_3D_SEEDS)
    p.add_argument("--stress-percentile-2d", type=float, default=60.0)
    p.add_argument("--stress-percentile-3d", type=float, default=60.0)
    p.add_argument("--max-iters", type=int, default=5)
    p.add_argument("--solver-iters", type=int, default=120)
    p.add_argument("--problem-timeout-s", type=int, default=1800)
    p.add_argument("--job-timeout-s", type=int, default=0,
                   help="Hard wall-time limit per run_benchmark.py job. "
                        "Use 0 to disable; per-problem observers still apply.")
    p.add_argument("--fixed-volume", action="store_true",
                   help="Pass --fixed-volume to every generated run_benchmark.py job.")
    p.add_argument("--model", default="gemini-3.1-flash-lite-preview")
    p.add_argument("--results-dir", default="results/revision_matrix")
    p.add_argument("--problems", nargs="+", default=None)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--allow-missing-api", action="store_true",
                   help="Allow API-backed LLM jobs to run without GEMINI_API_KEY.")
    p.add_argument("--allow-llm-fallback", action="store_true",
                   help="Do not pass --require-llm-success to API-backed jobs.")
    args = p.parse_args()

    if args.full:
        args.conditions = FULL_CONDITIONS

    jobs = _suite_cmds(args, args.conditions) + _sweep_cmds(args)
    manifest = Path(args.results_dir) / "revision_experiment_manifest.json"
    _write_manifest(manifest, args, jobs)

    print(f"Revision experiment manifest: {manifest}")
    print(f"Jobs: {len(jobs)}")

    has_api = bool(load_gemini_api_key())
    missing_api = [j for j in jobs if j["needs_api"] and not has_api]
    if missing_api and not args.allow_missing_api:
        print("\nRefusing to execute API-backed LLM jobs without GEMINI_API_KEY.")
        print("Set GEMINI_API_KEY or rerun with --allow-missing-api for fallback-only diagnostics.")
        for job in missing_api[:8]:
            print(f"  needs API: {job['suite']} / {job['label']}")
        if not args.execute:
            print("\nDry-run commands:")
            for job in jobs:
                print(_cmd_to_string(job["command"]))
            return 0
        return 2

    if not args.execute:
        print("\nDry-run commands:")
        for job in jobs:
            print(_cmd_to_string(job["command"]))
        return 0

    for idx, job in enumerate(jobs, 1):
        print(f"\n[{idx}/{len(jobs)}] {job['suite']} / {job['label']}")
        print(_cmd_to_string(job["command"]))
        _run_job(job["command"], Path.cwd(), args.job_timeout_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
