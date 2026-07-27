"""
multimodel_sweep.py  —  Revision R1

Run the published fixed-volume IterSIMP-sigma protocol end-to-end under
different vision models, so that the manuscript's conclusions can be separated
from the capability of the single lite-tier preview model used originally
(reviewer comments R1-3, R2-Q3, R2-Q5).

Everything scientific is held fixed: the SIMP solver, the stress pass, the
system prompt, the action schema, the interpreter validation, the modifier, the
gate evaluator, the fixed-volume protocol, the 16 problems and the three seeds.
This launcher invokes the *original, unmodified* ``run_benchmark.py``.

Only the provider transport layer differs, via ``e2_transport_patch``, which is
installed into every worker process by ``usercustomize.py`` on PYTHONPATH.  See
that module for the rationale (output-token budget, request timeout, Gemma
compatibility).  No file in the original code base is modified.

Per-call audit records (pinned model id, redacted request, raw response with
the served ``modelVersion``, parsed actions, rendered input images) are written
by the pipeline's own ``llm_audit`` mechanism inside the results directory, and
a flat telemetry JSONL is accumulated for the cost cost accounting.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

# Model roster for the capability sweep.  Each id is pinned explicitly; the
# served revision actually used is recorded per call in the audit records.
SWEEP_MODELS = {
    "flash_lite_preview": "gemini-3.1-flash-lite-preview",   # manuscript model
    "pro": "gemini-3.1-pro-preview",
    "flash": "gemini-3-flash-preview",
    "flash_25_stable": "gemini-2.5-flash",
    "gemma_open": "gemma-4-31b-it",
}


def run_one(model_key: str, model_id: str, out_root: str,
            seeds: list[int], sigma_yield: float, problems: list[str] | None,
            max_output_tokens: int, timeout_s: int) -> dict:
    results_dir = os.path.join(out_root, model_key)
    os.makedirs(results_dir, exist_ok=True)
    telemetry_path = os.path.join(results_dir, "transport_telemetry.jsonl")
    log_path = os.path.join(out_root, f"{model_key}.log")

    env = os.environ.copy()
    env["E2_TRANSPORT_PATCH"] = "1"
    env["E2_MAX_OUTPUT_TOKENS"] = str(max_output_tokens)
    env["E2_REQUEST_TIMEOUT_S"] = str(timeout_s)
    env["E2_TELEMETRY_PATH"] = os.path.abspath(telemetry_path)
    env["E2_PATCH_STATUS_LOG"] = os.path.abspath(
        os.path.join(results_dir, "patch_status.log"))
    # Put the revision code dir first so ``usercustomize`` resolves to ours.
    env["PYTHONPATH"] = _HERE + os.pathsep + env.get("PYTHONPATH", "")

    cmd = [
        sys.executable, os.path.join(_ROOT, "run_benchmark.py"),
        "--only-2d-iter",
        "--stress",
        "--sigma-yield", str(sigma_yield),
        "--fixed-volume",
        "--interpreter-mode", "llm",
        "--model", model_id,
        "--results-dir", os.path.abspath(results_dir),
        "--repeat", str(len(seeds)),
        "--seeds", *[str(s) for s in seeds],
        "--require-llm-success",
    ]
    if problems:
        cmd += ["--problems", *problems]

    print(f"[sweep] === {model_key}  ({model_id}) ===", flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(cmd, cwd=_ROOT, env=env,
                              stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0

    calls: list[dict] = []
    if os.path.exists(telemetry_path):
        with open(telemetry_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        calls.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    ok = sum(1 for c in calls if c.get("ok"))
    trunc = sum(1 for c in calls if c.get("truncated"))
    summary = {
        "model_key": model_key,
        "model_id": model_id,
        "returncode": proc.returncode,
        "wall_time_s": round(wall, 1),
        "n_calls": len(calls),
        "n_ok": ok,
        "n_failed": len(calls) - ok,
        "n_truncated": trunc,
        "served_versions": sorted({c.get("model_version")
                                   for c in calls
                                   if c.get("model_version")}),
        "results_dir": os.path.abspath(results_dir),
        "log": os.path.abspath(log_path),
    }
    print(f"[sweep] {model_key}: rc={proc.returncode} wall={wall/60:.1f}min "
          f"calls={len(calls)} ok={ok} truncated={trunc} "
          f"served={summary['served_versions']}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(SWEEP_MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 7])
    ap.add_argument("--sigma-yield", type=float, default=163.457,
                    help="fixed-volume calibrated threshold from the manuscript")
    ap.add_argument("--problems", nargs="+", default=None)
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--request-timeout-s", type=int, default=180)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    summaries = []
    for key in args.models:
        if key not in SWEEP_MODELS:
            print(f"[sweep] unknown model key {key!r}", file=sys.stderr)
            continue
        summaries.append(run_one(
            key, SWEEP_MODELS[key], args.out, args.seeds, args.sigma_yield,
            args.problems, args.max_output_tokens, args.request_timeout_s))

        with open(os.path.join(args.out, "e2_sweep_summary.json"), "w",
                  encoding="utf-8") as f:
            json.dump({
                "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                               time.gmtime()),
                "protocol": "fixed-volume 2D, 16 problems, "
                            "sigma_yield=%.3f, seeds=%s" % (args.sigma_yield,
                                                            args.seeds),
                "transport": {
                    "max_output_tokens": args.max_output_tokens,
                    "request_timeout_s": args.request_timeout_s,
                    "note": "prompt, schema, solver and gates identical to the "
                            "published pipeline; only transport differs",
                },
                "runs": summaries,
            }, f, indent=2)

    print(f"[sweep] sweep complete: {len(summaries)} model conditions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
