from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one AutoSIMP problem and write an eval JSON record.")
    parser.add_argument("--spec-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-design-iters", type=int, required=True)
    parser.add_argument("--controller", required=True)
    parser.add_argument("--max-solver-iter", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sigma-yield", type=float, default=None)
    parser.add_argument("--interpreter-mode", default="llm")
    parser.add_argument("--fixed-volume", action="store_true")
    parser.add_argument("--require-llm-success", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "_observer_worker_status.json"
    heartbeat_path = output_dir / "_observer_heartbeat.json"
    stop_heartbeat = threading.Event()

    def write_json(path: Path, payload: dict) -> None:
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, default=str)
        except OSError:
            # Status and heartbeat files are advisory.  They must never crash the
            # worker, because the parent observer owns timeout enforcement.
            pass

    write_json(status_path, {
        "state": "worker_started",
        "pid": os.getpid(),
        "time": time.time(),
    })

    def heartbeat() -> None:
        while not stop_heartbeat.wait(5.0):
            write_json(heartbeat_path, {
                "pid": os.getpid(),
                "time": time.time(),
                "state": "running",
            })

    hb_thread = threading.Thread(target=heartbeat, daemon=True)
    hb_thread.start()

    try:
        import faulthandler
        faulthandler.dump_traceback_later(60, repeat=True)
    except Exception:
        pass

    write_json(status_path, {
        "state": "importing_design_iterator",
        "pid": os.getpid(),
        "time": time.time(),
    })
    from design_iterator import design_iterate
    from problem_spec import ProblemSpec

    write_json(status_path, {
        "state": "loading_spec",
        "pid": os.getpid(),
        "time": time.time(),
    })

    with open(args.spec_json, "r", encoding="utf-8") as f:
        spec = ProblemSpec.from_dict(json.load(f))

    api_key = os.environ.get("AUTOSIMP_WORKER_API_KEY")

    write_json(status_path, {
        "state": "running_design_iterate",
        "pid": os.getpid(),
        "time": time.time(),
    })

    trace = design_iterate(
        spec=spec,
        max_design_iters=args.max_design_iters,
        controller=args.controller,
        max_solver_iter=args.max_solver_iter,
        model=args.model,
        api_key=api_key,
        output_dir=str(output_dir),
        verbose=args.verbose,
        sigma_yield=args.sigma_yield,
        interpreter_mode=args.interpreter_mode,
        fixed_volume=args.fixed_volume,
        require_llm_success=args.require_llm_success,
    )

    with open(output_dir / "_observed_eval.json", "w", encoding="utf-8") as f:
        json.dump(trace.to_eval_dict(), f, indent=2, default=str)

    stop_heartbeat.set()
    write_json(status_path, {
        "state": "completed",
        "pid": os.getpid(),
        "time": time.time(),
    })


if __name__ == "__main__":
    main()
