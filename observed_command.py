from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _kill_process_tree(proc: subprocess.Popen, timeout_s: float = 2.0) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a command with a hard wall-time timeout.")
    parser.add_argument("--timeout-s", type=float, required=True)
    parser.add_argument("--cwd", default=None)
    parser.add_argument("--stdout", default=None)
    parser.add_argument("--stderr", default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("missing command")

    stdout_handle = None
    stderr_handle = None
    try:
        stdout_target = subprocess.PIPE
        stderr_target = subprocess.PIPE
        if args.stdout:
            Path(args.stdout).parent.mkdir(parents=True, exist_ok=True)
            stdout_handle = open(args.stdout, "w", encoding="utf-8", errors="replace")
            stdout_target = stdout_handle
        if args.stderr:
            Path(args.stderr).parent.mkdir(parents=True, exist_ok=True)
            stderr_handle = open(args.stderr, "w", encoding="utf-8", errors="replace")
            stderr_target = stderr_handle

        proc = subprocess.Popen(
            command,
            cwd=args.cwd,
            stdout=stdout_target,
            stderr=stderr_target,
            text=True,
        )
        try:
            out, err = proc.communicate(timeout=args.timeout_s)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            try:
                out, err = proc.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                out, err = "", ""
            if out and stdout_handle is None:
                sys.stdout.write(out)
            if err and stderr_handle is None:
                sys.stderr.write(err)
            print(f"OBSERVED_TIMEOUT after {args.timeout_s:g}s", file=sys.stderr)
            return 124

        if out and stdout_handle is None:
            sys.stdout.write(out)
        if err and stderr_handle is None:
            sys.stderr.write(err)
        return int(proc.returncode)
    finally:
        if stdout_handle:
            stdout_handle.close()
        if stderr_handle:
            stderr_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
