"""
usercustomize.py  —  Revision R1 bootstrap

CPython imports ``usercustomize`` automatically at interpreter start-up when it
is importable.  Putting this directory on ``PYTHONPATH`` therefore reaches every
worker process the benchmark spawns, without modifying any file in the original
code base.

At start-up the workspace root is not yet on ``sys.path``, so this module adds
it (it is a fixed two levels above this file), imports ``interpreter_agent`` and
applies the transport patch immediately.  Doing it eagerly costs one module
import per worker and is far more predictable than trying to hook the import
machinery.

The whole mechanism is inert unless ``E2_TRANSPORT_PATCH=1``.
"""

import os
import sys

if os.environ.get("E2_TRANSPORT_PATCH", "").strip() == "1":
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _ROOT = os.path.abspath(os.path.join(_HERE, ".."))

    for _p in (_HERE, _ROOT):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    _status = "not-attempted"
    try:
        import e2_transport_patch
        _status = "applied" if e2_transport_patch.install() else "install-failed"
    except Exception as _exc:                                  # noqa: BLE001
        # Never break a worker because instrumentation failed; record why.
        _status = f"error: {type(_exc).__name__}: {_exc}"

    # Leave a breadcrumb so a run can be verified after the fact.
    _log = os.environ.get("E2_PATCH_STATUS_LOG", "").strip()
    if _log:
        try:
            os.makedirs(os.path.dirname(_log), exist_ok=True)
            with open(_log, "a", encoding="utf-8") as _f:
                _f.write(f"{os.getpid()}\t{_status}\t{sys.argv[0]}\n")
        except Exception:                                      # noqa: BLE001
            pass
