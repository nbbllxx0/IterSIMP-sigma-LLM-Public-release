"""Workspace-wide Python startup tweaks.

Force UTF-8 output so scripts can print Unicode status markers without
crashing on Windows consoles that default to a legacy code page.
"""

from __future__ import annotations

import sys


def _reconfigure(stream) -> None:
    try:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        # Keep startup resilient even if a stream refuses reconfiguration.
        pass


_reconfigure(sys.stdout)
_reconfigure(sys.stderr)
