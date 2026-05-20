"""Local secret loading for experiment runners.

The repo intentionally avoids hard-coded API keys. For local runs, place one
of the following untracked files in the repository root:

    .env.local      with GEMINI_API_KEY=<key>
    .gemini_key     containing only the key

Environment variables still take precedence.
"""

from __future__ import annotations

import os
from pathlib import Path


def _repository_root() -> Path:
    return Path(__file__).resolve().parent


def _parse_env_local(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip().lstrip("\ufeff") == "GEMINI_API_KEY":
            return value.strip().strip('"').strip("'")
    return ""


def load_gemini_api_key() -> str:
    """Return a Gemini API key from env or local untracked files."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key

    root = _repository_root()
    key = _parse_env_local(root / ".env.local")
    if not key:
        try:
            key = (root / ".gemini_key").read_text(encoding="utf-8").strip()
        except OSError:
            key = ""

    if key:
        os.environ["GEMINI_API_KEY"] = key
    return key
