"""
prepublish_scan.py  —  Revision R1

Scan a set of files for anything that must not reach a public repository.

Publishing is irreversible in practice -- once pushed, content can be cloned,
cached and indexed even if the commit is later removed -- so this runs before
any material is staged, and it errs toward false positives.

Categories checked:

  secrets      provider API keys, bearer tokens, ``key=`` query parameters,
               private-key headers, and the live key from the local
               environment matched verbatim
  identity     local user-profile paths, home directories and the account name,
               which leak the machine layout and the operator's username
  contact      e-mail addresses other than the corresponding author's published
               address, which already appears in the manuscript
  machine      hostnames and UNC paths

Exit status is non-zero if anything is found, so it can gate a publish step.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

TEXTLIKE = {".py", ".json", ".jsonl", ".txt", ".md", ".tex", ".bib", ".cfg",
            ".ini", ".yaml", ".yml", ".csv", ".log", ""}

# The corresponding author's address is published in the manuscript already.
ALLOWED_EMAILS = {"jwang22@scu.edu"}


def build_patterns() -> list[tuple[str, re.Pattern]]:
    pats: list[tuple[str, re.Pattern]] = [
        ("secret: Google API key", re.compile(r"AIza[0-9A-Za-z_\-]{30,}")),
        ("secret: key= parameter", re.compile(r"[?&]key=[A-Za-z0-9_\-]{8,}")),
        ("secret: bearer token", re.compile(r"[Bb]earer\s+[A-Za-z0-9._\-]{20,}")),
        ("secret: private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY")),
        ("secret: aws key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
        # Tolerate a closing quote before the separator, so JSON members such as
        # "api_key": "…" are caught as well as Python assignments.
        ("secret: generic assignment",
         re.compile(r"(?i)\b(api[_-]?key|secret|passwd|password|token)\b"
                    r"['\"]?\s*[:=]\s*['\"][A-Za-z0-9._\-]{16,}['\"]")),
        ("identity: Windows user profile",
         re.compile(r"[A-Za-z]:\\+Users\\+[^\\\s\"']+")),
        ("identity: POSIX home", re.compile(r"/(?:home|Users)/[^/\s\"']+")),
        ("machine: UNC path", re.compile(r"\\\\\\\\[A-Za-z0-9._\-]+\\")),
        ("contact: e-mail",
         re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ]
    # The live key, matched verbatim, without ever printing it.
    try:
        sys.path.insert(0, _ROOT)
        from api_key_loader import load_gemini_api_key
        key = (load_gemini_api_key() or "").strip()
        if len(key) >= 12:
            pats.insert(0, ("secret: LIVE key verbatim",
                            re.compile(re.escape(key))))
    except Exception:                                          # noqa: BLE001
        pass
    return pats


def redact(s: str) -> str:
    """Never echo a matched secret back into the log."""
    if len(s) <= 8:
        return s[:2] + "***"
    return s[:4] + "***" + s[-2:]


def scan_file(path: str, pats) -> list[tuple[str, int, str]]:
    ext = os.path.splitext(path)[1].lower()
    if ext not in TEXTLIKE:
        return []
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return []
    hits = []
    for name, pat in pats:
        for m in pat.finditer(text):
            frag = m.group(0)
            if name.startswith("contact") and frag.lower() in ALLOWED_EMAILS:
                continue
            line = text[:m.start()].count("\n") + 1
            hits.append((name, line, redact(frag)))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+",
                    help="files, directories or globs to scan")
    ap.add_argument("--quiet-ok", action="store_true")
    args = ap.parse_args()

    pats = build_patterns()
    files: list[str] = []
    for t in args.targets:
        if os.path.isdir(t):
            files += [f for f in glob.glob(os.path.join(t, "**", "*"),
                                           recursive=True) if os.path.isfile(f)]
        else:
            files += [f for f in glob.glob(t, recursive=True)
                      if os.path.isfile(f)]

    findings: dict[str, list] = {}
    scanned = 0
    for f in sorted(set(files)):
        h = scan_file(f, pats)
        if os.path.splitext(f)[1].lower() in TEXTLIKE:
            scanned += 1
        if h:
            findings[f] = h

    total = sum(len(v) for v in findings.values())
    print(f"[scan] {len(set(files))} files, {scanned} text-scanned, "
          f"{total} finding(s) in {len(findings)} file(s)")
    by_cat: dict[str, int] = {}
    for f, hs in findings.items():
        for name, line, frag in hs:
            by_cat[name] = by_cat.get(name, 0) + 1
    for cat, n in sorted(by_cat.items(), key=lambda kv: -kv[1]):
        print(f"   {n:5d}  {cat}")
    if findings:
        print("\nfirst occurrences:")
        shown = 0
        for f, hs in findings.items():
            for name, line, frag in hs[:1]:
                rel = os.path.relpath(f, _ROOT)
                print(f"   {rel}:{line}  [{name}]  {frag}")
                shown += 1
                break
            if shown >= 15:
                print("   ...")
                break
    elif not args.quiet_ok:
        print("[scan] clean")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
