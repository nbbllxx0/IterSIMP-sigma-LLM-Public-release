"""
assemble_grounding_from_audit.py  —  Revision R1

Rebuild a ``grounding_results.json``-shaped file from the per-call audit
records.  The probe writes its consolidated results file only when the whole
matrix finishes; the audit directory, by contrast, is complete for every call
already made.  This lets the analysis run on a partial matrix, and -- more
importantly -- makes the audit records the authoritative source, so the reported
numbers can always be regenerated from the retained payloads alone.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    results, models = [], {}
    for f in sorted(glob.glob(os.path.join(args.audit, "*.json"))):
        try:
            blob = json.load(open(f, encoding="utf-8"))
        except Exception:                                      # noqa: BLE001
            continue
        rec = blob.get("record")
        if not rec:
            continue
        results.append(rec)
        models.setdefault(rec["model_key"], {
            "id": rec.get("model_id"),
            "tier": rec.get("tier"),
            "weights": rec.get("weights"),
        })

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": "reassembled from per-call audit records",
            "audit_dir": os.path.abspath(args.audit),
            "models": models,
            "channels": sorted({r["channel"] for r in results}),
            "results": results,
        }, f, indent=2)

    ok = sum(1 for r in results if r.get("parse_ok"))
    print(f"[assemble] {len(results)} records ({ok} strictly parsed) "
          f"from {len(models)} models -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
