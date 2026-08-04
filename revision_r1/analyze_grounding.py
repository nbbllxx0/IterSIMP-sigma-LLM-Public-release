"""
analyze_grounding.py  —  Revision R1

Scores the spatial grounding probe and produces the summary table and figure.

Two ground truths
-----------------
The obvious target -- the global argmax of the element von Mises field -- turns
out to be a poor scoring target on this benchmark.  In 9 of the 16 problems the
argmax lands within 5% of a domain diagonal of a *point* load or a *point*
support, i.e. on a finite-element stress singularity whose magnitude is mesh
dependent and which occupies one or two elements.  Because the rendered stress
image is normalised by that maximum, the singular element saturates the colour
scale and the rest of the structure is compressed into the low end: the target
is, quite literally, not visible in the image the model is given.

So both targets are reported:

  ``argmax``        global maximum over solid elements (the manuscript's
                    original definition, retained for continuity)
  ``no_singular``   maximum over solid elements at least 5% of a domain
                    diagonal away from every point load and point support --
                    the load-path hotspot a designer would act on

Reference baselines
-------------------
  ``centre``        always answer the domain centre
  ``random_solid``  expected score of a uniformly random solid element
                    (computed exactly over all solid elements, not sampled)
  ``no_image``      the probe's own text-only condition: what the model can do
                    from the problem description alone, with no image at all.
                    This is the floor the image channel has to beat.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

from run_benchmark import PROBLEMS_2D_CONTROL, PROBLEMS_2D_ITER  # noqa: E402

SINGULARITY_RADIUS_FRAC = 0.05      # of the domain diagonal
CHANNEL_ORDER = ["dual", "stress_only", "density_only", "no_image"]
MODEL_ORDER = ["gemma_open", "flash_25_stable", "flash_lite_stable",
               "flash_lite_preview", "flash", "pro"]

# Figure labels.  The keys above are the probe's internal registry names; the
# figure is a published artifact and must carry the pinned model identifiers the
# manuscript tables use, not those keys.
MODEL_LABELS = {
    "gemma_open":         "gemma-4-31b-it",
    "flash_25_stable":    "gemini-2.5-flash",
    "flash_lite_stable":  "gemini-3.1-flash-lite",
    "flash_lite_preview": "gemini-3.1-flash-lite-preview",
    "flash":              "gemini-3-flash-preview",
    "pro":                "gemini-3.1-pro-preview",
}
CHANNEL_LABELS = {
    "dual":         "dual image",
    "stress_only":  "stress only",
    "density_only": "density only",
    "no_image":     "no image",
}


def model_label(key: str, rows: list[dict] | None = None) -> str:
    """Pinned identifier for a registry key, preferring the served one."""
    if rows:
        for r in rows:
            if r.get("model_key") == key and r.get("model_id"):
                return str(r["model_id"])
    return MODEL_LABELS.get(key, key)


def point_singularities(spec) -> list[tuple[float, float]]:
    pts = []
    for s in list(spec.supports) + list(spec.loads):
        x, y = getattr(s, "x", None), getattr(s, "y", None)
        if x is not None and y is not None:
            pts.append((float(x), float(y)))
    return pts


def build_targets(fields_dir: str, index: dict) -> dict:
    """Per-problem ground truths, stress bands and reference baselines."""
    P = {**PROBLEMS_2D_ITER, **PROBLEMS_2D_CONTROL}
    out = {}
    for name, meta in index["problems"].items():
        npz = np.load(os.path.join(fields_dir, f"{name}_fields.npz"))
        sigma, rho = npz["sigma_vm"], npz["rho"]
        nelx, nely = meta["nelx"], meta["nely"]
        Lx, Ly = meta["Lx"], meta["Ly"]
        hx, hy = Lx / nelx, Ly / nely
        diag = float(np.hypot(Lx, Ly))

        col, row = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
        ex = ((col + 0.5) * hx).ravel()
        ey = ((row + 0.5) * hy).ravel()
        solid = rho >= 0.3
        if not solid.any():
            solid = np.ones_like(rho, dtype=bool)

        # Distance to the nearest point load / point support.
        pts = point_singularities(P[name])
        if pts:
            dmin = np.min([np.hypot(ex - px, ey - py) for px, py in pts],
                          axis=0)
        else:
            dmin = np.full(ex.shape, np.inf)
        far = dmin >= SINGULARITY_RADIUS_FRAC * diag

        def argmax_over(m: np.ndarray) -> int:
            masked = np.where(m, sigma, -np.inf)
            return int(np.argmax(masked))

        e_all = argmax_over(solid)
        e_ns = argmax_over(solid & far) if (solid & far).any() else e_all

        s_solid = sigma[solid]
        bands = {q: float(np.percentile(s_solid, 100 - q))
                 for q in (1, 5, 10, 25)}

        out[name] = {
            "sigma": sigma, "rho": rho, "solid": solid,
            "ex": ex, "ey": ey, "diag": diag,
            "nelx": nelx, "nely": nely, "hx": hx, "hy": hy,
            "Lx": Lx, "Ly": Ly,
            "bands": bands,
            "gt": {
                "argmax": (float(ex[e_all]), float(ey[e_all])),
                "no_singular": (float(ex[e_ns]), float(ey[e_ns])),
            },
            "gt_is_singular": bool(e_all != e_ns),
            "n_singularity_points": len(pts),
        }
    return out


def score_point(t: dict, cx: float, cy: float, gt_key: str) -> dict:
    cx = float(np.clip(cx, 0.0, t["Lx"]))
    cy = float(np.clip(cy, 0.0, t["Ly"]))
    gx, gy = t["gt"][gt_key]
    err = float(np.hypot(cx - gx, cy - gy)) / t["diag"]

    col = int(np.clip(int(cx / t["hx"]), 0, t["nelx"] - 1))
    r = int(np.clip(int(cy / t["hy"]), 0, t["nely"] - 1))
    e = col * t["nely"] + r
    s = float(t["sigma"][e])
    return {"err": err,
            **{f"hit{q}": bool(s >= t["bands"][q]) for q in (1, 5, 10, 25)}}


def baseline_scores(t: dict, gt_key: str) -> dict:
    """Centre-guess and exact expected random-solid-element scores."""
    centre = score_point(t, t["Lx"] / 2, t["Ly"] / 2, gt_key)

    gx, gy = t["gt"][gt_key]
    m = t["solid"]
    errs = np.hypot(t["ex"][m] - gx, t["ey"][m] - gy) / t["diag"]
    s = t["sigma"][m]
    rand = {"err": float(errs.mean())}
    for q in (1, 5, 10, 25):
        rand[f"hit{q}"] = float((s >= t["bands"][q]).mean())
    return {"centre": centre, "random_solid": rand}


_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
_CX = re.compile(r'"cx"\s*:\s*(' + _NUM + r')')
_CY = re.compile(r'"cy"\s*:\s*(' + _NUM + r')')


def salvage(audit_dir: str, r: dict) -> dict | None:
    """Recover coordinates from a response whose trailing JSON was cut off.

    A response can finish normally and still be emitted without its closing
    brace, leaving the object unparseable even though ``cx`` and ``cy`` -- its
    first two fields -- were written intact. Every such call in this probe
    reports ``finishReason`` ``STOP`` well inside the output budget, so the
    cause is a response-formatting defect rather than budget exhaustion.
    Scoring the call as a localization failure would confound that defect with
    an inability to point at the hotspot, so the coordinates are recovered by
    direct field extraction. Salvaged calls are counted separately from strictly
    parsed ones in the reported parse rates.
    """
    pat = os.path.join(
        audit_dir,
        f"{r['model_key']}_{r['channel']}_{r['problem']}_r{r['repeat']}_*.json")
    for f in glob.glob(pat):
        try:
            blob = json.load(open(f, encoding="utf-8"))
        except Exception:                                      # noqa: BLE001
            continue
        text = ""
        for c in (blob.get("response_raw") or {}).get("candidates") or []:
            for p in c.get("content", {}).get("parts", []):
                text += p.get("text", "")
        if not text:
            text = blob.get("record", {}).get("raw_text") or ""
        mx, my = _CX.search(text), _CY.search(text)
        if mx and my:
            try:
                return {"cx": float(mx.group(1)), "cy": float(my.group(1))}
            except ValueError:
                continue
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit-dir", default=None,
                    help="audit directory used to salvage truncated responses")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = json.load(open(os.path.join(args.fields, "fields_index.json"),
                           encoding="utf-8"))
    data = json.load(open(args.results, encoding="utf-8"))
    recs = data["results"]
    targets = build_targets(args.fields, index)

    n_singular = sum(1 for t in targets.values() if t["gt_is_singular"])

    # ---------------------------------------------------------- rescoring
    audit_dir = args.audit_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.results)), "audit")
    rows = []
    n_salvaged = collections.Counter()
    for r in recs:
        row = {k: r.get(k) for k in
               ("model_key", "model_id", "tier", "weights", "channel",
                "problem", "repeat", "parse_ok", "latency_s",
                "model_version", "finish_reason", "error")}
        row["strict_parse_ok"] = bool(r.get("parse_ok"))
        row["salvaged"] = False
        if not r.get("parse_ok") and os.path.isdir(audit_dir):
            sv = salvage(audit_dir, r)
            if sv:
                r = {**r, "parse_ok": True, "pred": sv}
                row["parse_ok"] = True
                row["salvaged"] = True
                n_salvaged[r["model_key"]] += 1
        if r.get("parse_ok"):
            t = targets[r["problem"]]
            p = r["pred"]
            row["cx"], row["cy"] = p["cx"], p["cy"]
            for gt_key in ("argmax", "no_singular"):
                sc = score_point(t, p["cx"], p["cy"], gt_key)
                for k, v in sc.items():
                    row[f"{gt_key}_{k}"] = v
            row["out_of_domain"] = r.get("out_of_domain")
        rows.append(row)

    # ------------------------------------------------------------ summary
    def agg(sel, gt_key):
        ok = [r for r in sel if r.get("parse_ok")]
        if not ok:
            return None
        return {
            "n": len(sel),
            "n_parsed": len(ok),
            "n_strict_parsed": sum(1 for r in sel if r.get("strict_parse_ok")),
            "n_salvaged": sum(1 for r in sel if r.get("salvaged")),
            "parse_rate": len(ok) / len(sel),
            "strict_parse_rate": sum(
                1 for r in sel if r.get("strict_parse_ok")) / len(sel),
            "mean_err": float(np.mean([r[f"{gt_key}_err"] for r in ok])),
            "median_err": float(np.median([r[f"{gt_key}_err"] for r in ok])),
            **{f"hit{q}": float(np.mean([r[f"{gt_key}_hit{q}"] for r in ok]))
               for q in (1, 5, 10, 25)},
            "mean_latency_s": float(np.mean([r["latency_s"] for r in ok])),
        }

    models = [m for m in MODEL_ORDER
              if any(r["model_key"] == m for r in rows)]
    models += [m for m in sorted({r["model_key"] for r in rows})
               if m not in models]

    summary = {"argmax": {}, "no_singular": {}}
    for gt_key in summary:
        for m in models:
            summary[gt_key][m] = {}
            for c in CHANNEL_ORDER:
                sel = [r for r in rows
                       if r["model_key"] == m and r["channel"] == c]
                if sel:
                    summary[gt_key][m][c] = agg(sel, gt_key)

    # ------------------------------------------------------- baselines
    base = {"argmax": {}, "no_singular": {}}
    for gt_key in base:
        acc = collections.defaultdict(list)
        for name, t in targets.items():
            b = baseline_scores(t, gt_key)
            for kind, sc in b.items():
                acc[kind].append(sc)
        for kind, lst in acc.items():
            base[gt_key][kind] = {
                "mean_err": float(np.mean([s["err"] for s in lst])),
                **{f"hit{q}": float(np.mean([float(s[f"hit{q}"]) for s in lst]))
                   for q in (1, 5, 10, 25)},
            }

    # ---------------------------------------------- endpoint determinism
    det = {}
    for m in models:
        same, tot = 0, 0
        for c in CHANNEL_ORDER:
            for p in targets:
                g = [r for r in rows if r["model_key"] == m
                     and r["channel"] == c and r["problem"] == p
                     and r.get("parse_ok")]
                if len(g) < 2:
                    continue
                tot += 1
                coords = {(round(x["cx"], 6), round(x["cy"], 6)) for x in g}
                same += int(len(coords) == 1)
        det[m] = {"groups": tot, "identical": same,
                  "identical_rate": (same / tot) if tot else None}

    # ------------------------------------------------------ failure modes
    fails = collections.Counter()
    for r in rows:
        if not r.get("parse_ok"):
            fails[(r["model_key"], str(r.get("finish_reason")),
                   str(r.get("error"))[:40])] += 1

    report = {
        "n_records": len(rows),
        "n_salvaged_by_model": dict(n_salvaged),
        "salvage_note": "responses that finished normally but were emitted "
                        "without a closing brace, leaving the object "
                        "unparseable although cx/cy were already written; "
                        "recovered by field extraction and counted separately "
                        "from strict parses",
        "singularity_radius_frac": SINGULARITY_RADIUS_FRAC,
        "n_problems_with_singular_argmax": n_singular,
        "n_problems": len(targets),
        "per_problem_gt": {
            k: {"argmax": v["gt"]["argmax"],
                "no_singular": v["gt"]["no_singular"],
                "argmax_is_singular": v["gt_is_singular"]}
            for k, v in targets.items()},
        "summary": summary,
        "baselines": base,
        "determinism": det,
        "failure_modes": [{"model": k[0], "finish_reason": k[1],
                           "error": k[2], "count": v}
                          for k, v in fails.most_common()],
        "served_model_versions": sorted(
            {f"{r['model_key']} -> {r['model_version']}" for r in rows
             if r.get("model_version")}),
    }
    with open(os.path.join(args.out, "e1_grounding_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # --------------------------------------------------------- text table
    lines = ["=" * 96,
             "  Spatial grounding probe",
             "=" * 96, "",
             f"  {len(rows)} calls; {n_singular}/{len(targets)} problems have "
             f"their global stress argmax within "
             f"{SINGULARITY_RADIUS_FRAC:.0%} of a point load/support",
             ""]
    for gt_key, title in (("no_singular",
                           "Target: load-path hotspot (singularities excluded)"),
                          ("argmax",
                           "Target: global argmax (original definition)")):
        lines += ["-" * 96, f"  {title}", "-" * 96,
                  f"  {'model':20s} {'channel':13s} {'parse':>6s} "
                  f"{'mean err':>9s} {'med err':>8s} {'hit@1%':>7s} "
                  f"{'hit@5%':>7s} {'hit@10%':>8s} {'lat s':>6s}"]
        for m in models:
            for c in CHANNEL_ORDER:
                s = summary[gt_key].get(m, {}).get(c)
                if not s:
                    continue
                lines.append(
                    f"  {m:20s} {c:13s} {s['parse_rate']:6.2f} "
                    f"{s['mean_err']:9.3f} {s['median_err']:8.3f} "
                    f"{s['hit1']:7.2f} {s['hit5']:7.2f} {s['hit10']:8.2f} "
                    f"{s['mean_latency_s']:6.1f}")
            lines.append("")
        b = base[gt_key]
        lines += [f"  {'[baseline] centre':20s} {'-':13s} {'-':>6s} "
                  f"{b['centre']['mean_err']:9.3f} {'-':>8s} "
                  f"{b['centre']['hit1']:7.2f} {b['centre']['hit5']:7.2f} "
                  f"{b['centre']['hit10']:8.2f}",
                  f"  {'[baseline] random':20s} {'-':13s} {'-':>6s} "
                  f"{b['random_solid']['mean_err']:9.3f} {'-':>8s} "
                  f"{b['random_solid']['hit1']:7.2f} "
                  f"{b['random_solid']['hit5']:7.2f} "
                  f"{b['random_solid']['hit10']:8.2f}",
                  ""]

    lines += ["-" * 96, "  Repeated-request determinism (identical coordinates "
              "across repeats, temperature 0)", "-" * 96]
    for m in models:
        d = det[m]
        if d["identical_rate"] is not None:
            lines.append(f"  {m:20s} {d['identical']}/{d['groups']} groups "
                         f"identical  ({d['identical_rate']:.2f})")
    lines.append("")
    if report["failure_modes"]:
        lines += ["-" * 96, "  Failure modes", "-" * 96]
        for f_ in report["failure_modes"][:12]:
            lines.append(f"  {f_['model']:20s} finish={f_['finish_reason']:12s}"
                         f" n={f_['count']:3d}  {f_['error']}")
    txt = "\n".join(lines)
    with open(os.path.join(args.out, "e1_grounding_summary.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt)
    print(txt)

    # ------------------------------------------------------------- figure
    # Models run along the vertical axis of (a) and (b) so that the pinned
    # identifiers -- which are what the manuscript tables cite -- fit at a
    # legible size once the figure is scaled into a journal column.
    labels = [model_label(m, rows) for m in models]
    fig, axes = plt.subplots(
        1, 3, figsize=(9.8, 3.7),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.12]})
    fig.subplots_adjust(left=0.225, right=0.985, top=0.845, bottom=0.225,
                        wspace=0.36)
    y = np.arange(len(models))[::-1]
    height = 0.2
    colours = {"dual": "#1f77b4", "stress_only": "#d62728",
               "density_only": "#2ca02c", "no_image": "#7f7f7f"}

    for ax, (key, lab) in zip(
            axes[:2],
            [("mean_err", "mean normalized localization error"),
             ("hit5", "fraction landing in top-5% stress band")]):
        for i, c in enumerate(CHANNEL_ORDER):
            vals = [(summary["no_singular"].get(m, {}).get(c) or {}).get(key,
                                                                         np.nan)
                    for m in models]
            ax.barh(y + (1.5 - i) * height, vals, height,
                    label=CHANNEL_LABELS[c], color=colours[c])
        ax.set_yticks(y)
        ax.set_ylim(y.min() - 0.55, y.max() + 0.55)
        ax.set_xlabel(lab, fontsize=9.5)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8.8)
    axes[0].set_yticklabels(labels, fontsize=8.6, family="monospace")
    axes[1].set_yticklabels([])

    axes[0].axvline(base["no_singular"]["random_solid"]["mean_err"],
                    color="k", ls=":", lw=1.2, label="random solid element")
    axes[0].set_title("(a) Localization error\n(lower is better)", fontsize=10)
    axes[1].axvline(base["no_singular"]["random_solid"]["hit5"],
                    color="k", ls=":", lw=1.2)
    axes[1].set_title("(b) Top-5% stress hit rate\n(higher is better)",
                      fontsize=10)

    ax = axes[2]
    dual = [(summary["no_singular"].get(m, {}).get("dual") or {}).get(
        "mean_err", np.nan) for m in models]
    stress = [(summary["no_singular"].get(m, {}).get("stress_only") or {}).get(
        "mean_err", np.nan) for m in models]
    ax.plot(dual, stress, "o", ms=6)
    # Identifiers that resolve to the same served weights land exactly on top of
    # each other; label such a group once rather than stacking two captions.
    groups: dict[tuple[float, float], list[str]] = {}
    for i, m in enumerate(models):
        if np.isnan(dual[i]) or np.isnan(stress[i]):
            continue
        groups.setdefault((round(dual[i], 4), round(stress[i], 4)),
                          []).append(labels[i])
    dx_all = [d for d in dual if not np.isnan(d)]
    lo, hi = float(min(dx_all + stress)), float(max(dx_all + stress))
    pad = 0.14 * (hi - lo)
    # Captions sit to the right of their point; the rightmost point would run
    # its caption back across the others, so that one is dropped underneath.
    x_last = max(dx for dx, _ in groups)
    for (dx, sy), names in groups.items():
        below = dx == x_last
        # A group of coincident identifiers is a stack of lines; anchor it by
        # its foot so the stack grows upward, clear of neighbouring markers.
        va = "top" if below else ("bottom" if len(names) > 1 else "center")
        ax.annotate("\n".join(names), (dx, sy), fontsize=7.0,
                    family="monospace",
                    ha="center" if below else "left", va=va,
                    xytext=(0, -8) if below else (7, -3),
                    textcoords="offset points", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none",
                              boxstyle="square,pad=0.15", alpha=0.85))
    # Under the captions, not across them.
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, zorder=1)
    # The widest caption stack is ~29 monospace characters; leave it room.
    ax.set_xlim(lo - pad, hi + 4.3 * pad)
    ax.set_ylim(lo - 1.7 * pad, hi + pad)
    ax.set_xlabel("dual-image error", fontsize=9.5)
    ax.set_ylabel("stress-only error", fontsize=9.5)
    ax.tick_params(labelsize=8.8)
    ax.set_title("(c) Two-image effect\n(above the diagonal: dual is better)",
                 fontsize=10)
    ax.grid(alpha=0.3)

    handles, hlabels = axes[0].get_legend_handles_labels()
    fig.legend(handles, hlabels, loc="lower center", ncol=5, fontsize=8.6,
               frameon=False, columnspacing=1.6, handlelength=1.5,
               handletextpad=0.5, bbox_to_anchor=(0.55, 0.005))
    fig.savefig(os.path.join(args.out, "fig_grounding_probe.png"), dpi=300)
    plt.close(fig)
    print(f"\n[grounding] wrote figure and summary to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
