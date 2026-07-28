"""
grounding_probe.py  —  Revision R1

A controlled *spatial grounding* benchmark that isolates the one capability the
IterSIMP-sigma controller actually depends on: converting a rendered von Mises
stress field into a coordinate in the physical design domain.

Motivation (reviewer comments)
------------------------------
R2-Q2 asks whether the coordinates a model emits really correspond to where it
claims to be pointing.  R2-Q5 and R1-3 ask whether the paper's null result is a
property of "LLM visual reasoning" or of one lite-tier preview model.  Both are
unanswerable from the end-to-end controller traces alone, because a controller
outcome convolves grounding accuracy with seeding dynamics, gate behaviour and
solver response.  This probe removes that convolution: it asks each model a
single question with a known numerical answer.

Design
------
For every 2D benchmark problem we render the exact controller inputs (see
``gen_grounding_fields.py``) and ask for the location of maximum von Mises stress in
physical domain coordinates.  The ground truth is the numerical argmax of the
element stress field over solid elements.

Factors
    model      : lite-tier preview (the manuscript model), flash-tier, pro-tier,
                 a pinned non-preview stable model, and an open-weights model
    channel    : dual | stress_only | density_only | no_image
    repeat     : identical requests, to measure hosted-endpoint determinism

Metrics
    err_norm   : euclidean distance to the true hotspot / domain diagonal
    hit@k      : does the reported point land in an element whose stress is at
                 or above the (100-k)-th percentile of the solid stress field
    parse_ok   : whether a schema-valid coordinate was returned at all

Reference baselines computed analytically in the analysis stage:
    exact-hotspot (0 by construction), domain-centre guess, and the expected
    error of a uniformly random solid element.

Every call is written to a full audit record (pinned model id, request payload,
raw provider response including ``modelVersion``, latency, usage metadata), so
the benchmark is re-runnable and the provider-side behaviour is inspectable —
directly addressing the reproducibility gap raised in R1-2.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from api_key_loader import load_gemini_api_key  # noqa: E402

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"

# Model roster.  Each entry pins an explicit API model id; ``family`` records
# whether the served weights are open (locally re-runnable) or hosted-only.
MODELS = {
    "flash_lite_preview": {
        "id": "gemini-3.1-flash-lite-preview",
        "tier": "lite (manuscript model)",
        "weights": "hosted-preview",
    },
    "flash_lite_stable": {
        "id": "gemini-3.1-flash-lite",
        "tier": "lite (non-preview)",
        "weights": "hosted-stable",
    },
    "flash": {
        "id": "gemini-3-flash-preview",
        "tier": "flash",
        "weights": "hosted-preview",
    },
    "pro": {
        "id": "gemini-3.1-pro-preview",
        "tier": "pro",
        "weights": "hosted-preview",
    },
    "flash_25_stable": {
        "id": "gemini-2.5-flash",
        "tier": "flash (pinned stable generation)",
        "weights": "hosted-stable",
    },
    "gemma_open": {
        "id": "gemma-4-31b-it",
        "tier": "open-weights 31B",
        "weights": "open",
    },
}

CHANNELS = ("dual", "stress_only", "density_only", "no_image")

INSTRUCTIONS = """\
You are analysing the output of a 2D finite-element topology optimization run.

TASK: report the location of the single highest von Mises stress in the
structure, in the physical coordinates of the design domain.

COORDINATE FRAME (this is exact, do not rescale):
  The design domain is a rectangle of width Lx and height Ly.
  x runs from 0 at the LEFT edge of the image to Lx at the RIGHT edge.
  y runs from 0 at the BOTTOM edge of the image to Ly at the TOP edge.
  Note the y axis points UP; image row 0 is the TOP of the domain, i.e. y = Ly.

{image_help}

Respond with ONLY this JSON object and nothing else:
{{"cx": <float>, "cy": <float>, "confidence": <float 0-1>, "reason": "<short>"}}
"""

IMAGE_HELP = {
    "dual": (
        "You are given TWO images of the same domain, pixel-registered to each "
        "other.\n"
        "  IMAGE 1 = density field: black = solid material, white = void.\n"
        "  IMAGE 2 = von Mises stress field: blue = low stress, red = high "
        "stress, white = void.\n"
        "Use the stress image to find the red hotspot and the density image to "
        "confirm it lies in solid material."
    ),
    "stress_only": (
        "You are given ONE image of the domain.\n"
        "  IMAGE 1 = von Mises stress field: blue = low stress, red = high "
        "stress, white = void."
    ),
    "density_only": (
        "You are given ONE image of the domain.\n"
        "  IMAGE 1 = density field: black = solid material, white = void.\n"
        "No stress image is provided; infer the most likely stress "
        "concentration from the geometry and the stated loads and supports."
    ),
    "no_image": (
        "NO image is provided.  Infer the most likely stress concentration "
        "from the numerical description alone."
    ),
}


def build_context(name: str, meta: dict) -> str:
    gt = meta["ground_truth"]
    return (
        f"PROBLEM: {name}\n"
        f"Domain: Lx = {meta['Lx']:.3f}, Ly = {meta['Ly']:.3f}\n"
        f"Mesh: {meta['nelx']} x {meta['nely']} bilinear plane-stress elements\n"
        f"Volume fraction target: {meta['volfrac']:.3f}\n"
        f"Compliance of the displayed state: {meta['compliance']:.4f}\n"
        f"Number of solid elements: {gt['n_solid']}\n"
        f"Mean von Mises stress over solid elements: "
        f"{gt['sigma_solid_mean']:.4f}\n"
    )


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def build_payload(model_id: str, channel: str, context: str,
                  dens_b64: str, strs_b64: str,
                  max_output_tokens: int = 8192) -> dict:
    """Assemble the provider request.

    Gemma served through the Generative Language API does not accept a
    ``system_instruction`` block or a forced JSON response MIME type, so for
    that family the same instruction text is prepended to the user turn.  The
    instruction *content* is byte-identical across models.
    """
    instr = INSTRUCTIONS.format(image_help=IMAGE_HELP[channel])
    is_gemma = model_id.startswith("gemma")

    parts: list[dict] = []
    if channel in ("dual", "density_only"):
        parts.append({"inline_data": {"mime_type": "image/png",
                                      "data": dens_b64}})
    if channel in ("dual", "stress_only"):
        parts.append({"inline_data": {"mime_type": "image/png",
                                      "data": strs_b64}})

    text = (instr + "\n" + context) if is_gemma else context
    parts.append({"text": text})

    # 8192 output tokens rather than the controller's 2000: pro/flash-tier
    # models spend a variable number of *thinking* tokens against this budget,
    # and a tight cap truncates the JSON mid-string, which would be scored as a
    # grounding failure when it is really a budget failure.  No thinkingConfig
    # is set, so every model reasons at its own default depth.
    gen_cfg: dict = {"temperature": 0.0,
                     "maxOutputTokens": max_output_tokens}
    payload: dict = {"contents": [{"role": "user", "parts": parts}],
                     "generationConfig": gen_cfg}
    if not is_gemma:
        payload["system_instruction"] = {"parts": [{"text": instr}]}
        gen_cfg["responseMimeType"] = "application/json"
    return payload


def parse_coords(text: str) -> tuple[dict | None, str | None]:
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()
    start = cleaned.find("{")
    if start < 0:
        return None, "no JSON object in response"
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    except json.JSONDecodeError as e:
        return None, f"JSON decode: {e}"
    if not isinstance(obj, dict) or "cx" not in obj or "cy" not in obj:
        return None, "missing cx/cy"
    try:
        return {"cx": float(obj["cx"]), "cy": float(obj["cy"]),
                "confidence": float(obj.get("confidence", float("nan"))),
                "reason": str(obj.get("reason", ""))[:400]}, None
    except (TypeError, ValueError) as e:
        return None, f"non-numeric cx/cy: {e}"


def call_model(api_key: str, model_id: str, payload: dict,
               timeout: int = 120, retries: int = 4) -> tuple[dict, float]:
    url = f"{API_ROOT}/models/{model_id}:generateContent?key={api_key}"
    data = json.dumps(payload).encode()
    last_err = ""
    for attempt in range(retries):
        t0 = time.time()
        try:
            req = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode()), time.time() - t0
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:400]
            last_err = f"HTTP {e.code}: {body}"
            # 429/5xx are transient; back off and retry.
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(60.0, 5.0 * (2 ** attempt)))
                continue
            break
        except Exception as e:                      # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(30.0, 3.0 * (2 ** attempt)))
    return {"_error": last_err}, 0.0


def score(pred: dict, meta: dict, fields: dict) -> dict:
    """Localization error and top-k stress hit rates for one prediction."""
    gt = meta["ground_truth"]
    Lx, Ly = meta["Lx"], meta["Ly"]
    nelx, nely = meta["nelx"], meta["nely"]
    diag = gt["domain_diagonal"]

    cx = float(np.clip(pred["cx"], 0.0, Lx))
    cy = float(np.clip(pred["cy"], 0.0, Ly))
    clipped = (abs(cx - pred["cx"]) > 1e-9) or (abs(cy - pred["cy"]) > 1e-9)

    err = float(np.hypot(cx - gt["cx"], cy - gt["cy"])) / diag

    # Element the reported point falls inside, and its stress percentile rank.
    col = int(min(nelx - 1, max(0, int(cx / (Lx / nelx)))))
    row = int(min(nely - 1, max(0, int(cy / (Ly / nely)))))
    e = col * nely + row
    sigma = fields["sigma_vm"]
    rho = fields["rho"]
    s_here = float(sigma[e])

    solid = rho >= 0.3
    s_solid = sigma[solid] if np.any(solid) else sigma
    pct_rank = float((s_solid < s_here).mean() * 100.0)

    hits = {f"hit_top{q}": bool(s_here >= gt["stress_percentiles"][f"p{q}"])
            for q in (1, 5, 10, 25)}

    return {
        "cx_clipped": cx, "cy_clipped": cy, "out_of_domain": clipped,
        "err_norm": err,
        "elem_index": e, "sigma_at_pred": s_here,
        "sigma_pct_rank": pct_rank,
        "in_solid": bool(rho[e] >= 0.3),
        **hits,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--channels", nargs="+", default=list(CHANNELS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    # Read timeout per HTTP attempt.  120 s is ample for the hosted
    # Gemini tiers but sits inside the open-weights tail, so that
    # condition needs a larger value; the default is unchanged.
    ap.add_argument("--timeout", type=int, default=120)
    # Output budget.  A reasoning model that exhausts it returns
    # truncated JSON, which scores as a grounding failure when it is
    # really a budget failure, so the value is recorded per run.
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--problems", nargs="+", default=None,
                    help="subset of problem names (default: all)")
    args = ap.parse_args()

    api_key = load_gemini_api_key()
    if not api_key:
        print("ERROR: no GEMINI_API_KEY available", file=sys.stderr)
        return 2

    with open(os.path.join(args.fields, "fields_index.json"),
              encoding="utf-8") as f:
        index = json.load(f)

    audit_dir = os.path.join(args.out, "audit")
    os.makedirs(audit_dir, exist_ok=True)

    # Pre-load images and field arrays once.
    cache: dict[str, dict] = {}
    for name in index["problems"]:
        npz = np.load(os.path.join(args.fields, f"{name}_fields.npz"))
        cache[name] = {
            "dens_b64": _b64(os.path.join(args.fields, f"{name}_density.png")),
            "strs_b64": _b64(os.path.join(args.fields, f"{name}_stress.png")),
            "fields": {"sigma_vm": npz["sigma_vm"], "rho": npz["rho"]},
            "context": build_context(name, index["problems"][name]),
        }

    probs = args.problems or list(index["problems"])
    unknown = [p for p in probs if p not in index["problems"]]
    if unknown:
        sys.exit("unknown problem(s): %s" % ", ".join(unknown))
    jobs = [(m, c, p, r)
            for m in args.models
            for c in args.channels
            for p in probs
            for r in range(args.repeats)]
    print(f"[grounding-probe] {len(jobs)} calls "
          f"({len(args.models)} models x {len(args.channels)} channels x "
          f"{len(index['problems'])} problems x {args.repeats} repeats)",
          flush=True)

    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    results: list[dict] = []
    lock = threading.Lock()
    done = [0]

    def worker() -> None:
        while True:
            try:
                model_key, channel, prob, rep = q.get_nowait()
            except queue.Empty:
                return
            meta = index["problems"][prob]
            cc = cache[prob]
            model_id = MODELS[model_key]["id"]
            payload = build_payload(model_id, channel, cc["context"],
                                    cc["dens_b64"], cc["strs_b64"],
                                    args.max_output_tokens)
            resp, latency = call_model(api_key, model_id, payload,
                                       timeout=args.timeout)

            rec: dict = {
                "model_key": model_key, "model_id": model_id,
                "tier": MODELS[model_key]["tier"],
                "weights": MODELS[model_key]["weights"],
                "channel": channel, "problem": prob, "repeat": rep,
                "latency_s": round(latency, 3),
                "ground_truth": {"cx": meta["ground_truth"]["cx"],
                                 "cy": meta["ground_truth"]["cy"]},
            }

            err = resp.get("_error")
            if err:
                rec.update({"parse_ok": False, "error": err})
            else:
                rec["model_version"] = resp.get("modelVersion")
                rec["response_id"] = resp.get("responseId")
                rec["usage"] = resp.get("usageMetadata")
                cands = resp.get("candidates") or []
                text = ""
                if cands:
                    rec["finish_reason"] = cands[0].get("finishReason")
                    for part in cands[0].get("content", {}).get("parts", []):
                        if "text" in part:
                            text += part["text"]
                pred, perr = parse_coords(text)
                if pred is None:
                    rec.update({"parse_ok": False,
                                "error": perr or "empty response",
                                "raw_text": text[:600]})
                else:
                    rec.update({"parse_ok": True, "pred": pred})
                    rec.update(score(pred, meta, cc["fields"]))

            # Full audit record: request (images referenced by the shared
            # field directory, not duplicated) + raw provider response.
            call_id = (f"{model_key}_{channel}_{prob}_r{rep}_"
                       f"{uuid.uuid4().hex[:6]}")
            scrub = {
                **payload,
                "contents": [
                    {**c, "parts": [
                        ({"inline_data": {
                            "mime_type": p["inline_data"]["mime_type"],
                            "base64_chars": len(p["inline_data"]["data"]),
                            "source_file": (
                                f"{prob}_density.png"
                                if p["inline_data"]["data"] == cc["dens_b64"]
                                else f"{prob}_stress.png")}}
                         if "inline_data" in p else p)
                        for p in c.get("parts", [])]}
                    for c in payload.get("contents", [])],
            }
            with open(os.path.join(audit_dir, f"{call_id}.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"record": rec, "request_redacted": scrub,
                           "response_raw": resp}, f, indent=2)

            with lock:
                results.append(rec)
                done[0] += 1
                if done[0] % 25 == 0:
                    print(f"[grounding-probe] {done[0]}/{len(jobs)}", flush=True)

    threads = [threading.Thread(target=worker, daemon=True)
               for _ in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    out_path = os.path.join(args.out, "grounding_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "models": {k: MODELS[k] for k in args.models},
            "channels": args.channels,
            "repeats": args.repeats,
            "fields_index": os.path.abspath(
                os.path.join(args.fields, "fields_index.json")),
            "results": results,
        }, f, indent=2)

    ok = sum(1 for r in results if r.get("parse_ok"))
    print(f"[grounding-probe] wrote {len(results)} records ({ok} parsed) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
