"""
transport_patch.py  —  Revision R1 support module

Runtime replacement for ``interpreter_agent._call_gemini_vision``.

The benchmark runs each problem in a separate worker process, so this patch is
installed by ``usercustomize.py`` (which CPython imports automatically at
interpreter start-up when this directory is on ``PYTHONPATH``).  Nothing on
disk in the original code base is modified.

Scope of the change — transport only
------------------------------------
The system prompt, the rendered images, the action schema, the interpreter
validation and every downstream numerical stage are untouched.  Three transport
parameters differ from the published pipeline:

  maxOutputTokens  2000 -> ``E2_MAX_OUTPUT_TOKENS`` (default 8192)
      Gemini 3 pro/flash tiers consume a variable number of internal reasoning
      tokens from this same budget.  At 2000 they truncate the JSON action
      object mid-string; the interpreter then records a parse failure, which
      would be indistinguishable from a genuine reasoning failure.  The
      lite-tier manuscript model uses ~350 output tokens per call, so the
      larger cap is inert for the reproduction condition.

  request timeout  45 s -> ``E2_REQUEST_TIMEOUT_S`` (default 180 s)
      Same reason: reasoning tiers are slower per call.

  Gemma family
      Gemma served through the Generative Language API rejects both
      ``system_instruction`` and a forced JSON response MIME type.  For that
      family the identical system prompt is prepended to the user turn instead.

Every call additionally appends one JSON line to ``E2_TELEMETRY_PATH`` with the
pinned model id, the served ``modelVersion``, latency, finish reason and token
counts, which feeds the cost cost accounting.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_MAX_OUTPUT_TOKENS = 8192
DEFAULT_TIMEOUT_S = 180


def _telemetry(record: dict) -> None:
    path = os.environ.get("E2_TELEMETRY_PATH", "").strip()
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        record["pid"] = os.getpid()
        record["t_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        # One compact line per call; append is atomic enough at this size for
        # the few concurrent workers the benchmark uses.
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception:                                          # noqa: BLE001
        pass


def install() -> bool:
    """Patch ``interpreter_agent._call_gemini_vision``. Returns True on success."""
    try:
        import interpreter_agent as IA
    except Exception:                                          # noqa: BLE001
        return False

    if getattr(IA, "_E2_TRANSPORT_PATCHED", False):
        return True

    max_tokens = int(os.environ.get("E2_MAX_OUTPUT_TOKENS",
                                    DEFAULT_MAX_OUTPUT_TOKENS))
    timeout_s = int(os.environ.get("E2_REQUEST_TIMEOUT_S", DEFAULT_TIMEOUT_S))

    def _call(metrics_text, image_b64, image_mime, model, api_key,
              temperature=0.0, stress_image_b64=None,
              stress_image_mime="image/png"):
        model_path = model if model.startswith("models/") else f"models/{model}"
        url = (f"https://generativelanguage.googleapis.com/v1beta/"
               f"{model_path}:generateContent?key={api_key}")
        is_gemma = "gemma" in model.lower()

        parts = []
        if image_b64:
            parts.append({"inline_data": {"mime_type": image_mime,
                                          "data": image_b64}})
        if stress_image_b64:
            parts.append({"inline_data": {"mime_type": stress_image_mime,
                                          "data": stress_image_b64}})
        parts.append({"text": (IA.SYSTEM_PROMPT + "\n\n" + metrics_text)
                      if is_gemma else metrics_text})

        gen_cfg = {"temperature": temperature, "maxOutputTokens": max_tokens}
        payload = {"contents": [{"role": "user", "parts": parts}],
                   "generationConfig": gen_cfg}
        if not is_gemma:
            payload["system_instruction"] = {"parts": [{"text": IA.SYSTEM_PROMPT}]}
            gen_cfg["responseMimeType"] = "application/json"

        data = json.dumps(payload).encode("utf-8")
        t0 = time.time()
        try:
            req = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))
            latency = time.time() - t0

            cands = resp_json.get("candidates", [])
            if not cands:
                IA._write_llm_audit(payload, model_path, temperature, latency,
                                    image_b64, image_mime, stress_image_b64,
                                    stress_image_mime, resp_json=resp_json,
                                    error=f"No candidates: {resp_json}")
                _telemetry({"model": model, "ok": False,
                            "reason": "no_candidates",
                            "latency_s": round(latency, 3)})
                return None, f"No candidates: {resp_json}"

            finish = cands[0].get("finishReason")
            raw = "".join(p.get("text", "") for p in
                          cands[0].get("content", {}).get("parts", []))
            usage = resp_json.get("usageMetadata") or {}
            base_rec = {
                "model": model,
                "model_version": resp_json.get("modelVersion"),
                "latency_s": round(latency, 3),
                "finish_reason": finish,
                "truncated": finish == "MAX_TOKENS",
                "prompt_tokens": usage.get("promptTokenCount"),
                "output_tokens": usage.get("candidatesTokenCount"),
                "thought_tokens": usage.get("thoughtsTokenCount"),
                "total_tokens": usage.get("totalTokenCount"),
                "n_images": sum(1 for p in parts if "inline_data" in p),
            }

            try:
                parsed = IA._parse_first_json_object(raw)
            except Exception as pe:                            # noqa: BLE001
                IA._write_llm_audit(payload, model_path, temperature, latency,
                                    image_b64, image_mime, stress_image_b64,
                                    stress_image_mime, resp_json=resp_json,
                                    error=f"JSON parse: {pe}")
                _telemetry({**base_rec, "ok": False,
                            "reason": f"parse: {type(pe).__name__}"})
                return None, f"JSON parse: {pe}"

            IA._write_llm_audit(payload, model_path, temperature, latency,
                                image_b64, image_mime, stress_image_b64,
                                stress_image_mime, resp_json=resp_json,
                                parsed_json=parsed)
            _telemetry({**base_rec, "ok": True})
            return parsed, None

        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:400]
            IA._write_llm_audit(payload, model_path, temperature,
                                time.time() - t0, image_b64, image_mime,
                                stress_image_b64, stress_image_mime,
                                error=f"HTTP {e.code}: {body}")
            _telemetry({"model": model, "ok": False,
                        "reason": f"HTTP {e.code}",
                        "latency_s": round(time.time() - t0, 3)})
            return None, f"HTTP {e.code}: {body}"
        except Exception as exc:                               # noqa: BLE001
            IA._write_llm_audit(payload, model_path, temperature,
                                time.time() - t0, image_b64, image_mime,
                                stress_image_b64, stress_image_mime,
                                error=str(exc))
            _telemetry({"model": model, "ok": False,
                        "reason": type(exc).__name__,
                        "latency_s": round(time.time() - t0, 3)})
            return None, str(exc)

    IA._call_gemini_vision = _call
    IA._E2_TRANSPORT_PATCHED = True
    return True
