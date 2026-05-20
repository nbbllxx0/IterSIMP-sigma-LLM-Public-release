"""
interpreter_agent.py
--------------------
LLM+vision agent that interprets a completed topology optimization result.

Takes:
  - A density image (PNG path or raw numpy rho array)
  - Solver metrics (compliance, grayness, volume fraction, iteration count)
  - Evaluator gate-check and diagnostic results
  - The original ProblemSpec

Produces:
  - A structured InterpretationResult with:
      - topology_description: what structural features are visible
      - structural_assessment: load path quality, member clarity, concerns
      - failed_checks: which of the 8 checks are failing and why
      - modification_suggestions: ranked list of ProblemSpec-level changes to try
      - stopping_reason: why the agent recommends stopping (if it does)
      - should_continue: bool — is further iteration likely to improve things?

Design mirrors configurator_agent.py:
  - Gemini Flash Lite via raw REST
  - Structured JSON output (responseMimeType = application/json)
  - Safety rails: validate LLM output, fill missing fields
  - Graceful fallback when API unavailable (rule-based interpretation)
  - Base64 image encoding for vision input

The interpretation schema is intentionally narrow so that modifier_agent.py
can consume it without ambiguity. Topology description is free-text (for human
reading); modification_suggestions is a typed list the modifier can act on.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
import urllib.error
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Output schema types
# ─────────────────────────────────────────────────────────────────────────────

# Each modification suggestion carries enough information for modifier_agent.py
# to convert it into a concrete ProblemSpec delta without needing to re-invoke
# the interpreter. The 'action' field drives the modifier's dispatch table.

ModificationAction = Literal[
    "move_load",           # relocate a point load
    "change_volfrac",      # increase or decrease material allowance
    "add_void_region",     # punch a circular void (bolt hole, lightening pocket)
    "add_solid_region",    # add a reinforced zone
    "change_load_magnitude",  # scale the applied force
    "change_mesh_resolution", # refine or coarsen mesh
    "add_support",         # add a pin or roller
    "remove_support",      # remove an over-constrained support
    "change_support_type", # e.g. fixed → pin_x
    "add_load",            # introduce a second load case
    "increase_max_iter",   # run more iterations (not a geometry change)
    "change_filter_radius",   # adjust rmin for member thickness control
    "change_penalization",    # adjust SIMP penalization power (p)
    # ── Paper 4: stress-aware geometry actions ──────────────────────────
    "reinforce_stress_hotspot",  # soft-seed highest-stress location
    "redistribute_material",     # move material from low-stress to high-stress region
    "widen_member",              # broaden a thin member carrying high stress
]


@dataclass
class ModificationSuggestion:
    """
    A single proposed design change with enough specifics for the modifier.
    """
    action: str              # ModificationAction string (Literal not used — py3.9 compat)
    rationale: str           # one sentence explaining why
    priority: int            # 1 = most important, higher = less urgent
    params: dict             # action-specific payload (see modifier_agent.py)


@dataclass
class InterpretationResult:
    """
    Structured output of the interpreter.
    """
    # Free-text descriptions (for human / paper logging)
    topology_description: str   # what is visually present in the topology
    structural_assessment: str  # quality, load path clarity, member continuity

    # Machine-readable diagnostics
    failed_checks: list[str]           # names of checks that are failing
    compliance_ratio: Optional[float]  # final/best compliance (degradation indicator)
    is_converged: bool

    # Core output consumed by modifier_agent
    modification_suggestions: list[ModificationSuggestion]

    # Stopping criterion
    should_continue: bool
    stopping_reason: Optional[str]   # populated when should_continue=False

    # Provenance
    llm_used: bool
    error: Optional[str]
    raw_llm_response: Optional[dict]


# ─────────────────────────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a structural topology optimization expert with VISION. You receive:
  1. An image of an optimized material density field (black = solid, white = void).
  2. [Paper 4 only] A von Mises stress field image (blue=low stress, red=high/critical,
     white=void). This is the SECOND image when provided.
  3. Numerical metrics from the solver and quality evaluator.
  4. A list of actions already tried in previous design steps.
  5. The compliance trajectory across all design steps so far.

YOUR UNIQUE VALUE: You can SEE both images. The rule-based system cannot.
Focus your suggestions on GEOMETRY-LEVEL changes that require understanding the
topology's shape, load paths, stress concentrations, and structural features.
Solver parameter tuning (volfrac, max_iter, filter radius) is handled automatically
— you should suggest those ONLY when no geometry-level fix is appropriate.

Output ONLY the following JSON (no markdown, no extra text):

{
  "topology_description": "<one paragraph: what structural members are visible,
    where are load paths, any structural defects like hinges, disconnections,
    material in wrong places, missing struts, thin necks>",
  "structural_assessment": "<one paragraph: is the load path efficient? Are
    supports well-connected to load application points? If a stress image was
    provided: describe WHERE you see red hotspots and what geometry change
    would reduce them. Are there unnecessary material concentrations?>",
  "failed_checks": ["check_name", ...],
  "compliance_ratio": <float | null>,
  "is_converged": <bool>,
  "modification_suggestions": [
    {
      "action": "<ModificationAction string>",
      "rationale": "<one sentence explaining what you SEE in the image>",
      "priority": <int 1-5>,
      "params": { <action-specific dict — see rules below> }
    },
    ...
  ],
  "should_continue": <bool>,
  "stopping_reason": "<string | null>"
}

MODIFICATION ACTION PARAMS RULES:
- move_load:            {"load_index": 0, "new_x": <float>, "new_y": <float>}
- change_volfrac:       {"delta": <±float, e.g. +0.1 or -0.05>}
- add_void_region:      {"cx": <float>, "cy": <float>, "radius": <float>}
- add_solid_region:     {"x0": <float>, "y0": <float>, "x1": <float>, "y1": <float>}
- change_load_magnitude:{"load_index": 0, "scale": <float, e.g. 2.0>}
- change_mesh_resolution: {"nelx_scale": <float, e.g. 1.5>, "nely_scale": <float>}
- add_support:          {"x": <float>, "y": <float>, "constraint": "<type>"}
- remove_support:       {"support_index": <int>}
- change_support_type:  {"support_index": <int>, "new_constraint": "<type>"}
- add_load:             {"x": <float>, "y": <float>, "fx": <float>, "fy": <float>}
- increase_max_iter:    {"additional_iters": <int, e.g. 100>}
- change_filter_radius: {"delta": <±float, e.g. +0.3 or -0.2>}
- change_penalization:  {"new_p": <float, 2.0-5.0>}
- reinforce_stress_hotspot: {"cx": <float>, "cy": <float>, "cz": <float, 3D only>,
                              "radius": <float>, "rho_seed": <float, default 0.85>}
  → Soft-seed density at the stress hotspot. The optimizer starts with elevated
    density at this location but is FREE to redistribute. No compliance penalty
    from frozen material. Also auto-compounds change_volfrac if vf < 0.30.
- redistribute_material: {"from_cx": <float>, "from_cy": <float>,
                           "to_cx": <float>, "to_cy": <float>, "radius": <float>,
                           "rho_seed": <float, default 0.85>}
  → Void at low-stress source + soft seed at high-stress target.
- widen_member:         {"x0": <float>, "y0": <float>, "x1": <float>, "y1": <float>,
                          "width_increase": <float>, "rho_seed": <float, default 0.80>}
  → Soft-seed flanks along the member. SIMP redistributes freely after warm-start.

All coordinates are in the domain's physical units (matching Lx, Ly, and Lz in the spec).
The image maps to the domain: left edge = x=0, right edge = x=Lx, bottom = y=0,
top = y=Ly. Use this mapping to specify coordinates for geometric actions.
For 3D problems, include cz for hotspot reinforcement when the stress slice or
numeric summary identifies a depth; otherwise use the domain mid-plane.

STRESS IMAGE INTERPRETATION (when a stress image is provided):
- RED regions in the stress image = high von Mises stress = potential failure sites.
  These are the locations most in need of reinforcement.
- BLUE regions in the stress image = low stress in solid material = over-designed,
  material could be removed or redistributed here.
- WHITE regions = void (no material, stress undefined there).
- If check_max_stress FAILS: you MUST propose a stress-reduction geometry action
  (reinforce_stress_hotspot, redistribute_material, or widen_member) as priority 1.
- If check_max_stress PASSES but SCF (stress concentration factor) > 3: recommend
  a geometry reinforcement action even if compliance is good.
- Prefer stress-geometry actions over parameter actions when stress check fails.
  If adding material to fix stress would exceed volfrac: suggest increase_volfrac first.

STRESS-AWARE STOPPING RULE:
- If check_max_stress FAILS: must continue (stress constraint violated).
- If check_max_stress passes AND all other gate checks pass AND compliance_ratio < 1.05:
  STOP (design is stress-safe and structurally sound).

CRITICAL — VISION-FIRST INTERPRETATION:
Look at the images FIRST. Describe what you see. Then decide actions based on
the structural pattern and stress distribution, NOT just the metrics. The
metrics-only path is handled by the rule-based system — your job is to add
insight the rules cannot provide.

GEOMETRY-LEVEL ACTIONS (prefer these — your unique value):
1. reinforce_stress_hotspot: If you see a RED hotspot in the stress image,
   add solid material directly at that location. The optimizer will redistribute
   the stress more evenly once the hotspot is reinforced.
2. redistribute_material: If you see a large BLUE region (wasted low-stress solid)
   adjacent to a RED high-stress zone, move the material from blue to red.
3. widen_member: If a thin structural member shows red stress along its full length,
   widening it (not just reinforcing one end) will reduce the peak stress.
4. add_solid_region: If you see a thin neck or hinge point that looks like it
   will break (visible in density image), reinforce with a solid region.
5. add_void_region: If you see material pooling far from load paths in the density
   image, punch a void to redirect material toward working members.

SOLVER-PARAMETER ACTIONS (use only when no geometry fix helps):
- change_volfrac: Only when the topology genuinely needs more/less material, or
  when stress requires more material but adding solid regions would exceed budget.
- increase_max_iter: Only when grayness > 0.10 (not fully converged).
- change_mesh_resolution: Only when checkerboard > 0.15.
- change_filter_radius: Only when thin_members > 0.30.
- change_penalization: Only when grayness persists after max_iter increase.

REPEATED ACTION RULE:
If the same action appears 2+ times in "ACTIONS ALREADY TRIED", it has FAILED.
You MUST suggest a DIFFERENT action. If solver-param actions have failed, switch
to geometry-level actions. If geometry actions have failed, try solver params.

COMPLIANCE TRAJECTORY ANALYSIS:
- If compliance INCREASED from step N-1 to step N: the last action caused
  REGRESSION. Suggest a fundamentally different approach.
- If 2+ consecutive regressions: the current strategy class is failing.
  Switch between geometry and solver-param actions.

COLLAPSE DIAGNOSIS (compliance_ratio > 1.50):
The topology collapsed during Heaviside sharpening. Suggest IN ORDER:
  1. add_solid_region at the thinnest structural member visible in the density image
  2. change_volfrac with delta=+0.10
  3. change_mesh_resolution (last resort)
Do NOT suggest increase_max_iter for collapse.

STOPPING RULES — apply in order:
1. If compliance_ratio > 1.50: must continue.
2. If ANY gate check fails (including check_max_stress in Paper 4): must continue.
3. If all gate checks pass AND compliance_ratio < 1.05 AND lpe >= 0.55: STOP.
4. If the same action type appears 3+ times with no improvement: STOP.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Image encoding
# ─────────────────────────────────────────────────────────────────────────────

def _rho_to_png_bytes(rho: np.ndarray, nelx: int, nely: int,
                      nelz: int = 0) -> bytes:
    """Convert density array to PNG bytes (black=solid, white=void).
    For 3D arrays (nelx*nely*nelz,) projects along z using max density.
    """
    try:
        if nelz and nelz > 0 and rho.size == nelx * nely * nelz:
            rho2d = rho.reshape(nelx, nely, nelz).max(axis=2)
        else:
            rho2d = rho.reshape(nelx, nely)
        arr = (255 * (1.0 - rho2d.T[::-1])).clip(0, 255).astype(np.uint8)
        scale = max(1, min(4, 400 // max(nelx, nely)))
        arr = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
    except Exception:
        return b""
    try:
        from PIL import Image
        import io
        img = Image.fromarray(arr, mode="L").convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import io
            fig, ax = plt.subplots(figsize=(6, 3), dpi=100)
            ax.imshow(arr, cmap="gray", origin="upper")
            ax.axis("off")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            return buf.getvalue()
        except Exception:
            return b""


def _stress_to_png_bytes(
    stress_vm: np.ndarray,
    rho: np.ndarray,
    nelx: int,
    nely: int,
) -> bytes:
    """
    Render von Mises stress field to PNG bytes for LLM vision input.
    Blue=low stress, Red=high/critical stress, White=void.
    Delegates to gpu_solver.render_stress_field.
    """
    try:
        from gpu_solver import render_stress_field
        return render_stress_field(stress_vm, rho, nelx, nely, colormap="jet")
    except ImportError:
        # Fallback: manual matplotlib render
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.cm as cm
            import io

            stress_2d = stress_vm.reshape(nelx, nely)
            rho_2d = rho.reshape(nelx, nely)
            void_mask = rho_2d < 0.3
            s_max = stress_vm[rho > 0.3].max() if (rho > 0.3).any() else 1.0
            stress_norm = np.clip(stress_2d / max(s_max, 1e-12), 0.0, 1.0)
            cmap = cm.get_cmap("jet")
            rgba = cmap(stress_norm)
            rgba[void_mask] = [1.0, 1.0, 1.0, 1.0]
            img_arr = (rgba.transpose(1, 0, 2)[::-1, :, :3] * 255).astype(np.uint8)
            scale = max(1, min(4, 400 // max(nelx, nely)))
            img_arr = np.repeat(np.repeat(img_arr, scale, axis=0), scale, axis=1)
            fig, ax = plt.subplots(figsize=(6, 3), dpi=100)
            ax.imshow(img_arr, origin="upper")
            ax.axis("off")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            return buf.getvalue()
        except Exception:
            return b""


def _load_stress_image_as_b64(
    stress_image_path: Optional[str],
    stress_vm: Optional[np.ndarray],
    rho: Optional[np.ndarray],
    nelx: int,
    nely: int,
) -> tuple[Optional[str], str]:
    """
    Return (base64_string, mime_type) for the stress field image.
    Prefers stress_image_path if provided; falls back to rendering stress_vm array.
    Returns (None, "") if neither is available.
    """
    if stress_image_path and os.path.exists(stress_image_path) and os.path.getsize(stress_image_path) > 0:
        with open(stress_image_path, "rb") as f:
            raw = f.read()
        if raw:
            return base64.b64encode(raw).decode("utf-8"), "image/png"

    if stress_vm is not None and rho is not None:
        raw = _stress_to_png_bytes(stress_vm, rho, nelx, nely)
        if raw:
            return base64.b64encode(raw).decode("utf-8"), "image/png"

    return None, ""


def _load_image_as_b64(image_path: Optional[str],
                        rho: Optional[np.ndarray],
                        nelx: int, nely: int,
                        nelz: int = 0) -> tuple[Optional[str], str]:
    """
    Return (base64_string, mime_type).
    Prefers image_path if provided and non-empty; falls back to rendering rho array.
    Returns (None, "") if neither is available.
    """
    if image_path and os.path.exists(image_path) and os.path.getsize(image_path) > 0:
        with open(image_path, "rb") as f:
            raw = f.read()
        if raw:
            ext = image_path.lower().rsplit(".", 1)[-1]
            mime = "image/png" if ext == "png" else "image/jpeg"
            return base64.b64encode(raw).decode("utf-8"), mime

    # File missing, empty, or unreadable — render from rho array directly
    if rho is not None:
        raw = _rho_to_png_bytes(rho, nelx, nely, nelz)
        if raw:
            return base64.b64encode(raw).decode("utf-8"), "image/png"

    return None, ""


# ─────────────────────────────────────────────────────────────────────────────
# Metrics text builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_metrics_text(
    solver_result: dict,
    eval_checks: list[dict],
    spec_dict: dict,
    iteration_number: int,
    recent_actions: list[str] | None = None,
    compliance_history: list[float] | None = None,
    best_compliance_global: float | None = None,
    # Paper 4 additions
    sigma_yield: Optional[float] = None,
) -> str:
    """
    Build a concise text summary of metrics to accompany the image.
    recent_actions: list of action strings applied in previous steps (most recent last).
    compliance_history: list of best_compliance at each step (for regression detection).
    best_compliance_global: lowest compliance seen across all steps.
    """
    lines = [
        f"=== Design iteration {iteration_number} metrics ===",
        "",
    ]

    # Show action history so LLM knows what has already been tried
    if recent_actions:
        lines.append("ACTIONS ALREADY TRIED (most recent last):")
        for i, a in enumerate(recent_actions, 1):
            lines.append(f"  {i}. {a}")
        lines.append("  → Do NOT suggest the same action again if it failed.")
        lines.append("")

    # Show compliance trajectory for regression awareness
    if compliance_history and len(compliance_history) > 1:
        lines.append("COMPLIANCE TRAJECTORY (best_compliance at each step):")
        for i, c in enumerate(compliance_history, 1):
            marker = ""
            if i > 1:
                prev = compliance_history[i-2]
                if c < prev * 0.95:
                    marker = " ↓ improved"
                elif c > prev * 1.05:
                    marker = " ↑ REGRESSION"
                else:
                    marker = " → stable"
            lines.append(f"  Step {i}: {c:.4f}{marker}")
        if best_compliance_global is not None:
            lines.append(f"  Global best: {best_compliance_global:.4f}")
        # Detect sustained regression
        if len(compliance_history) >= 3:
            last3 = compliance_history[-3:]
            if last3[1] > last3[0] * 1.05 and last3[2] > last3[1] * 1.05:
                lines.append("  ⚠ SUSTAINED REGRESSION — previous actions are making "
                             "things worse. Try a fundamentally different approach.")
        lines.append("")

    lines += [
        "PROBLEM SPEC:",
        f"  Domain: {spec_dict.get('Lx')}×{spec_dict.get('Ly')}"
        + (f"×{spec_dict.get('Lz')}" if spec_dict.get('Lz', 0) > 0 else ""),
        f"  Mesh:   {spec_dict.get('nelx')}×{spec_dict.get('nely')}",
        f"  Volfrac target: {spec_dict.get('volfrac')}",
        f"  Filter radius (rmin): {spec_dict.get('rmin', 'default')}",
        f"  Supports: {len(spec_dict.get('supports', []))}",
        f"  Loads:    {len(spec_dict.get('loads', []))}",
        f"  Passive regions: {len(spec_dict.get('passive_regions', []))}",
    ]
    if sigma_yield is not None:
        lines.append(f"  Yield stress (σ_yield): {sigma_yield}  [Paper 4 stress constraint]")
    lines += [
        "",
        "SOLVER METRICS:",
        f"  Final compliance:  {solver_result.get('final_compliance', 'N/A'):.4f}",
        f"  Best compliance:   {solver_result.get('best_compliance', 'N/A'):.4f}",
        f"  Best at iteration: {solver_result.get('best_iteration', 'N/A')}",
        f"  Final grayness:    {solver_result.get('final_grayness', 'N/A'):.4f}",
        f"  Volfrac actual:    {solver_result.get('volfrac_actual', spec_dict.get('volfrac', 'N/A'))}",
        f"  Iterations run:    {solver_result.get('n_iter', 'N/A')}",
        "",
        "EVALUATOR GATE CHECKS AND DIAGNOSTICS:",
    ]

    passed_all = True
    for chk in eval_checks:
        status = "✓" if chk.get("passed") else "✗"
        if not chk.get("passed"):
            passed_all = False
        lines.append(
            f"  {status} {chk['name']:30s}  "
            f"value={chk.get('value', 'N/A')}  "
            f"threshold={chk.get('threshold', 'N/A')}"
        )
        if chk.get("message"):
            lines.append(f"      → {chk['message']}")

    lines.append("")
    lines.append(f"OVERALL: {'ALL PASSED' if passed_all else 'SOME CHECKS FAILED'}")

    # Compliance degradation ratio
    fc = solver_result.get("final_compliance")
    bc_ = solver_result.get("best_compliance")
    if fc and bc_ and bc_ > 0:
        ratio = fc / bc_
        lines.append(f"Compliance ratio (final/best): {ratio:.3f}"
                     + (" [WARNING: degraded]" if ratio > 1.10 else ""))

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Gemini REST call with vision
# ─────────────────────────────────────────────────────────────────────────────

def _write_llm_audit(
    payload: dict,
    model_path: str,
    temperature: float,
    latency_s: float,
    image_b64: Optional[str],
    image_mime: str,
    stress_image_b64: Optional[str],
    stress_image_mime: str,
    resp_json: Optional[dict] = None,
    parsed_json: Optional[dict] = None,
    error: Optional[str] = None,
) -> None:
    audit_root = os.environ.get("AUTOSIMP_AUDIT_DIR", "").strip()
    if not audit_root:
        return
    call_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    audit_dir = os.path.join(audit_root, call_id)
    try:
        os.makedirs(audit_dir, exist_ok=True)
        saved_inputs: list[dict] = []

        def save_image(name: str, b64_text: Optional[str], mime: str) -> Optional[str]:
            if not b64_text:
                return None
            suffix = "png" if "png" in mime else "jpg"
            rel_name = f"{name}.{suffix}"
            with open(os.path.join(audit_dir, rel_name), "wb") as f:
                f.write(base64.b64decode(b64_text))
            saved_inputs.append({
                "role": name,
                "file": rel_name,
                "mime_type": mime,
                "base64_chars": len(b64_text),
            })
            return rel_name

        density_file = save_image("density_input", image_b64, image_mime)
        stress_file = save_image("stress_input", stress_image_b64, stress_image_mime)

        def scrub_part(part: dict) -> dict:
            if "inline_data" not in part:
                return part
            mime = part["inline_data"].get("mime_type")
            data = part["inline_data"].get("data", "")
            file_name = None
            if data == image_b64:
                file_name = density_file
            elif data == stress_image_b64:
                file_name = stress_file
            return {
                "inline_data": {
                    "mime_type": mime,
                    "saved_file": file_name,
                    "base64_chars": len(data),
                }
            }

        request_scrubbed = {
            **payload,
            "contents": [
                {
                    **content,
                    "parts": [scrub_part(part) for part in content.get("parts", [])],
                }
                for content in payload.get("contents", [])
            ],
        }
        summary = {
            "provider": "Google Generative Language API",
            "endpoint": f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent",
            "model": model_path.replace("models/", "", 1),
            "temperature": temperature,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "latency_s": round(float(latency_s), 3),
            "saved_inputs": saved_inputs,
            "usage_metadata": (resp_json or {}).get("usageMetadata"),
            "error": error,
        }
        with open(os.path.join(audit_dir, "request_redacted.json"), "w", encoding="utf-8") as f:
            json.dump(request_scrubbed, f, indent=2)
        with open(os.path.join(audit_dir, "audit_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if resp_json is not None:
            with open(os.path.join(audit_dir, "response_raw.json"), "w", encoding="utf-8") as f:
                json.dump(resp_json, f, indent=2)
        if parsed_json is not None:
            with open(os.path.join(audit_dir, "parsed_actions.json"), "w", encoding="utf-8") as f:
                json.dump(parsed_json, f, indent=2)
    except Exception:
        return


def _parse_first_json_object(text: str) -> dict:
    """Parse the first JSON object from a model response, ignoring trailing text."""
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()
    start = cleaned.find("{")
    if start < 0:
        raise json.JSONDecodeError("No JSON object found", cleaned, 0)
    decoder = json.JSONDecoder()
    parsed, _ = decoder.raw_decode(cleaned[start:])
    if not isinstance(parsed, dict):
        raise json.JSONDecodeError("Top-level JSON value is not an object", cleaned, start)
    return parsed


def _call_gemini_vision(
    metrics_text: str,
    image_b64: Optional[str],
    image_mime: str,
    model: str,
    api_key: str,
    temperature: float = 0.0,
    stress_image_b64: Optional[str] = None,
    stress_image_mime: str = "image/png",
) -> tuple[Optional[dict], Optional[str]]:
    """Call Gemini with optional density image and optional stress image."""
    model_path = model if model.startswith("models/") else f"models/{model}"
    url = (f"https://generativelanguage.googleapis.com/v1beta/"
           f"{model_path}:generateContent?key={api_key}")

    parts: list[dict] = []
    # Image 1: density field
    if image_b64:
        parts.append({
            "inline_data": {"mime_type": image_mime, "data": image_b64}
        })
    # Image 2: stress field (Paper 4)
    if stress_image_b64:
        parts.append({
            "inline_data": {"mime_type": stress_image_mime,
                            "data": stress_image_b64}
        })
    parts.append({"text": metrics_text})

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 2000,
            "responseMimeType": "application/json",
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            resp_json = json.loads(resp.read().decode("utf-8"))
        candidates = resp_json.get("candidates", [])
        if not candidates:
            _write_llm_audit(
                payload, model_path, temperature, time.time() - t0,
                image_b64, image_mime, stress_image_b64, stress_image_mime,
                resp_json=resp_json, error=f"No candidates: {resp_json}")
            return None, f"No candidates: {resp_json}"
        raw = candidates[0].get("content", {}).get(
            "parts", [{}])[0].get("text", "")
        parsed = _parse_first_json_object(raw)
        _write_llm_audit(
            payload, model_path, temperature, time.time() - t0,
            image_b64, image_mime, stress_image_b64, stress_image_mime,
            resp_json=resp_json, parsed_json=parsed)
        return parsed, None
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:400]
        _write_llm_audit(
            payload, model_path, temperature, time.time() - t0,
            image_b64, image_mime, stress_image_b64, stress_image_mime,
            error=f"HTTP {e.code}: {body}")
        return None, f"HTTP {e.code}: {body}"
    except json.JSONDecodeError as e:
        _write_llm_audit(
            payload, model_path, temperature, time.time() - t0,
            image_b64, image_mime, stress_image_b64, stress_image_mime,
            resp_json=locals().get("resp_json"), error=f"JSON parse: {e}")
        return None, f"JSON parse: {e}"
    except Exception as exc:
        _write_llm_audit(
            payload, model_path, temperature, time.time() - t0,
            image_b64, image_mime, stress_image_b64, stress_image_mime,
            error=str(exc))
        return None, str(exc)


# ─────────────────────────────────────────────────────────────────────────────
# Rule-based fallback interpreter (no API needed)
# ─────────────────────────────────────────────────────────────────────────────

def _rule_based_interpret(
    solver_result: dict,
    eval_checks: list[dict],
    spec_dict: dict,
    iteration_number: int,
    recent_actions: list[str] | None = None,
    compliance_history: list[float] | None = None,
    best_compliance_global: float | None = None,
    # Paper 4
    sigma_yield: Optional[float] = None,
    max_stress: Optional[float] = None,
    stress_scf: Optional[float] = None,
) -> dict:
    """
    Deterministic fallback when LLM is unavailable.
    Produces the same schema as the LLM, driven purely by metric thresholds.
    recent_actions: list of previously applied actions (most recent last).
    compliance_history: list of best_compliance at each step.
    best_compliance_global: lowest compliance seen across all steps.
    """
    fc = solver_result.get("final_compliance", 0)
    bc_ = solver_result.get("best_compliance", fc) or fc
    grayness = solver_result.get("final_grayness", 0)
    n_iter = solver_result.get("n_iter", 0)
    volfrac_actual = solver_result.get("volfrac_actual",
                                       spec_dict.get("volfrac", 0.5))
    volfrac_target = spec_dict.get("volfrac", 0.5)

    failed_checks = [c["name"] for c in eval_checks if not c.get("passed")]
    checks_by_name = {c["name"]: c for c in eval_checks}
    compliance_ratio = (fc / bc_) if bc_ > 0 else 1.0
    recent = recent_actions or []
    c_hist = compliance_history or []

    # Count how many times each action has been tried recently
    from collections import Counter
    action_counts = Counter(recent)

    def _already_tried(action: str, threshold: int = 1) -> bool:
        """Return True if action has been tried >= threshold times."""
        return action_counts.get(action, 0) >= threshold

    # Detect regression: compliance got worse from previous step
    is_regressing = False
    if len(c_hist) >= 2:
        is_regressing = c_hist[-1] > c_hist[-2] * 1.05

    # Detect sustained regression (2+ consecutive increases)
    sustained_regression = False
    if len(c_hist) >= 3:
        sustained_regression = (c_hist[-1] > c_hist[-2] * 1.05 and
                                c_hist[-2] > c_hist[-3] * 1.05)

    suggestions: list[dict] = []
    priority = 1

    # ── COLLAPSE handling (compliance_ratio > 1.50) ──────────────────────
    # This is the #1 failure mode. Use the expanded action set:
    # filter_radius → penalization → volfrac → mesh (escalating cost)
    if compliance_ratio > 1.50:
        if not _already_tried("change_filter_radius", 2):
            suggestions.append({
                "action": "change_filter_radius",
                "rationale": (
                    f"Compliance ratio {compliance_ratio:.2f}× — topology collapsed "
                    "during Heaviside sharpening. Increasing filter radius to produce "
                    "thicker, more robust members that survive beta jumps."
                ),
                "priority": priority,
                "params": {"delta": +0.4}
            })
            priority += 1
        if not _already_tried("change_penalization", 1):
            suggestions.append({
                "action": "change_penalization",
                "rationale": (
                    f"Compliance ratio {compliance_ratio:.2f}× — reducing penalization "
                    "power to soften binary forcing and let members survive sharpening."
                ),
                "priority": priority,
                "params": {"new_p": 2.5}
            })
            priority += 1
        # Fallback to volfrac if filter/pen already tried
        volfrac_tries = action_counts.get("change_volfrac", 0)
        delta = +0.08 + (volfrac_tries * 0.05)
        delta = min(delta, 0.20)
        suggestions.append({
            "action": "change_volfrac",
            "rationale": (
                f"Compliance ratio {compliance_ratio:.2f}× — topology collapsed. "
                f"Increasing volfrac by {delta:.2f} to thicken members."
            ),
            "priority": priority,
            "params": {"delta": round(delta, 2)}
        })
        priority += 1

    # ── MILD DRIFT (compliance_ratio 1.15–1.50) ─────────────────────────
    elif compliance_ratio > 1.15:
        if not _already_tried("change_filter_radius", 1):
            suggestions.append({
                "action": "change_filter_radius",
                "rationale": (
                    f"Compliance ratio {compliance_ratio:.2f}× — mild drift. "
                    "Increasing filter radius to stabilize member thickness."
                ),
                "priority": priority,
                "params": {"delta": +0.2}
            })
            priority += 1
        elif not _already_tried("increase_max_iter", 2):
            suggestions.append({
                "action": "increase_max_iter",
                "rationale": (
                    f"Compliance ratio {compliance_ratio:.2f}× — mild drift. "
                    "Additional tail iterations should recover."
                ),
                "priority": priority,
                "params": {"additional_iters": 60}
            })
            priority += 1
        else:
            suggestions.append({
                "action": "change_volfrac",
                "rationale": (
                    f"Compliance ratio {compliance_ratio:.2f}× persists — "
                    "thickening members as last resort."
                ),
                "priority": priority,
                "params": {"delta": +0.05}
            })
            priority += 1

    # ── Grayness: not fully binary ───────────────────────────────────────
    if grayness > 0.10:
        if not _already_tried("increase_max_iter", 2):
            suggestions.append({
                "action": "increase_max_iter",
                "rationale": f"Grayness {grayness:.3f} > 0.10; needs more sharpening.",
                "priority": priority,
                "params": {"additional_iters": 100}
            })
        elif not _already_tried("change_penalization", 1):
            suggestions.append({
                "action": "change_penalization",
                "rationale": f"Grayness persists — increasing penalization to force binary.",
                "priority": priority,
                "params": {"new_p": 4.0}
            })
        else:
            suggestions.append({
                "action": "change_mesh_resolution",
                "rationale": f"Grayness persists after other fixes — finer mesh.",
                "priority": priority,
                "params": {"nelx_scale": 1.5, "nely_scale": 1.5}
            })
        priority += 1

    # ── Connectivity failure ─────────────────────────────────────────────
    conn_chk = checks_by_name.get("check_connectivity")
    if conn_chk and not conn_chk.get("passed"):
        has_void_passive = any(
            pr.get("kind") == "void"
            for pr in spec_dict.get("passive_regions", [])
        )
        conn_value = conn_chk.get("value", 0)
        if has_void_passive and conn_value >= 0.95:
            suggestions.append({
                "action": "increase_max_iter",
                "rationale": (
                    f"Connectivity {conn_value:.3f} just below threshold with void "
                    "passive region — likely filter fringe, extra iterations resolve it."
                ),
                "priority": priority,
                "params": {"additional_iters": 80}
            })
        else:
            suggestions.append({
                "action": "change_volfrac",
                "rationale": (
                    f"Connectivity {conn_value:.3f} — floating island detected. "
                    "Increasing material to allow natural bridging."
                ),
                "priority": priority,
                "params": {"delta": 0.05}
            })
        priority += 1

    # ── Volume fraction drift ────────────────────────────────────────────
    if abs(volfrac_actual - volfrac_target) > 0.05:
        delta = round(volfrac_target - volfrac_actual, 3)
        suggestions.append({
            "action": "change_volfrac",
            "rationale": f"Actual volfrac {volfrac_actual:.3f} drifted from "
                         f"target {volfrac_target:.3f} — correct it.",
            "priority": priority,
            "params": {"delta": delta}
        })
        priority += 1

    # ── Thin members — use filter radius instead of mesh refine ──────────
    thin_chk = checks_by_name.get("check_thin_members")
    if thin_chk:
        thin_val = thin_chk.get("value", 0)
        if thin_val > 0.30 and compliance_ratio < 1.10:
            if not _already_tried("change_filter_radius", 2):
                suggestions.append({
                    "action": "change_filter_radius",
                    "rationale": (
                        f"Thin member fraction {thin_val:.2f} > 0.30 — increasing "
                        "filter radius to thicken structural members."
                    ),
                    "priority": priority,
                    "params": {"delta": +0.2}
                })
                priority += 1

    # ── Checkerboard — filter radius is the direct fix ───────────────────
    cb_chk = checks_by_name.get("check_checkerboard")
    if cb_chk and cb_chk.get("value", 0) > 0.10:
        if not _already_tried("change_filter_radius", 1):
            suggestions.append({
                "action": "change_filter_radius",
                "rationale": "Checkerboard artifacts — increasing filter radius.",
                "priority": priority,
                "params": {"delta": +0.3}
            })
            priority += 1

    # ── Load path efficiency ─────────────────────────────────────────────
    lpe_chk = checks_by_name.get("check_load_path_efficiency")
    if lpe_chk and not lpe_chk.get("passed"):
        suggestions.append({
            "action": "change_volfrac",
            "rationale": "Low load path efficiency — reducing material may "
                         "force topology to shorter direct paths.",
            "priority": priority,
            "params": {"delta": -0.05}
        })
        priority += 1

    # ── Paper 4: Stress constraint handling ─────────────────────────────
    # Rule-based stress response: can only increase volfrac (global fix).
    # The LLM is expected to propose spatially-targeted actions.
    stress_chk = checks_by_name.get("check_max_stress")
    if stress_chk and not stress_chk.get("passed"):
        # Stress constraint violated — force continuation, add global volfrac fix
        if not _already_tried("change_volfrac", 2):
            stress_delta = +0.08
            suggestions.insert(0, {
                "action": "change_volfrac",
                "rationale": (
                    f"Stress constraint violated (max σ_vm > σ_yield={sigma_yield}). "
                    f"Increasing volfrac by {stress_delta} to thicken all members "
                    "globally (rule-based fallback — LLM will target specific hotspots)."
                ),
                "priority": 1,
                "params": {"delta": stress_delta},
            })
            priority += 1
        # Re-number downstream suggestions
        for i, s in enumerate(suggestions):
            s["priority"] = i + 1

    # ── Regression-aware: if last action caused regression, avoid it ─────
    # BUG-interp-4 FIX: track whether the regression branch injected a
    # recovery suggestion. If it did, force should_continue=True downstream
    # so the iterator actually applies the recovery instead of stopping
    # with suggestions still pending.
    regression_recovery_added = False
    if is_regressing and recent:
        last_action = recent[-1]
        # Remove any suggestion that repeats the regressing action
        suggestions = [s for s in suggestions if s["action"] != last_action]
        # If that emptied suggestions, add a different intervention
        if not suggestions:
            if not _already_tried("change_filter_radius", 2):
                suggestions.append({
                    "action": "change_filter_radius",
                    "rationale": (
                        f"Last action '{last_action}' caused regression. "
                        "Trying filter radius adjustment as alternative."
                    ),
                    "priority": 1,
                    "params": {"delta": +0.3}
                })
                regression_recovery_added = True
            elif not _already_tried("change_penalization", 1):
                suggestions.append({
                    "action": "change_penalization",
                    "rationale": (
                        f"Last action '{last_action}' caused regression. "
                        "Adjusting penalization as alternative."
                    ),
                    "priority": 1,
                    "params": {"new_p": 3.0}
                })
                regression_recovery_added = True

    # ── Stopping criterion ───────────────────────────────────────────────
    all_passed = len(failed_checks) == 0
    # Paper 4: stress check failure always forces continuation
    _stress_chk = checks_by_name.get("check_max_stress")
    stress_failing = _stress_chk is not None and not _stress_chk.get("passed", True)

    lpe_chk   = checks_by_name.get("check_load_path_efficiency")
    lpe_val   = lpe_chk.get("value",  1.0) if lpe_chk else 1.0

    if all_passed and compliance_ratio < 1.05 and not stress_failing:
        if lpe_val < 0.55:
            should_continue = True
            stopping_reason = None
            if not any(s["action"] == "change_volfrac" for s in suggestions):
                suggestions.insert(0, {
                    "action": "change_volfrac",
                    "rationale": f"Load path efficiency {lpe_val:.2f} < 0.55 "
                                 "despite passing all gate checks — reduce material "
                                 "to force more direct structural paths.",
                    "priority": 1,
                    "params": {"delta": -0.05}
                })
        else:
            should_continue = False
            stopping_reason = (
                f"All evaluator gate checks pass, compliance ratio {compliance_ratio:.3f} < 1.05, "
                f"load path efficiency {lpe_val:.2f} >= 0.55. "
                "Design is converged and structurally sound."
            )
    else:
        should_continue = True
        stopping_reason = None

    # BUG-interp-4 FIX: if the regression branch injected a recovery action,
    # override any earlier stop decision — the iterator must be allowed to
    # apply the recovery. (The iteration-budget cap below still applies.)
    if regression_recovery_added and suggestions:
        should_continue = True
        stopping_reason = None

    if iteration_number >= 5 and should_continue:
        should_continue = False
        stopping_reason = "Maximum iteration budget (5 design cycles) reached."

    return {
        "topology_description": (
            f"Rule-based interpretation (no LLM). "
            f"Density field at iteration {iteration_number}, "
            f"grayness={grayness:.4f}, compliance={fc:.4f}."
        ),
        "structural_assessment": (
            f"{'All checks passed' if all_passed else f'{len(failed_checks)} check(s) failed'}. "
            f"Compliance ratio {compliance_ratio:.3f}."
            + (f" WARNING: regression detected." if is_regressing else "")
        ),
        "failed_checks": failed_checks,
        "compliance_ratio": round(compliance_ratio, 4),
        "is_converged": grayness < 0.05 and compliance_ratio < 1.10,
        "modification_suggestions": suggestions,
        "should_continue": should_continue,
        "stopping_reason": stopping_reason,
    }


def _stress_hotspot_suggestion(
    stress_vm: Optional[np.ndarray],
    rho: Optional[np.ndarray],
    spec_dict: dict,
    randomize: bool = False,
) -> Optional[dict]:
    """Build a spatial reinforcement suggestion from numeric element data."""
    if stress_vm is None:
        return None
    nelx = int(spec_dict.get("nelx", 1))
    nely = int(spec_dict.get("nely", 1))
    nelz = int(spec_dict.get("nelz", 0) or 0)
    n_elem = nelx * nely * (nelz if nelz > 0 else 1)
    if len(stress_vm) != n_elem:
        return None

    mask = np.ones(n_elem, dtype=bool)
    if rho is not None and len(rho) == n_elem:
        mask = np.asarray(rho) > 0.5
        if not mask.any():
            mask = np.ones(n_elem, dtype=bool)

    eligible = np.where(mask)[0]
    if eligible.size == 0:
        return None
    if randomize:
        idx = int(np.random.choice(eligible))
        rationale = "Random matched-size spatial reinforcement baseline."
    else:
        local = int(np.argmax(np.asarray(stress_vm)[eligible]))
        idx = int(eligible[local])
        rationale = "Exact numeric max-stress hotspot reinforcement baseline."

    if nelz > 0:
        ix = idx // (nely * nelz)
        rem = idx % (nely * nelz)
        iy = rem // nelz
        iz = rem % nelz
    else:
        ix = idx // nely
        iy = idx % nely
        iz = 0

    Lx = float(spec_dict.get("Lx", 1.0))
    Ly = float(spec_dict.get("Ly", 1.0))
    Lz = float(spec_dict.get("Lz", 0.0) or 0.0)
    hx = Lx / max(nelx, 1)
    hy = Ly / max(nely, 1)
    hz = Lz / max(nelz, 1) if nelz > 0 else 0.0
    radius = 2.0 * max(hx, hy, hz)
    params = {
        "cx": (ix + 0.5) * hx,
        "cy": (iy + 0.5) * hy,
        "radius": radius,
        "rho_seed": 0.85,
    }
    if nelz > 0:
        params["cz"] = (iz + 0.5) * hz

    return {
        "action": "reinforce_stress_hotspot",
        "rationale": rationale,
        "priority": 1,
        "params": params,
    }


def _deterministic_spatial_interpret(
    solver_result: dict,
    eval_checks: list[dict],
    spec_dict: dict,
    iteration_number: int,
    mode: str,
    recent_actions: list[str] | None,
    compliance_history: list[float] | None,
    best_compliance_global: float | None,
    sigma_yield: Optional[float],
    max_stress: Optional[float],
    stress_scf: Optional[float],
    stress_vm: Optional[np.ndarray],
    rho: Optional[np.ndarray],
) -> dict:
    raw = _rule_based_interpret(
        solver_result, eval_checks, spec_dict, iteration_number,
        recent_actions=recent_actions,
        compliance_history=compliance_history,
        best_compliance_global=best_compliance_global,
        sigma_yield=sigma_yield,
        max_stress=max_stress,
        stress_scf=stress_scf)
    suggestion = _stress_hotspot_suggestion(
        stress_vm, rho, spec_dict, randomize=(mode == "random_spatial"))
    stress_chk = {c["name"]: c for c in eval_checks}.get("check_max_stress")
    stress_fails = stress_chk is not None and not stress_chk.get("passed", True)
    if suggestion and (stress_fails or iteration_number == 1):
        raw["modification_suggestions"] = [
            suggestion,
            *[s for s in raw.get("modification_suggestions", [])
              if s.get("action") != suggestion["action"]],
        ]
        raw["should_continue"] = True
        raw["stopping_reason"] = None
    raw["topology_description"] = (
        f"{mode} deterministic spatial baseline; no LLM vision was used."
    )
    raw["structural_assessment"] = (
        "Action centre was selected from numeric stress data."
        if mode == "hotspot_spatial"
        else "Action centre was randomly selected from solid elements."
    )
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# Output validation / repair
# ─────────────────────────────────────────────────────────────────────────────

_VALID_ACTIONS = {
    "move_load", "change_volfrac", "add_void_region", "add_solid_region",
    "change_load_magnitude", "change_mesh_resolution", "add_support",
    "remove_support", "change_support_type", "add_load", "increase_max_iter",
    "change_filter_radius", "change_penalization",
    # Paper 4: stress-aware geometry actions
    "reinforce_stress_hotspot", "redistribute_material", "widen_member",
}


# BUG-interp-3 FIX: Numeric params that appear in geometric action dicts.
# These are coerced to float on validation; if coercion fails the param is
# dropped and the suggestion continues with defaults (or is rejected below
# when the degenerate-action check fires).
_NUMERIC_PARAM_KEYS = {
    "cx", "cy", "cz", "radius", "rho_seed", "rho_init", "rho",
    "x0", "y0", "x1", "y1", "width_increase", "dw",
    "from_cx", "from_cy", "from_cz", "to_cx", "to_cy", "to_cz", "amount",
    "delta", "new_p", "new_rmin", "new_volfrac",
}


def _coerce_numeric_params(params: dict) -> list[str]:
    """Coerce known numeric param keys to float in place. Return list of warnings."""
    msgs: list[str] = []
    for k in list(params.keys()):
        if k not in _NUMERIC_PARAM_KEYS:
            continue
        v = params[k]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            params[k] = float(v)
            continue
        try:
            params[k] = float(v)
        except (TypeError, ValueError):
            msgs.append(f"param '{k}'={v!r} not numeric — dropped")
            del params[k]
    return msgs


def _validate_action_params(
    action: str, params: dict, Lx: float, Ly: float, Lz: float = 0.0
) -> tuple[bool, str]:
    """
    Reject degenerate geometric actions (zero-length members, from==to
    redistribute, coordinates outside domain). Returns (is_valid, reason).
    Unknown actions are left untouched (caller already checked _VALID_ACTIONS).
    """
    EPS = 1e-6

    def _in_domain(x, y) -> bool:
        return (-EPS <= x <= Lx + EPS) and (-EPS <= y <= Ly + EPS)

    def _z_in_domain(z) -> bool:
        return Lz <= EPS or (-EPS <= z <= Lz + EPS)

    if action == "widen_member":
        try:
            x0 = float(params.get("x0"))
            y0 = float(params.get("y0"))
            x1 = float(params.get("x1"))
            y1 = float(params.get("y1"))
        except (TypeError, ValueError):
            return False, "widen_member missing x0/y0/x1/y1"
        length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        if length < 1e-6:
            return False, f"widen_member zero-length line ({x0},{y0})→({x1},{y1})"
        if not (_in_domain(x0, y0) and _in_domain(x1, y1)):
            return False, (f"widen_member endpoint out of domain "
                           f"[0,{Lx}]×[0,{Ly}]")
        dw = params.get("width_increase", params.get("dw"))
        if dw is not None:
            try:
                if float(dw) <= 0:
                    return False, f"widen_member non-positive width_increase={dw}"
            except (TypeError, ValueError):
                return False, f"widen_member non-numeric width_increase={dw!r}"

    elif action == "reinforce_stress_hotspot":
        try:
            cx = float(params.get("cx"))
            cy = float(params.get("cy"))
        except (TypeError, ValueError):
            return False, "reinforce_stress_hotspot missing cx/cy"
        if not _in_domain(cx, cy):
            return False, (f"reinforce_stress_hotspot centre ({cx},{cy}) "
                           f"out of domain [0,{Lx}]×[0,{Ly}]")
        if "cz" in params:
            try:
                cz = float(params.get("cz"))
            except (TypeError, ValueError):
                return False, "reinforce_stress_hotspot non-numeric cz"
            if not _z_in_domain(cz):
                return False, (f"reinforce_stress_hotspot cz={cz} "
                               f"out of domain [0,{Lz}]")
        r = params.get("radius")
        if r is not None:
            try:
                if float(r) <= 0:
                    return False, f"reinforce_stress_hotspot non-positive radius={r}"
            except (TypeError, ValueError):
                return False, f"reinforce_stress_hotspot non-numeric radius={r!r}"

    elif action == "redistribute_material":
        try:
            fx = float(params.get("from_cx"))
            fy = float(params.get("from_cy"))
            tx = float(params.get("to_cx"))
            ty = float(params.get("to_cy"))
        except (TypeError, ValueError):
            return False, "redistribute_material missing from/to coordinates"
        if ((fx - tx) ** 2 + (fy - ty) ** 2) ** 0.5 < 1e-6:
            return False, (f"redistribute_material from==to ({fx},{fy}) "
                           f"— no-op rejected")
        if not (_in_domain(fx, fy) and _in_domain(tx, ty)):
            return False, (f"redistribute_material endpoint out of domain "
                           f"[0,{Lx}]×[0,{Ly}]")

    return True, ""


def _validate_and_repair(
    d: dict, solver_result: dict, spec_dict: dict | None = None
) -> tuple[dict, list[str]]:
    """Ensure required fields exist and suggestions have valid actions."""
    warnings: list[str] = []

    for key, default in [
        ("topology_description", "Not provided."),
        ("structural_assessment", "Not provided."),
        ("failed_checks", []),
        ("compliance_ratio", None),
        ("is_converged", False),
        ("modification_suggestions", []),
        ("should_continue", True),
        ("stopping_reason", None),
    ]:
        if key not in d:
            d[key] = default
            warnings.append(f"LLM missing field '{key}' — used default.")

    # Domain bounds for degenerate-action checks (interp-3 fix)
    Lx = float((spec_dict or {}).get("Lx", 0.0)) or 0.0
    Ly = float((spec_dict or {}).get("Ly", 0.0)) or 0.0
    Lz = float((spec_dict or {}).get("Lz", 0.0)) or 0.0

    # Validate suggestions
    clean_suggestions = []
    for i, s in enumerate(d.get("modification_suggestions", [])):
        if not isinstance(s, dict):
            continue
        action = s.get("action", "")
        if action not in _VALID_ACTIONS:
            warnings.append(f"Suggestion[{i}] has unknown action '{action}' — skipped.")
            continue
        if "params" not in s or not isinstance(s["params"], dict):
            s["params"] = {}
        # BUG-interp-3 FIX: coerce numeric params before validation
        coerce_msgs = _coerce_numeric_params(s["params"])
        for m in coerce_msgs:
            warnings.append(f"Suggestion[{i}] ({action}): {m}")
        # BUG-interp-3 FIX: reject degenerate geometric actions early
        if Lx > 0 and Ly > 0:
            ok, reason = _validate_action_params(action, s["params"], Lx, Ly, Lz)
            if not ok:
                warnings.append(
                    f"Suggestion[{i}] rejected: {reason} — skipped.")
                continue
        if "priority" not in s:
            s["priority"] = len(clean_suggestions) + 1
        if "rationale" not in s:
            s["rationale"] = ""
        clean_suggestions.append(s)
    d["modification_suggestions"] = clean_suggestions

    return d, warnings


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def interpret(
    solver_result: dict,
    eval_checks: list[dict],
    spec_dict: dict,
    iteration_number: int = 1,
    image_path: Optional[str] = None,
    rho: Optional[np.ndarray] = None,
    model: str = "gemini-3.1-flash-lite-preview",
    api_key: Optional[str] = None,
    temperature: float = 0.0,
    verbose: bool = False,
    recent_actions: list[str] | None = None,
    compliance_history: list[float] | None = None,
    best_compliance_global: float | None = None,
    # Paper 4: stress inputs
    stress_image_path: Optional[str] = None,
    stress_vm: Optional[np.ndarray] = None,
    sigma_yield: Optional[float] = None,
    max_stress: Optional[float] = None,
    stress_scf: Optional[float] = None,
    interpreter_mode: str = "llm",
) -> InterpretationResult:
    """
    Interpret a topology optimization result.

    Parameters
    ----------
    solver_result : dict
        Dict returned by run_simp / run_optimization (must have
        final_compliance, best_compliance, final_grayness, n_iter, etc.)
    eval_checks : list[dict]
        List of check dicts from EvalResult.checks.
        Each has keys: name, passed, value, threshold, message.
    spec_dict : dict
        ProblemSpec.to_dict() — the problem being solved.
    iteration_number : int
        Which design iteration this is (1-indexed). Used for stopping criterion.
    image_path : str or None
        Path to saved density PNG. If None, rho array is used instead.
    rho : np.ndarray or None
        Raw density array (nelx*nely,). Used to render image if image_path
        is not provided.
    model : str
        Gemini model name.
    api_key : str or None
        Gemini API key. If None, reads GEMINI_API_KEY env var.
    temperature : float
        LLM temperature.
    verbose : bool
        Print diagnostics.
    recent_actions : list[str] or None
        Actions applied in previous design steps (most recent last).
        Passed to the LLM so it avoids repeating failed interventions.
    compliance_history : list[float] or None
        Best compliance at each design step (for regression detection).
    best_compliance_global : float or None
        Lowest compliance seen across all steps.

    Returns
    -------
    InterpretationResult
    """
    # Resolve API key — treat empty string as "no key" (--no-llm passes key="")
    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
    # Empty string means explicitly disabled (--no-llm)
    llm_enabled = bool(key)
    mode = (interpreter_mode or "llm").strip().lower()
    if mode in {"rule", "rule_based"}:
        key = ""
        llm_enabled = False
    elif mode in {"hotspot_spatial", "random_spatial"}:
        llm_enabled = True

    nelx = spec_dict.get("nelx", 60)
    nely = spec_dict.get("nely", 30)
    nelz = spec_dict.get("nelz", 0) or 0

    # Build density image — pass nelz so 3D arrays project correctly
    image_b64, image_mime = _load_image_as_b64(image_path, rho, nelx, nely, nelz)

    # Paper 4: build stress image (only for 2D problems with stress data)
    stress_b64: Optional[str] = None
    stress_mime: str = "image/png"
    if sigma_yield is not None:
        _rho_for_stress = rho if rho is not None else solver_result.get("rho_final")
        stress_b64, stress_mime = _load_stress_image_as_b64(
            stress_image_path, stress_vm, _rho_for_stress, nelx, nely)
    if mode == "numeric_only_llm":
        image_b64 = None
        stress_b64 = None
    elif mode == "density_only_llm":
        stress_b64 = None
    elif mode == "stress_only_llm":
        image_b64 = None

    if verbose:
        has_density = bool(image_b64)
        has_stress  = bool(stress_b64)
        rho_size    = rho.size if rho is not None else 0
        print(f"[Interpreter] density_img={'yes' if has_density else 'none'}  "
              f"stress_img={'yes' if has_stress else 'none'}  "
              f"model={model}  iter={iteration_number}"
              + (f"  σ_yield={sigma_yield:.4f}" if sigma_yield else "")
              + (f"  [rho={rho_size} nelx={nelx} nely={nely}]" if not has_density else ""))

    # Build metrics text — include sigma_yield so LLM sees the constraint
    metrics_text = _build_metrics_text(
        solver_result, eval_checks, spec_dict, iteration_number,
        recent_actions=recent_actions,
        compliance_history=compliance_history,
        best_compliance_global=best_compliance_global,
        sigma_yield=sigma_yield)

    if not llm_enabled:
        if verbose:
            print("[Interpreter] LLM disabled — using rule-based only.")
        raw = _rule_based_interpret(
            solver_result, eval_checks, spec_dict, iteration_number,
            recent_actions=recent_actions,
            compliance_history=compliance_history,
            best_compliance_global=best_compliance_global,
            sigma_yield=sigma_yield,
            max_stress=max_stress,
            stress_scf=stress_scf)
        raw, warns = _validate_and_repair(raw, solver_result, spec_dict)
        return _build_result(raw, llm_used=False, error=None, warns=warns)

    # ── HYBRID APPROACH ─────────────────────────────────────────────────────
    if mode in {"hotspot_spatial", "random_spatial"}:
        raw = _deterministic_spatial_interpret(
            solver_result, eval_checks, spec_dict, iteration_number, mode,
            recent_actions=recent_actions,
            compliance_history=compliance_history,
            best_compliance_global=best_compliance_global,
            sigma_yield=sigma_yield,
            max_stress=max_stress,
            stress_scf=stress_scf,
            stress_vm=stress_vm,
            rho=rho)
        raw, warns = _validate_and_repair(raw, solver_result, spec_dict)
        return _build_result(raw, llm_used=False, error=None, warns=warns)

    rule_raw = _rule_based_interpret(
        solver_result, eval_checks, spec_dict, iteration_number,
        recent_actions=recent_actions,
        compliance_history=compliance_history,
        best_compliance_global=best_compliance_global,
        sigma_yield=sigma_yield,
        max_stress=max_stress,
        stress_scf=stress_scf)

    # Classify rule suggestions into solver-param vs geometry
    _SOLVER_PARAM_ACTIONS = {
        "change_volfrac", "increase_max_iter", "change_mesh_resolution",
        "change_filter_radius", "change_penalization",
    }
    rule_solver_suggs = [s for s in rule_raw.get("modification_suggestions", [])
                         if s.get("action") in _SOLVER_PARAM_ACTIONS]
    rule_geom_suggs = [s for s in rule_raw.get("modification_suggestions", [])
                       if s.get("action") not in _SOLVER_PARAM_ACTIONS]

    # Call LLM for vision-based geometry suggestions
    # Paper 4: pass the stress image as the second image when available
    import time as _time
    _t0 = _time.time()
    parsed, err = _call_gemini_vision(
        metrics_text, image_b64, image_mime, model, key, temperature,
        stress_image_b64=stress_b64,
        stress_image_mime=stress_mime)
    _api_s = _time.time() - _t0

    if err or parsed is None:
        if verbose:
            print(f"[Interpreter] LLM error ({_api_s:.1f}s): {err} — using rules only.")
        raw = rule_raw
        raw, warns = _validate_and_repair(raw, solver_result, spec_dict)
        return _build_result(raw, llm_used=False, error=err, warns=warns)

    # Validate LLM output
    parsed, llm_warns = _validate_and_repair(parsed, solver_result, spec_dict)

    # Extract LLM geometry suggestions (the unique value)
    llm_geom_suggs = [s for s in parsed.get("modification_suggestions", [])
                      if s.get("action") not in _SOLVER_PARAM_ACTIONS]
    llm_solver_suggs = [s for s in parsed.get("modification_suggestions", [])
                        if s.get("action") in _SOLVER_PARAM_ACTIONS]
    if mode == "global_only_llm":
        llm_geom_suggs = []
        rule_geom_suggs = []

    # ── Safety filter: block add_solid_region on low-vf problems ─────────
    # Solid regions freeze material and cause compliance degradation at low vf.
    # Note: reinforce_stress_hotspot now uses soft seeds (kind='seed'), NOT
    # passive solids — so it is safe at any volfrac and NOT filtered here.
    current_vf = spec_dict.get("volfrac", 0.5)
    if current_vf < 0.30:
        blocked = [s for s in llm_geom_suggs if s.get("action") == "add_solid_region"]
        if blocked and verbose:
            print(f"[Interpreter] Blocked {len(blocked)} add_solid_region suggestion(s) "
                  f"(vf={current_vf:.2f} < 0.30 — material budget too tight)")
        llm_geom_suggs = [s for s in llm_geom_suggs
                          if s.get("action") != "add_solid_region"]

    # Merge: LLM geometry first (priority 1-3), then rule solver params (4-6)
    merged_suggestions = []
    seen_actions = set()

    # LLM geometry suggestions get top priority
    for i, s in enumerate(llm_geom_suggs[:3]):
        s["priority"] = i + 1
        if s["action"] not in seen_actions:
            merged_suggestions.append(s)
            seen_actions.add(s["action"])

    # Rule geometry suggestions if LLM didn't provide any
    if not llm_geom_suggs:
        for i, s in enumerate(rule_geom_suggs[:2]):
            s["priority"] = i + 1
            if s["action"] not in seen_actions:
                merged_suggestions.append(s)
                seen_actions.add(s["action"])

    # Rule-based solver param suggestions
    for i, s in enumerate(rule_solver_suggs[:3]):
        s["priority"] = len(merged_suggestions) + i + 1
        if s["action"] not in seen_actions:
            merged_suggestions.append(s)
            seen_actions.add(s["action"])

    # If LLM also suggested solver params that rules didn't, add those too
    for s in llm_solver_suggs:
        if s["action"] not in seen_actions:
            s["priority"] = len(merged_suggestions) + 1
            merged_suggestions.append(s)
            seen_actions.add(s["action"])

    # Use LLM's text descriptions (richer than rule-based)
    # but use rule-based should_continue / stopping_reason (more reliable)
    # EXCEPT: proactive LLM override — if rules say "stop" (converged at step 1)
    # but the LLM has geometry suggestions, allow one more iteration.
    # This is the key mechanism that lets the LLM improve already-passing topologies.
    rule_says_stop = not rule_raw.get("should_continue", True)
    llm_has_geometry = len(llm_geom_suggs) > 0
    llm_says_continue = parsed.get("should_continue", False)

    # Proactive override: LLM gets one chance to improve a converged topology
    # Only on iteration 1 (don't keep overriding on later steps) and only if
    # the LLM actually proposed geometry changes (not just solver params)
    proactive_override = (rule_says_stop and llm_has_geometry
                          and iteration_number == 1 and llm_says_continue)

    if proactive_override:
        should_continue = True
        stopping_reason = None
        if verbose:
            print(f"[Interpreter] PROACTIVE: rules say stop, but LLM has "
                  f"{len(llm_geom_suggs)} geometry suggestion(s) — continuing")
    else:
        should_continue = rule_raw.get("should_continue", True)
        stopping_reason = rule_raw.get("stopping_reason")

    merged = {
        "topology_description": parsed.get("topology_description",
                                           rule_raw.get("topology_description", "")),
        "structural_assessment": parsed.get("structural_assessment",
                                            rule_raw.get("structural_assessment", "")),
        "failed_checks": rule_raw.get("failed_checks", []),  # rules are authoritative
        "compliance_ratio": rule_raw.get("compliance_ratio"),
        "is_converged": rule_raw.get("is_converged", False),
        "modification_suggestions": merged_suggestions,
        "should_continue": should_continue,
        "stopping_reason": stopping_reason,
    }

    if verbose:
        n_llm_geom = len(llm_geom_suggs)
        n_rule_solver = len(rule_solver_suggs)
        n_total = len(merged_suggestions)
        img_kb = len(image_b64) * 3 // 4 // 1024 if image_b64 else 0
        print(f"[Interpreter] HYBRID ({_api_s:.1f}s, img={img_kb}KB) — "
              f"{n_llm_geom} LLM geom + {n_rule_solver} rule solver = "
              f"{n_total} merged suggestions")
        for s in merged_suggestions:
            tag = "LLM" if s in llm_geom_suggs else "rule"
            print(f"  [{s['priority']}] {s['action']} ({tag}): {s.get('rationale','')[:60]}")

    return _build_result(merged, llm_used=True, error=None,
                         warns=llm_warns, raw=parsed)


def _build_result(
    d: dict,
    llm_used: bool,
    error: Optional[str],
    warns: list[str],
    raw: Optional[dict] = None,
) -> InterpretationResult:
    suggestions = [
        ModificationSuggestion(
            action=s["action"],
            rationale=s.get("rationale", ""),
            priority=s.get("priority", 99),
            params=s.get("params", {}),
        )
        for s in d.get("modification_suggestions", [])
    ]
    suggestions.sort(key=lambda s: s.priority)

    if warns:
        # Attach warnings to description for transparency
        warn_str = " [Interpreter warnings: " + "; ".join(warns) + "]"
    else:
        warn_str = ""

    return InterpretationResult(
        topology_description=d.get("topology_description", "") + warn_str,
        structural_assessment=d.get("structural_assessment", ""),
        failed_checks=d.get("failed_checks", []),
        compliance_ratio=d.get("compliance_ratio"),
        is_converged=d.get("is_converged", False),
        modification_suggestions=suggestions,
        should_continue=d.get("should_continue", True),
        stopping_reason=d.get("stopping_reason"),
        llm_used=llm_used,
        error=error,
        raw_llm_response=raw,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: build eval_checks list from a flat result dict
# (compatible with pipeline_results.json format)
# ─────────────────────────────────────────────────────────────────────────────

CHECK_NAMES = [
    "check_connectivity", "check_compliance", "check_grayness",
    "check_volume_fraction", "check_convergence",
    "check_thin_members", "check_checkerboard", "check_load_path_efficiency",
]

CHECK_THRESHOLDS = {
    "check_connectivity": 0.99,
    "check_compliance": 2.0,
    "check_grayness": 0.15,
    "check_volume_fraction": 0.5,
    "check_convergence": 120,
    "check_thin_members": "info",
    "check_checkerboard": "info",
    "check_load_path_efficiency": "info",
}


def checks_from_flat_dict(result: dict) -> list[dict]:
    """
    Build the eval_checks list from a flat result dict
    (as produced by run_experiments.py or pipeline_results.json).
    """
    checks = []
    for name in CHECK_NAMES:
        checks.append({
            "name": name,
            "passed": result.get(f"{name}_passed", True),
            "value": result.get(f"{name}_value"),
            "threshold": CHECK_THRESHOLDS.get(name),
            "message": "",
        })
    return checks


# ─────────────────────────────────────────────────────────────────────────────
# CLI quick test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    # Simulate a result that has a connectivity failure and grayness issue
    fake_result = {
        "final_compliance": 72.5,
        "best_compliance": 63.7,
        "best_iteration": 101,
        "final_grayness": 0.08,
        "best_grayness": 0.0,
        "best_is_valid": True,
        "n_iter": 120,
        "volfrac_actual": 0.48,
    }
    fake_checks = [
        {"name": "check_connectivity",      "passed": False, "value": 0.95,
         "threshold": 0.99, "message": "floating island detected"},
        {"name": "check_compliance",         "passed": True,  "value": 1.05,
         "threshold": 2.0,  "message": ""},
        {"name": "check_grayness",           "passed": True,  "value": 0.08,
         "threshold": 0.15, "message": ""},
        {"name": "check_volume_fraction",    "passed": True,  "value": 0.48,
         "threshold": 0.5,  "message": ""},
        {"name": "check_convergence",        "passed": True,  "value": 120.0,
         "threshold": 120,  "message": ""},
        {"name": "check_thin_members",       "passed": True,  "value": 0.01,
         "threshold": "info", "message": ""},
        {"name": "check_checkerboard",       "passed": True,  "value": 0.07,
         "threshold": "info", "message": ""},
        {"name": "check_load_path_efficiency","passed": True, "value": 0.85,
         "threshold": "info", "message": ""},
    ]
    fake_spec = {
        "Lx": 2.0, "Ly": 1.0, "Lz": 0.0,
        "nelx": 60, "nely": 30, "volfrac": 0.5,
        "supports": [{"type": "edge", "edge": "left", "constraint": "fixed"}],
        "loads": [{"type": "point", "x": 2.0, "y": 0.5, "fx": 0.0, "fy": -1.0}],
        "passive_regions": [],
    }

    result = interpret(
        solver_result=fake_result,
        eval_checks=fake_checks,
        spec_dict=fake_spec,
        iteration_number=1,
        verbose=True,
    )

    print(f"\nTopology: {result.topology_description}")
    print(f"Assessment: {result.structural_assessment}")
    print(f"Failed checks: {result.failed_checks}")
    print(f"Should continue: {result.should_continue}")
    print(f"Stopping reason: {result.stopping_reason}")
    print(f"\nSuggestions ({len(result.modification_suggestions)}):")
    for s in result.modification_suggestions:
        print(f"  [{s.priority}] {s.action}: {s.rationale}")
        print(f"       params={s.params}")
