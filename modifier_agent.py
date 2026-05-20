"""
modifier_agent.py
-----------------
Takes the output of interpreter_agent.py (an InterpretationResult) and the
current ProblemSpec, and produces a modified ProblemSpec to run next.

Two modes:
  1. Deterministic dispatch (preferred): maps ModificationSuggestion.action
     to a pure-Python ProblemSpec mutation. No API call needed. This is the
     default and is always available.

  2. LLM-assisted modification (optional): if the suggestion requires
     understanding complex geometry or the deterministic rules produce a
     physically invalid spec, an LLM call is made to generate the full
     modified spec JSON from scratch, using the original spec + suggestion
     as context.

Design notes:
  - The ProblemSpec dataclass is JSON round-trip safe (to_dict / from_dict).
    All mutations operate on the dict representation and re-parse at the end,
    so ProblemSpec's own validation runs on every output.
  - Modifications are non-destructive: original spec is never mutated.
  - The modifier returns a ModificationResult that includes both the new spec
    and a human-readable explanation of what changed, for logging and paper.
  - Multiple suggestions can be batched: apply_top_n(n) applies the top-n
    priority suggestions in order, stopping if any produces an invalid spec.

Public API:
    modify(spec, interpretation, ...) -> ModificationResult
        Apply the top-priority suggestion.
    modify_top_n(spec, interpretation, n, ...) -> ModificationResult
        Apply up to n suggestions, taking the first that produces a valid spec.
"""

from __future__ import annotations

import copy
import json
import math
import os
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Optional

from problem_spec import (
    ProblemSpec,
    PointSupport, EdgeSupport,
    PointLoad, DistributedLoad,
    CircularRegion, SphericalRegion, RectangularRegion,
)
from interpreter_agent import InterpretationResult, ModificationSuggestion


def _fixed_volume_enabled() -> bool:
    return os.environ.get("AUTOSIMP_FIXED_VOLUME", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Result type
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ModificationResult:
    """Output of the modifier."""
    new_spec: ProblemSpec         # The modified spec (ready for bc_generator)
    applied_action: str           # Which action was applied
    applied_params: dict          # The params that were used
    explanation: str              # Human-readable description of the change
    validation_errors: list[str]  # From ProblemSpec.validate() on the new spec
    llm_used: bool
    error: Optional[str]

    @property
    def is_valid(self) -> bool:
        return len(self.validation_errors) == 0


# ─────────────────────────────────────────────────────────────────────────────
# LLM system prompt (fallback / complex modifications)
# ─────────────────────────────────────────────────────────────────────────────

_LLM_SYSTEM_PROMPT = """\
You are a topology optimization problem modifier.

You receive:
  1. The current ProblemSpec as JSON.
  2. A proposed modification action with parameters.
  3. The structural interpretation from the previous run.

Your job is to output a COMPLETE, VALID modified ProblemSpec JSON.

Rules:
  - Keep all fields not mentioned in the modification unchanged.
  - Respect the domain bounds (Lx, Ly, Lz) for all coordinates.
  - Never add a load at a fully-fixed support location.
  - Volume fraction must stay in [0.01, 0.99].
  - Output ONLY the JSON, no markdown, no explanation.

The output format is identical to the input ProblemSpec JSON schema.
"""


def _call_gemini_modifier(
    spec_dict: dict,
    suggestion: ModificationSuggestion,
    interpretation_text: str,
    model: str,
    api_key: str,
    temperature: float = 0.0,
) -> tuple[Optional[dict], Optional[str]]:
    """Call Gemini to produce a modified spec JSON. Returns (dict, error)."""
    model_path = model if model.startswith("models/") else f"models/{model}"
    url = (f"https://generativelanguage.googleapis.com/v1beta/"
           f"{model_path}:generateContent?key={api_key}")

    user_msg = (
        f"CURRENT SPEC:\n{json.dumps(spec_dict, indent=2)}\n\n"
        f"PROPOSED ACTION: {suggestion.action}\n"
        f"ACTION PARAMS: {json.dumps(suggestion.params, indent=2)}\n"
        f"RATIONALE: {suggestion.rationale}\n\n"
        f"STRUCTURAL CONTEXT:\n{interpretation_text}\n\n"
        f"Output the complete modified ProblemSpec JSON."
    )

    payload = {
        "system_instruction": {"parts": [{"text": _LLM_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 1500,
            "responseMimeType": "application/json",
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp_json = json.loads(resp.read().decode("utf-8"))
        candidates = resp_json.get("candidates", [])
        if not candidates:
            return None, f"No candidates: {resp_json}"
        raw = candidates[0].get("content", {}).get(
            "parts", [{}])[0].get("text", "")
        text = raw.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(text), None
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:300]
        return None, f"HTTP {e.code}: {body}"
    except json.JSONDecodeError as e:
        return None, f"JSON parse: {e}"
    except Exception as exc:
        return None, str(exc)


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic mutation handlers
# One function per ModificationAction. Each takes (spec_dict, params) and
# returns (modified_spec_dict, explanation_string).
# ─────────────────────────────────────────────────────────────────────────────

def _apply_move_load(d: dict, p: dict) -> tuple[dict, str]:
    idx = int(p.get("load_index", 0))
    loads = d.get("loads", [])
    if idx >= len(loads):
        idx = len(loads) - 1
    if not loads:
        return d, "No loads to move."
    ld = copy.deepcopy(loads[idx])
    old_x, old_y = ld.get("x", 0), ld.get("y", 0)
    ld["x"] = float(_clamp(p.get("new_x", old_x), 0, d["Lx"]))
    ld["y"] = float(_clamp(p.get("new_y", old_y), 0, d["Ly"]))
    d = copy.deepcopy(d)
    d["loads"][idx] = ld
    return d, (f"Moved load[{idx}] from ({old_x:.3f}, {old_y:.3f}) "
               f"to ({ld['x']:.3f}, {ld['y']:.3f}).")


def _apply_change_volfrac(d: dict, p: dict) -> tuple[dict, str]:
    if _fixed_volume_enabled():
        return copy.deepcopy(d), "Skipped volume-fraction change in fixed-volume mode."
    old = d.get("volfrac", 0.5)
    delta = float(p.get("delta", 0.0))
    new_vf = float(_clamp(old + delta, 0.01, 0.99))
    d = copy.deepcopy(d)
    d["volfrac"] = round(new_vf, 4)
    return d, f"Changed volfrac from {old:.4f} to {new_vf:.4f} (delta={delta:+.4f})."


def _apply_add_void_region(d: dict, p: dict) -> tuple[dict, str]:
    cx = float(_clamp(p.get("cx", d["Lx"] / 2), 0, d["Lx"]))
    cy = float(_clamp(p.get("cy", d["Ly"] / 2), 0, d["Ly"]))
    r = max(0.01, float(p.get("radius", 0.1)))
    d = copy.deepcopy(d)
    d.setdefault("passive_regions", []).append(
        {"type": "circle", "cx": cx, "cy": cy, "radius": r, "kind": "void"})
    return d, f"Added circular void at ({cx:.3f}, {cy:.3f}) r={r:.3f}."


def _apply_add_solid_region(d: dict, p: dict) -> tuple[dict, str]:
    x0 = float(_clamp(p.get("x0", 0), 0, d["Lx"]))
    y0 = float(_clamp(p.get("y0", 0), 0, d["Ly"]))
    x1 = float(_clamp(p.get("x1", d["Lx"]), 0, d["Lx"]))
    y1 = float(_clamp(p.get("y1", d["Ly"]), 0, d["Ly"]))
    if x0 >= x1:
        x1 = min(x0 + 0.05 * d["Lx"], d["Lx"])
    if y0 >= y1:
        y1 = min(y0 + 0.05 * d["Ly"], d["Ly"])
    d = copy.deepcopy(d)
    d.setdefault("passive_regions", []).append(
        {"type": "rect", "x0": x0, "y0": y0, "x1": x1, "y1": y1, "kind": "solid"})
    return d, (f"Added solid region [{x0:.3f},{y0:.3f}]→[{x1:.3f},{y1:.3f}].")


def _apply_change_load_magnitude(d: dict, p: dict) -> tuple[dict, str]:
    idx = int(p.get("load_index", 0))
    scale = float(p.get("scale", 1.0))
    loads = d.get("loads", [])
    if idx >= len(loads):
        return d, "Load index out of range."
    ld = copy.deepcopy(loads[idx])
    if ld.get("type") == "point":
        old_fx, old_fy = ld.get("fx", 0), ld.get("fy", 0)
        ld["fx"] = old_fx * scale
        ld["fy"] = old_fy * scale
        d = copy.deepcopy(d)
        d["loads"][idx] = ld
        return d, (f"Scaled load[{idx}] by {scale}×: "
                   f"({old_fx:.3f},{old_fy:.3f}) → ({ld['fx']:.3f},{ld['fy']:.3f}).")
    elif ld.get("type") == "distributed":
        old_mag = ld.get("magnitude", -1.0)
        ld["magnitude"] = old_mag * scale
        d = copy.deepcopy(d)
        d["loads"][idx] = ld
        return d, f"Scaled distributed load[{idx}] by {scale}×."
    return d, "Load type not recognized."


def _apply_change_mesh_resolution(d: dict, p: dict) -> tuple[dict, str]:
    sx = float(p.get("nelx_scale", 1.5))
    sy = float(p.get("nely_scale", 1.5))
    sz = float(p.get("nelz_scale", sx))   # default: same scale as x
    old_nelx, old_nely = d.get("nelx", 60), d.get("nely", 30)
    old_nelz = d.get("nelz", 0) or 0
    is_3d = old_nelz > 0

    # Cap scale factor for 3D to avoid runaway mesh sizes
    if is_3d:
        sx = min(sx, 1.5)
        sy = min(sy, 1.5)
        sz = min(sz, 1.5)

    d = copy.deepcopy(d)
    d["nelx"] = int(_clamp(round(old_nelx * sx), 4, 400))
    d["nely"] = int(_clamp(round(old_nely * sy), 4, 200))

    if is_3d:
        d["nelz"] = int(_clamp(round(old_nelz * sz), 2, 50))
        return d, (f"Refined mesh from {old_nelx}×{old_nely}×{old_nelz} "
                   f"to {d['nelx']}×{d['nely']}×{d['nelz']} "
                   f"(scale {sx}×{sy}×{sz}).")
    return d, (f"Refined mesh from {old_nelx}×{old_nely} "
               f"to {d['nelx']}×{d['nely']} (scale {sx}×{sy}).")


def _apply_add_support(d: dict, p: dict) -> tuple[dict, str]:
    x = float(_clamp(p.get("x", 0), 0, d["Lx"]))
    y = float(_clamp(p.get("y", 0), 0, d["Ly"]))
    constraint = p.get("constraint", "pin_y")
    d = copy.deepcopy(d)
    d.setdefault("supports", []).append(
        {"type": "point", "x": x, "y": y, "z": 0.0, "constraint": constraint})
    return d, f"Added {constraint} support at ({x:.3f}, {y:.3f})."


def _apply_remove_support(d: dict, p: dict) -> tuple[dict, str]:
    idx = int(p.get("support_index", -1))
    supports = d.get("supports", [])
    if len(supports) <= 1:
        return d, "Cannot remove last support — problem would be unconstrained."
    if idx < 0 or idx >= len(supports):
        return d, f"Support index {idx} out of range."
    d = copy.deepcopy(d)
    removed = d["supports"].pop(idx)
    return d, f"Removed support[{idx}] ({removed})."


def _apply_change_support_type(d: dict, p: dict) -> tuple[dict, str]:
    idx = int(p.get("support_index", 0))
    new_constraint = p.get("new_constraint", "pin_y")
    supports = d.get("supports", [])
    if idx >= len(supports):
        return d, f"Support index {idx} out of range."
    d = copy.deepcopy(d)
    old_c = d["supports"][idx].get("constraint", "?")
    d["supports"][idx]["constraint"] = new_constraint
    return d, f"Changed support[{idx}] constraint {old_c} → {new_constraint}."


def _apply_add_load(d: dict, p: dict) -> tuple[dict, str]:
    x = float(_clamp(p.get("x", d["Lx"]), 0, d["Lx"]))
    y = float(_clamp(p.get("y", d["Ly"] / 2), 0, d["Ly"]))
    fx = float(p.get("fx", 0.0))
    fy = float(p.get("fy", -1.0))
    fz = float(p.get("fz", 0.0))
    d = copy.deepcopy(d)
    d.setdefault("loads", []).append(
        {"type": "point", "x": x, "y": y, "z": 0.0,
         "fx": fx, "fy": fy, "fz": fz})
    return d, f"Added point load at ({x:.3f},{y:.3f}) fx={fx} fy={fy}."


def _apply_increase_max_iter(d: dict, p: dict) -> tuple[dict, str]:
    additional = int(p.get("additional_iters", 100))
    old = d.get("max_iter") or 300
    d = copy.deepcopy(d)
    d["max_iter"] = old + additional
    return d, f"Increased max_iter from {old} to {d['max_iter']} (+{additional})."


def _apply_change_filter_radius(d: dict, p: dict) -> tuple[dict, str]:
    """
    Adjust rmin (filter radius) — controls minimum member thickness.
    Larger rmin → thicker members that survive Heaviside sharpening.
    This is the cheapest fix for topology collapse (no DOF change).

    IMPORTANT: rmin is in ELEMENT-COUNT units (not physical units).
    The solver default is rmin=1.5 (meaning the filter spans 1.5 elements).
    The solver schedule reduces it during sharpening (1.50 → 1.40 → 1.35 → 1.25 → 1.20).
    The delta parameter adjusts rmin in element-count units.

    NOTE: If ProblemSpec doesn't support 'rmin' as a field, the key is
    still set in the dict — ProblemSpec.from_dict() typically passes
    unknown keys through or stores them in extras. The solver reads rmin
    from the spec dict, not from a typed attribute.
    """
    delta = float(p.get("delta", 0.5))
    old_rmin = d.get("rmin")
    if old_rmin is None:
        # Solver default: rmin=1.5 (element-count units)
        old_rmin = 1.5
    new_rmin = max(0.5, old_rmin + delta)
    # Cap at 6.0 elements (very thick filter — ~6 element member width)
    new_rmin = min(new_rmin, 6.0)
    d = copy.deepcopy(d)
    d["rmin"] = round(new_rmin, 2)
    return d, (f"Changed filter radius from {old_rmin:.2f} to {new_rmin:.2f} "
               f"(delta={delta:+.2f} elements).")


def _apply_change_penalization(d: dict, p: dict) -> tuple[dict, str]:
    """
    Adjust SIMP penalization power (p).
    Lower p → softer density transition → members survive beta jumps better.
    Higher p → sharper binary forcing → helps with grayness.
    Standard: p=3. Range: 2.0 to 5.0.

    NOTE: Stored as 'penalization' in the spec dict. If ProblemSpec doesn't
    have this field, it is passed through to the solver via spec_to_simp_params().
    If the field is entirely unsupported, the solver uses its default (p=3)
    and this action becomes a no-op — safe to try, but won't help.
    """
    new_p = float(p.get("new_p", 3.0))
    new_p = max(2.0, min(5.0, new_p))  # clamp to safe range
    old_p = d.get("penalization", 3.0)
    d = copy.deepcopy(d)
    d["penalization"] = round(new_p, 2)
    return d, f"Changed penalization from {old_p} to {new_p}."


# ── Paper 4: Stress-aware geometry action handlers ───────────────────────────

def _apply_reinforce_stress_hotspot(d: dict, p: dict) -> tuple[dict, str]:
    """
    Paper 4 (v2 — soft seed): Warm-start the optimizer with elevated density
    at the stress hotspot instead of locking it as a passive solid.

    The seed element gets rho_init=rho_seed (default 0.85) on the first OC
    iteration, then SIMP can freely redistribute. This avoids the compliance
    penalty of frozen passive-solid regions while still biasing the optimizer
    toward reinforcing the hotspot.

    If volfrac < 0.30, also compounds a small change_volfrac (+0.06) to give
    the optimizer enough material budget to actually place the seed material
    without starving the rest of the structure.
    """
    cx = float(_clamp(p.get("cx", d["Lx"] / 2), 0, d["Lx"]))
    cy = float(_clamp(p.get("cy", d["Ly"] / 2), 0, d["Ly"]))
    r  = max(0.02, float(p.get("radius", 0.08)))
    rho_seed = float(p.get("rho_seed", 0.85))
    material_kind = os.environ.get("AUTOSIMP_SEED_KIND", "seed").strip().lower()
    if material_kind not in {"seed", "solid"}:
        material_kind = "seed"

    d = copy.deepcopy(d)
    if d.get("Lz", 0.0) and d.get("nelz", 0):
        cz = float(_clamp(p.get("cz", d["Lz"] / 2), 0, d["Lz"]))
        # Paper-v4 artifacts used circular regions extruded through depth for
        # 3D hotspot seeds. Keep that as the default reproduction path; an
        # explicit environment override can exercise spherical seeds outside
        # the reported benchmark.
        shape = os.environ.get("AUTOSIMP_3D_HOTSPOT_SHAPE", "cylinder").strip().lower()
        if shape == "sphere":
            region = {
                "type": "sphere", "cx": cx, "cy": cy, "cz": cz,
                "radius": r, "kind": material_kind,
            }
            loc_msg = f"({cx:.3f},{cy:.3f},{cz:.3f})"
            shape_msg = "spherical"
        else:
            region = {
                "type": "circle", "cx": cx, "cy": cy,
                "radius": r, "kind": material_kind,
            }
            loc_msg = f"({cx:.3f},{cy:.3f})"
            shape_msg = "extruded circular"
        if material_kind == "seed":
            region["rho_seed"] = rho_seed
        d.setdefault("passive_regions", []).append(region)
        if material_kind == "solid":
            msg = (f"Passive-solid 3D stress hotspot at {loc_msg} "
                   f"as a {shape_msg} region, r={r:.3f} "
                   f"(frozen and charged to the volume budget).")
        else:
            msg = (f"Soft-seeded 3D stress hotspot at {loc_msg} "
                   f"as a {shape_msg} region, r={r:.3f} "
                   f"rho_seed={rho_seed:.2f} (SIMP can redistribute freely).")
    else:
        region = {
            "type": "circle", "cx": cx, "cy": cy,
            "radius": r, "kind": material_kind,
        }
        if material_kind == "seed":
            region["rho_seed"] = rho_seed
        d.setdefault("passive_regions", []).append(region)
        if material_kind == "solid":
            msg = (f"Passive-solid stress hotspot at ({cx:.3f},{cy:.3f}) "
                   f"r={r:.3f} (frozen and charged to the volume budget).")
        else:
            msg = (f"Soft-seeded stress hotspot at ({cx:.3f},{cy:.3f}) "
                   f"r={r:.3f} rho_seed={rho_seed:.2f} (SIMP can redistribute freely).")

    # Safety compound: if volfrac is tight, add a little material budget
    current_vf = d.get("volfrac", 0.5)
    if current_vf < 0.30 and not _fixed_volume_enabled():
        old_vf = current_vf
        d["volfrac"] = round(min(0.99, current_vf + 0.06), 4)
        msg += f" Auto-compounded volfrac {old_vf:.2f}→{d['volfrac']:.2f} (budget too tight)."

    return d, msg


def _apply_redistribute_material(d: dict, p: dict) -> tuple[dict, str]:
    """
    Paper 4 (v2): Move material from a low-stress region to a high-stress region.

    Adds a circular void at (from_cx, from_cy) — the blue low-stress zone —
    and a soft seed at (to_cx, to_cy) — the red high-stress zone.
    The void removes material; the seed biases the optimizer to place it at
    the target location. Net material budget change ≈ 0.
    """
    r = max(0.02, float(p.get("radius", 0.08)))

    from_cx = float(_clamp(p.get("from_cx", 0.0),       0, d["Lx"]))
    from_cy = float(_clamp(p.get("from_cy", d["Ly"]/2), 0, d["Ly"]))
    to_cx   = float(_clamp(p.get("to_cx",   d["Lx"]/2), 0, d["Lx"]))
    to_cy   = float(_clamp(p.get("to_cy",   d["Ly"]/2), 0, d["Ly"]))
    rho_seed = float(p.get("rho_seed", 0.85))
    material_kind = os.environ.get("AUTOSIMP_SEED_KIND", "seed").strip().lower()
    if material_kind not in {"seed", "solid"}:
        material_kind = "seed"

    d = copy.deepcopy(d)
    passive = d.setdefault("passive_regions", [])

    # Void at low-stress source
    passive.append({
        "type": "circle", "cx": from_cx, "cy": from_cy,
        "radius": r, "kind": "void",
    })
    # Soft seed at high-stress target (not locked — SIMP decides final placement)
    target = {
        "type": "circle", "cx": to_cx, "cy": to_cy,
        "radius": r, "kind": material_kind,
    }
    if material_kind == "seed":
        target["rho_seed"] = rho_seed
    passive.append(target)

    if material_kind == "solid":
        return d, (
            f"Redistributed: void at ({from_cx:.3f},{from_cy:.3f}) r={r:.3f} "
            f"to passive solid at ({to_cx:.3f},{to_cy:.3f})."
        )

    return d, (
        f"Redistributed: void at ({from_cx:.3f},{from_cy:.3f}) r={r:.3f} "
        f"→ seed at ({to_cx:.3f},{to_cy:.3f}) rho_seed={rho_seed:.2f}."
    )


def _apply_widen_member(d: dict, p: dict) -> tuple[dict, str]:
    """
    Paper 4 (v2 — soft seed): Widen a thin structural member under high stress
    by soft-seeding density along its length.

    The spec schema only supports axis-aligned rectangles and circles as
    passive regions.  A rotated stripe along an arbitrary line cannot be
    expressed as a single axis-aligned rectangle without ballooning its
    bounding box — the old implementation did exactly that and for a
    diagonal line from (0.2,1.5) to (1.8,1.9) with dw=0.15 it produced a
    1.6×0.4 rectangle covering the entire top strip of the domain, which
    then silently clobbered any overlapping passive void.

    The fix: walk a chain of small circles of radius dw/2 along the member
    centreline, spaced at dw/2 so the union forms a continuous tube of
    thickness dw.  This represents the member accurately at any angle and
    never extends outside a dw/2 band around the line.
    """
    x0_m = float(_clamp(p.get("x0", 0),           0, d["Lx"]))
    y0_m = float(_clamp(p.get("y0", 0),           0, d["Ly"]))
    x1_m = float(_clamp(p.get("x1", d["Lx"]),     0, d["Lx"]))
    y1_m = float(_clamp(p.get("y1", d["Ly"] / 2), 0, d["Ly"]))
    dw   = max(0.02, float(p.get("width_increase", 0.05)))
    rho_seed = float(p.get("rho_seed", 0.80))
    material_kind = os.environ.get("AUTOSIMP_SEED_KIND", "seed").strip().lower()
    if material_kind not in {"seed", "solid"}:
        material_kind = "seed"

    dx = x1_m - x0_m
    dy = y1_m - y0_m
    length = math.sqrt(dx**2 + dy**2)
    if length < 1e-9:
        return d, "widen_member: degenerate member (zero length) — skipped."

    r = dw / 2.0                       # seed-circle radius
    step = max(r, 1e-6)                # 50% overlap between successive circles
    n_circles = max(2, int(math.ceil(length / step)) + 1)

    d = copy.deepcopy(d)
    passive = d.setdefault("passive_regions", [])

    for i in range(n_circles):
        t = i / (n_circles - 1)
        cx = x0_m + t * dx
        cy = y0_m + t * dy
        # No need to clamp the centre — the solver's rasteriser simply
        # intersects the circle with the domain; out-of-bounds parts are
        # ignored.  Clamping the centre distorts the stripe near borders.
        region = {
            "type": "circle",
            "cx": float(cx),
            "cy": float(cy),
            "radius": float(r),
            "kind": material_kind,
        }
        if material_kind == "seed":
            region["rho_seed"] = rho_seed
        passive.append(region)

    if material_kind == "solid":
        return d, (
            f"Passive-solid member ({x0_m:.3f},{y0_m:.3f}) to ({x1_m:.3f},{y1_m:.3f}) "
            f"as a chain of {n_circles} circles (r={r:.3f})."
        )

    return d, (
        f"Soft-seeded member ({x0_m:.3f},{y0_m:.3f})→({x1_m:.3f},{y1_m:.3f}) "
        f"as a chain of {n_circles} circles (r={r:.3f}), rho_seed={rho_seed:.2f}."
    )


# Dispatch table
_HANDLERS = {
    "move_load":              _apply_move_load,
    "change_volfrac":         _apply_change_volfrac,
    "add_void_region":        _apply_add_void_region,
    "add_solid_region":       _apply_add_solid_region,
    "change_load_magnitude":  _apply_change_load_magnitude,
    "change_mesh_resolution": _apply_change_mesh_resolution,
    "add_support":            _apply_add_support,
    "remove_support":         _apply_remove_support,
    "change_support_type":    _apply_change_support_type,
    "add_load":               _apply_add_load,
    "increase_max_iter":      _apply_increase_max_iter,
    "change_filter_radius":   _apply_change_filter_radius,
    "change_penalization":    _apply_change_penalization,
    # Paper 4: stress-aware geometry actions
    "reinforce_stress_hotspot": _apply_reinforce_stress_hotspot,
    "redistribute_material":    _apply_redistribute_material,
    "widen_member":             _apply_widen_member,
}


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


# ─────────────────────────────────────────────────────────────────────────────
# Core modifier
# ─────────────────────────────────────────────────────────────────────────────

def _apply_suggestion(
    spec_dict: dict,
    suggestion: ModificationSuggestion,
    interpretation: InterpretationResult,
    model: str,
    api_key: Optional[str],
    verbose: bool,
) -> tuple[dict, str, bool, Optional[str]]:
    """
    Apply a single suggestion. Returns (new_spec_dict, explanation, llm_used, error).
    Tries deterministic handler first; falls back to LLM if handler missing.
    """
    action = suggestion.action
    params = suggestion.params

    handler = _HANDLERS.get(action)
    if handler is not None:
        new_dict, explanation = handler(spec_dict, params)
        return new_dict, explanation, False, None

    # Unknown action — try LLM
    if not api_key:
        return spec_dict, f"Unknown action '{action}' and no API key.", False, \
               f"Unknown action: {action}"

    context = (
        f"Topology: {interpretation.topology_description}\n"
        f"Assessment: {interpretation.structural_assessment}"
    )
    parsed, err = _call_gemini_modifier(
        spec_dict, suggestion, context, model, api_key)
    if err or parsed is None:
        return spec_dict, f"LLM modifier failed: {err}", True, err
    return parsed, f"LLM applied action '{action}'.", True, None


def modify(
    spec: ProblemSpec,
    interpretation: InterpretationResult,
    suggestion_index: int = 0,
    model: str = "gemini-2.0-flash-lite",
    api_key: Optional[str] = None,
    verbose: bool = False,
    fixed_volume: bool = False,
) -> ModificationResult:
    """
    Apply a single suggestion (by index in interpretation.modification_suggestions)
    to the spec and return the modified spec.

    Parameters
    ----------
    spec : ProblemSpec
        Current problem specification (not mutated).
    interpretation : InterpretationResult
        Output of interpreter_agent.interpret().
    suggestion_index : int
        Which suggestion to apply (0 = highest priority).
    model : str
        Gemini model for LLM fallback.
    api_key : str or None
        Gemini API key.
    verbose : bool

    Returns
    -------
    ModificationResult
    """
    suggestions = [
        s for s in interpretation.modification_suggestions
        if not (fixed_volume and s.action == "change_volfrac")
    ]
    if not suggestions:
        return ModificationResult(
            new_spec=spec,
            applied_action="none",
            applied_params={},
            explanation="No modification suggestions available.",
            validation_errors=[],
            llm_used=False,
            error=None,
        )

    if suggestion_index >= len(suggestions):
        suggestion_index = 0

    suggestion = suggestions[suggestion_index]
    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()

    if verbose:
        print(f"[Modifier] Applying action='{suggestion.action}' "
              f"priority={suggestion.priority}")
        print(f"[Modifier] Params: {suggestion.params}")
        print(f"[Modifier] Rationale: {suggestion.rationale}")

    spec_dict = spec.to_dict()
    new_dict, explanation, llm_used, err = _apply_suggestion(
        spec_dict, suggestion, interpretation, model, key, verbose)

    # Build ProblemSpec and validate
    try:
        new_spec = ProblemSpec.from_dict(new_dict)
        validation_errors = new_spec.validate()
    except Exception as e:
        validation_errors = [f"ProblemSpec construction failed: {e}"]
        new_spec = spec  # fall back to original

    if verbose:
        status = "valid" if not validation_errors else f"{len(validation_errors)} errors"
        print(f"[Modifier] Result: {status}")
        print(f"[Modifier] {explanation}")

    return ModificationResult(
        new_spec=new_spec,
        applied_action=suggestion.action,
        applied_params=suggestion.params,
        explanation=explanation,
        validation_errors=validation_errors,
        llm_used=llm_used,
        error=err,
    )


def modify_top_n(
    spec: ProblemSpec,
    interpretation: InterpretationResult,
    n: int = 3,
    model: str = "gemini-2.0-flash-lite",
    api_key: Optional[str] = None,
    verbose: bool = False,
    fixed_volume: bool = False,
) -> ModificationResult:
    """
    Try applying suggestions in priority order. Return the first that produces
    a valid ProblemSpec.

    After applying the primary suggestion, attempt to compound compatible
    secondary actions. Compatible means: the actions are orthogonal (e.g.
    change_volfrac + increase_max_iter + change_filter_radius can all be
    applied to the same spec without conflict). This addresses the failure
    mode where problems need compound fixes (e.g., both thicker members
    AND more iterations) but only get one per step.
    """
    suggestions = [
        s for s in interpretation.modification_suggestions
        if not (fixed_volume and s.action == "change_volfrac")
    ]
    if not suggestions:
        return modify(spec, interpretation, 0, model, api_key, verbose,
                      fixed_volume=fixed_volume)

    # Orthogonal action groups: actions within different groups can compound
    _COMPOUND_GROUPS = {
        "geometry": {"move_load", "add_void_region", "add_solid_region",
                     "add_support", "remove_support", "change_support_type",
                     "add_load", "change_load_magnitude",
                     # Paper 4
                     "reinforce_stress_hotspot", "redistribute_material",
                     "widen_member"},
        "material": {"change_volfrac"},
        "solver":   {"increase_max_iter", "change_penalization"},
        "filter":   {"change_filter_radius"},
        "mesh":     {"change_mesh_resolution"},
    }

    def _get_group(action: str) -> str:
        for group, actions in _COMPOUND_GROUPS.items():
            if action in actions:
                return group
        return action  # unique group per unknown action

    # Find first valid primary suggestion
    first_result = None
    primary_idx = None
    for i in range(min(n, len(suggestions))):
        result = modify(spec, interpretation, i, model, api_key, verbose,
                        fixed_volume=fixed_volume)
        if first_result is None:
            first_result = result
        if result.is_valid:
            primary_idx = i
            break

    if primary_idx is None:
        if verbose:
            print(f"[Modifier] No valid suggestion found in top-{n}; returning first.")
        return first_result

    primary_result = first_result if primary_idx == 0 else result
    primary_action = primary_result.applied_action
    primary_group = _get_group(primary_action)

    # Try compounding compatible secondary actions
    compounded_spec = primary_result.new_spec
    compounded_actions = [primary_action]
    compounded_explanations = [primary_result.explanation]

    for j in range(min(n, len(suggestions))):
        if j == primary_idx:
            continue
        secondary = suggestions[j]
        secondary_group = _get_group(secondary.action)

        # Only compound if different orthogonal group
        if secondary_group == primary_group:
            continue
        if secondary_group in [_get_group(a) for a in compounded_actions]:
            continue

        # Try applying secondary to already-modified spec
        secondary_dict = compounded_spec.to_dict()
        handler = _HANDLERS.get(secondary.action)
        if handler is None:
            continue

        try:
            new_dict, explanation = handler(secondary_dict, secondary.params)
            new_spec = ProblemSpec.from_dict(new_dict)
            errors = new_spec.validate()
            if not errors:
                compounded_spec = new_spec
                compounded_actions.append(secondary.action)
                compounded_explanations.append(explanation)
                if verbose:
                    print(f"[Modifier] Compounded: {secondary.action} — {explanation}")
        except Exception:
            pass  # skip failed secondary, keep primary

    if len(compounded_actions) > 1:
        return ModificationResult(
            new_spec=compounded_spec,
            applied_action="+".join(compounded_actions),
            applied_params=primary_result.applied_params,
            explanation=" | ".join(compounded_explanations),
            validation_errors=[],
            llm_used=primary_result.llm_used,
            error=None,
        )

    return primary_result


# ─────────────────────────────────────────────────────────────────────────────
# Diff utility (for logging / paper)
# ─────────────────────────────────────────────────────────────────────────────

def spec_diff(old: ProblemSpec, new: ProblemSpec) -> dict:
    """
    Return a human-readable dict of what changed between two specs.
    Useful for logging each design iteration in the paper's iteration trace.
    """
    od, nd = old.to_dict(), new.to_dict()
    diff = {}

    scalar_fields = ["Lx", "Ly", "Lz", "nelx", "nely", "nelz",
                      "E", "nu", "volfrac", "max_iter", "rmin", "penalization"]
    for f in scalar_fields:
        if od.get(f) != nd.get(f):
            diff[f] = {"before": od.get(f), "after": nd.get(f)}

    for list_field in ["supports", "loads", "passive_regions"]:
        old_len = len(od.get(list_field, []))
        new_len = len(nd.get(list_field, []))
        if old_len != new_len:
            diff[list_field] = {"before_count": old_len, "after_count": new_len}
        elif od.get(list_field) != nd.get(list_field):
            diff[list_field] = {"changed": True,
                                 "before": od.get(list_field),
                                 "after": nd.get(list_field)}

    return diff


# ─────────────────────────────────────────────────────────────────────────────
# CLI quick test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from interpreter_agent import (
        InterpretationResult, ModificationSuggestion, interpret
    )
    from problem_spec import EdgeSupport, PointLoad

    # Build a fake InterpretationResult
    fake_interp = InterpretationResult(
        topology_description="Diagonal strut with floating island near center.",
        structural_assessment="Load path is clear but connectivity fails.",
        failed_checks=["check_connectivity"],
        compliance_ratio=1.14,
        is_converged=False,
        modification_suggestions=[
            ModificationSuggestion(
                action="add_solid_region",
                rationale="Bridge the floating island to the main structure.",
                priority=1,
                params={"x0": 0.9, "y0": 0.4, "x1": 1.1, "y1": 0.6},
            ),
            ModificationSuggestion(
                action="increase_max_iter",
                rationale="Compliance ratio 1.14 — solver degraded slightly.",
                priority=2,
                params={"additional_iters": 60},
            ),
        ],
        should_continue=True,
        stopping_reason=None,
        llm_used=False,
        error=None,
        raw_llm_response=None,
    )

    spec = ProblemSpec(
        Lx=2.0, Ly=1.0, nelx=60, nely=30, volfrac=0.5,
        supports=[EdgeSupport(edge="left", constraint="fixed")],
        loads=[PointLoad(x=2.0, y=0.5, fy=-1.0)],
    )

    print("=== Test: apply top suggestion ===")
    result = modify(spec, fake_interp, verbose=True)
    print(f"\nAction:  {result.applied_action}")
    print(f"Explain: {result.explanation}")
    print(f"Valid:   {result.is_valid}")
    print(f"Errors:  {result.validation_errors}")
    print(f"\nDiff:")
    import json
    print(json.dumps(spec_diff(spec, result.new_spec), indent=2))

    print("\n=== Test: apply_top_n ===")
    result2 = modify_top_n(spec, fake_interp, n=2, verbose=True)
    print(f"Applied: {result2.applied_action}, valid={result2.is_valid}")
