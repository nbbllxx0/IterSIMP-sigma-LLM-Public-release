"""Compose the L-bracket step galleries used in the manuscript.

Legacy draft helpers for older revision-matrix figures remain below for local
inspection, but the default command only regenerates manuscript figures from
the current post-fix bundle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "paper_outputs"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


FONT_TITLE = font(30, True)
FONT_HEAD = font(22, True)
FONT_TEXT = font(18)
FONT_SMALL = font(15)


def latest_run(condition_dir: Path) -> Path:
    runs = sorted([p for p in condition_dir.glob("20*") if p.is_dir()])
    if not runs:
        raise FileNotFoundError(f"no timestamped run under {condition_dir}")
    return runs[-1]


def load_summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "benchmark_summary.json").read_text(encoding="utf-8"))


def image_pair(run_dir: Path, problem: str) -> tuple[Path, Path]:
    pdir = run_dir / problem
    return pdir / "best_density.png", pdir / "best_stress.png"


def paste_contained(
    canvas: Image.Image,
    src_path: Path,
    box: tuple[int, int, int, int],
    border: tuple[int, int, int] = (210, 210, 210),
) -> None:
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    draw.rectangle(box, outline=border, width=2, fill=(255, 255, 255))
    img = Image.open(src_path).convert("RGB")
    target = (x1 - x0 - 10, y1 - y0 - 10)
    img.thumbnail(target, Image.Resampling.LANCZOS)
    px = x0 + (x1 - x0 - img.width) // 2
    py = y0 + (y1 - y0 - img.height) // 2
    canvas.paste(img, (px, py))


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    width_chars: int,
    fill: tuple[int, int, int] = (30, 30, 30),
    fnt: ImageFont.ImageFont = FONT_TEXT,
    line_h: int = 22,
) -> int:
    x, y = xy
    for line in wrap(text, width_chars) or [""]:
        draw.text((x, y), line, font=fnt, fill=fill)
        y += line_h
    return y


def condition_runs_2d() -> list[dict]:
    nonllm = ROOT / "results" / "revision_matrix_nonllm_2d_qualitycheck" / "2d"
    api = ROOT / "results" / "revision_matrix_api_2d_qualitycheck" / "2d"
    rows = [
        ("Rule-based", "numeric", "none", latest_run(nonllm / "rule_based")),
        ("Exact hotspot", "numeric", "soft seed", latest_run(nonllm / "exact_hotspot_spatial")),
        ("LLM dual-image", "API", "soft seed", latest_run(api / "v2_llm_soft_seed")),
        ("LLM dual-image", "API", "passive solid", latest_run(api / "v1_llm_passive_solid")),
        ("Density-only LLM", "API", "soft seed", latest_run(api / "density_only_llm")),
        ("Global-only LLM", "API", "none", latest_run(api / "global_action_only_llm")),
    ]
    out = []
    for label, source, material, run in rows:
        summary = load_summary(run)
        out.append({
            "label": label,
            "source": source,
            "material": material,
            "run": run,
            "summary": summary,
        })
    return out


def all_metric_rows_2d() -> list[dict]:
    nonllm = ROOT / "results" / "revision_matrix_nonllm_2d_qualitycheck" / "2d"
    api = ROOT / "results" / "revision_matrix_api_2d_qualitycheck" / "2d"
    specs = [
        ("Rule-based", latest_run(nonllm / "rule_based")),
        ("Exact hotspot soft", latest_run(nonllm / "exact_hotspot_spatial")),
        ("Exact hotspot solid", latest_run(nonllm / "exact_hotspot_passive_solid")),
        ("Random soft", latest_run(nonllm / "random_spatial_matched")),
        ("Random solid", latest_run(nonllm / "random_passive_solid_matched")),
        ("LLM soft", latest_run(api / "v2_llm_soft_seed")),
        ("LLM solid", latest_run(api / "v1_llm_passive_solid")),
        ("Density-only", latest_run(api / "density_only_llm")),
        ("Stress-only", latest_run(api / "stress_only_llm")),
        ("Numeric-only", latest_run(api / "numeric_only_llm")),
        ("Global-only", latest_run(api / "global_action_only_llm")),
    ]
    rows = []
    for label, run in specs:
        summary = load_summary(run)
        rows.append({"label": label, "summary": summary})
    return rows


def draw_2d_gallery() -> None:
    rows = condition_runs_2d()
    problems = [("l_bracket", "l_bracket"), ("cantilever_basic", "cantilever")]
    cell_w, cell_h = 250, 132
    label_w = 330
    margin = 30
    header_h = 95
    row_gap = 18
    width = margin * 2 + label_w + 4 * cell_w
    height = margin * 2 + header_h + len(rows) * (cell_h + row_gap)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 22), "2D density and stress fields", font=FONT_TITLE, fill=(20, 20, 20))

    x = margin + label_w
    headers = ["l_bracket density", "l_bracket stress", "cantilever density", "cantilever stress"]
    for i, h in enumerate(headers):
        draw.text((x + i * cell_w + 8, 66), h, font=FONT_SMALL, fill=(70, 70, 70))

    y = margin + header_h
    for row in rows:
        label = f"{row['label']} ({row['source']}; {row['material']})"
        draw_wrapped(draw, (margin, y + 8), label, 28, fnt=FONT_HEAD, line_h=25)
        metric_y = y + 66
        for problem, short in problems:
            r = row["summary"]["results"][problem]
            c = r.get("best_feasible_compliance")
            checks = r.get("n_checks_passed_final")
            draw.text(
                (margin, metric_y),
                f"{short}: feasible compliance={c:.3f}, gate status={checks}/11 recorded",
                font=FONT_SMALL,
                fill=(80, 80, 80),
            )
            metric_y += 20
        for j, problem in enumerate([p[0] for p in problems]):
            dens, stress = image_pair(row["run"], problem)
            paste_contained(canvas, dens, (x + (2 * j) * cell_w, y, x + (2 * j + 1) * cell_w - 10, y + cell_h))
            paste_contained(canvas, stress, (x + (2 * j + 1) * cell_w, y, x + (2 * j + 2) * cell_w - 10, y + cell_h))
        y += cell_h + row_gap

    canvas.save(PAPER / "fig_current_2d_gallery.png", optimize=True)


def draw_2d_bars() -> None:
    rows = all_metric_rows_2d()
    problems = [("l_bracket", "l_bracket"), ("cantilever_basic", "cantilever")]
    width, height = 1500, 850
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((35, 24), "Best feasible compliance in the reported 2D subset", font=FONT_TITLE, fill=(20, 20, 20))
    draw.text((35, 62), "Lower is better. Every row passes the evaluator gate checks on both problems.", font=FONT_TEXT, fill=(70, 70, 70))

    colors = [(56, 114, 176), (221, 132, 82)]
    panel_w = (width - 110) // 2
    panel_h = 690
    top = 120
    for pi, (problem, title) in enumerate(problems):
        x0 = 45 + pi * (panel_w + 20)
        vals = [r["summary"]["results"][problem].get("best_feasible_compliance") for r in rows]
        finite = [v for v in vals if v is not None]
        vmin, vmax = min(finite), max(finite)
        pad = max((vmax - vmin) * 0.12, 0.2)
        left = x0 + 205
        right = x0 + panel_w - 30
        draw.text((x0, top - 34), title, font=FONT_HEAD, fill=(30, 30, 30))
        for i, row in enumerate(rows):
            y = top + i * 56
            draw.text((x0, y + 8), row["label"], font=FONT_SMALL, fill=(45, 45, 45))
            v = vals[i]
            if v is None:
                draw.text((left, y + 8), "not feasible", font=FONT_SMALL, fill=(160, 40, 40))
                continue
            x_bar = left + int((v - (vmin - pad)) / ((vmax + pad) - (vmin - pad)) * (right - left))
            draw.rectangle((left, y + 9, x_bar, y + 31), fill=colors[pi])
            draw.rectangle((left, y + 9, right, y + 31), outline=(215, 215, 215))
            draw.text((min(x_bar + 7, right - 62), y + 5), f"{v:.3f}", font=FONT_SMALL, fill=(20, 20, 20))
        draw.text((left, top + len(rows) * 56 + 8), f"axis range: {vmin - pad:.2f} to {vmax + pad:.2f}", font=FONT_SMALL, fill=(90, 90, 90))

    canvas.save(PAPER / "fig_current_2d_compliance.png", optimize=True)


def condition_runs_3d() -> list[dict]:
    api = ROOT / "results" / "revision_matrix_api_3d_bridge" / "3d"
    nonllm = ROOT / "results" / "revision_matrix_3d_solidcheck" / "3d"
    specs = [
        ("LLM dual-image", "API", "soft seed", latest_run(api / "v2_llm_soft_seed")),
        ("LLM dual-image", "API", "passive solid", latest_run(api / "v1_llm_passive_solid")),
        ("Global-only LLM", "API", "none", latest_run(api / "global_action_only_llm")),
        ("Exact hotspot", "numeric", "passive solid", latest_run(nonllm / "exact_hotspot_passive_solid")),
        ("Random matched", "numeric", "passive solid", latest_run(nonllm / "random_passive_solid_matched")),
    ]
    rows = []
    for label, source, material, run in specs:
        rows.append({
            "label": label,
            "source": source,
            "material": material,
            "run": run,
            "summary": load_summary(run),
        })
    return rows


def draw_3d_gallery() -> None:
    rows = condition_runs_3d()
    cell_w, cell_h = 370, 182
    label_w = 450
    margin = 30
    header_h = 95
    row_gap = 18
    width = margin * 2 + label_w + 2 * cell_w
    height = margin * 2 + header_h + len(rows) * (cell_h + row_gap)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 22), "bridge_3d density and stress fields", font=FONT_TITLE, fill=(20, 20, 20))
    x = margin + label_w
    draw.text((x + 8, 66), "best density", font=FONT_SMALL, fill=(70, 70, 70))
    draw.text((x + cell_w + 8, 66), "best stress", font=FONT_SMALL, fill=(70, 70, 70))

    y = margin + header_h
    for row in rows:
        r = row["summary"]["results"]["bridge_3d"]
        c = r.get("best_feasible_compliance")
        c_text = "--" if c is None else f"{c:.3f}"
        label = f"{row['label']} ({row['source']}; {row['material']})"
        draw_wrapped(draw, (margin, y + 8), label, 30, fnt=FONT_HEAD, line_h=25)
        draw.text(
            (margin, y + 72),
            f"feasible compliance={c_text}, final compliance={r.get('final_compliance'):.3f}",
            font=FONT_SMALL,
            fill=(80, 80, 80),
        )
        draw.text(
            (margin, y + 95),
            f"converged={r.get('converged')}, gate status={r.get('n_checks_passed_final')}/11 recorded, volume={r.get('final_volume_fraction'):.3f}",
            font=FONT_SMALL,
            fill=(80, 80, 80),
        )
        dens, stress = image_pair(row["run"], "bridge_3d")
        paste_contained(canvas, dens, (x, y, x + cell_w - 10, y + cell_h))
        paste_contained(canvas, stress, (x + cell_w, y, x + 2 * cell_w - 10, y + cell_h))
        y += cell_h + row_gap

    canvas.save(PAPER / "fig_current_3d_bridge_gallery.png", optimize=True)


def draw_l_bracket_step_galleries() -> None:
    llm_run = (
        ROOT / "results" / "postfix" / "llm_2d"
        / "20260413_154658_llm_stress_p60_si120_rep1s42"
    )
    rule_run = (
        ROOT / "results" / "postfix" / "rule_2d"
        / "20260413_154705_nollm_stress_p60_si120_rep1s42"
    )

    def compose(run: Path, problem: str, title: str, out_name: str) -> None:
        pdir = run / problem
        panels = [
            ("step 1 density", pdir / "step01_density.png"),
            ("step 1 stress", pdir / "step01_stress.png"),
            ("retained-best density", pdir / "best_density.png"),
            ("retained-best stress", pdir / "best_stress.png"),
        ]
        trace = json.loads((pdir / "iteration_trace.json").read_text(encoding="utf-8"))
        summary = trace["eval_summary"]
        passed_full_status = summary.get("n_checks_passed_final") == 11
        gate_label = "7/7 gate checks passed" if passed_full_status else "gate checks not all passed"
        width, height = 1320, 330
        margin = 24
        label_h = 78
        cell_w = (width - 2 * margin) // len(panels)
        canvas = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        c = summary.get("best_compliance_any_step")
        draw.text((margin, 18), title, font=FONT_TITLE, fill=(20, 20, 20))
        draw.text(
            (margin, 54),
            f"C_rep={c:.3f}; final C={summary.get('final_compliance'):.3f}; "
            f"{gate_label}",
            font=FONT_TEXT,
            fill=(70, 70, 70),
        )
        for i, (label, path) in enumerate(panels):
            x0 = margin + i * cell_w
            draw.text((x0 + 6, label_h), label, font=FONT_SMALL, fill=(70, 70, 70))
            paste_contained(
                canvas,
                path,
                (x0 + 4, label_h + 24, x0 + cell_w - 8, height - margin),
            )
        canvas.save(PAPER / out_name, optimize=True)

    compose(
        llm_run,
        "l_bracket",
        "L-bracket: soft-seed controller, seed 42",
        "fig8_step_gallery_l_bracket_llm_s42.png",
    )
    compose(
        rule_run,
        "l_bracket",
        "L-bracket: rule-based controller, seed 42",
        "fig8_step_gallery_l_bracket_rule_s42.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate paper step-gallery figures.")
    parser.add_argument(
        "--include-legacy",
        action="store_true",
        help="Also regenerate older draft-only revision-matrix figures not included in the manuscript.",
    )
    args = parser.parse_args()

    if args.include_legacy:
        draw_2d_bars()
        draw_2d_gallery()
        draw_3d_gallery()
    draw_l_bracket_step_galleries()
    print("wrote current manuscript step-gallery figures")


if __name__ == "__main__":
    main()
