# IterSIMP-sigma Code Release

This repository is the code release for:

**IterSIMP-sigma: Evaluating LLM-Assisted Spatial Interventions in
Stress-Aware Topology Optimization**

Paper:

- arXiv: <https://arxiv.org/abs/2605.19110>
- DOI: <https://doi.org/10.48550/arXiv.2605.19110>

Repository:
<https://github.com/nbbllxx0/IterSIMP-sigma-LLM-Assisted-Spatial-Interventions-for-Stress-Aware-Topology-Optimization>

Release status: public code release synchronized with the arXiv v1 preprint. It includes the solver, benchmark
definitions, controller implementations, baseline interpreters, full
experiment-suite orchestrator, figure-generation scripts, smoke tests, compact
paper-reference summaries, and a comprehensive README for reproducing and
extending the full experiment implementation. It does not include private API
credentials, the full raw experiment output tree, or a separate supporting-data
bundle.

The local upload archive is `git_release_20260501_submission.zip`. Reuse terms
are stated in `LICENSE`.

## Citation

If this release is useful for your work, cite:

```bibtex
@misc{yang2026itersimpsigma,
  title        = {IterSIMP-{\sigma}: Evaluating LLM-Assisted Spatial Interventions in Stress-Aware Topology Optimization},
  author       = {Yang, Shaoliang and Wang, Jun and Wang, Yunsheng},
  year         = {2026},
  eprint       = {2605.19110},
  archivePrefix = {arXiv},
  primaryClass = {cs.CE},
  doi          = {10.48550/arXiv.2605.19110},
  url          = {https://arxiv.org/abs/2605.19110}
}
```

## Scope of This Release

This is the reader-facing code release for the arXiv preprint. The paper itself
is self-contained; this repository documents and reproduces the implementation,
benchmark runner, full experiment suite, figure-generation workflow, and compact
reported-result summaries. The full raw run archive and superseded local outputs are
intentionally excluded.

Included:

- Stress-gated benchmark runner: `run_benchmark.py`
- Full experiment-suite orchestrator: `run_revision_experiments.py`
- SIMP solver and finite-element utilities: `auto_simp.py`, `pub_simp_solver.py`,
  `gpu_solver.py`
- Controller components: `configurator_agent.py`, `interpreter_agent.py`,
  `modifier_agent.py`, `evaluator_agent.py`, `design_iterator.py`
- Baselines and ablations: rule-based, hotspot spatial, random spatial,
  passive-solid seed ablation, and LLM input ablations
- Fixed-volume execution mode for same-volume controller comparisons
- Decisive fixed-volume wrapper and analyzer for LLM-vs-hotspot-vs-rule
  feasible-primary scoring and full input-ablation summaries
- Spatial-action localization diagnostics and future-run LLM audit logging
- Figure and summary regeneration scripts
- Smoke tests under `tests/`
- Compact paper-reference artifacts under `paper_artifacts/`
- `environment.yml`, `COMPUTATIONAL_ENVIRONMENT.md`, and `LICENSE`

Not included:

- `.env.local`, `.gemini_key`, or any API key
- Raw hosted-model request/response payloads
- Full raw experiment output directories or local scratch archives
- Local cache folders, build folders, and historical backup folders

## Folder Layout

Path | Purpose
--- | ---
`run_benchmark.py` | Runs one benchmark suite, subset, sweep, or condition
`run_revision_experiments.py` | Builds and optionally executes the full experiment matrix
`run_fixed_volume_decisive_experiment.ps1`, `run_fixed_volume_decisive_experiment.cmd` | One-command fixed-volume 2D core run plus summary analysis
`resume_fixed_volume_decisive_experiment.ps1`, `resume_fixed_volume_decisive_experiment.cmd` | Resume an interrupted fixed-volume 2D full-suite run without redoing completed seeds or completed seed/problem folders
`recover_seed_benchmark_summary.py` | Rebuild a seed-level benchmark summary from completed per-problem `_observed_eval.json` files after an interrupted seed
`merge_condition_repeat_summary.py` | Merge complete per-seed benchmark summaries after a resumed condition
`analyze_fixed_volume_experiment.py` | Feasible-retained, feasible-final, volume, and localization summaries for fixed-volume result trees
`auto_simp.py`, `pub_simp_solver.py`, `gpu_solver.py` | SIMP and finite-element solver implementation
`problem_spec.py`, `bc_generator.py` | Benchmark definitions and boundary-condition construction
`configurator_agent.py`, `interpreter_agent.py`, `modifier_agent.py`, `evaluator_agent.py`, `design_iterator.py` | Controller pipeline
`pub_llm_agent.py`, `pub_baseline_controller.py` | Hosted-model and deterministic controller helpers
`regenerate_*.py`, `compose_*.py`, `generate_figures.py`, `make_current_figures.py` | Figure and summary regeneration scripts
`tests/test_smoke.py` | Small release-safe checks for imports, image encoding, and a tiny CPU solve
`paper_artifacts/` | Compact paper-reference summaries and selected rendered figure assets

Exact provider-level replay of the historical paper runs is not possible because
raw Google API payloads were not persisted. New API-backed runs write redacted
request records, rendered inputs, raw provider responses, parsed actions, token
metadata when returned by the provider, latency, solver summaries, and
applied/rejected action state.

## Reported-Result Source of Truth

The reported numerical claims are tied to curated summaries rather than to
workspace folder names:

Reader-facing item | Curated source | Notes
--- | --- | ---
Main 2D and 3D scalar tables | `paper_artifacts/final_table4_agg.json`; compact context in `paper_artifacts/canonical_run_config.json` | Retained-best compliance `C_rep`, not necessarily final-iterate compliance
Feasibility-conditioned re-score | `paper_artifacts/feasible_metrics_existing.json` and `paper_artifacts/feasible_metrics_table.tex` | Existing-trace audit only; infeasible traces are excluded from feasible metrics
Fixed-volume 2D attribution study | `paper_artifacts/fixed_volume_decisive_summary.json`, `paper_artifacts/fixed_volume_decisive_table.tex`, `paper_artifacts/fig_fixed_volume_feasible_ratios.png`, `paper_artifacts/fig_fixed_volume_localization.png` | Fixed-volume LLM/hotspot/rule/random/input-ablation comparison with completed-evaluation counts, missing-execution counts, and trace-available localization metrics
Passive-solid ablation table | `paper_artifacts/v1_ablation_agg.json` | Three-condition 2D ablation summary
Sensitivity analysis | `paper_artifacts/current_sensitivity_summary.json` | Calibration evidence only; the deterministic study uses the rule-based interpreter path
Statistical tests | `paper_artifacts/wilcoxon_summary.json` | Inputs and outputs for reported Wilcoxon values
Figure provenance and model/runtime notes | `paper_artifacts/reproducibility_manifest.txt` | Human-readable provenance notes for the code release
3D bridge validity audit | `paper_artifacts/reproducibility_manifest.txt` and manuscript appendix | Original `llm_3d` bridge summary had nonphysical retained compliance; reported row uses the validity-checked bridge rerun

The small files in `paper_artifacts/` are included for traceability. They are
not a raw data supplement and they are not a substitute for running the code.

## Requirements

Tested environment:

- Python 3.11
- NumPy 1.24.3
- SciPy 1.11.1
- Matplotlib 3.7.2
- Pillow 9.4.0
- pytest for smoke tests
- Numerical backend: OpenBLAS ILP64 as reported by `numpy.show_config()`
- TeX build environment for the source package: MiKTeX-pdfTeX 4.23 / MiKTeX 25.12

Install the CPU dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For conda-style setup, use:

```powershell
conda env create -f environment.yml
conda activate itersimp-sigma-release
```

Optional GPU path:

- `--gpu` attempts to patch the solver through `gpu_solver.py`.
- The GPU path requires a compatible NVIDIA GPU and a matching CuPy build.
- The reported timing path was CPU-only; use GPU results only after validating
  your local backend.

## API Key Configuration

API-backed LLM-controller conditions require a Gemini API key. Set one of:

```powershell
$env:GEMINI_API_KEY = "your-key"
```

or create a local untracked `.env.local` file:

```text
GEMINI_API_KEY=your-key
```

The release includes `.env.example` only. Do not commit `.env.local` or
`.gemini_key`.

Pinned model identifier used by the runner:

```text
gemini-3.1-flash-lite-preview
```

Because this is a hosted proprietary model, exact results can depend on the
provider continuing to serve the same model behavior behind the pinned
identifier.

## Quick Smoke Test

Run these commands before launching the full suite:

```powershell
python -m pytest
python run_benchmark.py --skip-3d --problems cantilever_basic --max-iters 1 --solver-iters 2 --no-llm --results-dir results/smoke_rule
```

For an API-backed smoke test:

```powershell
python run_benchmark.py --skip-3d --problems cantilever_basic --max-iters 1 --solver-iters 2 --interpreter-mode llm --require-llm-success --results-dir results/smoke_llm
```

## Single Benchmark Runner

`run_benchmark.py` runs one benchmark suite or subset and writes timestamped
outputs under the requested result directory.

Common commands:

```powershell
# All 16 two-dimensional problems, rule-based controller
python run_benchmark.py --stress --skip-3d --no-llm --interpreter-mode rule --repeat 3 --seeds 42 123 7 --results-dir results/rule_2d

# All 16 two-dimensional problems, LLM controller
python run_benchmark.py --stress --skip-3d --interpreter-mode llm --repeat 3 --seeds 42 123 7 --results-dir results/llm_2d

# Six three-dimensional problems, rule-based controller
python run_benchmark.py --stress --only-3d --no-llm --interpreter-mode rule --repeat 3 --seeds 42 123 7 --stress-calibration-dim 3d --results-dir results/rule_3d

# Six three-dimensional problems, LLM controller
python run_benchmark.py --stress --only-3d --interpreter-mode llm --repeat 3 --seeds 42 123 7 --stress-calibration-dim 3d --results-dir results/llm_3d

# Passive-solid seed ablation
python run_benchmark.py --stress --skip-3d --interpreter-mode llm --v1-ablation --repeat 3 --seeds 42 123 7 --results-dir results/v1_ablation

# Fixed-volume LLM, deterministic hotspot, random, and rule subset
python run_revision_experiments.py --suite 2d --conditions llm hotspot rule random --fixed-volume --repeat-2d 3 --seeds-2d 42 123 7 --stress-percentile-2d 50 --execute --results-dir results/fixed_volume_core

# Stress-threshold sweep
python run_benchmark.py --stress --sweep --skip-3d --interpreter-mode rule --no-llm --sweep-percentiles 40 45 50 55 60 70 --results-dir results/sweep_rule
```

Useful subset flags:

- `--skip-3d`: run the two-dimensional suite only
- `--only-3d`: run the three-dimensional suite only
- `--only-2d-iter`: run the thirteen 2D problems expected to require iteration
- `--only-control`: run the three 2D single-step controls
- `--problems NAME ...`: run named problems only

## Full Experiment Suite Implementation

`run_revision_experiments.py` is the release entry point for the full experiment
matrix. By default it writes a manifest and prints commands without executing
them. Add `--execute` to run.

Recommended execution order:

1. Install dependencies.
2. Run `python -m pytest`.
3. Generate a dry-run manifest for the intended suite.
4. Inspect `revision_experiment_manifest.json`.
5. Set `GEMINI_API_KEY` if running API-backed LLM conditions.
6. Re-run the same command with `--execute`.

Dry-run the core suite:

```powershell
python run_revision_experiments.py --suite all --results-dir results/revision_matrix
```

Run the core suite:

```powershell
python run_revision_experiments.py --suite all --execute --results-dir results/revision_matrix
```

Run the full condition set, including LLM input ablations:

```powershell
python run_revision_experiments.py --suite all --full --execute --results-dir results/revision_matrix_full
```

Run the full condition set plus stress-threshold sweeps:

```powershell
python run_revision_experiments.py --suite all --full --include-sweeps --execute --results-dir results/revision_matrix_full_sweeps
```

Default full-suite settings:

- 2D repeats: 10 seeds
- 3D repeats: 5 seeds
- Core conditions: LLM soft seed, LLM passive-solid ablation, rule-based,
  hotspot spatial baseline, random spatial baseline
- Full conditions additionally include hotspot passive-solid, random
  passive-solid, density-only LLM, stress-only LLM, numeric-only LLM, and
  global-action-only LLM
- Default stress calibration percentile: 60 for both 2D and 3D in the revision
  orchestrator

Dry-run job counts:

- Core `--suite all`: 10 jobs
- Full `--suite all --full`: 22 jobs
- Full plus sweeps `--suite all --full --include-sweeps`: 26 jobs

Large executions are CPU-heavy and API-backed conditions require provider
access. Use `--job-timeout-s` to bound each generated `run_benchmark.py` job and
`--problems NAME ...` to test a subset before launching the full matrix.
Use `--fixed-volume` when the comparison must hold the initial volume fraction
constant and disable controller volume-fraction target changes.
API-backed conditions receive `--require-llm-success` by default in the
revision orchestrator, so provider failures are recorded as failed jobs rather
than silently contaminating LLM evidence with fallback controller output. Use
`--allow-llm-fallback` only for debugging provider connectivity.

For the reviewer-requested decisive 2D comparison, run the bundled wrapper.
From PowerShell:

```powershell
.\run_fixed_volume_decisive_experiment.ps1 -ResultsDir results\fixed_volume_decisive_20260503 -Repeat 3 -Seeds 42,123,7
```

From Command Prompt:

```bat
run_fixed_volume_decisive_experiment.cmd -ResultsDir results\fixed_volume_decisive_20260503 -Repeat 3 -Seeds 42,123,7
```

Double-clicking `run_fixed_volume_decisive_experiment.cmd` now invokes the
resume workflow by default, so an interrupted full-suite run continues from
`results\fixed_volume_decisive_20260503_full` instead of starting over.

For the same run plus LLM input ablations:

```powershell
.\run_fixed_volume_decisive_experiment.ps1 -ResultsDir results\fixed_volume_decisive_20260503_full -Repeat 3 -Seeds 42,123,7 -FullAblations
```

Use `-DryRun` first if you want only the manifest and printed commands:

```bat
run_fixed_volume_decisive_experiment.cmd -DryRun -ResultsDir results\fixed_volume_decisive_20260503_full -Repeat 3 -Seeds 42,123,7 -FullAblations
```

The wrapper runs the fixed-volume 2D matrix and then calls:

```powershell
python analyze_fixed_volume_experiment.py --results-dir results\fixed_volume_decisive_20260503 --out-dir paper_v4
```

The analyzer writes a JSON summary, a LaTeX table, and two compact figures for
  feasible-primary ratios and spatial-localization diagnostics.

If the full-suite run is interrupted after some condition/repeat folders have
completed, resume it instead of starting over:

```bat
resume_fixed_volume_decisive_experiment.cmd
```

The resume wrapper reuses completed benchmark summaries under
`results\fixed_volume_decisive_20260503_full`. If an LLM seed was interrupted
before `benchmark_summary.json` was written, it scans completed
`_observed_eval.json` problem folders, runs only the remaining problems for that
seed, recovers the seed summary, merges the LLM repeat summary, then runs any
remaining conditions without repeat summaries. Use `-DryRun` to print the
planned resume steps.

To reproduce the three-seed reported comparison rather than the larger
revision matrix, use explicit repeat counts and seeds:

```powershell
python run_revision_experiments.py --suite all --conditions llm rule --repeat-2d 3 --repeat-3d 3 --seeds-2d 42 123 7 --seeds-3d 42 123 7 --stress-percentile-2d 50 --stress-percentile-3d 50 --execute --results-dir results/paper_scale
```

## Conditions and Labels

Reader-facing condition | Command condition | Description
--- | --- | ---
LLM soft-seed controller | `llm` | Hosted-model interpreter with soft seed regions
LLM passive-solid ablation | `v1` | Hosted-model interpreter with seed regions frozen as solid
Rule-based controller | `rule` | Deterministic non-LLM interpretation path
Hotspot spatial baseline | `hotspot` | Deterministic hotspot-based spatial action
Random spatial baseline | `random` | Random spatial action matched to the controller interface
Hotspot passive-solid baseline | `hotspot_solid` | Hotspot baseline with passive-solid seed treatment
Random passive-solid baseline | `random_solid` | Random baseline with passive-solid seed treatment
Density-only LLM ablation | `density` | LLM interpreter with density image input only
Stress-only LLM ablation | `stress` | LLM interpreter with stress image input only
Numeric-only LLM ablation | `numeric` | LLM interpreter with numeric summaries only
Global-action-only LLM ablation | `global` | LLM interpreter restricted to global actions

## Output Structure

Each benchmark writes a timestamped directory containing per-problem traces and
summary JSON files. Important generated files include:

- `benchmark_summary.json`: scalar summary for one run directory
- `repeat_summary.json`: aggregate summary across repeated seeds
- `calibration.json`: stress-threshold calibration settings
- `sweep_summary.json`: stress-threshold sweep summary
- `iteration_trace.json`: per-problem iteration-level controller and solver trace

Retained compliance values are selected-state values tracked by the benchmark
runner. They are not necessarily final-iterate values, and they are not
fixed-volume comparisons when the controller changes volume fraction. Check the
pass-count fields separately when feasibility matters.

## Regenerating Figures and Summaries

The figure scripts expect result directories with the same structure produced by
the benchmark runner. The small artifacts in `paper_artifacts/` document the
source-of-truth summaries used for the submitted paper figures, but the full raw
result directories are not bundled in this code release.

After producing result folders, update paths or pass `--results-dir` /
`--out-dir` where the script supports those options. By default, most scripts
write to a local `paper_v4/` folder; use `--out-dir paper_artifacts` only when
you intentionally want to refresh the compact release figures.

```powershell
python regenerate_fig2.py
python regenerate_fig3.py
python regenerate_sensitivity_postfix.py
python aggregate_v1_ablation.py
python regenerate_composite_postfix.py
```

## Paper-Support Artifacts

`paper_artifacts/` contains:

- `canonical_run_config.json`: reported model, seed, and summary pointers
- `fig_architecture.png`: supplied workflow schematic, not a numeric result
  panel generated from a result table
- `final_table4_agg.json`: main 2D and 3D scalar-table aggregate
- `feasible_metrics_existing.json`: feasible-retained and feasible-final
  re-score of existing 2D traces
- `feasible_metrics_table.tex`: LaTeX table generated from the feasible
  re-score
- `fixed_volume_decisive_summary.json`: fixed-volume LLM, deterministic
  hotspot, rule, random, and input-ablation attribution summary with completed,
  missing-execution, and trace-availability counts
- `fixed_volume_decisive_table.tex`: LaTeX table generated from the
  fixed-volume feasible-retained study
- `v1_ablation_agg.json`: passive-solid ablation aggregate
- `reproducibility_manifest.txt`: artifact and figure provenance notes
- `current_sensitivity_summary.json`: compact sensitivity summary
- `wilcoxon_summary.json`: statistical summary used by the paper
- Selected PNG figure assets generated from the local paper bundle, including
  the fixed-volume feasible-ratio and localization audit figures

These files are included for provenance and reviewer traceability. They are not
a raw data supplement and they are not a substitute for running the full
experiment suite.

## Limitations for Reproduction

- Hosted LLM behavior can drift if the provider changes the served model behind
  the pinned identifier.
- Raw Google API payloads from the historical paper runs were not persisted, so
  exact provider-level replay of those runs is unavailable.
- Full raw result directories are not bundled in this code release.
- Some historical local folder names in the original workspace were not
  release-quality identifiers; this release README uses reader-facing condition
  names and maps them to command conditions above.
- Large full-suite runs can take substantial CPU time. Start with smoke tests
  and dry-run manifests before executing the complete matrix.

For future audit-quality LLM reruns, keep the generated `llm_audit/<call-id>/`
folders alongside solver traces. They include rendered input images, redacted
request metadata, raw provider outputs, parsed JSON actions, token metadata when
available, latency, action history, and solver-state summaries. Redact
credentials before sharing logs.

## Recommended Verification Procedure

Before relying on a fresh checkout:

```powershell
python -m pytest
python run_revision_experiments.py --suite all --full --include-sweeps --results-dir results/release_dryrun
```

Inspect `results/release_dryrun/revision_experiment_manifest.json` before
launching the full run with `--execute`.

Before committing, also scan for credentials:

```powershell
Get-ChildItem -Recurse -File | Select-String -Pattern 'AIza[0-9A-Za-z_-]{20,}'
```

Expected result: no matches. The literal name `GEMINI_API_KEY` appears in the
README, `.env.example`, and sanitized loader by design; actual key material
must not appear.
