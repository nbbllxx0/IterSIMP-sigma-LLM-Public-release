# IterSIMP-sigma Code Release

This repository contains the reader-facing code release for:

**IterSIMP-sigma: Evaluating LLM-Assisted Spatial Interventions in
Stress-Aware Topology Optimization**

- arXiv: <https://arxiv.org/abs/2605.19110>
- DOI: <https://doi.org/10.48550/arXiv.2605.19110>
- Public repository: <https://github.com/nbbllxx0/IterSIMP-sigma-LLM-Assisted-Spatial-Interventions-for-Stress-Aware-Topology-Optimization>

This is a code-side release. It provides the solver, benchmark definitions,
controller implementations, experiment orchestration, analysis scripts, and
release-safe tests needed to rerun and extend the study. It intentionally does
not publish local raw result trees, manuscript build folders, private provenance
manifests, API logs from historical runs, or private credentials.

## Citation

If this repository is useful for your work, please cite the preprint:

```bibtex
@misc{yang2026itersimpsigma,
  title         = {IterSIMP-{\sigma}: Evaluating LLM-Assisted Spatial Interventions in Stress-Aware Topology Optimization},
  author        = {Yang, Shaoliang and Wang, Jun and Wang, Yunsheng},
  year          = {2026},
  eprint        = {2605.19110},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CE},
  doi           = {10.48550/arXiv.2605.19110},
  url           = {https://arxiv.org/abs/2605.19110}
}
```

## What Is Included

The repository is organized around reproducible execution rather than author
paper-building artifacts.

Path | Purpose
--- | ---
`run_benchmark.py` | Run one benchmark suite, subset, sweep, or condition
`run_revision_experiments.py` | Plan or execute the full experiment matrix
`run_fixed_volume_decisive_experiment.ps1`, `run_fixed_volume_decisive_experiment.cmd` | Run the fixed-volume 2D comparison and follow-up analysis
`resume_fixed_volume_decisive_experiment.ps1`, `resume_fixed_volume_decisive_experiment.cmd` | Resume an interrupted fixed-volume full-suite run
`recover_seed_benchmark_summary.py` | Rebuild a seed summary from completed per-problem outputs
`merge_condition_repeat_summary.py` | Merge completed seed summaries into a condition summary
`auto_simp.py`, `pub_simp_solver.py`, `gpu_solver.py` | SIMP and finite-element solver implementation
`problem_spec.py`, `bc_generator.py` | Benchmark definitions and boundary-condition construction
`configurator_agent.py`, `interpreter_agent.py`, `modifier_agent.py`, `evaluator_agent.py`, `design_iterator.py` | Controller pipeline
`pub_llm_agent.py`, `pub_baseline_controller.py` | Hosted-model and deterministic controller helpers
`analyze_fixed_volume_experiment.py` | Fixed-volume feasibility, volume, runtime, and localization summaries
`analyze_revision_metrics.py`, `aggregate_v1_ablation.py`, `cmame_stats.py`, `extract_results.py` | Analysis and statistics helpers
`regenerate_*.py`, `compose_*.py`, `generate_figures.py`, `make_current_figures.py` | Figure and summary regeneration scripts for newly generated results
`tests/` | Small release-safe smoke tests
`requirements.txt`, `environment.yml` | Dependency specifications
`COMPUTATIONAL_ENVIRONMENT.md` | Environment notes for the release verification
`LICENSE` | BSD 3-Clause code license

The repository does not include a general `results/` directory. Commands below
create their own result folders under paths you choose. One curated dataset is
included, described next.

## Revision Materials and the Grounding-Probe Archive

`revision_r1/` contains the scripts added for the first revision: the spatial
grounding probe and its analysis, the multi-model controller sweep runner, and
the resolution, cost, image-channel and worked-example analyses.

`data/grounding_probe/` contains the complete evidence behind the reported
grounding results:

- `fields/` — the rendered density and von Mises stress panels for all 16 2D
  benchmark problems, exactly as the controller presents them to the model,
  together with the numerical fields and the ground-truth hotspot table
- `audit/` — 960 per-call audit records, one per model call. Every record holds
  the redacted request, the rendered panels that condition supplied, the
  provider response and the latency. The **906** calls the provider completed
  also carry the served `modelVersion`, token counts by modality and the finish
  reason, and **887** of those returned a schema-valid answer. The remaining
  **42** were refused at the provider's rate limit before reaching the model, so
  they carry the request, the refusal and the latency but no model version or
  token counts
- `grounding_results.json` — the consolidated result table

The reported numbers can be regenerated from these records alone:

```bash
python revision_r1/analyze_grounding.py \
    --fields    data/grounding_probe/fields \
    --results   data/grounding_probe/grounding_results.json \
    --audit-dir data/grounding_probe/audit \
    --out       out/grounding
```

All 960 calls were completed by the provider. An earlier version of this
archive carried 42 calls refused with HTTP 429 against an account quota; those
calls have since been re-run and the archive is complete. Should a refusal ever
appear here it is recorded in full — code, `RESOURCE_EXHAUSTED` status and the
affected call — with only the provider's human-readable billing message
replaced by a redaction marker.

## What Is Excluded

The public repository intentionally excludes:

- API keys, `.env.local`, `.gemini_key`, shell history, and private config files
- Raw local result trees, scratch outputs, caches, and manuscript build folders
- PDF submission packages, TeX build intermediates, and local provenance dumps
- Any machine-local path that is not needed to run the code

Two exclusions from earlier releases no longer apply in full. The
grounding-probe archive above is included. Hosted-model request and response
payloads for the fixed-volume attribution study are retained by the authors and
available on request; they are not bundled here only because of size.

Generated `llm_audit/` folders from your own API-backed runs may contain
provider outputs and should be reviewed before sharing, even though the runner
avoids recording API keys.

## Requirements

The release was checked with Python 3.11 and these core packages:

- `numpy==1.24.3`
- `scipy==1.11.1`
- `matplotlib==3.7.2`
- `Pillow==9.4.0`
- `pytest`

Install with pip:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Or create the conda environment:

```powershell
conda env create -f environment.yml
conda activate itersimp-sigma-release
```

The reported timing path in the paper is CPU-only. The optional `--gpu` path
requires a compatible NVIDIA/CuPy environment and should be treated as a local
backend option, not as a reported timing configuration.

## API Key Setup

API-backed LLM-controller conditions require a Gemini API key. Use an
environment variable:

```powershell
$env:GEMINI_API_KEY = "your-key"
```

or create an untracked `.env.local` file in the repository root:

```text
GEMINI_API_KEY=your-key
```

The repository includes `.env.example` only. Do not commit `.env.local`,
`.gemini_key`, provider logs, or generated audit folders without reviewing them
for sensitive content.

The model identifier used by the runner is:

```text
gemini-3.1-flash-lite-preview
```

Hosted-model behavior can change if the provider changes the served model behind
the same identifier. This is not hypothetical: the endpoint that reported
`gemini-3.1-flash-lite-preview` in May 2026 reported `gemini-3.1-flash-lite`
when re-queried in July 2026.

Replay coverage differs by run block, and the statement below is scoped
accordingly:

- **2D controller-policy benchmark** — predates per-call audit logging. Raw
  provider payloads were not retained, so exact provider-level replay of that
  block is unavailable.
- **Grounding probe** — fully auditable and deterministically re-analyzable
  from retained records. The 960 per-call records under
  `data/grounding_probe/audit/` are in this repository, and
  `revision_r1/analyze_grounding.py` regenerates the reported numbers from them.
  This is not bit-exact hosted-model replay, which no retained archive can
  provide once the served weights behind an identifier change; it means every
  reported figure can be re-derived from the responses actually received.
- **Fixed-volume attribution study** — 956 per-call records were retained,
  including served `modelVersion`, token counts by modality and latency. They
  are held by the authors and available on request; they are not bundled here
  only because of size.

## License

The code in this repository is released under the BSD 3-Clause License; see
`LICENSE`. Separately shared data archives, if any are created later, should
state their own reuse terms and checksums.

## Quick Verification

Run the release-safe tests:

```powershell
python -m pytest -q
```

Run a tiny deterministic smoke benchmark:

```powershell
python run_benchmark.py --skip-3d --problems cantilever_basic --max-iters 1 --solver-iters 2 --no-llm --results-dir results/smoke_rule
```

Plan the full suite without executing it:

```powershell
python run_revision_experiments.py --suite all --full --include-sweeps --results-dir results/release_dryrun
```

Inspect `results/release_dryrun/revision_experiment_manifest.json` before
launching any long run.

## Single Benchmark Runner

`run_benchmark.py` executes one benchmark suite, subset, sweep, or condition and
writes timestamped outputs under the requested result directory.

Common examples:

```powershell
# Two-dimensional rule-based controller
python run_benchmark.py --stress --skip-3d --no-llm --interpreter-mode rule --repeat 3 --seeds 42 123 7 --results-dir results/rule_2d

# Two-dimensional LLM controller
python run_benchmark.py --stress --skip-3d --interpreter-mode llm --repeat 3 --seeds 42 123 7 --results-dir results/llm_2d

# Three-dimensional rule-based controller
python run_benchmark.py --stress --only-3d --no-llm --interpreter-mode rule --repeat 3 --seeds 42 123 7 --stress-calibration-dim 3d --results-dir results/rule_3d

# Three-dimensional LLM controller
python run_benchmark.py --stress --only-3d --interpreter-mode llm --repeat 3 --seeds 42 123 7 --stress-calibration-dim 3d --results-dir results/llm_3d

# Passive-solid seed ablation
python run_benchmark.py --stress --skip-3d --interpreter-mode llm --v1-ablation --repeat 3 --seeds 42 123 7 --results-dir results/v1_ablation

# Stress-threshold sweep
python run_benchmark.py --stress --sweep --skip-3d --interpreter-mode rule --no-llm --sweep-percentiles 40 45 50 55 60 70 --results-dir results/sweep_rule
```

Useful subset flags:

- `--skip-3d`: run the two-dimensional suite only
- `--only-3d`: run the three-dimensional suite only
- `--only-2d-iter`: run the two-dimensional problems expected to require iteration
- `--only-control`: run the two-dimensional single-step controls
- `--problems NAME ...`: run named problems only

## Full Experiment Orchestrator

`run_revision_experiments.py` is the main entry point for planning or executing
the experiment matrix. Without `--execute`, it writes a manifest and prints the
commands that would be run. Add `--execute` only after inspecting the manifest.

Recommended workflow:

1. Install dependencies.
2. Run `python -m pytest -q`.
3. Generate a dry-run manifest for the intended suite.
4. Inspect the generated manifest.
5. Set `GEMINI_API_KEY` if running API-backed conditions.
6. Re-run the same command with `--execute`.

Plan the core suite:

```powershell
python run_revision_experiments.py --suite all --results-dir results/revision_matrix
```

Execute the core suite:

```powershell
python run_revision_experiments.py --suite all --execute --results-dir results/revision_matrix
```

Execute the full condition set, including input ablations:

```powershell
python run_revision_experiments.py --suite all --full --execute --results-dir results/revision_matrix_full
```

Execute the full condition set plus stress-threshold sweeps:

```powershell
python run_revision_experiments.py --suite all --full --include-sweeps --execute --results-dir results/revision_matrix_full_sweeps
```

Default full-suite settings:

- 2D repeats: 10 seeds
- 3D repeats: 5 seeds
- Core conditions: LLM soft-seed controller, LLM passive-solid ablation,
  rule-based controller, hotspot spatial baseline, and random spatial baseline
- Full conditions additionally include hotspot passive-solid, random
  passive-solid, density-only LLM, stress-only LLM, numeric-only LLM, and
  global-action-only LLM
- Default stress calibration percentile in the orchestrator: 60 for both 2D and
  3D

Dry-run job counts:

- Core `--suite all`: 10 jobs
- Full `--suite all --full`: 22 jobs
- Full plus sweeps `--suite all --full --include-sweeps`: 26 jobs

API-backed conditions receive `--require-llm-success` by default in the
orchestrator. Provider failures are therefore recorded as failed jobs rather
than silently contaminating LLM evidence with fallback output. Use
`--allow-llm-fallback` only for provider-connectivity debugging.

## Fixed-Volume Comparison

The fixed-volume mode holds the initial volume fraction constant and disables
controller volume-fraction target changes. This is useful when comparing spatial
interventions without allowing one controller to change material volume.

PowerShell:

```powershell
.\run_fixed_volume_decisive_experiment.ps1 -ResultsDir results\fixed_volume_decisive -Repeat 3 -Seeds 42,123,7
```

Command Prompt:

```bat
run_fixed_volume_decisive_experiment.cmd -ResultsDir results\fixed_volume_decisive -Repeat 3 -Seeds 42,123,7
```

Run the same comparison with input ablations:

```powershell
.\run_fixed_volume_decisive_experiment.ps1 -ResultsDir results\fixed_volume_decisive_full -Repeat 3 -Seeds 42,123,7 -FullAblations
```

Use `-DryRun` first to write only the manifest and planned commands:

```bat
run_fixed_volume_decisive_experiment.cmd -DryRun -ResultsDir results\fixed_volume_decisive_full -Repeat 3 -Seeds 42,123,7 -FullAblations
```

If a full-suite run is interrupted, resume it instead of starting over:

```bat
resume_fixed_volume_decisive_experiment.cmd
```

The resume wrapper reuses completed benchmark summaries. If an LLM seed was
interrupted before `benchmark_summary.json` was written, it scans completed
per-problem `_observed_eval.json` folders, runs only remaining problems for that
seed, recovers the seed summary, and then merges the condition summary.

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

## Generated Output Structure

Each benchmark writes a timestamped directory containing per-problem traces and
summary files. Common generated files include:

- `benchmark_summary.json`: scalar summary for one run directory
- `repeat_summary.json`: aggregate summary across repeated seeds
- `calibration.json`: stress-threshold calibration settings
- `sweep_summary.json`: stress-threshold sweep summary
- `iteration_trace.json`: per-problem iteration-level controller and solver trace
- `llm_audit/<call-id>/`: future-run API audit material for hosted-model calls

Retained compliance values are selected-state values tracked by the benchmark
runner. They are not necessarily final-iterate values, and they are not
fixed-volume comparisons when the controller changes volume fraction. Check
feasibility and pass-count fields separately when interpreting generated
summaries.

## Regenerating Analysis Outputs

Analysis scripts expect result folders with the structure produced by
`run_benchmark.py` or `run_revision_experiments.py`. This repository does not
bundle the historical result folders, so regenerate summaries from your own
outputs or from any separately shared data archive.

Examples:

```powershell
python analyze_fixed_volume_experiment.py --results-dir results\fixed_volume_decisive --out-dir paper_outputs
python aggregate_v1_ablation.py --results results\v1_ablation --out-dir paper_outputs
python regenerate_fig2.py --out-dir paper_outputs
python regenerate_fig3.py --out-dir paper_outputs
python regenerate_sensitivity_postfix.py --out-dir paper_outputs
python regenerate_composite_postfix.py --out-dir paper_outputs
```

Some legacy figure composers contain named historical folder labels to help
readers map regenerated folders to paper conditions. Pass `--results` and
`--out` explicitly when your result layout differs.

## Reproducibility Boundary

This code release is intended to support reruns, inspection, and extension of
the implementation. It is not a raw data supplement.

Important boundaries:

- Hosted-model behavior may drift behind a pinned model identifier.
- Raw provider payloads are included for the grounding probe
  (`data/grounding_probe/audit/`, 960 records) and are not included for the
  other historical runs.
- Numerical reruns are expected to be structurally reproducible under the
  documented settings, but not bitwise identical across OS, BLAS/SciPy, GPU,
  or hosted-model revisions.
- Full-suite executions are CPU-heavy and API-backed conditions require
  provider access.
- New public data archives, if created later, should document checksums, folder
  layout, and exact commands separately from this code repository.

## Release Hygiene

Before committing local changes, run:

```powershell
python -m pytest -q
python run_revision_experiments.py --suite all --full --include-sweeps --results-dir results/release_dryrun
```

Also scan for accidental secrets, then review diffs for machine-local absolute
paths:

```powershell
Get-ChildItem -Recurse -File | Select-String -Pattern 'AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN .*PRIVATE KEY'
```

Expected result for the public tree: no private paths and no real credential
matches. The literal variable name `GEMINI_API_KEY` appears in documentation,
`.env.example`, and the sanitized loader by design.
