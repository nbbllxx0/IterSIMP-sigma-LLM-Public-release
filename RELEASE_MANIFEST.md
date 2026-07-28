# Release Manifest

This directory is the public, reader-facing code release for:

**IterSIMP-sigma: Evaluating LLM-Assisted Spatial Interventions in
Stress-Aware Topology Optimization**

- arXiv: <https://arxiv.org/abs/2605.19110>
- DOI: <https://doi.org/10.48550/arXiv.2605.19110>
- Repository: <https://github.com/nbbllxx0/IterSIMP-sigma-LLM-Assisted-Spatial-Interventions-for-Stress-Aware-Topology-Optimization>

The release contains runnable code, benchmark definitions, experiment
orchestration, analysis helpers, environment notes, and smoke tests. It is not a
bundle of local manuscript artifacts or raw experiment outputs.

## Included

- Benchmark and orchestration entry points:
  - `run_benchmark.py`
  - `run_revision_experiments.py`
  - `run_fixed_volume_decisive_experiment.ps1`
  - `run_fixed_volume_decisive_experiment.cmd`
  - `resume_fixed_volume_decisive_experiment.ps1`
  - `resume_fixed_volume_decisive_experiment.cmd`
- Solver and benchmark implementation:
  - `auto_simp.py`
  - `pub_simp_solver.py`
  - `gpu_solver.py`
  - `problem_spec.py`
  - `bc_generator.py`
- Controller implementation:
  - `configurator_agent.py`
  - `interpreter_agent.py`
  - `modifier_agent.py`
  - `evaluator_agent.py`
  - `design_iterator.py`
  - `pub_llm_agent.py`
  - `pub_baseline_controller.py`
- Resume, merge, extraction, analysis, and figure-generation helpers.
- `tests/` release smoke tests.
- `requirements.txt`, `environment.yml`, and `COMPUTATIONAL_ENVIRONMENT.md`.
- `.env.example`, which contains only a placeholder variable name.
- `LICENSE`, the BSD 3-Clause code license.

## Excluded

The public release intentionally excludes:

- API keys, `.env.local`, `.gemini_key`, private config files, and shell history.
- Raw hosted-model request/response payloads from historical runs, **other than
  the grounding-probe archive** in `data/grounding_probe/`, which is published
  in full (960 per-call records).
- Generated `results/`, `outputs/`, `llm_audit/`, cache folders, and bytecode,
  excluding the published grounding-probe archive above.
- Manuscript build folders, compiled PDFs, TeX intermediates, and upload ZIPs.
- Local provenance dumps, private provenance manifests, scratch images, and
  historical backup folders.

## Reader-Facing Boundary

The repository is suitable for readers who want to inspect, rerun, or extend the
implementation. It does not attempt to preserve the author's private folder
layout. Generated outputs should be treated as local artifacts unless a separate
data archive with checksums and provenance is published.

Future API-backed runs can create audit folders containing rendered inputs,
redacted request metadata, provider outputs, parsed actions, token metadata when
available, latency, action history, and solver summaries. Review those folders
before sharing them publicly.

## Verification Checklist

For a clean public checkout:

```powershell
python -m pytest -q
python run_revision_experiments.py --suite all --full --include-sweeps --results-dir results/release_dryrun
```

Expected behavior:

- Smoke tests pass.
- The dry run writes a 26-job full-suite manifest without needing an API key.
- No generated output folder is tracked by Git.
- Secret scans find no real API keys and no machine-local private paths.
