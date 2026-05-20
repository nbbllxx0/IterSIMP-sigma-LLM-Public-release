# Release Manifest

This folder is the public code-release view of the local experiment workspace
for the arXiv v1 preprint:

https://arxiv.org/abs/2605.19110

DOI:

https://doi.org/10.48550/arXiv.2605.19110

Public repository:

https://github.com/nbbllxx0/IterSIMP-sigma-LLM-Assisted-Spatial-Interventions-for-Stress-Aware-Topology-Optimization

It contains runnable code, the comprehensive README for the full experiment
suite, release-safe tests, compact paper-reference summaries, and selected
rendered figure assets. It does not include the full raw experiment output tree
or historical raw hosted-model payloads.

## Top-Level Source Files

- `run_benchmark.py`: single benchmark or subset runner
- `run_revision_experiments.py`: full experiment-suite orchestrator, including
  fixed-volume comparison planning
- `run_fixed_volume_decisive_experiment.ps1` and
  `run_fixed_volume_decisive_experiment.cmd`: one-command fixed-volume 2D core
  experiment plus analysis wrapper for PowerShell and Command Prompt
- `resume_fixed_volume_decisive_experiment.ps1` and
  `resume_fixed_volume_decisive_experiment.cmd`: resume interrupted
  fixed-volume full-suite runs without redoing completed seeds or completed
  seed/problem folders
- `auto_simp.py`, `pub_simp_solver.py`, `gpu_solver.py`: optimization and solver code
- `problem_spec.py`, `bc_generator.py`: benchmark specification and boundary-condition utilities
- `configurator_agent.py`, `interpreter_agent.py`, `modifier_agent.py`, `evaluator_agent.py`, `design_iterator.py`: controller pipeline with spatial-action diagnostics and future-run LLM audit logging
- `pub_llm_agent.py`, `pub_baseline_controller.py`: hosted-model and deterministic controller helpers
- `observed_command.py`, `observed_problem_worker.py`: bounded worker execution helpers
- `extract_results.py`, `cmame_stats.py`, `aggregate_v1_ablation.py`: result extraction and statistics helpers
- `analyze_revision_metrics.py`: feasibility-conditioned re-score of existing
  paper traces
- `merge_condition_repeat_summary.py`: merges per-seed benchmark summaries into
  a condition-level repeat summary after a resumed run
- `recover_seed_benchmark_summary.py`: rebuilds a seed-level benchmark summary
  from completed per-problem `_observed_eval.json` files after an interrupted
  seed
- `analyze_fixed_volume_experiment.py`: feasible-retained, feasible-final,
  volume, runtime, and localization summaries for fixed-volume result trees
- `regenerate_*.py`, `compose_*.py`, `generate_figures.py`, `make_current_figures.py`: figure-generation scripts
- `local_secrets.py`: sanitized environment/key loader; no credentials are bundled
- `environment.yml`: portable conda environment specification for the release
- `COMPUTATIONAL_ENVIRONMENT.md`: recorded host runtime, numerical backend, and
  TeX build environment notes
- `LICENSE`: peer-review and reproducibility reuse terms for the release
- `tests/`: release-safe smoke tests

## Paper-Support Artifacts

`paper_artifacts/` contains compact paper-reference summaries, provenance notes,
and selected figure assets copied from the paper bundle. It intentionally does
not contain the full raw experiment output tree and should not be interpreted as
a raw data supplement. The compact artifacts include the fixed-volume 2D
attribution-study summary, core table, ablation summary table, reconstructed
full-suite manifest, and feasible-endpoint/localization figures. These compact
summaries separate completed evaluations, missing executions, and
trace-available diagnostics, but do not include the raw per-problem result
directories.

`fig_architecture.png` is a supplied workflow schematic, not a numeric result
panel generated from a result table. Quantitative figure panels are tied to the
compact summaries and provenance notes listed below.

Included compact summaries:

- `canonical_run_config.json`
- `final_table4_agg.json`
- `feasible_metrics_existing.json`
- `feasible_metrics_table.tex`
- `v1_ablation_agg.json`
- `current_sensitivity_summary.json`
- `fixed_volume_decisive_summary.json`
- `wilcoxon_summary.json`
- `reproducibility_manifest.txt`

## Explicitly Excluded

- `.env.local` and `.gemini_key`
- `.claude/`, `.pytest_cache/`, `__pycache__/`
- `back up good/`
- raw `results/`, `resultspostfix/`, and `outputs/`
- non-release local run folders
- compiled TeX build intermediates
- local PDF-render scratch images

## Release Hygiene Notes

- This directory is synchronized to the target GitHub repository after the arXiv
  preprint became public.
- The root workspace currently is not a Git repository.
- The local release archive is `git_release_20260501_submission.zip`; verify
  its checksum before redistribution.
- Reuse and redistribution terms are stated in `LICENSE`.
- Do not commit API keys. Future-run hosted-model audit logs should be redacted
  before sharing.
- The included compact summaries are provenance aids for the manuscript, not a
  raw data release.
- If raw result outputs are published separately later, document their checksum,
  folder layout, and the exact command that generated them.
- New API-backed runs write `llm_audit/<call-id>/` folders with rendered
  model-input images, redacted request metadata, raw model outputs, parsed JSON
  actions, provider/model identifiers, timestamps, token counts when returned by
  the provider, latency, action history, and solver-state summaries.
