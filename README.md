# IterSIMP-sigma

**LLM-assisted spatial interventions for stress-aware topology optimization**

IterSIMP-sigma studies whether a multimodal language model can act as an
auditable outer-loop proposal module for stress-aware SIMP topology
optimization. The finite-element solver, stress evaluation, feasibility gates,
and retained-design selection remain deterministic; the model proposes
candidate spatial interventions that are checked by the optimization pipeline.

## Release Status

The complete code release will be posted here after the arXiv preprint is
online. The release will include implementation code, experiment orchestration
scripts, figure-generation utilities, compact paper-reference artifacts,
environment files, and a comprehensive README for reproducing the reported
experiment suite.

## What Will Be Included

The planned release will include:

- stress-aware SIMP and finite-element solver utilities;
- benchmark definitions and boundary-condition construction code;
- deterministic controller baselines and LLM-controller components;
- fixed-volume attribution-study scripts;
- experiment-suite orchestration and resume utilities;
- figure and summary regeneration scripts;
- compact paper-reference summaries and selected figure assets for provenance;
- release-safe smoke tests;
- dependency and computational-environment documentation.

The repository will not include private API credentials, local scratch folders,
full raw experiment-output trees, or historical raw hosted-model
request/response payloads.

## Reproducibility Scope

The release is intended to support code-level replay of the controller and
solver under documented settings. Exact provider-level replay of historical
hosted-model calls is not expected, because the historical traces do not contain
complete raw provider payloads or served-model revision metadata.

API-backed LLM runs will require users to provide their own model API
credentials. No key material will be included in this repository.
