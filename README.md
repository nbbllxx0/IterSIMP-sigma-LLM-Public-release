# IterSIMP-sigma

**IterSIMP-sigma: LLM-Assisted Spatial Interventions for Stress-Aware Topology Optimization**

This repository is reserved for the code release associated with the arXiv preprint. The full code release, including a comprehensive README for the complete experiment implementation, will be uploaded here after the arXiv preprint is online.

## Planned Release Contents

The release is planned as a code release rather than a full raw experiment-output archive. It will include:

- runnable implementation code for the stress-gated iterative SIMP controller;
- benchmark definitions and boundary-condition construction utilities;
- deterministic controller baselines and LLM-controller components;
- full experiment-suite orchestration scripts;
- fixed-volume attribution-study scripts and analysis utilities;
- figure and summary regeneration scripts;
- release-safe smoke tests;
- environment specifications and computational-environment notes;
- compact paper-reference summaries and selected figure assets for provenance.

The release will not include private API credentials, local scratch folders, full raw experiment output trees, or historical raw hosted-model request/response payloads.

## Reproducibility Scope

The release will support code-level replay of the controller and solver implementation under documented settings. Exact provider-level replay of historical hosted-model calls is not expected because the historical traces do not contain complete raw provider payloads or served-model revision metadata.

API-backed LLM runs will require users to provide their own model API credentials. No key material will be included in this repository.

## Current Status

- arXiv manuscript: pending online availability.
- Full code release: prepared locally and scheduled for upload after the arXiv preprint is online.
- JMD-specific version: to be synchronized later after the arXiv release is online.
