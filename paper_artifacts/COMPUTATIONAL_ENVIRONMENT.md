# Computational Environment

This file records the environment used for the final local source-package
rebuild and release verification on 2026-05-07. The reported timing results
were CPU-only; optional GPU code paths are not part of the reported timing
claims.

## Host Runtime

- Python: `3.11.5 | packaged by Anaconda, Inc. | MSC v.1916 64 bit (AMD64)`
- Python executable: `C:\Users\nbbll\anaconda3\python.exe`
- OS/platform recorded in the manifest: Windows 10.0.26200, AMD64
- CPU recorded in the manifest: 13th Gen Intel(R) Core(TM) i9-13900KF
- Logical processors visible to the runtime: 32
- Physical memory visible to the runtime: 95.85 GiB

## Core Python Packages

- `numpy==1.24.3`
- `scipy==1.11.1`
- `matplotlib==3.7.2`
- `Pillow==9.4.0`
- `pytest` for smoke tests

The portable dependency files are `requirements.txt` in the code release and
`environment.yml` in this source package. The host Anaconda environment
contains many unrelated packages, so the release pins the packages required by
this codebase rather than exporting the full global environment.

## Numerical Backend

`numpy.show_config()` reported OpenBLAS ILP64:

```text
libraries = ['openblas64_', 'openblas64_']
library_dirs = ['openblas\\lib']
define_macros = [('HAVE_CBLAS', None), ('BLAS_SYMBOL_SUFFIX', '64_'), ('HAVE_BLAS_ILP64', None), ('HAVE_LAPACKE', None)]
baseline SIMD = SSE,SSE2,SSE3
available SIMD = SSSE3,SSE41,POPCNT,SSE42,AVX,F16C,FMA3,AVX2
not available SIMD = AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL
```

## TeX Build Environment

- `MiKTeX-pdfTeX 4.23 (MiKTeX 25.12)`
- The main PDF metadata reports `MiKTeX pdfTeX-1.40.28`.
- The source package bundles the local ASME class/style files used for the
  final rebuild.
- MiKTeX emitted local update/log-access warnings during command-line probing;
  these were not fatal for the source-package rebuild.

## Reproducibility Boundary

Numerical reruns are expected to be statistically and structurally
reproducible under the documented solver settings. They are not expected to be
bitwise identical across OS, BLAS/SciPy, or hosted-model revisions. Exact
provider-level replay of historical Gemini calls is unavailable because raw
provider request/response payloads and served-model revision metadata were not
persisted for the historical traces.
