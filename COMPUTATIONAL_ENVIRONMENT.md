# Computational Environment

This file records the environment used for public release verification. The
paper timing path was CPU-only; optional GPU code paths are local backend
options and are not part of the reported timing claims.

## Runtime

- Python: `3.11.5`
- OS/platform used for release verification: Windows, AMD64
- CPU class used for release verification: Intel Core i9 workstation class
- Logical processors visible to the runtime: 32
- Physical memory visible to the runtime: approximately 96 GiB

The repository does not require the author's local Python installation path.
Use `requirements.txt` or `environment.yml` to create a fresh environment.

## Core Python Packages

- `numpy==1.24.3`
- `scipy==1.11.1`
- `matplotlib==3.7.2`
- `Pillow==9.4.0`
- `pytest`

The release pins the packages required by this codebase rather than exporting a
full user environment.

## Numerical Backend

The verification environment used OpenBLAS ILP64 through NumPy:

```text
libraries = ['openblas64_', 'openblas64_']
define_macros = [('HAVE_CBLAS', None), ('BLAS_SYMBOL_SUFFIX', '64_'), ('HAVE_BLAS_ILP64', None), ('HAVE_LAPACKE', None)]
baseline SIMD = SSE,SSE2,SSE3
available SIMD = SSSE3,SSE41,POPCNT,SSE42,AVX,F16C,FMA3,AVX2
not available SIMD = AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL
```

## Reproducibility Boundary

Numerical reruns are expected to be statistically and structurally reproducible
under the documented solver settings. They are not expected to be bitwise
identical across operating systems, BLAS/SciPy builds, optional GPU backends, or
hosted-model revisions. Exact provider-level replay of historical Gemini calls
is unavailable because historical raw provider payloads are not part of this
code release.
