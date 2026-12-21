# dlm-tvm-eval

Evaluation of block-diffusion language models (SDAR, Fast-dLLM v2, Nemotron-Diffusion) compiled with
Apache TVM, on NVIDIA CUDA and Apple Metal. This repository holds only what the evaluation needs:
the TVM patches, the model ports, the build, run, selection, profiling and report code, and one
script per stage.

> Work in progress. The stage documents in `docs/` and the full-run scripts are being written.

## Stages

| Stage | Doc | Script |
|---|---|---|
| Motivation | `docs/00_motivation.md` | |
| Setup: patched TVM, Python env | `docs/01_setup.md` | `scripts/01_setup.sh` |
| Models and decoding | `docs/02_models_decoding.md` | |
| Builds | `docs/03_builds.md` | `scripts/03_build.sh` |
| Configuration selection | `docs/04_configuration.md` | `scripts/04_calibrate.sh` |
| End-to-end evaluation (protocol) | `docs/05_end_to_end.md` | `scripts/05_run.sh` |
| Analysis | `docs/06_analysis.md` | `scripts/06_report.sh` |
| Full runs | `docs/07_full_runs.md` | `scripts/07_full.sh` |

## Quick start

```bash
CUDA_ARCH=89 scripts/01_setup.sh cuda     # or: scripts/01_setup.sh metal
. env.local.sh
scripts/00_smoke.sh
```

TVM is upstream `apache/tvm` at the commit in `patches/PIN` plus the patches in `patches/`. Where each
file came from is listed in `PROVENANCE.md`.
