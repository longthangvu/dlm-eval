# dlm-tvm-eval

Evaluation of block-diffusion language models (SDAR, Fast-dLLM v2, Nemotron-Diffusion) compiled with
Apache TVM, on NVIDIA CUDA and Apple Metal. This repository holds only what the evaluation needs:
- the TVM patches;
- the model ports;
- the build, run, selection, profiling and report code;
- one script per stage.

> The measurement protocol is frozen in `configs/protocol.toml` (version 1.1, 2026-12-27; explained in
> `docs/05_end_to_end.md`), and every run records its hash. The specialized-engine baselines
> (`docs/specialized_baselines.md`) are not final yet.

## Stages

| Stage | Doc | Script |
|---|---|---|
| Motivation | `docs/00_motivation.md` | |
| Setup: patched TVM, Python env | `docs/01_setup.md` | `scripts/01_setup.sh`, then `scripts/00_smoke.sh` |
| Models and decoding | `docs/02_models_decoding.md` | |
| Builds | `docs/03_builds.md` | `scripts/03_build.sh` |
| Configurations and their selection | `docs/04_configuration.md` | `scripts/04_calibrate.sh` |
| End-to-end evaluation | `docs/05_end_to_end.md` | `scripts/05_run.sh` |
| Analysis: reports, ledger, figures | `docs/06_analysis.md` | `scripts/06_report.sh` |
| Full runs | `docs/07_full_runs.md` | `scripts/07_full.sh` |
| Which code and configuration produced each measurement | `docs/measurements.md` | |
| Historical decoding loops (E3.4) | `history/e34/README.md` | `history/e34/copy.sh`, `hostcount.sh` |

## Quick start

```bash
DLMEVAL_PRESET=ws CUDA_ARCH=89 scripts/01_setup.sh cuda   # a published machine (ws, orin: cuda; m4: metal),
                                                          # or plain `scripts/01_setup.sh cuda|metal`
. env.local.sh
scripts/00_smoke.sh                                       # environment, and B2 / B4 on two GSM8K prompts
scripts/04_calibrate.sh check                             # the frozen selector reproduces its 45 choices
scripts/05_run.sh suite sdar B4 --tasks gsm8k --n 50
scripts/06_report.sh --all
```

TVM is upstream `apache/tvm` at the commit in `patches/PIN`, plus the patches in `patches/`. `PROVENANCE.md` lists
where each file came from.
