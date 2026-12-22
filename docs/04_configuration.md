# 04 Configurations and their selection

## Configurations

A **configuration** is what one run executes: a backend, and for bare TVM a build (`docs/03_builds.md`) plus
runner arguments (`docs/02_models_decoding.md`). `configs/<model>.toml` defines them per preset.
`python -m dlmeval.configs <model> [--preset P] [name]` resolves them.

| name | what |
|---|---|
| B0 | HF eager: the reference implementation and loop |
| B1 | `torch.compile` of the same loop: dynamic shapes on CUDA, automatic on MPS |
| B2 | generic TVM: the `b2` build, no decoding adaptation |
| c0 | the selection build at d = 0 with the fold off and the default graph set: the configuration space's origin, and the selector's reference (mode `fixed:tir`) |
| B3 | an aggressive fixed rule: d = 3, the fold on where the model has one, no graphs |
| B4 | the frozen selector's choice for the (model, machine) |
| `grid_*` | the measured configuration grid: `grid_[nofold_]<tw\|ng\|pl>_d<d>[_<graph set>]` |
| ablations | `B2_dense`, `chain_*`, `gemm_*`, `nofold_d2` (`docs/07_full_runs.md`) |

A name may carry a variant tag, `<name>@<tag>`. It runs the same configuration, and its runs are kept apart from
the untagged ones. `B4@round1` and `B4@round0` run from the historical decoding loops in `history/e34/`.

## The selector

The selector picks (fold, d, graph set, build) for one model on one machine. It does not run the model. It
predicts the request time T of every candidate from three inputs:
- the **calibration workload**: the forwards per request at each d, replayed from logged HF loops on the
  calibration tasks;
- the machine's **profile**: kind timings, host unit costs, graph capture cost and memory;
- a cross-machine error term σ.

Mode `cost` picks the fastest candidate whose predicted net gain over c0 passes `net − kσ > θ`, and keeps c0
otherwise. The other modes are the comparison selectors: `argmax_g`, `gpu_only`, `host_width` and `fixed:tir`.
`dlmeval/select/configure.py` documents the screens and every mode.

**The freeze.** The selector's inputs, its rule (k = 0, θ = 0.02) and its 45 choices (3 models × 3 machines × 5
modes) were frozen before any held-out run. They are in `data/selector/` (`freeze.json` holds their sha256 and
the choices).

```bash
scripts/04_calibrate.sh check                 # inputs hash-identical to the freeze; all 45 choices reproduce
scripts/04_calibrate.sh select sdar           # this preset's choice (ws, orin or m4), with its prediction
scripts/04_calibrate.sh select sdar --mode argmax_g
```

## The measured grid: oracle and regret

`scripts/04_calibrate.sh grid <model> calib|heldout` runs every grid cell of the preset on the first 50 documents:
- `calib`: gsm8k and humaneval;
- `heldout`: math500, mbpp, mbpp_plus and ifeval.

A finished cell is skipped. The grid's fastest cell is the oracle. The selector report compares each mode's
choice with it (regret) and with c0 (`python -m dlmeval.select.evaluate`, run by `scripts/06_report.sh`). The
published grids already exist and are paired by `DLMEVAL_HISTORY`. Rerunning them is a reproduction, not a
requirement.

## Calibrating a new machine

These are the steps that produced the frozen inputs on ws, orin and m4, in order. `<C>` is the machine's
calibration directory. Wrap each command in `python -m dlmeval.stages <stage> --host <preset> --model <m> -- …` so
that the configuration-cost report counts it. The wrapper records the command's wall time, its peak RSS, and the
device busy time. The busy time is integrated from sampled GPU utilization (`dlmeval/devtime.py`), so the report
labels it an estimate.

| stage | command |
|---|---|
| traces | `python -m dlmeval.select.log <m> --lm-eval-task <gsm8k\|humaneval> --n 50 --max-new-tokens 2048 --out <loops>/<m>/<task>_2048` |
| replay | `python -m dlmeval.select.replay <m> --log <loops>/<m>/gsm8k_2048 --log <loops>/<m>/humaneval_2048 --exact --workload [--fold] --guesses 0 1 2 3 --out <C>/workload_<m>.json` |
| export, tuning | `scripts/03_build.sh <m> b2 sel_tw sel_ng` (Metal: `b2 sel`). The first export tunes (`docs/01_setup.md`, "Adding a machine") |
| microbench | `python -m dlmeval.select.kind_bench <m> <sel_tw artifact> --past 256,1024,2048,4096 --graph-keys 8 --prefill <lengths> --out <C>/kinds_<m>.json`, the same on `sel_ng` without `--graph-keys`, `python -m dlmeval.bench.hostops --host <preset> --out <C>/hostops.json`, `python -m dlmeval.select.compile_cost --host <preset> <artifacts…> --out <C>/compile.json`, and `python -m dlmeval.profile.peaks … --out <C>/peaks.json` |
| profile | `python -m dlmeval.select.profile --host <preset> --model <m> --kinds … --nograph-kinds … --hostops … --compile … --peaks … --out <C>/<m>.json` |
| select | `python -m dlmeval.select.configure <m> --host <preset> --data <dir>` |
| grid | `scripts/04_calibrate.sh grid <m> calib` |
| validation | `scripts/04_calibrate.sh grid <m> heldout`, and `python -m dlmeval.select.evaluate` |

The calibration workloads in `data/selector/workload/` do not depend on the machine, except Nemotron's, whose
tie-breaking does. A new machine can reuse them and start at the export step.

**Limits.** `dlmeval.select.configure` knows the three published machines. A new one needs two additions:
- its c0 graph set, in `TIR_GRAPHS` in `dlmeval/select/configure.py`;
- a data directory holding `<preset>/<model>.json` beside a copy of `workload/` and `ws/transfer.json`.

The cross-machine σ in `ws/transfer.json` was fitted on the three published machines.
