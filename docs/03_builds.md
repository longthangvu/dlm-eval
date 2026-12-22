# 03 Builds

A **build** is one compiled artifact of one model for one machine: `model.so` (or `model.tar` on Metal),
`params.npz`, and `artifact.json`, which records the flags, the TVM commit and the tuning records used. The
builds the evaluation uses are listed per model and preset in `configs/<model>.toml` (`[builds.<preset>]`), each
with the exact `dlmeval.build.export` flags that make it.

```bash
scripts/03_build.sh sdar --dry-run          # this preset's builds: present, missing, new
scripts/03_build.sh sdar b2 sel_tw          # export the named builds (an existing artifact is skipped)
scripts/03_build.sh sdar b2_dense --remove  # free disk: delete a build this repository made
python -m dlmeval.configs sdar B4           # one configuration, with its build's export command
```

`historical = true` marks an artifact that the published runs used. Such artifacts keep their development names,
and `--remove` refuses them. The others are new builds of the final evaluation's ablations.

## What every build does

`dlmeval.build.export` writes the model's forward once (`dlmeval/build/nn_decoder.py`, configured by the port's
spec) and compiles each of the model's call kinds with one pipeline (`dlmeval/build/pipeline.py`). Every build
does the following:
- combines parallel matmuls (q/k/v, gate/up);
- lifts parameter-only work out of the functions;
- keeps the KV cache in place;
- stacks grouped-query heads along the rows.

The rest is generic TVM:
- attention goes through Relax `nn.attention` and the patched `DispatchAttention` kernels;
- GEMMs go to cuBLAS (`--cublas`, CUDA) or to MetaSchedule-tuned kernels;
- the remaining kernels are tuned by MetaSchedule or scheduled by DLight.

**Tuning.** MetaSchedule measures on the machine that runs the build, so builds are made on their own machine.
After tuning, every static kernel is timed with its tuned record and with DLight, and only the winning records are
kept (`<DLMEVAL_TUNE>/<preset>/<model>_<dtype>/selected/`). `--reuse-selected` applies that selection, so builds
that differ in one option share their kernels. `--selection-row` names the row whose added kernels a variant
reuses.

## The builds

| key | used by | what differs |
|---|---|---|
| `b2` | B2 | the generic build: fp32 matmul outputs and a cast, the full LM head, KV rewrites by concatenation (`--kv-replace concat`), CUDA graphs for the appending kinds (`--cuda-graph`, CUDA) |
| `sel_tw` | c0, B3, B4, grid `tw` cells (CUDA) | the selection build: guessed segment kinds up to d = 3 (`--guesses 3 --kv-bias inplace`), SDAR's fold (`--fold`), Fast-dLLM v2's in-place window, and graphed twins so that the run picks the graph set (`--cuda-graph-twins`) |
| `sel_ng` | grid `ng` cells, orin's c0 and Nemotron B4 | the selection build without CUDA graphs |
| `sel` | the same configurations on m4 | the selection build on Metal (no graphs) |
| `sel_g1` | Nemotron on m4, d ≤ 1 | the guesses = 1 build the m4 grid used |
| `b2_dense` | E3.5 | B2 with the decoder's own dense attention (`--kv-attn dense`) |
| `chain_fix1`, `chain_fix2`, `chain_window` | E3.5 / E3.3 | the B2 → c0 chain: model-dtype matmul outputs, then last-row logits, then the in-place window (Fast-dLLM v2) |
| `gemm_dlight`, `gemm_cublas`, `gemm_tuned` | E3.1 (Nemotron, ws and orin) | GEMMs by DLight, by cuBLAS untuned, by MetaSchedule without cuBLAS |

Which chain builds a model has depends on its call kinds: `python -m dlmeval.configs <model>` shows what applies on
a preset.

## Build cost

Each export runs under `dlmeval.stages build`, which appends its wall time and peak resident memory to
`<DLMEVAL_OUT>/stages/<preset>.jsonl`. `--retime` exports an existing build again under a temporary name, records
its time and library size, and removes it. This gives the timed exports of the configuration cost
(`docs/04_configuration.md`) for builds that were made before timing existed.
