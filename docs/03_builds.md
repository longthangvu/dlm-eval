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
- attention goes through Relax `nn.attention` and the `DispatchAttention` kernels of `patches/tvm/` (below);
- GEMMs go to cuBLAS (`--cublas`, CUDA) or to MetaSchedule-tuned kernels;
- the remaining kernels are tuned by MetaSchedule or scheduled by DLight.

**Tuning.** MetaSchedule measures on the machine that runs the build, so builds are made on their own machine.
After tuning, every static kernel is timed with its tuned record and with DLight, and only the winning records are
kept (`<DLMEVAL_TUNE>/<preset>/<model>_<dtype>/selected/`). `--reuse-selected` applies that selection, so builds
that differ in one option share their kernels. `--selection-row` names the row whose added kernels a variant
reuses.

## What B2, "generic TVM", contains

B2 is TVM without the DLM adaptations. It is not stock upstream TVM. Two of its parts were written for this work and
count as generic, because both baselines already have them and any decoder gains from them: the measure is the
same as for the rest of the generic stack, no loss against HF eager or `torch.compile`. This was decided on 2026-12-08,
before any end-to-end run of this evaluation. Upstream TVM's non-paged prefill attention has no split-KV and no
tensor cores, and its split-KV kernels work only on a paged cache. HF eager and `torch.compile` both use SDPA.

**Attention** (`--kv-attn tir`, the default and B2's). Relax `nn.attention` / `nn.attention_bias` is lowered by
`relax.backend.DispatchAttention` to tiled split-KV kernels: tensor cores on CUDA, a scalar kernel on Metal. The
kernels read a contiguous view of the cache in place. The pass and its kernels are patches 0005–0013 in
`patches/tvm/`:

| patch | what it adds |
|---|---|
| 0005 | `DispatchAttention`: tiled split-KV attention kernels |
| 0006 | the tensor-core split-KV kernel for CUDA |
| 0007 | its tile sizes, and the split rule |
| 0008 | `DispatchAttention` in the default CUDA pipeline |
| 0009 | its numerics tests run on Metal too |
| 0010 | the block order picked from the shape |
| 0011 | every bias dtype staged in shared memory |
| 0012 | just enough KV splits to fill the GPU |
| 0013 | Q staged through shared memory in the tensor-core kernel |

Patches 0001–0004 are fixes that the bare pipeline needs: CUTLASS BYOC build and load, no Relax external modules
imported into the TIR module, the frontend's block-causal mode and offset K/V views, and the legalization of
`nn.attention` for grouped-query attention. `patches/tvm-tirx/` holds a symbolic-arithmetic fix and the opt-in
per-dispatch Metal encoders that the m4 profiler uses.

`b2_dense` (`--kv-attn dense`) is B2 with the decoder's own attention instead. K/V are repeated to every query head,
the scores and softmax run in fp32 with the mask, and a matmul follows: the bare baseline as first written,
before the attention kernels. E3.5 compares B2 against it (`dlmeval.report.ablation`). Per request, the attention
kernels are the largest single compiler change on every host, from +7% to +21% net.

**Tuning.** B2 tunes with MetaSchedule: the xgb cost model, 64 trials per static task (`--trials-per-task`), seed 0.
Then the kernel selection of *Tuning* above keeps a tuned record only where it beats DLight. Dynamic-shape kernels
are scheduled by DLight. On CUDA the GEMMs go to cuBLAS (`--cublas`); on Metal, which has no cuBLAS, they are tuned
or scheduled like the rest. There is one tuning database per preset and model, and B2 shares it with the selection
builds (`--reuse-selected`). So B2, c0 and B4 run the same kernels, except for the call kinds a selection build adds.
Each database's tuning time is in its artifacts' `artifact.json` (`tune.tune_seconds`) and in the configuration cost
(`docs/04_configuration.md`, shared column):

| preset | SDAR | Nemotron | Fast-dLLM v2 |
|---|---|---|---|
| ws | 13.8 min (32 static tasks) | 16.9 min (27) | 26.9 min (47) |
| orin | 27.4 min | 34.5 min | 55.0 min |
| m4 | 17.7 min | 23.6 min | 34.0 min |

Nothing is tuned by hand for a model or a host. B2's export flags are the same on every preset, except what the
platform decides (`--cublas` and `--cuda-graph` on CUDA only, and the cache capacity `--kv-cap`), and the name of the
selection row that it reuses.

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
