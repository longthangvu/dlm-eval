# 02 Models and decoding

## The models

| model | Hugging Face id (revision in `config.py`) | size | block | decoding (greedy) |
|---|---|---|---|---|
| `sdar` | `JetLM/SDAR-1.7B-Chat` | 1.7B | 4 | 4 denoising steps per block, low-confidence dynamic remasking, threshold 0.9 |
| `fast_dllm_v2` | `Efficient-Large-Model/Fast_dLLM_v2_1.5B` | 1.5B | 32 (refined in windows of 8) | unmask every position above confidence 0.9, at least one per step |
| `nemotron_diffusion` | `nvidia/Nemotron-Labs-Diffusion-3B` | 3B | 32 | the model card's dLM mode, threshold 0.9 |

Each model's decoding parameters are those of its model card or reference code. `dlmeval/models/<model>/config.py`
states them with their sources. Every run is greedy and batch 1. The generation budget is 2048 new tokens unless a
sweep sets it.

## A model port

`dlmeval/models/<model>/` holds one model. It exposes `PORT` (`dlmeval/port.py`), which has these parts:

- **The HF reference loop** (`runners.py`, and SDAR's `decode.py`): the model's own `generate` code on the
  pinned remote modeling code. This loop *is* the decoding policy in every configuration. It decides what
  each forward computes and which tokens are committed.
- **The bare-TVM spec** (`bare.py`): the model's forward written once for `dlmeval.build.nn_decoder`, and its
  **call kinds**. A call kind is one shape class of forward the loop makes, for example `prefill`, a block step
  `block`, a commit, or a Fast-dLLM v2 `window`. Each kind becomes one compiled function. `tests/models/*_bare.py`
  checks every kind against the checkpoint's own modeling code.
- **Profile hooks** (`profile.py`): how the profiler classifies each forward into a kind and a role (`step`,
  `commit`, `refresh`, `prefill`).
- **Replay hooks** (`replay.py`): the loop's transition on logged predictions, which the configuration study
  uses (`docs/04_configuration.md`).

## Running a build inside the loop

`dlmeval/run/bare_runner.py` loads a build and replaces only the HF model's `forward`. The loop, its policy and its
cache logic stay the HF code. Each call goes to the compiled function of its kind, and tensors move by DLPack. The
module docstring describes how the KV cache is kept in place and how CUDA graphs are replayed.

## The decoding adaptations

The configurations B2 to B4 differ in which of these adaptations they use. All of them leave the decoded tokens
those of the reference loop, up to rounding (see "Token equality" below).

| runner argument | what it does | exported with |
|---|---|---|
| `reuse_inputs=True` | persistent input buffers per call kind, filled in place | any build |
| `merge_commit=True` | the **fold**: block k's commit forward is merged into block k+1's first step, one forward over 2B rows. SDAR only: the other two models' configuration spaces have no fold | `--fold --kv-bias inplace` |
| `guesses=d` | **guessed forwards**: a step forward also carries up to d guessed future states, built from the previous forward's predictions with the loop's own transition (`dlmeval/run/multistep_driver.py`). A guess is accepted only if it equals the state the loop then reaches, so the tokens are unchanged | `--guesses <max d>` |
| `graph_kinds=a+b\|none` | which call kinds replay CUDA graphs (on a build exported with graphed twins) | `--cuda-graph-twins` |

`d` is the guess depth. `d = 0` is the loop without guesses. SDAR's 4 steps per block cap its useful depth at 2.

## Token equality

A configuration is meant to change only time, never tokens. The checks that support this:
- the port tests compare every compiled kind with the checkpoint's modeling code;
- `tests/models/*_multistep.py` checks that the loop with guesses emits the same tokens as without them;
- `scripts/00_smoke.sh --compare` and the profiler compare output hashes run against run.

Across builds, kernel choices and the fold change GEMM shapes, so bf16 rounding can flip a near-tie. The
end-to-end reports therefore compare task accuracy, not only token hashes (`docs/05_end_to_end.md`).
