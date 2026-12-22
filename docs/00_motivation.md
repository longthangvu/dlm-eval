# 00 Motivation

Block-diffusion language models such as SDAR, Fast-dLLM v2 and Nemotron-Diffusion decode a block of
tokens by repeatedly running the model over the whole block. Each forward unmasks the positions it is
confident about. Every forward reads all the weights, and many of them commit only one or two tokens. A
compiler that makes each forward fast therefore leaves much of the request's latency in places a kernel
compiler does not reach:
- the decoding loop's own host work between forwards;
- the forwards whose result the loop discards;
- the KV-cache rewrites the loop asks for;
- the extra rows of the LM head that the loop does not read.

The evaluation measures that gap and how much of it a compiler for these models can close. It runs three
models on three machines (an RTX 4500 Ada workstation, a Jetson Orin NX and an Apple M4), against two
baselines on each machine: the reference HF implementation and `torch.compile`.

## The motivation figure

`python -m dlmeval.paper.motivation --paper-dir <paper>` draws the figure and writes its numbers as LaTeX
macros. Its only inputs are the tables in `<paper>/data/`, which earlier report runs snapshot there
(`scripts/06_report.sh --paper-dir <paper>`; `docs/06_analysis.md`). It has three panels:

- **(a)** One Fast-dLLM v2 step window on GSM8K, split into the time at the weight-read bandwidth bound, GPU
  time above that bound, and GPU-idle time.
- **(b)** Request latency of HF eager, `torch.compile` and generic TVM, on short prompts and on padded prompts
  of 1k and 2k tokens.
- **(c)** A generic-TVM request, divided by what its time above the bound is spent on: block-caching
  forwards, KV-cache rewrites, the decoding policy, and generic overhead.

The ledger behind (a) and (c) is described in `docs/06_analysis.md`. The configurations (B0 to B4) are in
`docs/04_configuration.md`.
