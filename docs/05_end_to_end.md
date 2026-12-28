# 05 End-to-end evaluation

> **Protocol 1.0, frozen 2026-12-22** (`configs/protocol.toml`). Every run records the file's sha256 in its manifest
> (`protocol_sha256`). Editing the file makes later runs a different protocol, and `tests/test_protocol.py` fails when
> the code and the file disagree. This page explains the file. Where they differ, the file wins.

## The configurations

| name | what it is |
|---|---|
| B0 | HF eager: the model's reference runner, bf16 |
| B1 | `torch.compile` of `model.forward`: `dynamic=True` on CUDA, `dynamic=None` on MPS. The decoding loop stays eager |
| B2 | generic TVM: the default pipeline with the split-KV attention kernels of `patches/tvm/` (`docs/03_builds.md`), MetaSchedule where it beats DLight. Graphs follow the preset: the ws `block` set, orin CUDA graphs, m4 fp16 |
| c0 | the selection build at d = 0, fold off: the compiler and runtime improvements without the decoding transformation |
| B3 | an aggressive fixed width, the same on every host: d = 3 (SDAR: fold on), graph set `{}` |
| B4 | the frozen hardware-aware choice, the cost model's `cost` mode |

B3 is not the best hardware-independent configuration. Its rule was set on 2026-12-21, after the grids had measured
every width. For SDAR, d = 3 is structurally d = 2: its 4-step blocks cap a useful guess chain at 2.

## The protocol

**Request set.**
- The first 50 documents (ids 0–49) of each of the seven tasks, identical on every host.
- Latency pairs use ids 1–49.
- Greedy decoding, batch 1, the chat template, and up to 2048 new tokens.
- 0-shot, except mbpp and mbpp_plus (3-shot).
- Every dataset is loaded at the revision `[request_set.datasets]` pins. `dlmeval.run.lm_eval` passes it to
  `datasets.load_dataset`. These are the snapshots the published runs used.

**Full-set quality** runs on ws only: all seven tasks, full sets, for B0, B1, B2 and B4.

**Exclusions.** These requests are dropped from latency:
- request 0;
- the first request of each later slice (m4's 45-minute process slices);
- for B1, every request in which `torch.compile` compiled a graph.

When configurations are compared, the excluded set is the union over all of them, applied to each. The per-config
lists are reported, and nothing is dropped silently.

**Aggregation.**
- Per (model, host, task): mean request latency = Σ latency ÷ n over the paired requests; speedup is the ratio of the
  sums; tokens/s = Σ generated tokens ÷ Σ latency.
- Across tasks: the geometric mean of per-task ratios. HumanEval+ folds into HumanEval (same prompts), and MBPP+ counts
  once on the prompts it shares with MBPP.
- Each latency ratio is reported with the generated lengths, the identical-output subset and the per-forward cost.

**Statistics.**
- Latency ratios: a 95% paired bootstrap over requests (2000 resamples, seed 0).
- Accuracy: an exact McNemar test with Holm correction per model and comparison, and Wilson 95% intervals.

**`torch.compile` (B1)** reports three numbers, kept apart:
- **initial compilation:** request 0, and the cold compile with an empty Inductor cache;
- **steady-state latency:** every request that compiled a graph excluded;
- **observed latency:** dynamic recompilations included, only request 0 excluded.

Each request also records `dynamo_graphs_compiled`, graph breaks, recompile-limit hits and the share of forwards that
ran compiled.

**Failures.**
- orin retries a task once after a transient allocator out-of-memory error.
- A request that still fails is recorded as failed, and its cell's n shows it.
- A configuration that cannot run is reported as infeasible, with the reason. Nothing is substituted.
- On a long-generation task (below), out of memory on every attempt is that configuration's **limit**:
  `failed<k>.json` records `limit: "oom"`, and for each attempt the request in flight and the requests finished
  (`progress.json`). `.requests_partial.jsonl` keeps the finished requests' records (latency, peak memory). The step
  counts as finished and is not rerun.

**Repeats.** Some B4 cells decided between configurations by a margin under 5%: B4 against c0, or against the
next-best measured cell. Each such cell, and the cell it was compared with, is repeated in an independent session on
another day, on gsm8k and humaneval ids 0–49. The report gives the drift between the two sessions. The full suite is
not repeated.

**Long generation (protocol 1.1, `[long_generation]`).** The seven tasks' outputs rarely fill the 2048-token budget:
B4's mean outputs are 380–690 tokens, and outputs that reach 2048 are repetition loops. The long-generation tasks
ask for many GSM8K *training* problems in one prompt, each restated, worked step by step and closed with
"Answer: N", so the real outputs fill most of the budget:
- **Tasks:** `gsm8k_multi18` (18 problems per prompt; SDAR, Fast-dLLM v2; train items 4000–4449) and
  `gsm8k_multi24` (24; Nemotron; items 5000–5599). The workspace pilot chose k per model; its problems are disjoint
  from these.
- **Requests:** 25 documents; latency pairs use ids 1–24. Budget 2048, greedy, chat template, 0-shot.
- **Configurations:** B0, B2 and B4 on ws; B2 and B4 on orin and m4.
- **Scoring:** `problem_acc` = correct ÷ k (an unanswered problem is wrong) and `answered_frac` = answers ÷ k, from
  the response's "Answer:" lines in order.
- **Loops:** the zlib compression ratio of a response's last 1500 characters. Clean at 0.26 or more, a loop under
  0.20, ambiguous between. The **full-budget subset** holds the requests whose outputs are clean and at least 1500
  tokens in both compared configurations.
- **Content check:** `longgen_essay` (ten article prompts), Nemotron B2 and B4 on ws, n = 10. The cost per token
  depends on content; this task shows by how much. No quality claim.
- Prompts are 1,050–1,890 tokens, so a request ends at about 3,300–3,830 cache rows. The tasks measure long context
  and long generation together, and the prompt length is reported beside every number.
- The predictions for these runs are committed before the first measured run.

**Environment.** `dlmeval.envrecord` records the following at the start and the end of every run:

| host | recorded |
|---|---|
| ws | `nvidia-smi`: clocks, power limit, persistence mode, temperature, driver, GPU compute processes |
| orin | `nvpmodel -q`, `jetson_clocks --show` (where readable without root), GPU and EMC frequency, the nvmap page-pool parameters, every thermal zone |
| m4 | `pmset -g`, `pmset -g therm`, OS version |
| every host | versions, load average |

**Historical runs.** A published run fills a final cell only when all of these hold:
- **The executable is equivalent:** the same `artifact.json` sha256 for TVM. For HF and `torch.compile`: the same model
  revision, dtype, torch, transformers and runner arguments.
- **The runtime configuration is equivalent:** runner arguments, graph set, width and fold.
- **The request ids and scoring are the same.**
- **The runner code passed the equivalence checks on that host.**

Anything else is cited as historical. Output agreement on a subset is supporting evidence only. Two more limits:
- Historical runs carry no per-request peak memory, so memory cells come from new runs.
- Historical Fast-dLLM v2 runs, in every configuration, had one extra device sync per request inside the timed
  region: the runner's former prefill hook. Any pairing of historical and new Fast-dLLM v2 latency says so.

**Equivalence** means:
- token-identical responses, equal `generated_tokens` and equal forward counts, on the same request ids;
- when a comparison fails, the reference runner is rerun the same day before concluding, to separate a code
  difference from nondeterminism.

## Tasks

| task | lm-eval task (`dlmeval/run/tasks/`) | metric |
|---|---|---|
| gsm8k | `gsm8k_local` | exact match on the final answer, boxed-aware (lm-eval's flexible extract is secondary) |
| math500 | `minerva_math500_local` | math-verify against the dataset's own answer |
| humaneval | `humaneval_local` | pass@1 |
| humaneval_plus | `humaneval_plus_local` | pass@1 |
| mbpp | `mbpp_local` | pass@1 |
| mbpp_plus | `mbpp_plus_local` | pass@1 |
| ifeval | `ifeval` | prompt-level strict accuracy (instruction-level loose is secondary) |
| gsm8k_multi18, gsm8k_multi24 | `gsm8k_multi18_local`, `gsm8k_multi24_local` (`longgen/`) | `problem_acc` (`answered_frac` is secondary); long generation only |
| longgen_essay | `longgen_essay_local` (`longgen/`) | `words`, informational; long generation's content check only |

gsm8k and humaneval are the **calibration tasks**: the selector was fitted on them. The other five are
**held out**. Prompts use each task's chat template and few-shot setting as `dlmeval/run/eval.sh` builds them.
Generation is greedy, batch 1, with up to 2048 new tokens.

## Request runs

```bash
scripts/05_run.sh suite sdar B4 --tasks gsm8k,humaneval --n 50     # the first 50 documents of each task
scripts/05_run.sh suite sdar B2 --tasks all                        # full sets
scripts/05_run.sh suite sdar B4 --tasks gsm8k --n 50 --dry-run     # what would run, and what is done
```

Each (model, preset, configuration, task, document set) is one **run**:
`<DLMEVAL_OUT>/<model>/<preset>/<config>/<run id>/`. Its `manifest.json` is written once when the run starts. It
records the following:
- the configuration with its build and runner arguments;
- the artifact's hash;
- the TVM provenance and this repository's commit;
- the environment.

`done.json` is written at the end. A rerun with the same manifest resumes or skips, and anything else gets a new run
id, so no result is ever overwritten. Every document's metrics and every request's latency are kept
(`lm_eval_requests.jsonl`).

## Peak memory and instrumented runs

Every request run samples **peak memory** (`dlmeval/memory.py`). A host thread reads one counter every 5 ms and
never synchronizes the device. Its baseline is read before the model loads. Each request records:
- `peak_mem_bytes`, the counter's largest value during the request;
- `peak_mem_above_baseline_bytes`;
- the counter's name and its scope.

| host | counter | scope |
|---|---|---|
| ws (discrete CUDA GPU) | `nvml_used`: NVML device memory in use | device. No other compute process may use the GPU. Graphics contexts, such as a desktop's X server, are recorded at start |
| orin (Jetson) | `meminfo_used`: `MemTotal − MemAvailable` | system, unified |
| m4 (Metal) | `phys_footprint` of the process (Metal buffers included) | process |

`python -m dlmeval.memory check --device <dev>` validates a host's counter. It allocates 1 GiB from torch, then 1 GiB
from TVM. The counter, and the sampler's peak, must each move by 0.95–1.10 GiB. Runner argument `mem_sample_ms=0`
turns the sampler off. Profiles (`dlmeval.profile.run`) run without it. The sweeps (`dlmeval.steps sweep`) pass the
protocol's interval, because they measure peak memory.

**Memory on orin: the nvmap page pool is off.**
- The Tegra nvmap driver keeps freed GPU pages in a page pool (L4T R36: `enable_page_pools=Y`, about 1.9 GiB), and the
  kernel counts them as used.
- While the pool holds pages, it serves new allocations without moving `MemAvailable`. A 1 GiB allocation then moves
  `meminfo_used` by about 0.01 GiB, and a peak above the baseline undercounts by up to the pool's size.
- Runs that measure memory therefore run with the pool off. Changing it needs root:

  ```bash
  echo N | sudo tee /sys/module/nvmap/parameters/enable_page_pools   # before; Y restores it
  ```

- Every `meminfo_used` reading (`memory check`, `memory read`) and every environment record carries the pool's
  parameters (`nvmap`), so a run says which state it measured in.

This is a deviation from protocol 1.0, which names the counter but not the pool. The counter is unchanged.

**Instrumented runs** split each request into **prefill and decode**. Runner argument `instrumented=1` times every
forward that the port's profile spec classifies as `prefill`, with a device sync before and after it
(`dlmeval/run/prefill.py`). The request then records:
- `prefill_latency_s` and `prefill_forwards`;
- `decode_latency_s` = latency − prefill;
- `decode_tokens_per_s`.

The syncs cost time, so headline latency always comes from uninstrumented runs. The reports never pick a run with
`instrumented=1` as a configuration's run. Run instrumented subsamples under a variant tag:

```bash
scripts/05_run.sh suite sdar B4@instr --tasks gsm8k --n 25 --args instrumented=1
python -m dlmeval.report.instrumentation --ref off=<run> --cmp instr=<run> --out <new dir>   # identity, overhead, split
```

## Pairing with the published runs

With `DLMEVAL_HISTORY` set, the reports pair new runs with the published ones per (model, preset, configuration,
task) (`dlmeval/report/runs.py`). Historical runs were recorded under their development names, and
`configs/history.toml` maps them to B0, B1 and B2. The grid cells, and the named configurations that equal a grid
cell (c0, B3 and B4 usually do), are found under the grid's names. When both exist, the run covering the most
documents is used.

## Reports

`scripts/06_report.sh` makes the latency report (per configuration and task, with paired speedups over B0) and the
accuracy report (per task: Wilson intervals and a paired exact McNemar test against B0, per document). See `docs/06_analysis.md`.
