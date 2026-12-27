# 06 Analysis

```bash
scripts/06_report.sh --all [--presets ws orin m4] [--dry-run]     # every report whose inputs exist
scripts/06_report.sh --only latency,accuracy                      # some of them
scripts/06_report.sh --all --paper-dir <paper>                    # also snapshot the data and draw the figures
```

`scripts/06_report.sh` (`dlmeval.report.all`) writes one new directory, `<DLMEVAL_OUT>/report/<UTC stamp>_all/`. Each
report gets its own subdirectory, and `index.json` lists every command, what ran, and what was skipped for lack of
inputs. Every report reads both the new runs and the published ones (`DLMEVAL_HISTORY`). No report overwrites an
earlier output.

| report | module | what it shows |
|---|---|---|
| `latency_<preset>` | `dlmeval.report.latency` | paired request latency of B0, B1, B2, c0, B3 and B4 per model and task (request 0 and requests that compiled a graph are dropped), with 95% paired-bootstrap intervals; generated lengths; against B2, the identical-output subset and per-forward cost; B1's initial, steady-state and observed latency; geometric means over the protocol's task groups (HumanEval+ folded into HumanEval, MBPP+ counted once on prompts shared with MBPP) and over the 7 tasks |
| `accuracy` | `dlmeval.report.accuracy` | task accuracy on ws (full sets): B1, B2 and B4 against B0, paired per document |
| `selector` | `dlmeval.select.evaluate` | each selection mode against the measured grid: oracle, regret, gain over c0 |
| `b4check` | `dlmeval.report.b4check` | per preset and model: the configured B4 is the grid cell of the frozen `cost` choice, and every run the tables report for B4 ran it (fails otherwise) |
| `config_cost` | `dlmeval.report.config_cost` | what configuring costs: the workflow's stages against exhaustive end-to-end tuning |
| `instrumentation` | `dlmeval.report.instrumentation --presets` | item 1's instrumented runs (`<config>@instr`): the prefill / decode split and peak memory per preset, model and config, each run against its headline run (output identity, latency overhead). Given run directories instead (`--ref`, `--cmp`), the Phase 8 check of one run against sampler-on and instrumented runs |
| `completion` | `dlmeval.report.completion` | from the selector evaluation: every cell the final evaluation needs, and its status (`docs/07_full_runs.md`) |
| `sweeps` | `dlmeval.report.sweeps` | items 10c and 10g: latency, throughput and peak memory of B2 and B4 as the prompt (256–4096) or the generation budget (128–2048) grows, with each host's limits (`kv_cap`, out of memory) |
| `deploy` | `dlmeval.report.deploy` | per deployed build: export time and peak RSS (stage log), library and parameter size, load time; B1's cold start (item 11) |
| `repeats` | `dlmeval.report.repeats` | item 13: each repeat cell's latency drift between its first session and a later one (ids 1–49, paired-bootstrap interval), the margin that decided B4 in each session, and the temperatures each run recorded |
| `replay`, `saturation` | `dlmeval.select.replay`, `dlmeval.report.saturation` | E2.1: what wider guessing would buy, replayed offline on the HF loops, against the measured grid |
| `ablation` | `dlmeval.report.ablation` | E3.1–E3.5: each mechanism's paired net gain over its reference |
| `ledger_<preset>_<model>`, `remaining` | `dlmeval.profile.analyze`, `.summary`, `dlmeval.report.remaining` | where a request's time goes, and what remains above the reference kernels (this page, below) |
| `principles` | `dlmeval.paper.principles` | the analytical figures from the selector's inputs and the peaks |

Every report writes `provenance.json` beside its tables (`dlmeval.report.prov`): the script, this repository's commit,
the creation time and every input file with its sha256 and run id, so each reported number traces to its raw records.
Paths are relative to the root they lie under (`out/`, `history/`, `repo/`). The steps that find their own inputs (the
selector evaluation, the replays, the ledgers and summaries, the principles analysis) run through
`dlmeval.report.traced`, which records the data files the step actually opened: `selector/provenance.json`,
`replay/<model>_2048.provenance.json`, `provenance/{ledger,summary}_<preset>_<model>.json` and
`principles/provenance*.json`.

With `--paper-dir`, each report's JSON is also snapshotted into `<paper>/data/` with `PROVENANCE.tsv`, and the
motivation, hardware and principles figures are regenerated into `<paper>/figures/` and `<paper>/tables/`.

The rest of this page explains how a profiled request is turned into the remaining-cost table and figure. Each step reads only
the output of the step before it, so you can re-run any step on its own:

```
dlmeval.profile.run      three runs of the same requests: untraced, traced, count
        │                   (untraced/  traced/  count/  under <root>/<config>/<backend>_<task>_<len>/)
        ▼
nsys_parse | xctrace_parse   traced/trace.sqlite (CUDA) or the Instruments XML export (Metal)
        │                    -> traced/windows.json   (the parser interface, below)
        ▼
dlmeval.profile.analyze  joins windows + count forwards + untraced host stamps
        │                -> <root>/summary/{ledger.csv, ledger_requests.csv, steps.csv, checks.json, ...}
        ▼
dlmeval.profile.summary  one JSON per (model, config): cells by role, forwards, wall, peak memory
        │
        ▼
dlmeval.report.remaining remaining.json, remaining.md, remaining.png (+ provenance.json)
```

## 1. Profiling runs

`scripts/05_run.sh profile <model> <config>` runs `python -m dlmeval.profile.run <model> --backend bare --artifact-dir
<artifact> --task gsm8k --n 10 --max-new-tokens 256 --kind <kind> --out <root>/<config>/bare_gsm8k_256` once per kind,
where `<root>` is `<DLMEVAL_OUT>/profile/<preset>/<model>`. It runs the same N prompts three times, in three
processes:

| kind | what it records | used for |
|---|---|---|
| `untraced` | per-request wall time, and a host timestamp at every forward entry and request end (no device sync) | the ledger's budget: every millisecond in the ledger is untraced time |
| `traced` | the same requests under Nsight Systems (CUDA, NVTX ranges) or Instruments Metal System Trace (Metal, os_signpost) | how each forward window's time divides between GPU classes and exposed host |
| `count` | per forward: kind, rows, past length, committed tokens, host syncs | the policy's view of each window (roles, rows read) |

All three runs must decode the same tokens: each request records the sha1 of its output ids. analyze flags any
request where the three runs disagree in output or forward count, and leaves it out of the ledger.

## 2. The parser interface: `windows.json`

A trace parser turns one traced run into JSON with this shape. `nsys_parse.windows(trace.sqlite)` writes it on CUDA
and `xctrace_parse.windows(traced_dir)` on Metal. **A new backend needs only a parser that writes the same JSON**;
analyze and everything after it stay as they are.

```
{"windows":  [ one per forward, in launch order ],
 "requests": [ one per request ],
 "unclassified": [{"name", "ms"}],        # the largest GPU work no kernel class matched (refine kernel_classes.py)
 "diag": {...}}                           # optional, parser-specific (xctrace: signpost and label coverage)
```

**Window** = from a forward's launch to the next forward's launch, or to the request end for the last forward.
All times are in ms.

| field | meaning |
|---|---|
| `request_id`, `i`, `kind`, `rows`, `past` | identity: the forward's ordinal in its request, its call kind, query rows and past (KV) length |
| `wall_ms` | window wall time |
| `fwd_host_ms`, `policy_host_ms` | host time inside the forward call / after it (the decoding policy) |
| `gpu_busy_ms` | union of GPU activity clipped to the window |
| `exposed_host_ms` | `wall_ms - gpu_busy_ms`: time the GPU sat idle |
| `fwd_idle_ms`, `policy_idle_ms` | the idle time split between the forward and policy segments |
| `syncs`, `d2h` | host syncs and device-to-host copies in the window (null on Metal) |
| `<part>.<class>` | GPU ms by where the work was launched (`forward`, `attn`, `lm_head`, `policy`) and kernel class (`gemm`, `attention`, `copy`, `weight_copy`, `elementwise`, `other`; `kernel_classes.py`, or the bare artifact's kernel map) |
| `fwd_launch_ms`, `fwd_launches`, `fwd_tail_wait_ms`, `fwd_gpu_*` | CUDA only: the host-side split of the forward call (optional) |

**Request** fields: `request_id`, `wall_ms`, `setup_ms` (from the request start to its first forward), `forwards`,
`gpu_busy_ms`, `syncs`, and on CUDA `graph_captures` and `graph_launches`.

A bare-TVM run classifies its kernels by the artifact's kernel map, which `run.py` copies into the run directory.
Kernel names alone cannot tell a projection GEMM from an attention matmul. Without the map the parser stops and asks
for `python -m dlmeval.build.kernel_map --artifact-dir <artifact>`.

## 3. The ledger

`dlmeval.profile.ledger` places every millisecond of an untraced request in exactly one **cell** of one window. Each
cell's time is also split between **groups**: `floor`, plus headroom groups G and B1–B5. Groups are a diagnostic of
the ledger itself. The remaining-cost report uses only the cells, summed over groups.

GPU cells are the traced class times, scaled to the window's untraced GPU-busy time. Exposed host time is split
between the forward and policy segments:

| cell | what it is |
|---|---|
| `gemm` | projection matmuls |
| `attn_cache` | attention over the cache (score, softmax, value matmuls, fused attention kernels) |
| `kv_copy` | KV-cache copies and replacements |
| `elementwise` | norms, RoPE, activations, residual adds, casts |
| `weight_copy` | a bare build's per-call weight transposes |
| `lm_head_read` | the LM head at the width covering the rows the policy reads |
| `lm_head_ignored` | the rest of the LM head (rows nobody reads) |
| `policy_gpu` | GPU work launched between forwards (the decoding policy's kernels) |
| `other_gpu`, `unattributed_gpu` | unmatched kernel classes; GPU-busy time no traced kernel accounts for |
| `host_launch` | exposed host time in the forward segment (launches, framework) |
| `host_policy` | exposed host time in the policy segment (readback, policy in torch, syncs) |
| `setup` | request time before the first forward window |

Each window also has a **role**, taken from the count run:
- `step`: a denoising forward;
- `commit`: a block-append forward that commits tokens;
- `refresh`;
- `prefill`.

## 4. Cells to report categories

`dlmeval.report.remaining.CATEGORY` maps every ledger cell to exactly one category. A test checks that the mapping
covers `ledger.CELLS`, and an unknown cell is an error, never silently dropped. Prefill windows are reported as
prefill whatever their cells:

| category | ledger cells |
|---|---|
| GEMM | `gemm`, `lm_head_read`, `lm_head_ignored` |
| attention | `attn_cache` |
| KV-cache operations | `kv_copy` (copy and replace) |
| other GPU work | `elementwise`, `weight_copy`, `other_gpu`, `unattributed_gpu` |
| decoding policy (GPU and host) | `policy_gpu`, `host_policy` |
| exposed host time | `host_launch`, `setup` |
| prefill | every cell of a `prefill` window |

The report also lists, per (model, preset, config):
- forward counts by kind, role, rows and past;
- peak device memory.

## 5. Ledger summaries

```
python -m dlmeval.profile.summary <root>/summary --preset <preset> [--config <row>=<eval config>] --out <new dir>
```

This writes one `<model>.<preset>.<config>.json` per profile row, in the schema documented in the module and in
`dlmeval.report.remaining`. Requests of every task of a row are pooled. `--context` selects one context length
(default 0, the generation-length runs). Peak memory is the largest of the pooled untraced runs, and the summary
names the key it came from:
1. `device_used_delta_peak_gib`: bare runs, device memory above the pre-load baseline;
2. `mps_driver_allocated_peak_gib`: Metal, the process's Metal driver allocation. The runner samples it only
   every 8 requests, so it is a sampled peak. A run of fewer than 8 requests records 0, which the summary skips;
3. `peak_reserved_gib`: CUDA torch.

## 6. The four quantities

`dlmeval.report.remaining` puts four quantities in separate columns. Each is computed on its own, and no two are
merged:

1. **Documented architectural bound.** Weight-access time `b·P / B` over the decode forwards, where `B` is the
   vendor's documented bandwidth (`configs/hardware.toml`, with sources). No vendor documents a dense BF16/FP16 matmul
   rate for these parts, so there is no documented arithmetic time.
2. **Calibrated execution estimate.** Per forward, `max(b·P / B, 2·r·P / F)`, with the measured achievable `B` and
   `F` (`configs/hardware.toml`, calibrated). This is an estimate, not a lower bound.
3. **Measured reference-kernel latency.** The matched forward microbenchmark of each forward's kind at its past
   length, interpolated in past and multiplied by the count. The report shows it only when `--reference` is given
   for that row.
4. **Actual inference latency.** The untraced request wall, and its categories.

"Above reference, not attributed" is the actual decode time minus the reference-kernel time. It is not called
recoverable compiler overhead.

## 7. Checks against the workspace's own profiles

These checks were run on ws when this repository was made:
- **Nsight:** re-parsing 14 orin Nsight traces (`orin_fold`, `orin_attn_lastr`, `orin_multistep_long`) reproduces
  their stored `windows.json` exactly.
- **orin ledger tables:** re-running analyze reproduces every table to within 2e-12 relative, when given the peaks
  file those summaries used (the 5 December orin peaks).
- **m4 ledger tables:** analyze reproduces `m4_fold` and `m4_multistep` byte for byte.
- **Instruments exports:** every export on ws predates the last parser changes. The bare export reproduces apart
  from a diagnostic field added later; an HF export differs by the `elementwise` class added later.
- **Copy fidelity:** `dlmeval.profile` and the workspace harness give byte-identical output on all of these inputs.

`tests/test_ledger_summary.py` repeats one Nsight check and one Instruments check whenever `DLMEVAL_HISTORY` is set.
