# 05 End-to-end evaluation

> **Protocol: not frozen yet.** This page describes how request runs are made and recorded. The measurement
> protocol will be frozen into `configs/protocol.toml` and this page before the final runs, and every run after
> that records its hash. It will fix the sample sizes, repeats, the latency statistic and its interval, the
> peak-memory counters, and the rule for reusing historical runs.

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

## Pairing with the published runs

With `DLMEVAL_HISTORY` set, the reports pair new runs with the published ones per (model, preset, configuration,
task) (`dlmeval/report/runs.py`). Historical runs were recorded under their development names, and
`configs/history.toml` maps them to B0, B1 and B2. The grid cells, and the named configurations that equal a grid
cell (c0, B3 and B4 usually do), are found under the grid's names. When both exist, the run covering the most
documents is used.

## Reports

`scripts/06_report.sh` makes the latency report (per configuration and task, with paired speedups over B0) and the
accuracy report (per task: Wilson intervals and a paired exact McNemar test against B0, per document). See `docs/06_analysis.md`.
