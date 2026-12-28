# 07 Full runs

The final evaluation combines the published runs (`DLMEVAL_HISTORY`) with the runs that did not exist yet.
`configs/runs.toml` lists the missing runs, and `scripts/07_full.sh` runs them for one preset:

```bash
scripts/07_full.sh ws --dry-run            # every item for ws: its steps, done or left, and the existing runs it pairs with
scripts/07_full.sh ws                      # run them on ws, in budget order
scripts/07_full.sh ws --item 4 --item 4k   # only these items
scripts/07_full.sh orin --model sdar       # only one model's steps (a device's disk: one model's builds at a time)
```

Every step writes under `DLMEVAL_OUT` and skips what is finished, so you resume by rerunning the same command
(`dlmeval/steps.py`). Two kinds of item never run by default:
- an item with `needs` waits for a later piece of the evaluation;
- an item with `when` depends on a decision made elsewhere and runs only when you name it with `--item`.

Profiles that would run the same executable twice run once. On m4, c0 and B4 of Nemotron are the same build with
the same arguments, so the second profile is listed as "the same executable as" the first.

## The run list, in budget order

Builds come first, then the headline measurements, then the ablations, then the sweeps. "n" is the number of
documents (suite) or of requests after the warm-up (profile, sweep). Ablation runs use the calibration tasks
(gsm8k and humaneval, first 50 documents) unless stated.

| item | hosts | what |
|---|---|---|
| 5a | ws, orin | E3.1 builds: `gemm_dlight`, `gemm_cublas`, `gemm_tuned` (Nemotron; on orin, `gemm_tuned` tunes for about 0.6 h) |
| 6a | all | E3.5 / E3.3 builds: `b2_dense` and the chain builds |
| 4 | all | ledger profiles of B4, c0 and B2, n = 10, Nemotron first (remaining cost, `docs/06_analysis.md`) |
| 4k | all | the reference-kernel latency of those rows: `kind_bench` on their builds |
| 0 | all | runner equivalence: B0 (HF) and B1 (`torch.compile`) on gsm8k ids 0–9 against the published runs. Published B0/B1 cells count only once this gate passes on the host |
| 1 | all | B0–B4 instrumented (`<config>@instr`, `instrumented=1`), the first 25 documents of all 7 tasks: the prefill split and peak memory |
| 2 | m4 | B3 Nemotron (d = 3) on the held-out tasks |
| 2p | all | c0, B3 and B4 on HumanEval+ ids 0–49: the grid runs that hold their other tasks never ran HumanEval+ |
| 2c | ws | SDAR c0 on ids 0–49 of the other 6 tasks, on the shipped fold build. The published ws c0 runs used a no-fold build that is not shipped |
| 3 | ws | B4 full-set quality, 7 tasks |
| 3b | ws | B0, B1, B2 full sets again where a published run fails the reuse rule (*when*) |
| 5 | ws, orin | E3.1: Nemotron with 4 GEMM implementations × d = 0, 1, 2, in one session |
| 5r | ws, orin | E3.1: the d = 0 rows again at the end of that session (drift) |
| 5m | all | E3.1: the per-projection microbenchmark (`dlmeval.bench.shape_invariance`) |
| 6 | all | E3.5 / E3.3: `B2_dense` and the chain steps, request level |
| 6k | all | E3.3: forward microbenchmarks, concatenation against the in-place window (Fast-dLLM v2) |
| 7 | orin, m4 | E3.2: SDAR with the fold off at d = 2 (`nofold_d2`) |
| 8 | ws, orin | E3.4: host work per model call on B4 and its d = 0 row (`hostcount`; on orin, ops and CPU time only) |
| 8p | all | E3.4: the ledger of B4's d = 0 row |
| 8r | ws | E3.4: `hostcount` at the historical loop rounds (`history/e34/`) |
| 8s | ws | E3.4: B4 at the current loop, round 1 and round 0, in one session, request level |
| 9 | ws | E2.1: HF-eager loop logs at 2048 tokens on the held-out tasks (the saturation replay) |
| 10c | all | context sweep on B2 and B4: padded GSM8K prompts of 256–4096 tokens, 256 new tokens, n = 5, with peak memory |
| 10g | all | generation-budget sweep on B2 and B4: 128–2048 new tokens, n = 5, with peak memory |
| 11 | all | B1's cold compile at 2048 tokens with an empty Inductor cache |
| 12 | m4 | timed exports (wall, peak RSS, library size) of every m4 build |
| 13 | all | repeats of B4 and the cell it was compared with, in a later session, where B4 won by under 5% (*when*; the cells per preset and model are listed in `runs.toml`, and the completion matrix checks them) |
| 14a | all | long generation (protocol 1.1): SDAR and Fast-dLLM v2 on `gsm8k_multi18`, B4 then B2, n = 25 |
| 14b | all | long generation: Nemotron on `gsm8k_multi24`, B4 then B2, n = 25 |
| 14c | ws | long generation: SDAR and Fast-dLLM v2 B0 on `gsm8k_multi18`, n = 25 |
| 14d | ws | long generation: Nemotron B0 on `gsm8k_multi24`, n = 25 |
| 14e | ws | long generation, content check: Nemotron B4 then B2 on `longgen_essay`, n = 10 |

Items 14a–14e are protocol 1.1's long-generation runs (`docs/05_end_to_end.md`). B4 runs before B2, so a B2 that
runs out of memory comes last in its model's sequence. Out of memory on every attempt is recorded as the
configuration's limit, and the step counts as finished. On orin, run them with the nvmap page pool off, as every
earlier memory measurement was.

## The completion matrix

`python -m dlmeval.report.completion --eval <selector eval.json> --out <new dir>` lists every cell the final
evaluation needs. Those are:
- the headline B0–B4 and c0 runs on each preset;
- the full-set quality runs;
- every step of the list above;
- the specialized baselines.

Each cell gets one status:

| status | meaning |
|---|---|
| `complete` | a new run covers it |
| `historical-compatible` | a published run passes the protocol's reuse rule; its path and sha256 are kept |
| `scheduled` | an item above produces it, with the reason the published run does not count |
| `infeasible` | the configuration does not exist for the preset, with the reason |
| `pending-research` | a specialized baseline, until its research names the engines |
| `unassigned` | none of the above |

The matrix exits 1 while any cell is unassigned. Run it before the final runs start, and again after they finish:
then every cell must be complete, historical-compatible, failed or infeasible. A long-generation step that ended at
a recorded limit is complete, with the detail "recorded limit". It also names the repeat cells for
item 13, from the selector evaluation's measured margins. Item 13 lists them per preset and model; a repeat cell the
item omits, or a listed cell that is no repeat, is unassigned. A repeat cell is complete once its runs are done.

## Disk on ws

The ws disk holds at most three new artifacts beside the published ones. Build in batches:

```bash
scripts/07_full.sh ws --item 6a      # or scripts/03_build.sh <model> <builds…>
scripts/07_full.sh ws --item 6 --item 6k
scripts/03_build.sh fast_dllm_v2 b2_dense chain_fix1 chain_fix2 --remove   # then the next batch
```

`--remove` refuses the published (`historical`) builds.

## Several machines

Each machine runs its own preset's items and writes into its own `DLMEVAL_OUT`. The reports read every preset's
results from one place. Copy each machine's `DLMEVAL_OUT` tree (`profile/<preset>/…`, `<model>/<preset>/…`,
`sweep/<preset>/…` and so on) to the machine that runs `scripts/06_report.sh`. The paths contain the preset, so the
trees merge without collisions. Alternatively, keep each machine's tree at `<DLMEVAL_HISTORY>/<preset>/dlmeval/`: the
run resolver, the planner and the completion matrix read another preset's results there (`dlmeval.paths.out_for`).
