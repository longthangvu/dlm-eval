# E3.4: the decoding loop's host transitions, round by round

The guessed-state loop's host-side code was cut twice, exactly (the compiled model is unchanged and
every decision is the same):

| round | loop | what it changed |
|---|---|---|
| round 0 | before both cuts | every transition and acceptance flag read on the host, one sync each |
| round 1 | one sync per guessed call | transitions split into a once-per-logits part and a device-only apply; all d candidates and their carry flags built on the device and read in one sync; acceptance, stop and mask flags read in one sync; the segment bias built once per block layout |
| current | fewer torch ops per guessed call | acceptance by equality only (the needs-a-forward term is implied); the d + 1 reached states prepared and transitioned batched on a leading axis (Nemotron's top-k stays per candidate) |

This repository ships only the current loop. The two patches bring back the earlier rounds:

- `round1.patch`: current → round 1. The reverse of the non-test part of development commit `86dda77`,
  rebased on this repository's layout (4 files, +46 / −99).
- `round0.patch`: round 1 → round 0, applied after `round1.patch`. The reverse of the non-test part of
  development commit `33d636e` (6 files, +71 / −210; it also removes the cached segment bias in
  `build/spec.py` and `run/bare_runner.py`).

Each patch changes only loop code, so every round decodes the same tokens. The tiny-model loop tests
(`tests/models/test_*_multistep.py`, tokens equal to the reference `generate` at d = 0..3, one forward saved
per accepted guess) pass at every round. Only the unit tests of the helpers a round predates fail there.

## Commands

From a shell with `env.local.sh` sourced, in this directory's repository root, on a CUDA machine:

```bash
history/e34/hostcount.sh current            # all three models
history/e34/hostcount.sh round1
history/e34/hostcount.sh round0
```

For each model, each call runs `dlmeval.profile.hostcount` twice, on the preset's B4 and on its base row:
B4's build at d = 0 through our loop (`guesses=0 guesses_impl=ours`). The outputs go to
`<DLMEVAL_OUT>/hostcount/<preset>/<model>/{B4,B4_base}@<round>.json`. Each output records `code_commit`. In a
patched copy that is the commit plus the patches, as the copy's `SOURCE` file names them.

The patched copy is made by `history/e34/copy.sh <round1|round0>`. It prints the copy's path,
`<DLMEVAL_OUT>/e34/src/<round>_<commit>`, made from HEAD (uncommitted changes are not in it). The configurations
`B4@round1` and `B4@round0` run from that copy: `scripts/05_run.sh` makes it if needed and runs the step with the copy
as its working directory, because `python -m` imports the working directory's `dlmeval`. For example:

```bash
scripts/05_run.sh suite sdar B4@round1 --tasks gsm8k,humaneval --n 50   # request level (configs/runs.toml item 8s)
scripts/05_run.sh profile sdar B4@round1                                 # a ledger profile of B4 at round 1
```

## Reading the counts

`hostcount` splits each request's host work into regions: `fwd` (the model call), `bias`, `chain` (building
the guesses) and `loop` (everything else). Its `per_call` block gives syncs, kernel launches, D2H copies and
top-level torch ops per model call. The E3.4 figures are:

- **syncs per guessed call:** `per_call` syncs summed over all regions, on the B4 row;
- **extra torch ops per guessed call:** `per_call` ops summed over `bias`, `chain` and `loop` on the B4 row,
  minus the same sum on its base row. The `fwd` region is the model call, the same in every round.

Historical values on ws (development artifacts `*_g3_cap8k`, the B4 widths: Nemotron d = 2, Fast-dLLM v2
d = 3, SDAR d = 2; 2 GSM8K requests of 256 tokens after one warm-up):

| model | syncs, round 0 → round 1 | extra ops, round 1 → current |
|---|---|---|
| Nemotron | 169.6 → 6.1 | 138.3 → 105.2 |
| Fast-dLLM v2 | 18.7 → 8.6 | 80.5 → 60.3 |
| SDAR | 11.9 → 3.2 | 52.5 → 38.0 |

On orin, torch.profiler gets no CUDA runtime events. Syncs, launches and copies come out null there, and only
ops and CPU time hold. Metal has no `hostcount`: the m4 rows come from the ledger profiles.
