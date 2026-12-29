# 01 Setup

## Requirements

- **CUDA:** an NVIDIA GPU with a CUDA toolkit (12.x; the evaluation used sm_89 and sm_87), and LLVM for the host
  code. On a Jetson (JetPack 6), torch comes from the Jetson index named in `env/requirements-cuda.txt`.
- **Metal:** an Apple-silicon Mac, with Xcode's real Metal toolchain. Xcode 26 ships a stub `metal`:
  `xcrun metal --version` must succeed, and if it does not, run `xcodebuild -downloadComponent MetalToolchain`.
- CMake, Ninja and Python 3.12 or later: the pinned packages in `env/` have no builds for older versions. The code itself
  runs on 3.10 (JetPack 6), but only in an environment you prepared yourself (`--reuse-env`). The models' weights come from the Hugging Face Hub at pinned revisions
  (`dlmeval/models/*/config.py`), about 13 GB for the three.

## Install

```bash
DLMEVAL_PRESET=ws CUDA_ARCH=89 scripts/01_setup.sh cuda    # a published machine: ws or orin (cuda), m4 (metal)
CUDA_ARCH=86 scripts/01_setup.sh cuda                      # any other NVIDIA GPU: the generic `cuda` preset
scripts/01_setup.sh metal                                  # any other Apple-silicon Mac: the generic `metal` preset
. env.local.sh
scripts/00_smoke.sh
```

`scripts/01_setup.sh` does the following:
1. clones `apache/tvm` at `patches/PIN:tvm_base` into `3rdparty/tvm`;
2. applies `patches/tvm/` and `patches/tvm-tirx/` (`git apply`, no commits);
3. builds with `configs/tvm/<cuda|metal>.cmake`;
4. creates `.venv` with tvm-ffi from the checkout and the pinned requirements in `env/`;
5. writes `env.local.sh`, which every script sources.

On Metal, setup also builds `.run/libdlmsignpost.dylib` from `dlmeval/profile/signpost.c` with `clang`. The
traced profiles mark their ranges with it (`docs/06_analysis.md`).

The patched tree is identical to the development branch `patches/PIN:tvm_head`. `PROVENANCE.md` lists the
patches. `--tvm-src DIR` patches and builds an existing clean checkout of `tvm_base`. `--reuse-env FILE`
uses a TVM that is already built, and records whether it is the pinned tree. It changes nothing in that environment:
it lists the pinned requirements (`env/`) that the environment lacks or has at another version, with the `pip`
command to install the missing ones.

`scripts/00_smoke.sh` does two things:
- it prints the environment: torch, the device, the patch set, and whether TVM sees the GPU;
- it runs every model's B2 and B4 on GSM8K: a warm-up and two requests of 128 new tokens.

Pass `--compare <dir>` to compare the output tokens with another machine's smoke run.

## Where things go

| variable | default | what |
|---|---|---|
| `DLMEVAL_PRESET` | set by `01_setup.sh` | the machine preset (below) |
| `DLMEVAL_OUT` | `runs/` | every new result: runs, profiles, reports. Results are written once and never overwritten |
| `DLMEVAL_ARTIFACTS` | `artifacts/` | compiled builds (`docs/03_builds.md`) |
| `DLMEVAL_TUNE` | `tune/` | MetaSchedule tuning databases |
| `DLMEVAL_HISTORY` | none | earlier results to pair with, read only. The published evaluation's results are released separately |

## Machine presets

`configs/presets.toml` defines one preset per machine:
- the compile target;
- the torch device;
- the model dtype of TVM builds (bfloat16 on CUDA, float16 on Metal);
- the attention kernel's occupancy (`ctas_per_sm`);
- the memory budget of one deployment;
- the datasheet bandwidth.

`ws`, `orin` and `m4` are the three machines of the published evaluation. `cuda` and `metal` are generic presets:
- `cuda` takes its target from the local device;
- `metal` uses the M4's target, so set its `gpu_units` to your GPU core count.

### Adding a machine

On a generic preset you can run B0 and B1 as they are. The bare-TVM configurations need builds made and tuned on
the machine itself. A configuration whose build is not defined for a preset does not apply there
(`python -m dlmeval.configs <model>` lists what does). To add a machine:

1. **Make a preset.** Copy `[cuda]` or `[metal]` in `configs/presets.toml` to a new section, then fill in:
   - `mem_budget_gib`: what one run may use;
   - `datasheet_bw_GBps`: with its source;
   - `ctas_per_sm`: the evaluation swept it per device. `DLM_ATTN_CTAS_PER_SM` overrides it for a sweep.

   Then set `DLMEVAL_PRESET` to it.
2. **Add the builds.** In each `configs/<model>.toml`, add a `[builds.<preset>]` table. Copy it from the
   published machine of the same backend (orin for a CUDA device, m4 for Metal) and give the artifacts new names.
3. **Tune.** The first export on the machine is the generic build `b2` without `--reuse-selected`:
   `python -m dlmeval.build.export <model> --name <artifact> <b2's flags minus --reuse-selected and
   --selection-row>`. It tunes with MetaSchedule (an hour or more per model), keeps only the records that beat DLight, and
   writes `<DLMEVAL_TUNE>/<preset>/<model>_<dtype>/selected/`. Every other build then reuses that selection
   (`scripts/03_build.sh <model>`).
4. **Add the configurations.** In each `configs/<model>.toml`, add entries for the preset to `c0`, `B3`, and the
   `[grid]` cells you want to measure. B4 is the configuration selector's choice for one machine, and the frozen
   selector holds only the profiles of ws, orin and m4. To get B4 on a new machine, follow the calibration
   workflow in `docs/04_configuration.md`, then enter its choice as `B4`.

### Adding a backend

The published evaluation covers CUDA and Metal. A third backend, such as ROCm, is not part of this repository.
A port needs the following pieces, each local to one place. For ROCm, [`measurements.md`](measurements.md) ("AMD") says what is
already in place and what is missing:

| piece | where |
|---|---|
| a preset with `backend = "<kind>"` and its TVM target | `configs/presets.toml` |
| the torch device type the runs use | `TORCH_DEVICE` and `tvm_device` in `dlmeval/presets.py` (ROCm torch calls its GPU `cuda`) |
| a TVM build preset | `configs/tvm/<kind>.cmake`, and its case in `scripts/01_setup.sh` |
| the backend's library dispatch and legalization in the bare pipeline | `dlmeval/build/pipeline.py` (`_backend`) |
| `export` flags that are CUDA-only (`--cublas`, `--cuda-graph*`) | `dlmeval/build/export.py`. A backend without them builds the Metal configuration rows |
| a trace parser that writes `windows.json` | `docs/06_analysis.md` §2. The ledger and the reports after it stay as they are |
| a peak-memory reading | the runners' `peak_*` fields (`docs/06_analysis.md` §5) |
