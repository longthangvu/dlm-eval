# Where each measurement comes from

The code and configurations behind each measurement on our CUDA machines (`ws`: RTX 4500 Ada, `orin`: Jetson Orin NX)
and on Metal (`m4`: Mac mini M4). Paths are relative to the repository root. Our result files are not in this
repository. The outputs named below are where a run writes, under `DLMEVAL_OUT` (default `runs/`).

`d` is the speculation width (`guesses` in the runner arguments). "Fold" is SDAR's commit folding (`merge_commit`).
Builds and configurations are defined in [`configs/`](../configs), one file per model.
[`dlmeval/configs.py`](../dlmeval/configs.py) expands the `[grid]` table into the `grid_*` names used here.

## Hardware: memory bandwidth and matmul throughput

| | |
|---|---|
| Code | [`dlmeval/profile/peaks.py`](../dlmeval/profile/peaks.py): `bandwidth` (1 GiB read and copy), `gemm` (8192 × 8192 matmul), `fit_bw` |
| Our values | [`configs/hardware.toml`](../configs/hardware.toml), `calibrated` entries |
| Data type | CUDA: BF16. m4: FP16. We have no FP16 measurement on CUDA; the script takes `--dtype fp16` |

`bw_GBps` is the fastest of the read, the copy and the LM-head matmul. The `m4` matmul value in `hardware.toml` (3.82
TFLOP/s) is the best rate seen in the kernel microbenchmark below. `peaks.py` itself gave 2.45.

## Forward cost: Nemotron at 32, 64, 96 and 128 rows, 256 past tokens

| | |
|---|---|
| Code | [`dlmeval/select/kind_bench.py`](../dlmeval/select/kind_bench.py) |
| Rows | call kinds `block` (32), `block_m1` (64), `block_m2` (96), `block_m3` (128); the value is `ms["256"]` |
| Build, CUDA | `sel_tw` or `sel_ng` in [`configs/nemotron_diffusion.toml`](../configs/nemotron_diffusion.toml) |
| Build, m4 | `sel` (`sel_g1` stops at 64 rows) |
| Output | `kinds/<preset>/nemotron_diffusion_<build>.json` |

## Baselines: B0, B1, B2, all three models

| | CUDA | m4 | code |
|---|---|---|---|
| B0, Hugging Face eager | BF16 | BF16 | [`dlmeval/run/runner.py`](../dlmeval/run/runner.py), `dlmeval/models/<model>/runners.py` |
| B1, `torch.compile` | `compile=dyn` (dynamic shapes) | `compile=auto` | the same |
| B2, generic TVM | build `b2`, BF16 | build `b2`, FP16 | [`dlmeval/run/bare_runner.py`](../dlmeval/run/bare_runner.py), [`dlmeval/build/`](../dlmeval/build) |

All three are run by [`dlmeval/run/suite.py`](../dlmeval/run/suite.py), which writes to
`<model>/<preset>/<config>/<run id>/`. [`docs/03_builds.md`](03_builds.md) says what B2 contains. It includes the
attention kernels in [`patches/tvm/`](../patches/tvm), so it is not stock TVM.

## Fixed configurations on the optimized build

| | CUDA (build `sel_tw`) | m4 (build `sel`) |
|---|---|---|
| Nemotron, d = 0–3 | `grid_tw_d0_none` … `grid_tw_d3_none` | `grid_pl_d0`, `grid_pl_d1` (build `sel_g1`); `fixed_d2`, `B3` (d = 3) |
| Fast-dLLM v2, d = 0–3 | `grid_tw_d0_none` … `grid_tw_d3_none` | `grid_pl_d0` … `grid_pl_d3` |
| SDAR, fold on, d = 0–2 | `grid_tw_d0_none` … `grid_tw_d2_none` | `grid_pl_d0` … `grid_pl_d2` |
| SDAR, fold off, d = 0 | `grid_nofold_tw_d0_none` | `grid_nofold_pl_d0` |

- `none` means that no CUDA graphs are used.
- SDAR stops at 2 because its blocks take 4 steps, so a third guess cannot be used.
- The decoding loops are in `dlmeval/models/<model>/multistep.py` and
  [`dlmeval/run/multistep_driver.py`](../dlmeval/run/multistep_driver.py). SDAR's is in
  [`dlmeval/models/sdar/decode.py`](../dlmeval/models/sdar/decode.py).

## Kernel check: BLAS library against TVM-generated kernels, Nemotron, d = 0 and 1

We compared cuBLAS with TVM's kernels on CUDA. Metal builds have no BLAS library option, so `m4` has no request-level
comparison.

| matmul kernels | configurations (`ws`, `orin`) | build |
|---|---|---|
| cuBLAS, no tuning | `gemm_cublas_d0`, `gemm_cublas_d1` | `gemm_cublas` |
| TVM, default schedule (DLight) | `gemm_dlight_d0`, `gemm_dlight_d1` | `gemm_dlight` |
| TVM, tuned (MetaSchedule) | `gemm_tuned_d0`, `gemm_tuned_d1` | `gemm_tuned` |
| cuBLAS, other kernels tuned | `gemm_tuned_cublas_d0`, `gemm_tuned_cublas_d1` | `sel_ng` |

- The library is selected by `offload_cublas` in [`dlmeval/build/pipeline.py`](../dlmeval/build/pipeline.py), with the
  patterns in [`dlmeval/build/patterns.py`](../dlmeval/build/patterns.py). The export flag is `--cublas`.
- Per matmul, on CUDA and `m4`: [`dlmeval/bench/shape_invariance.py`](../dlmeval/bench/shape_invariance.py) times torch
  (cuBLAS or MPS) against TVM's kernels at 1–256 rows. It writes `bench/<preset>/shapeinv_<preset>.json`.

## ROCm

There is no ROCm support in this repository, and we have not run any of this on AMD hardware. The pieces a port needs are listed in
[`docs/01_setup.md`](01_setup.md), "Adding a backend". For the kernel check, the place to change is `offload_cublas`.
At our pinned commit, TVM's own BLAS path for ROCm is hipBLAS (`python/tvm/relax/backend/rocm/hipblas.py` in the TVM
tree).
