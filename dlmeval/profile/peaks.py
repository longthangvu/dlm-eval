"""A host's measured peaks, for the ledger's roofline floors.

    python -m dlmeval.profile.peaks --device cuda:0 --dtype bf16 --models fast_dllm_v2 sdar nemotron_diffusion \
        --out <DLMEVAL_OUT>/peaks/peaks_<preset>.json
    python -m dlmeval.profile.peaks --refit <DLMEVAL_OUT>/peaks/peaks_<preset>.json   # fit_bw only, no GPU

Writes {"host", "device", "device_name", "dtype", "bw_GBps", "gemm_TFLOPs", "lm_head": {model: {rows: ms}}}:
  bw_GBps      achievable DRAM bandwidth: the faster of a read-only stream (a bf16 sum over 1 GiB) and a
               device-to-device copy of 1 GiB (counting read and write), medians of 50. The weight-bound
               GEMVs of a decode step only read, and stream faster than a copy (ws: 400 against 361 GB/s),
               so a copy-only figure would put measured GEMMs below their floor. Both are kept
               (bw_read_GBps, bw_copy_GBps). Then raised to the 1-row LM-head GEMV's weight-read rate
               where that is faster (bw_lm_head_GBps; m4: 104 vs 97.6 GB/s; fit_bw)
  gemm_TFLOPs  achievable matmul throughput: the median of 20 [8192 x 8192] x [8192 x 8192] matmuls in dtype
  lm_head      the vocabulary GEMM at 1-512 rows per model (lm_scale.measure; the ledger's B1 uses the best
               width covering the read rows), from each port's decoder dimensions

Measured in torch on the device: achievable peaks, not datasheet numbers, so that a floor is a time
the host can actually reach. analyze.py --peaks reads this file.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

TORCH_DTYPE = {"bf16": "bfloat16", "fp16": "float16"}
DTYPE_BYTES = {"bf16": 2, "fp16": 2}


def _timed(fn, device: str, reps: int) -> list[float]:
    from dlmeval.profile.lm_scale import _sync  # noqa: PLC0415

    for _ in range(3):
        fn()
    out = []
    for _ in range(reps):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        out.append(time.perf_counter() - t0)
    return out


def bandwidth(device: str, gib: float = 1.0, reps: int = 50) -> tuple[float, float]:
    """(read-only GB/s, copy GB/s)."""
    import torch  # noqa: PLC0415

    n = int(gib * (1 << 30))
    x = torch.zeros(n, dtype=torch.uint8, device=device)
    y = torch.empty_like(x)
    xb = x.view(torch.bfloat16)
    copy = 2 * n / statistics.median(_timed(lambda: y.copy_(x), device, reps)) / 1e9
    read = n / statistics.median(_timed(lambda: xb.sum(dtype=torch.float32), device, reps)) / 1e9
    del x, y, xb
    return read, copy


def gemm(device: str, dtype: str, n: int = 8192, reps: int = 20) -> float:
    import torch  # noqa: PLC0415

    dt = getattr(torch, TORCH_DTYPE[dtype])
    a = torch.randn(n, n, device=device, dtype=dt)
    b = torch.randn(n, n, device=device, dtype=dt)
    t = statistics.median(_timed(lambda: a @ b, device, reps))
    del a, b
    return 2 * n ** 3 / t / 1e12


def lm_dims(model: str) -> tuple[int, int]:
    """(hidden, vocab) of a model's LM head."""
    from dlmeval import hf  # noqa: PLC0415
    from dlmeval.port import get  # noqa: PLC0415

    port = get(model)
    port.hf_runner()._before_load()
    cfg = port.bare(hf.config(port.hf_id, port.hf_revision)).config
    return int(cfg.hidden_size), int(cfg.vocab_size)


def lm_head(models: list[str], device: str, dtype: str) -> dict:
    from dlmeval.profile.lm_scale import measure  # noqa: PLC0415

    return {m: measure(*lm_dims(m), device, TORCH_DTYPE[dtype]) for m in models}


LM_STREAM_ROWS = 32  # LM-head widths that still just stream the weight (bf16 intensity <= 32 flop/B)


def fit_bw(res: dict, dims: dict) -> dict:
    """bw_GBps = the best of the read and copy benchmarks and the LM-head GEMM at its fastest width up to
    LM_STREAM_ROWS rows, which reads the whole weight: a floor is a lower bound only at the fastest rate
    any measured kernel reaches.
    - m4's 1-row LM head reads 467 MB at 104 GB/s against a 97.6 GB/s read benchmark, which put LM-head
      cells below their floor.
    - orin's copy benchmark gives 74.4 GB/s and one row is cuBLAS's slowest width on sm_87 (Nemotron
      47 GB/s); at 4-12 rows all three models' heads stream at 92.6-92.9 GB/s, the rate orin's decode
      GEMMs approach.
    `dims`: {model: (hidden, vocab)}. Records the LM-head rate as bw_lm_head_GBps."""
    nbytes = DTYPE_BYTES[res.get("dtype", "bf16")]
    lm = []
    for m, (h, v) in dims.items():
        ts = [float(t) for k, t in res.get("lm_head", {}).get(m, {}).items() if int(k) <= LM_STREAM_ROWS]
        if ts:
            lm.append(h * v * nbytes / (min(ts) * 1e-3) / 1e9)
    out = dict(res)
    if lm:
        out["bw_lm_head_GBps"] = max(lm)
    out["bw_GBps"] = max([res["bw_read_GBps"], res["bw_copy_GBps"], *lm])
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=sorted(TORCH_DTYPE), default="bf16")
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--out", type=Path)
    p.add_argument("--refit", type=Path, help="re-derive bw_GBps (fit_bw) of an existing peaks file in place; no GPU")
    a = p.parse_args(argv)
    if a.refit:
        res = json.loads(a.refit.read_text())
        res = fit_bw(res, {m: lm_dims(m) for m in res.get("lm_head", {})})
        a.refit.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: v for k, v in res.items() if k.startswith("bw")}))
        return
    if a.out is None:
        p.error("--out is required")
    import torch  # noqa: PLC0415

    from dlmeval.presets import current as this_host  # noqa: PLC0415

    name = (torch.cuda.get_device_name(0) if a.device.startswith("cuda") else a.device)
    res = {"host": this_host(), "device": a.device, "device_name": name, "dtype": a.dtype, "torch": torch.__version__,
           "gemm_TFLOPs": gemm(a.device, a.dtype)}
    read, copy = bandwidth(a.device)
    res.update(bw_GBps=max(read, copy), bw_read_GBps=read, bw_copy_GBps=copy)
    res["lm_head"] = lm_head(a.models, a.device, a.dtype)
    res = fit_bw(res, {m: lm_dims(m) for m in a.models})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in res.items() if k != "lm_head"}))


if __name__ == "__main__":
    main()
