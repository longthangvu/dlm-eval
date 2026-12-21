"""LM-head time against rows, for bound B1 of dlmeval.profile.bounds.

    python -m dlmeval.profile.lm_scale --artifact-dir artifacts/<a> [--artifact-dir ...] --device cuda:0 --out lm_scale.json

For each artifact's model, times the vocabulary GEMM [rows, hidden] x [hidden, vocab] in torch on the
device at 1-512 rows (the step widths of the DLMs here; LLaDA's prefix and refresh windows are wider). Writes {model: {rows: ms}}. At these widths the
GEMM reads the whole weight whatever the rows, so t(1)/t(32) is close to 1 (ws: 0.93-0.97); bounds.py
uses the ratio t(masked)/t(rows), not the absolute times.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROWS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)  # LLaDA: 32-398 rows


def _sync(device: str) -> None:
    import torch  # noqa: PLC0415

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()


def measure(hidden: int, vocab: int, device: str, dtype: str = "bfloat16", iters: int = 200) -> dict:
    import time  # noqa: PLC0415

    import torch  # noqa: PLC0415

    dt = getattr(torch, dtype)
    w = torch.randn(vocab, hidden, device=device, dtype=dt)
    out = {}
    for r in ROWS:
        x = torch.randn(r, hidden, device=device, dtype=dt)
        for _ in range(20):
            x @ w.t()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            x @ w.t()
        _sync(device)
        out[str(r)] = (time.perf_counter() - t0) * 1e3 / iters
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifact-dir", action="append", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {}
    for d in a.artifact_dir:
        meta = json.loads((Path(d) / "artifact.json").read_text())
        c = meta["bare_config"]
        dtype = {"float16": "float16", "bfloat16": "bfloat16"}.get(meta.get("dtype"), "bfloat16")
        res[meta["model"]] = measure(int(c["hidden_size"]), int(c["vocab_size"]), a.device, dtype)
        print(meta["model"], {k: round(v, 3) for k, v in res[meta["model"]].items()})
    a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
