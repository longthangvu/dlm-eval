"""Nemotron-Labs-Diffusion's decoding loop for dlmeval.select: the
checkpoint's own `generate` (diffusion mode, causal_context, temperature 0, with a threshold).

Unit: one block (`block_length` rows from the prompt end). Predictions, as `_get_transfer_index`
computes them at temperature 0: argmax of the logits, and its softmax probability in the logits
dtype. Policy: with a threshold, `num_transfer_tokens` is every masked position; the top-1 by
confidence is always committed and each other one is kept unless its confidence is below the
threshold (compared in the probability dtype), i.e. top-1 plus every masked position >= threshold.
The top-1 is taken from `torch.topk` itself on the same device and dtype (`_top1`): its order on
ties is the loop's. A replay on another device than the log's may break ties differently.
"""

from __future__ import annotations

import numpy as np

from dlmeval.select.replay import cast_threshold, positional_units


def loop_params(runner) -> dict:
    if runner.mode != "diffusion":
        raise ValueError("nemotron_diffusion replay: mode=diffusion only")
    return {"block_length": runner.block_length, "threshold": runner.threshold}


def predict(runner, kind, call, logits):
    import torch  # noqa: PLC0415
    from torch.nn import functional as F  # noqa: PLC0415

    x0 = torch.argmax(logits, dim=-1)
    p = F.softmax(logits, dim=-1)
    return x0, torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)


def units(records: list[dict], meta: dict):
    b = int(meta["loop"]["block_length"])
    return positional_units(records, key_of=lambda r: r["positions"][0] if len(r["ids"]) == b else None,
                            positions_of=lambda r, k: range(k, k + b), rows=b)


def _top1(conf, k: int, dtype: str | None) -> int:
    """`select_index[0]` of the loop's `torch.topk(confidence, k)`: the same call on the same device
    and dtype. Ties in bf16 confidence are common, and CUDA topk orders them neither by first nor by
    last index (self-check on the 2026-12-12 logs: 48 ties; first-index matched none of them, last-index
    20), so the replay asks topk itself."""
    import torch  # noqa: PLC0415

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.tensor(conf, dtype=torch.float32, device=dev).to(getattr(torch, dtype or "float32"))
    return int(torch.topk(t, k=k).indices[0])


def policy(state, tokens, probs, step: int, meta: dict):
    thr = cast_threshold(float(meta["loop"]["threshold"]), meta.get("prob_dtype"))
    masked = state == meta["mask_id"]
    conf = np.where(masked, probs, -np.inf).astype(np.float32)
    sel = masked & (conf >= thr)
    if masked.any():
        sel[_top1(conf, int(masked.sum()), meta.get("prob_dtype"))] = True
    out = state.copy()
    out[sel] = tokens[sel]
    return out


def segment_rows(kind: str, c: int, meta: dict) -> int:
    """`block_m{c}`: the block's 32 rows per state."""
    return int(meta["loop"]["block_length"]) * (1 + c)


def bench_kind(kind: str, c: int) -> str:
    """The bare kind that runs a forward of this shape (dlmeval.select.kind_bench, dlmeval.run.width)."""
    return "block" if c == 0 else f"block_m{c}"


#: the configuration space and the compiled call of each forward
CONFIG_SPACE = {"fold": (False,), "d": (0, 1, 2, 3),
                "graph_candidates": ("block", "commit", "block_m1", "block_m2", "block_m3"),
                "graph_default": ("block", "commit"),  # the export default (`--cuda-graph`) (c0)
                "key_period": 32,  # tokens per graph key of a candidate kind (one past per block): K_max = ceil(budget / key_period) + 1
                # dlmeval.select.configure: export flags / artifact tags / runner args a configuration adds
                "deploy": {"export": [], "tag": "", "row_tag": ""}}


def compiled(hf_kind: str, c: int, *, j: int, past: int, key=None, first_unit: bool, fold: bool, meta: dict,
             req: dict | None = None):
    """(kind, dims, rows) of the bare call (`bare._route`): a step is `block` (`block_m{c}`), a commit
    `commit`, both at the block's past."""
    b = int(meta["loop"]["block_length"])
    if hf_kind == "step":
        return ("block" if c == 0 else f"block_m{c}"), (past,), b * (1 + c)
    if hf_kind == "commit":
        return "commit", (past,), b
    return None
