"""SDAR's decoding loop for dlmeval.select: `decode.block_diffusion_generate`
with merge_commit off (the reference loop).

Unit: one block (B rows at its absolute positions); the step index is the loop's `step` within the
block. Predictions: `greedy_tokens` (softmax of the fp32 logits, max). Policy: the masked positions
whose confidence exceeds the threshold if there are at least `num_transfer_tokens[step]` of them,
else the top `num_transfer_tokens[step]` (fp32 comparison).
"""

from __future__ import annotations

import numpy as np

from dlmeval.select.replay import positional_units

from dlmeval.models.sdar.decode import get_num_transfer_tokens


def loop_params(runner) -> dict:
    return {"block_length": runner.block_length, "denoising_steps": runner.denoising_steps,
            "threshold": runner.confidence_threshold, "merge_commit": runner.merge_commit}


def predict(runner, kind, call, logits):
    from torch.nn import functional as F  # noqa: PLC0415

    probs = F.softmax(logits.float(), dim=-1)
    token_prob, token = probs.max(dim=-1)  # decode.greedy_tokens
    return token, token_prob


def units(records: list[dict], meta: dict):
    if meta["loop"].get("merge_commit"):
        raise ValueError("sdar replay: log the reference loop (merge_commit off)")
    b = int(meta["loop"]["block_length"])
    return positional_units(records, key_of=lambda r: r["positions"][0] if len(r["ids"]) == b else None,
                            positions_of=lambda r, k: range(k, k + b), rows=b)


def policy(state, tokens, probs, step: int, meta: dict):
    loop = meta["loop"]
    n = get_num_transfer_tokens(int(loop["block_length"]), int(loop["denoising_steps"])).tolist()
    k = n[min(step, len(n) - 1)]
    masked = state == meta["mask_id"]
    conf = np.where(masked, probs, -np.inf).astype(np.float32)
    high = conf > np.float32(loop["threshold"])
    if high.sum() >= k:
        sel = high
    else:
        sel = np.zeros_like(masked)
        sel[np.argsort(-conf, kind="stable")[:k]] = True
    out = state.copy()
    out[sel] = tokens[sel]
    return out


def segment_rows(kind: str, c: int, meta: dict) -> int:
    """`step_m{c}`: the block's B rows per state."""
    return int(meta["loop"]["block_length"]) * (1 + c)


def bench_kind(kind: str, c: int) -> str:
    """The bare kind that runs a forward of this shape (dlmeval.select.kind_bench, dlmeval.run.width)."""
    return "block" if c == 0 else f"block_m{c}"


#: the configuration space and the compiled call of each forward
CONFIG_SPACE = {"fold": (False, True), "d": (0, 1, 2, 3),
                "graph_candidates": ("block", "block_m1", "block_m2", "block_m3", "fold"),
                "graph_default": ("block",),  # the export default (`--cuda-graph`) (c0)
                "key_period": 4,  # tokens per graph key of a candidate kind (one past per block): K_max = ceil(budget / key_period) + 1
                # dlmeval.select.configure: export flags / artifact tags / runner args a configuration adds
                # (`row_tag`: the g3 kernel-selection row both fold variants reuse, scripts/costmodel_p2.sh)
                "deploy": {"export": [], "tag": "", "fold_export": ["--fold"], "fold_tag": "_fold",
                           "fold_runner": ["merge_commit=True"], "row_tag": "_fold"}}


def _budget_end(past: int, meta: dict, req: dict | None) -> bool:
    """The generation budget's last block (`decode.py`: num_blocks = ceil((prompt + gen) / B)); under
    merge_commit only its commit runs on its own."""
    if req is None:
        return False
    b = int(meta["loop"]["block_length"])
    num_blocks = (int(req["prompt_tokens"]) + int(meta["max_new_tokens"]) + b - 1) // b
    return past == (num_blocks - 1) * b


def compiled(hf_kind: str, c: int, *, j: int, past: int, key=None, first_unit: bool, fold: bool, meta: dict,
             req: dict | None = None):
    """(kind, dims, rows) of the bare call (`bare.route`): a step is `block` (`block_m{c}` with c
    guesses) at the block's past; with the fold, a block's first forward after the request's first
    block is `fold` (2B rows) at the previous block's past, and commits run only at the budget end."""
    b = int(meta["loop"]["block_length"])
    if hf_kind == "step":
        if fold and j == 0 and not first_unit:
            return "fold", (past - b,), 2 * b
        return ("block" if c == 0 else f"block_m{c}"), (past,), b * (1 + c)
    if hf_kind == "commit":
        if fold and not _budget_end(past, meta, req):
            return None
        return "block", (past,), b
    return None
