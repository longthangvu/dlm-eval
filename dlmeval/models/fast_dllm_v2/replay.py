"""Fast-dLLM v2's decoding loop for dlmeval.select: the checkpoint's own
`generate` (trust_remote_code, pinned revision), temperature 0, use_block_cache as configured.

Unit: one small-block window of a block (`small_block_size` positions). A `full` call (the whole
block) works on the first window of the block that still has a mask; a `partial` call carries that
window's rows itself (`replace_position`).
Predictions, as `generate` computes them: the logits shifted by one row within the call
(`cat(logits[:, :1], logits[:, :-1])`, so a partial call's first row uses its own logits), then
`sample_with_top_p` at temperature 0: softmax in the logits dtype, argmax, and that probability.
Policy: within the window, the masked positions whose probability exceeds the threshold (compared in
the probability dtype), plus the most probable masked position (first on ties, as `argmax`).
"""

from __future__ import annotations

import numpy as np

from dlmeval.select.replay import cast_threshold, positional_units


def loop_params(runner) -> dict:
    return {"block_size": runner.block_size, "small_block_size": runner.gen["small_block_size"],
            "threshold": runner.gen["threshold"], "temperature": runner.gen["temperature"],
            "use_block_cache": runner.gen["use_block_cache"]}


def predict(runner, kind, call, logits):
    import torch  # noqa: PLC0415

    if float(runner.gen["temperature"]) != 0.0:
        raise ValueError("fast_dllm_v2 replay: temperature 0 only")
    shifted = torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)
    p = torch.softmax(shifted, dim=-1)
    x = p.argmax(dim=-1)
    xp = torch.gather(p, -1, x.unsqueeze(-1)).squeeze(-1)
    return x, xp


def units(records: list[dict], meta: dict):
    loop = meta["loop"]
    bs, sb, mask = int(loop["block_size"]), int(loop["small_block_size"]), int(meta["mask_id"])

    def key_of(r):
        pos, ids = r["positions"], r["ids"]
        if r["kind"] == "partial" and len(ids) == sb:
            start = pos[0] - (pos[0] // bs) * bs  # block-relative window start (blocks at multiples of bs)
            return (pos[0] - start, start // sb)
        if r["kind"] == "full" and len(ids) == bs:
            for w in range(bs // sb):
                if mask in ids[w * sb:(w + 1) * sb]:
                    return (pos[0], w)
        return None

    return positional_units(records, key_of=key_of,
                            positions_of=lambda r, k: range(k[0] + k[1] * sb, k[0] + (k[1] + 1) * sb), rows=sb)


def policy(state, tokens, probs, step: int, meta: dict):
    thr = cast_threshold(float(meta["loop"]["threshold"]), meta.get("prob_dtype"))
    masked = state == meta["mask_id"]
    conf = np.where(masked, probs, -np.inf).astype(np.float32)
    sel = conf > thr
    sel[int(np.argmax(conf))] = True
    sel &= masked
    out = state.copy()
    out[sel] = tokens[sel]
    return out


def guessable(state, meta: dict) -> bool:
    """Exact rule: a guessed window state is verified as an
    8-row partial segment, which is the reference's call only once the window's first position is
    unmasked (`modeling.py:766`: a masked first position makes the loop call `full`, which rebuilds
    the block cache)."""
    return bool(state[0] != meta["mask_id"])


def segment_rows(kind: str, c: int, meta: dict) -> int:
    """Rows of a forward whose real state runs as `kind` and carries c guessed windows (8 rows each):
    `full_m{c}` is 32 + 8c, `partial_m{c}` 8(1 + c)."""
    loop = meta["loop"]
    bs, sb = int(loop["block_size"]), int(loop["small_block_size"])
    return (bs if kind == "full" else sb) + sb * c


def bench_kind(kind: str, c: int) -> str:
    """The bare kind that runs a forward of this shape (dlmeval.select.kind_bench, dlmeval.run.width):
    a `full` call is `block` (`block_m{c}` with guessed windows), a `partial` call `partial` (`partial_m{c}`)."""
    base = "block" if kind == "full" else "partial"
    return base if c == 0 else f"{base}_m{c}"


#: the configuration space and the compiled call of each forward.
# The partial kinds overwrite rows (`--kv-replace inplace`): graphing them cost 0.5-1.2% per request on ws
# (export --cuda-graph-kinds help), so they are not graph candidates.
CONFIG_SPACE = {"fold": (False,), "d": (0, 1, 2, 3),
                "graph_candidates": ("block", "block_m1", "block_m2", "block_m3"),
                "graph_default": ("block",),  # the export default (`--cuda-graph`) (c0)
                "key_period": 32,  # tokens per graph key of a candidate kind (one past per block): K_max = ceil(budget / key_period) + 1
                # dlmeval.select.configure: export flags / artifact tags / runner args a configuration adds
                # (the in-place window is fixed on)
                "deploy": {"export": ["--kv-replace", "inplace"], "tag": "_rep", "row_tag": "_rep"}}


def compiled(hf_kind: str, c: int, *, j: int, past: int, key=None, first_unit: bool, fold: bool, meta: dict,
             req: dict | None = None):
    """(kind, dims, rows) of the bare call (bare.py's table): `full` and the commit are `block` at the
    block's past (`block_m{c}` with c guessed windows); `partial` (`partial_m{c}`) is the in-place
    replace call, keyed (start, total) as the runner passes it: the window's first row and the block's
    end. A commit with no cache is the short prompt's first block: `prefill_last`."""
    loop = meta["loop"]
    bs, sb = int(loop["block_size"]), int(loop["small_block_size"])
    if hf_kind == "full":
        return ("block" if c == 0 else f"block_m{c}"), (past,), segment_rows("full", c, meta)
    if hf_kind == "partial":
        w = int(key[1]) if key is not None else 0
        return ("partial" if c == 0 else f"partial_m{c}"), (past + w * sb, past + bs), segment_rows("partial", c, meta)
    if hf_kind == "commit":
        return ("prefill_last", (), bs) if past == 0 else ("block", (past,), bs)
    return None
