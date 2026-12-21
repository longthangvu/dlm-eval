"""Fast-dLLM v2's bare-TVM spec: data for the generic
naive decoder (dlmeval/build/nn_decoder.py), and how the checkpoint's own `generate` maps onto it.

The remote `generate` (modeling.py at config.HF_REVISION, `use_block_cache=True` as the HF runner
runs it) makes four kinds of model call. They need three functions:

| HF call (kwargs)                                     | rows        | attends to                  | mask (HF `eval_mask`)     | function  | K/V rows go to          |
|------------------------------------------------------|-------------|-----------------------------|---------------------------|-----------|-------------------------|
| prompt prefill (`update_past_key_values`, no cache)  | L//32*32    | itself                      | block-causal, 32          | `prefill` | `past_key_values` (new) |
| commit (`update_past_key_values`, cache)             | 32          | cache + itself              | all visible (block-aligned) | `block`   | `past_key_values`       |
| full (`use_block_cache`, no block cache)             | 32          | cache + itself              | all visible               | `block`   | a new block cache       |
| partial (`block_past_key_values`, `replace_position`)| 8           | cache + the whole block     | none (dense)              | `partial` | block cache rows rp..rp+8 |

A call with an empty cache (short prompts, the loglikelihood forward) runs `prefill` with the
block-causal bias, which is what `eval_mask` gives at cache length 0. The empty-cache calls stored to
`past_key_values` are routed with logits="last". These are the prompt prefill, and a short prompt's
first-block commit. `generate` reads `logits[:, -1:]` of them, or nothing. An export with
--last-logits (the default) then runs `prefill_last`. The other empty-cache calls read every row.

`partial`: HF writes the 8 new rows into the block cache at `replace_position`, then attends over
cat(cache, block). The decoder gets cat(cache, block rows outside rp..rp+8) as its past and appends
its own new rows. The attention is unmasked, so the key order doesn't change the result beyond the
summation order. The cache plumbing is `FastDLLMCacheIO`. The decoder is unchanged.
With kv_replace="inplace" the block cache is a view of the shim's buffer, right after the committed
blocks, and `partial` overwrites its rows there (HF's own key order).
"""

from __future__ import annotations

from dlmeval.build.nn_decoder import BareConfig, CallKind
from dlmeval.build.spec import (BareSpec, CacheIO, Call, Route, append_rows, guesses_of, layer_kv, multi_kinds,
                               replace_rows, segment_kind, segments_of)

from dlmeval.models.fast_dllm_v2 import config

KINDS = [
    CallKind("prefill", "seq", "explicit", has_past=False),
    CallKind("block", config.BLOCK_SIZE, "none"),
    CallKind("partial", config.SMALL_BLOCK_SIZE, "none", writes="replace"),  # rows inside the block cache
]

NOTES = (
    "cache plumbing: the remote generate keeps a second (block) cache and writes partial rows at "
    "replace_position; FastDLLMCacheIO maps it onto past K/V + new rows (decoder unchanged)",
)


def block_causal_bias(rows: int, total: int, block: int, device):
    """HF `eval_mask` as an fp32 additive bias [1, 1, rows, total]: query block >= key block."""
    import torch  # noqa: PLC0415

    q = torch.arange(total - rows, total, device=device)[:, None] // block
    k = torch.arange(total, device=device)[None, :] // block
    return torch.zeros(rows, total, dtype=torch.float32, device=device).masked_fill_(q < k, float("-inf"))[None, None]


class FastDLLMCacheIO(CacheIO):
    """The remote generate's two caches: `past_key_values` (committed blocks) and the per-block
    `block_past_key_values` (see the module docstring)."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers

    def start(self, call: Call) -> int:
        if segments_of(call) and call.kwargs.get("block_past_key_values") is not None:
            return call.past_len + _block_len(call)  # partial_m: after the whole block cache
        rp = call.kwargs.get("replace_position")
        return call.past_len + (int(rp) if rp is not None and call.kwargs.get("block_past_key_values") is not None else 0)

    def past(self, call: Call, num_layers: int):
        import torch  # noqa: PLC0415

        ks, vs = super().past(call, num_layers) if call.past_len else ([None] * num_layers, [None] * num_layers)
        block = call.kwargs.get("block_past_key_values")
        if block is None:
            return ks, vs
        if segments_of(call):  # partial_m: the committed blocks and the whole block cache (the bias hides the window)
            pk, pv = self.replaced(call, num_layers)
            return [torch.cat(x, dim=-2) for x in pk], [torch.cat(x, dim=-2) for x in pv]
        rp, n = int(call.kwargs["replace_position"]), call.rows
        out_k, out_v = [], []
        for i in range(num_layers):
            bk, bv = layer_kv(block, i)
            parts_k = [t for t in (ks[i], bk[:, :, :rp], bk[:, :, rp + n:]) if t is not None]
            parts_v = [t for t in (vs[i], bv[:, :, :rp], bv[:, :, rp + n:]) if t is not None]
            out_k.append(torch.cat(parts_k, dim=-2))
            out_v.append(torch.cat(parts_v, dim=-2))
        return out_k, out_v

    def pieces(self, call: Call, num_layers: int):
        """partial_m: the committed blocks, then the whole
        block cache, adopted in place; the segment bias hides the window's rows."""
        if segments_of(call) and call.kwargs.get("block_past_key_values") is not None:
            return self.replaced(call, num_layers)
        return None

    def replaced(self, call: Call, num_layers: int):
        ks, vs = super().replaced(call, num_layers) if call.past_len else ([[] for _ in range(num_layers)],
                                                                          [[] for _ in range(num_layers)])
        for i in range(num_layers):  # the committed blocks, then the whole block cache
            bk, bv = layer_kv(call.kwargs["block_past_key_values"], i)
            ks[i], vs[i] = [*ks[i], bk], [*vs[i], bv]
        return ks, vs

    def store(self, call: Call, route: Route, keys, values) -> dict:
        from transformers import DynamicCache  # noqa: PLC0415

        cache = call.past_key_values
        if route.store == "past":
            cache = cache if cache is not None else DynamicCache()
            for i, (k, v) in enumerate(zip(keys, values)):
                append_rows(cache, i, k, v)
            return {"past_key_values": cache}
        if route.store == "block":
            block = DynamicCache()
            for i, (k, v) in enumerate(zip(keys, values)):
                append_rows(block, i, k, v)
            return {"past_key_values": cache if cache is not None else DynamicCache(), "block_past_key_values": block}
        if route.store == "block_replace":
            block = call.kwargs["block_past_key_values"]
            rp = int(call.kwargs["replace_position"])
            for i, (k, v) in enumerate(zip(keys, values)):
                bk, bv = layer_kv(block, i)
                replace_rows(bk, rp, k)
                replace_rows(bv, rp, v)
            return {"past_key_values": cache, "block_past_key_values": block}
        raise ValueError(f"unknown store destination {route.store!r}")


def _block_len(call: Call) -> int:
    from dlmeval.cache import past_len  # noqa: PLC0415

    return past_len(call.kwargs["block_past_key_values"])


def _segment_route(call: Call, guesses: int) -> Route:
    """A denoising call with guessed windows: `partial_m{d}`
    (the real window and d guessed windows, 8 rows each, over the committed blocks and the block cache;
    nothing stored) or `block_m{d}` (the full block, stored as the new block cache, and d guessed
    windows that see it outside their window)."""
    kw, segs = call.kwargs, segments_of(call)
    d, rows = len(segs) - 1, [int(s["rows"]) for s in segs]
    if not 1 <= d <= guesses or kw.get("update_past_key_values") or not kw.get("use_block_cache") \
            or any(r != config.SMALL_BLOCK_SIZE for r in rows[1:]):
        raise ValueError(f"fast_dllm_v2 bare: segment call with {d} guesses (artifact: {guesses}), rows {rows}")
    if kw.get("block_past_key_values") is not None:
        if rows[0] != config.SMALL_BLOCK_SIZE or _block_len(call) != config.BLOCK_SIZE:
            raise ValueError(f"fast_dllm_v2 bare: partial segment call with rows {rows}")
        return Route(segment_kind("partial", call), False)
    if rows[0] != config.BLOCK_SIZE or call.past_len % config.BLOCK_SIZE:
        raise ValueError(f"fast_dllm_v2 bare: full segment call with rows {rows}, past {call.past_len}")
    return Route(segment_kind("block", call), "block")


def route(call: Call, guesses: int = 0) -> Route:
    kw = call.kwargs
    past = call.past_len
    if segments_of(call):
        return _segment_route(call, guesses)
    block = int(kw.get("block_size") or config.BLOCK_SIZE)
    if kw.get("use_block_cache") and kw.get("block_past_key_values") is not None:
        if kw.get("replace_position") is None or call.rows != config.SMALL_BLOCK_SIZE:
            raise ValueError(f"fast_dllm_v2 bare: block-cache call with rows={call.rows}, "
                             f"replace_position={kw.get('replace_position')}")
        return Route("partial", "block_replace")
    store = "past" if kw.get("update_past_key_values") else ("block" if kw.get("use_block_cache") else False)
    if past == 0:  # generate's empty-cache commits read logits[:, -1:] only (or nothing); scoring keeps every row
        return Route("prefill", store, "last" if store == "past" else "all")
    if call.rows != config.BLOCK_SIZE or past % block:
        raise ValueError(f"fast_dllm_v2 bare: cached call with rows={call.rows}, past={past}: the 'block' "
                         "function assumes one block-aligned block (all keys visible)")
    return Route("block", store)


def _bias(call: Call, rows: int, total: int):
    return block_causal_bias(rows, total, int(call.kwargs.get("block_size") or config.BLOCK_SIZE),
                             call.input_ids.device)


def spec(hf_config, adaptations: tuple = ()) -> BareSpec:
    c = hf_config
    cfg = BareConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden_size, num_layers=c.num_hidden_layers,
        num_heads=c.num_attention_heads, num_kv_heads=c.num_key_value_heads,
        head_dim=getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads,
        intermediate_size=c.intermediate_size, rms_norm_eps=c.rms_norm_eps, rope_theta=c.rope_theta,
        qkv_bias=True, qk_norm=False, tie_word_embeddings=bool(c.tie_word_embeddings),
    )
    if getattr(c, "rope_scaling", None):
        raise NotImplementedError(f"fast_dllm_v2 bare: rope_scaling {c.rope_scaling} is not in the generic decoder")
    unknown = {a for a in adaptations if not str(a).startswith("guesses:")}
    if unknown:
        raise ValueError(f"fast_dllm_v2 bare: unknown adaptations {sorted(unknown)}")
    guesses = guesses_of(adaptations)
    kinds, notes = list(KINDS), NOTES
    if guesses:
        kinds += multi_kinds(KINDS[2], config.SMALL_BLOCK_SIZE, guesses)  # partial_m{d}
        kinds += multi_kinds(KINDS[1], config.SMALL_BLOCK_SIZE, guesses)  # block_m{d}: full + guessed windows
        notes += (f"guesses: partial_m1..{guesses} and block_m1..{guesses}, a window step (partial or full) with up "
                  f"to {guesses} guessed windows (segment bias)",)
    return BareSpec(cfg, kinds, lambda call: route(call, guesses), bias=_bias, cache=FastDLLMCacheIO(cfg.num_layers),
                    notes=notes, last_logits=("prefill",))
