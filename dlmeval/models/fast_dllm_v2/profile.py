"""Profiling spec (dlmeval.profile) for Fast-dLLM v2: the HF remote `generate` (and the bare runner, which drives it)."""

from __future__ import annotations

from dlmeval.models.fast_dllm_v2 import config
from dlmeval.profile import hooks


def _classify(call: hooks.Call) -> str:
    kw = call.kwargs
    if kw.get("update_past_key_values"):
        return "prefill" if call.past == 0 else "commit"  # prompt prefill / block-append
    if kw.get("replace_position") is not None:
        return "partial"  # small block against the block cache
    return "full"


def _start(call: hooks.Call) -> int:
    rp = call.kwargs.get("replace_position")
    return call.past + (int(rp) if rp is not None else 0)


def spec(runner) -> hooks.ProfileSpec:
    return hooks.ProfileSpec(
        classify=_classify, start=_start, mask_id=int(getattr(runner, "mask_id", None) or config.MASK_ID),
        modules={"lm_head": "lm_head", "model.layers.*.self_attn": "attn"},
        block_size=config.BLOCK_SIZE, block_origin="abs")

