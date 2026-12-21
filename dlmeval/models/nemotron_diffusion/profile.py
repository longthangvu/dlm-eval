"""Profiling spec (dlmeval.profile) for Nemotron-Labs-Diffusion `generate` (diffusion mode)."""

from __future__ import annotations

from dlmeval.profile import hooks


def _classify(call: hooks.Call) -> str:
    if call.past == 0:
        return "prefill"  # causal prompt prefill (+ next-block seed)
    if call.kwargs.get("use_cache"):
        return "commit"  # post-block causal forward that appends the block's KV
    return "step"


def spec(runner) -> hooks.ProfileSpec:
    return hooks.ProfileSpec(classify=_classify, mask_id=int(runner.model.mask_token_id),
                             modules={"diffusion_head": "lm_head", "encoder.layers.*.self_attn": "attn"},
                             block_size=int(runner.block_length), block_origin="prompt")
