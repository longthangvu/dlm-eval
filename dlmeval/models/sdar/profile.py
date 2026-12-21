"""Profiling spec (dlmeval.profile) for SDAR `block_diffusion_generate`."""

from __future__ import annotations

from dlmeval.profile import hooks


def _classifier(block_length: int):
    def classify(call: hooks.Call) -> str:
        if call.kwargs.get("store_kv"):
            if call.past == 0:
                return "prefill"
            # merge_commit: the commit of block k folded into block k+1's first step (2B rows)
            return "merged" if call.rows > block_length else "commit"
        return "step"

    return classify


def spec(runner) -> hooks.ProfileSpec:
    return hooks.ProfileSpec(classify=_classifier(int(runner.block_length)), mask_id=int(runner.tokenizer.mask_token_id),
                             modules={"lm_head": "lm_head", "model.layers.*.self_attn": "attn"},
                             block_size=int(runner.block_length), block_origin="abs")
