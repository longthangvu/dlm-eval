"""SDAR-1.7B's bare-TVM spec: data for the generic naive
decoder (Qwen3 shape: QK-norm, no bias, untied head) and how `decode.block_diffusion_generate` maps
onto it.

| loop call (decode.py)                       | rows      | attends to      | mask                        | function  | store |
|---------------------------------------------|-----------|-----------------|-----------------------------|-----------|-------|
| prefill (`store_kv=True`, empty cache)      | L//B*B    | itself          | block-causal (0/1 keep-mask) | `prefill` | yes   |
| denoising step (`store_kv=False`)           | B (4)     | cache + itself  | all ones                    | `block`   | no    |
| commit (`store_kv=True`)                    | B         | cache + itself  | all ones                    | `block`   | yes   |
| scoring (`block_logits`, no cache)          | n*B       | itself          | block-causal                | `prefill` | no    |
| merged commit + step (`merge_commit=True`)  | 2B        | cache + itself  | block-causal (explicit)     | `fold`    | yes   |

A call with an empty cache (prompts shorter than a block) runs `prefill` with its own mask. The
remote attention turns the mask into a bool keep-mask (`attention_mask.bool()`), so the bias hook
does the same.

`fold`: only in a spec built with
`adaptations=("fold",)` (export `--fold`, recorded in artifact.json). The loop's merged forward
(`decode._merged_forward`) runs the finished block and the next one as 2B rows with the loop's own
block-causal mask as the bias, stores all 2B rows, and the loop then crops its cache to the first B.
Without the adaptation the kinds are `prefill` and `block` and a 2B-row call raises, as before.
"""

from __future__ import annotations

from dlmeval.build.nn_decoder import BareConfig, CallKind
from dlmeval.build.spec import BareSpec, Call, Route, guesses_of, multi_kinds, segment_kind, segments_of

from dlmeval.models.sdar import config

KINDS = [
    CallKind("prefill", "seq", "explicit", has_past=False),
    CallKind("block", config.BLOCK_LENGTH, "none"),
]


FOLD = CallKind("fold", 2 * config.BLOCK_LENGTH, "explicit")


def route(call: Call, fold: bool = False, guesses: int = 0) -> Route:
    store = bool(call.kwargs.get("store_kv"))
    if segments_of(call):  # a denoising step with guessed states
        segs = segments_of(call)
        if store or call.past_len == 0 or not 1 <= len(segs) - 1 <= guesses \
                or any(int(s["rows"]) != config.BLOCK_LENGTH for s in segs):
            raise ValueError(f"sdar bare: segment call with {len(segs) - 1} guesses (artifact: {guesses}), "
                             f"rows {[s['rows'] for s in segs]}, store={store}")
        return Route(segment_kind("block", call), False)
    if call.past_len == 0:
        return Route("prefill", store)
    if call.rows == 2 * config.BLOCK_LENGTH and fold:
        if not store:
            raise ValueError("sdar bare: a 2B-row cached call that does not store (only the merged commit is 2B rows)")
        return Route("fold", True)
    if call.rows != config.BLOCK_LENGTH:
        raise ValueError(f"sdar bare: cached call with {call.rows} rows (merge_commit needs an artifact exported "
                         "with --fold)")
    m = call.attention_mask
    if m is not None and not bool(m.bool().all()):
        raise ValueError("sdar bare: a cached block call with a partial mask (the 'block' function is unmasked)")
    return Route("block", store)


def keep_mask_bias(call: Call, rows: int, total: int):
    """The call's 0/1 (or bool) keep-mask [1, rows, total] or [1, 1, rows, total] as an fp32 additive
    bias [1, 1, rows, total], as the remote attention reads it (`attention_mask.bool()`)."""
    import torch  # noqa: PLC0415

    m = call.attention_mask
    if m is None:
        return torch.zeros(1, 1, rows, total, dtype=torch.float32, device=call.input_ids.device)
    keep = m.bool().reshape(1, 1, *m.shape[-2:])[..., -rows:, -total:]
    return torch.zeros(keep.shape, dtype=torch.float32, device=m.device).masked_fill_(~keep, float("-inf"))


def spec(hf_config, adaptations: tuple = ()) -> BareSpec:
    unknown = {a for a in adaptations if a != "fold" and not str(a).startswith("guesses:")}
    if unknown:
        raise ValueError(f"sdar bare: unknown adaptations {sorted(unknown)}")
    fold = "fold" in adaptations
    guesses = guesses_of(adaptations)
    c = hf_config
    if getattr(c, "rope_scaling", None):
        raise NotImplementedError(f"sdar bare: rope_scaling {c.rope_scaling} is not in the generic decoder")
    cfg = BareConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden_size, num_layers=c.num_hidden_layers,
        num_heads=c.num_attention_heads, num_kv_heads=c.num_key_value_heads, head_dim=c.head_dim,
        intermediate_size=c.intermediate_size, rms_norm_eps=c.rms_norm_eps, rope_theta=float(c.rope_theta),
        qkv_bias=bool(getattr(c, "attention_bias", False)), qk_norm=True,
        tie_word_embeddings=bool(c.tie_word_embeddings),
    )
    if not fold and not guesses:
        return BareSpec(cfg, KINDS, route, bias=keep_mask_bias)
    kinds, notes = list(KINDS), []
    if fold:
        kinds.append(FOLD)
        notes.append("fold: the merged commit (2B rows, explicit block-causal bias)")
    if guesses:
        kinds += multi_kinds(KINDS[1], config.BLOCK_LENGTH, guesses)
        notes.append(f"guesses: block_m1..block_m{guesses}, a step with up to {guesses} guessed block states "
                     "(segment bias)")
    return BareSpec(cfg, kinds, lambda call: route(call, fold=fold, guesses=guesses), bias=keep_mask_bias,
                    notes=tuple(notes))
