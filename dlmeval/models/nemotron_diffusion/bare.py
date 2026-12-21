"""Nemotron-Labs-Diffusion-3B's bare-TVM spec: data for
the generic naive decoder (Ministral3 shape: no bias, GQA 32/8, head_dim 128 != hidden / heads,
YaRN RoPE) and how the checkpoint's own `generate` (diffusion mode, `causal_context=True`) maps onto
it. `dlm_paradigm` is "bidirectional", so every layer is `Ministral3Attention`. With
`diffusion_lm=True` it runs unmasked SDPA over cache + block. With `diffusion_lm=False` and
`use_causal_mask` it is causal.

| HF call (generate / the runner)                                   | rows   | attends to     | mask   | function  | store |
|-------------------------------------------------------------------|--------|----------------|--------|-----------|-------|
| prompt prefill (`use_cache`, `use_causal_mask`, no cache)         | L      | itself         | causal | `prefill` | yes   |
| denoising step (`use_cache=False`, diffusion_lm)                  | 32     | cache + itself | none   | `block`   | no    |
| post-block commit (`use_cache`, `use_causal_mask`)                | 32     | cache + itself | causal | `commit`  | yes   |
| loglikelihood (`_logits_causal`: `use_causal_mask`, no cache)     | n      | itself         | causal | `prefill` | no    |

The stored prompt prefill is routed with logits="last": `generate` reads only its `logits[:, -1, :]`.
An export with --last-logits (the default) then runs `prefill_last`. The commit is read the same
way, but a `commit_last` was neutral (bound by the LM-head weight read), so it is not declared. The loglikelihood call doesn't store, and
reads every row.

The `use_causal_mask` kwarg stands for the layers' `diffusion_lm=False`; `generate` flips both
together. The other modes (`ar`, `spec`) are not part of the bare build.

Model-specific (`NOTES`):
  - **YaRN RoPE** uses the generic static-table knob (`rope_inv_freq`, `rope_attention_scaling`),
    filled from transformers' `ROPE_INIT_FUNCTIONS` as the remote rotary embedding fills it.
  - **The Llama-4 query scale** `1 + beta * log(1 + floor(pos / 16384))` is exactly 1 below
    position 16384. The bare build leaves it out and the route refuses positions past it.
"""

from __future__ import annotations

from dlmeval.build.nn_decoder import BareConfig, CallKind
from dlmeval.build.spec import BareSpec, Call, Route, guesses_of, multi_kinds, segment_kind, segments_of

from dlmeval.models.nemotron_diffusion import config

KINDS = [
    CallKind("prefill", "seq", "causal", has_past=False),
    CallKind("block", config.BLOCK_LENGTH, "none"),
    CallKind("commit", config.BLOCK_LENGTH, "causal"),
]


def weight_name(name: str) -> str:
    if name == "lm_head.weight":
        return "diffusion_head.weight"
    if name.startswith("model."):
        return "encoder." + name[len("model."):]
    return name


def _route(max_pos: int, guesses: int = 0):
    def route(call: Call) -> Route:
        kw = call.kwargs
        past = call.past_len
        segs = segments_of(call)
        span = int(segs[0]["rows"]) if segs else call.rows  # every segment repeats the block's positions
        if past + span > max_pos:
            raise ValueError(f"nemotron bare: positions up to {past + span} pass {max_pos}, where the "
                             "Llama-4 query scale stops being 1 (not in the bare build)")
        if segs:  # a denoising step with guessed states
            if kw.get("use_cache") or kw.get("use_causal_mask") or past == 0 or not 1 <= len(segs) - 1 <= guesses \
                    or any(int(s["rows"]) != config.BLOCK_LENGTH for s in segs):
                raise ValueError(f"nemotron bare: segment call with {len(segs) - 1} guesses (artifact: {guesses}), "
                                 f"rows {[s['rows'] for s in segs]}, past={past}")
            return Route(segment_kind("block", call), False)
        store = bool(kw.get("use_cache"))
        if kw.get("use_causal_mask"):
            if past == 0:  # generate's prompt prefill reads logits[:, -1, :] only; scoring keeps every row
                return Route("prefill", store, "last" if store else "all")
            # generate reads only logits[:, -1, :] of the commit too, but a 32-row commit is bound by the
            # LM-head weight read: commit_last was neutral on ws
            return Route("commit", store)
        if past == 0 or call.rows != config.BLOCK_LENGTH:
            raise ValueError(f"nemotron bare: bidirectional call with past={past}, rows={call.rows} "
                             "(only cached denoising blocks are in the bare build)")
        return Route("block", store)

    return route


def spec(hf_config, adaptations: tuple = ()) -> BareSpec:
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS  # noqa: PLC0415

    c = hf_config
    rp = dict(c.rope_parameters)
    if c.dlm_paradigm != "bidirectional":
        raise NotImplementedError(f"nemotron bare: dlm_paradigm {c.dlm_paradigm!r}")
    if getattr(c, "sliding_window", None):
        raise NotImplementedError("nemotron bare: sliding_window")
    rope = {}
    if rp["rope_type"] != "default":
        inv, scale = ROPE_INIT_FUNCTIONS[rp["rope_type"]](c, "cpu")
        rope = dict(rope_inv_freq=tuple(float(x) for x in inv), rope_attention_scaling=float(scale))
    cfg = BareConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden_size, num_layers=c.num_hidden_layers,
        num_heads=c.num_attention_heads, num_kv_heads=c.num_key_value_heads,
        head_dim=getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads,
        intermediate_size=c.intermediate_size, rms_norm_eps=c.rms_norm_eps, rope_theta=float(rp["rope_theta"]),
        qkv_bias=bool(getattr(c, "attention_bias", False)), qk_norm=False,
        tie_word_embeddings=bool(c.tie_word_embeddings), **rope,
    )
    max_pos = int(rp.get("original_max_position_embeddings") or c.max_position_embeddings)
    notes = (f"rope: {rp['rope_type']} as a static table (generic knob)",
             f"llama-4 query scale omitted: exactly 1 below position {max_pos}; the route refuses beyond")
    unknown = {a for a in adaptations if not str(a).startswith("guesses:")}
    if unknown:
        raise ValueError(f"nemotron bare: unknown adaptations {sorted(unknown)}")
    guesses = guesses_of(adaptations)
    kinds = list(KINDS)
    if guesses:
        kinds += multi_kinds(KINDS[1], config.BLOCK_LENGTH, guesses)
        notes += (f"guesses: block_m1..block_m{guesses}, a step with up to {guesses} guessed block states "
                  "(segment bias)",)
    return BareSpec(cfg, kinds, _route(max_pos, guesses), weight_name=weight_name, notes=notes,
                    last_logits=("prefill",))
