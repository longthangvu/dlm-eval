"""Profiling spec (dlmeval.profile) for Fast-dLLM v2: the HF remote `generate` and the TVM Engine."""

from __future__ import annotations

import functools

from dlmeval.profile import hooks
from dlmeval.profile import ranges

from dlmeval.models.fast_dllm_v2 import config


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


def install_tvm(runner, recorder: hooks.Recorder | None = None):
    """Wrap the loaded TvmRunner's Engine methods: each compiled forward is a "fwd" range (kind from the
    method, or from the decoder's `ranges.forward_kind` for forward_cached), get_logits is "lm_head"."""
    eng = runner.engine
    sp = spec(runner)
    saved = {}

    def fwd(name, default_kind, start_of, ids_of):
        orig = getattr(eng, name)
        saved[name] = orig

        @functools.wraps(orig)
        def w(*a, **k):
            kind = ranges.current_forward_kind(default_kind)
            ids = list(ids_of(a))
            start = start_of(a)
            i = hooks._current.ordinal
            hooks._current.ordinal += 1
            past = a[1].prefix_len if len(a) > 1 and hasattr(a[1], "prefix_len") else 0
            if recorder is not None:
                recorder.on_forward(kind, len(ids), past, list(range(start, start + len(ids))), ids)
            with ranges.range("fwd", i=i, k=kind, rows=len(ids), past=past):
                return orig(*a, **k)

        setattr(eng, name, w)

    fwd("prefill", "prefill", lambda a: 0, lambda a: a[0])
    fwd("forward_cached", "full", lambda a: a[1].prefix_len, lambda a: a[0])
    fwd("forward_partial", "partial", lambda a: a[1].prefix_len + int(a[2]), lambda a: a[0])
    fwd("dense_logits", "full", lambda a: 0, lambda a: a[0])
    orig_logits = eng.logits
    saved["logits"] = orig_logits

    def logits(hidden):
        with ranges.range("lm_head"):
            return orig_logits(hidden)

    eng.logits = logits

    def uninstall():
        for name in saved:
            delattr(eng, name)

    return uninstall
