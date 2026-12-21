"""SDAR patches so the pinned remote code imports and runs on transformers 4.57.6 without flash-attn.

Applied by the runner *before* `from_pretrained` (the remote module imports these names at import
time). Nothing here runs when the real packages exist; `flash_attn` is deliberately not installed on
any host (user decision 2026-11-13).

1. `transformers.utils.LossKwargs` was removed in 4.57; `modeling_sdar.py:46,736` imports it and uses
   it as a TypedDict base. Restored as an empty-ish TypedDict, as it was in 4.53.
2. A stub `flash_attn` package with the two names modeling_sdar.py takes from it:
   * `flash_attn.ops.triton.layer_norm.rms_norm_fn` (`SDARRMSNorm.forward`, line 84): RMSNorm in
     fp32, weight applied in fp32, cast back to the input dtype (the fused kernel's numerics; the
     commented-out torch code in modeling_sdar.py casts *before* the weight multiply instead);
   * `flash_attn.flash_attn_func` (attention with an all-ones mask, i.e. every decode step,
     line 280): SDPA in [b, h, s, d] with GQA, same `causal` and `softmax_scale`.
   `flash_attn.bert_padding` is not stubbed: its import is in a try/except and unused at inference.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types


def _rms_norm_fn(x, weight, bias=None, residual=None, eps=1e-6, **_unused):
    import torch  # noqa: PLC0415

    if bias is not None or residual is not None:
        raise NotImplementedError("stub rms_norm_fn: bias/residual are not used by SDAR")
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    return y.to(x.dtype)


def _flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **_unused):
    import torch.nn.functional as F  # noqa: PLC0415

    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                         is_causal=causal, scale=softmax_scale, enable_gqa=True)
    return out.transpose(1, 2)


def _module(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    m.__path__ = []
    m.__dlm_stub__ = True
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


STUB_MODULES = ("flash_attn", "flash_attn.ops", "flash_attn.ops.triton", "flash_attn.ops.triton.layer_norm")


def remove() -> None:
    """Drop the flash_attn stub (tests; a process that later imports Fast-dLLM v2's callbacks would
    otherwise bind them to the stub instead of their own SDPA fallback)."""
    for name in STUB_MODULES:
        if getattr(sys.modules.get(name), "__dlm_stub__", False):
            del sys.modules[name]


def apply() -> list[str]:
    applied = []
    import transformers.utils as tu  # noqa: PLC0415

    if not hasattr(tu, "LossKwargs"):
        from typing import Optional, TypedDict  # noqa: PLC0415

        class LossKwargs(TypedDict, total=False):
            num_items_in_batch: Optional[int]

        tu.LossKwargs = LossKwargs
        applied.append("transformers.utils.LossKwargs restored")
    try:
        import flash_attn  # noqa: F401, PLC0415

        if not getattr(flash_attn, "__dlm_stub__", False):
            return applied  # the real package: leave it
    except ImportError:
        pass
    sys.modules["flash_attn"] = _module("flash_attn", flash_attn_func=_flash_attn_func)
    sys.modules["flash_attn.ops"] = _module("flash_attn.ops")
    sys.modules["flash_attn.ops.triton"] = _module("flash_attn.ops.triton")
    sys.modules["flash_attn.ops.triton.layer_norm"] = _module("flash_attn.ops.triton.layer_norm", rms_norm_fn=_rms_norm_fn)
    applied.append("flash_attn stub (rms_norm_fn, flash_attn_func -> torch)")
    return applied
