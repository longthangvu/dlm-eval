"""Apple MPS workarounds for HF-eager runs on m4.

torch 2.10's MPS `scaled_dot_product_attention` takes a vector kernel (`sdpa_vector_2pass`) for
unmasked queries of at most 8 rows, and that kernel writes out of bounds. The legacy Fast-dLLM
project worked around it by padding such queries to 9 rows (legacy m4 research 002, section A);
`sdpa_short_query_guard()` does the same for every model.

Padding is exact: each query row of attention is computed independently from the keys and values,
so extra rows of zeros change nothing in the rows we keep. Causal masking (`is_causal=True`) is
not exact under padding, because it's aligned to the top-left; those calls pass through unchanged.
"""

from __future__ import annotations

import contextlib
import functools

MIN_ROWS = 9  # pad queries of <= 8 rows to this many


def _patched(sdpa, devices=("mps",)):
    @functools.wraps(sdpa)
    def wrapper(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *args, **kwargs):
        rows = query.shape[-2]
        if query.device.type not in devices or rows >= MIN_ROWS or attn_mask is not None or is_causal:
            return sdpa(query, key, value, attn_mask, dropout_p, is_causal, *args, **kwargs)
        import torch  # noqa: PLC0415

        pad = query.new_zeros(*query.shape[:-2], MIN_ROWS - rows, query.shape[-1])
        out = sdpa(torch.cat([query, pad], dim=-2), key, value, None, dropout_p, False, *args, **kwargs)
        return out[..., :rows, :]

    wrapper.__dlm_mps_guard__ = True
    return wrapper


@contextlib.contextmanager
def sdpa_short_query_guard(enabled: bool = True):
    """Patch `torch.nn.functional.scaled_dot_product_attention` (and transformers' cached reference
    to it) for the duration of the block. A no-op off MPS or when `enabled` is False."""
    import torch.nn.functional as F  # noqa: PLC0415

    if not enabled or getattr(F.scaled_dot_product_attention, "__dlm_mps_guard__", False):
        yield
        return
    original = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _patched(original)
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


def install_sdpa_short_query_guard() -> None:
    """Install the guard for the rest of the process (HF runners on `mps` call this in `load`)."""
    import torch.nn.functional as F  # noqa: PLC0415

    if not getattr(F.scaled_dot_product_attention, "__dlm_mps_guard__", False):
        F.scaled_dot_product_attention = _patched(F.scaled_dot_product_attention)
