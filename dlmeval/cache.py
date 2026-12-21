"""HF KV-cache helpers shared by the runners, the bare spec and the profiler (no TVM import)."""

from __future__ import annotations

from typing import Any


def past_len(past: Any) -> int:
    """Cached rows of a past_key_values argument (DynamicCache, legacy tuples, or None). Shape only."""
    if past is None:
        return 0
    if hasattr(past, "get_seq_length"):
        return int(past.get_seq_length())
    try:
        return int(past[0][0].shape[-2])
    except (IndexError, TypeError, AttributeError):
        return 0
