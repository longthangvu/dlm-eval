"""What a model port provides for its bare-TVM build (`ModelPort.bare`).

`port.bare(hf_config) -> BareSpec`. This is the only per-model code of the bare path: the decoder
configuration, the HF weight name of each decoder parameter, the call kinds, and how a model call of
the HF loop maps to a call kind.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

from dlmeval.build.nn_decoder import BareConfig, CallKind
from dlmeval.cache import past_len


@dataclasses.dataclass
class Call:
    """One model call of the HF loop, as the shim receives it (torch tensors, HF objects)."""

    input_ids: Any
    attention_mask: Any
    position_ids: Any
    past_key_values: Any
    kwargs: dict

    @property
    def rows(self) -> int:
        return int(self.input_ids.shape[-1])

    @property
    def past_len(self) -> int:
        return past_len(self.past_key_values)


@dataclasses.dataclass(frozen=True)
class Route:
    """How to run one call: the call kind, and where its K/V rows go. `store` is interpreted by the
    spec's CacheIO: the default stores truthy values into the call's `past_key_values`; a port with
    several caches names the destination (e.g. "past", "block")."""

    kind: str
    store: bool | str
    # "last": the loop reads only the last row of this call's logits. The runner then calls the
    # kind's `<kind>_last` function if the artifact has one (export --last-logits), and returns
    # logits [1, 1, vocab].
    logits: str = "all"


def layer_kv(cache, i: int):
    """(keys, values) of layer i of a transformers Cache, [1, kv_heads, len, head_dim]."""
    if hasattr(cache, "layers"):  # transformers >= 4.56
        layer = cache.layers[i]
        return layer.keys, layer.values
    return cache.key_cache[i], cache.value_cache[i]


def _extend_view(old, new):
    """`old` grown by `new` along the sequence axis (-2) without a copy, when `new` continues `old` in
    the same storage with the same strides (both views of one buffer: kv_cache="inplace"); else None."""
    try:
        same = old.untyped_storage().data_ptr() == new.untyped_storage().data_ptr()
    except RuntimeError:  # storage-less tensors
        return None
    if not same or old.dtype != new.dtype or old.dim() != new.dim() or old.stride() != new.stride():
        return None
    if old.shape[:-2] != new.shape[:-2] or old.shape[-1] != new.shape[-1]:
        return None
    if new.storage_offset() != old.storage_offset() + old.shape[-2] * old.stride(-2):
        return None
    shape = (*old.shape[:-2], old.shape[-2] + new.shape[-2], old.shape[-1])
    return old.as_strided(shape, old.stride(), old.storage_offset())


def append_rows(cache, i: int, k, v) -> None:
    """`cache.update(k, v, i)` for a transformers Cache, without its torch.cat when the new rows are
    views that continue the layer's tensors (kv_cache="inplace"): the layer then holds a longer view
    of the shim's buffer. A first store installs the views themselves."""
    layers = getattr(cache, "layers", None)
    if layers is not None and i < len(layers) and getattr(layers[i], "is_initialized", False) \
            and layers[i].keys.numel():
        mk, mv = _extend_view(layers[i].keys, k), _extend_view(layers[i].values, v)
        if mk is not None and mv is not None:
            layers[i].keys, layers[i].values = mk, mv
            return
    was_empty = layers is None or i >= len(layers) or not getattr(layers[i], "is_initialized", False) \
        or not layers[i].keys.numel()
    cache.update(k, v, i)
    layers = getattr(cache, "layers", None)
    if was_empty and layers is not None and tuple(layers[i].keys.shape) == tuple(k.shape):
        layers[i].keys, layers[i].values = k, v


def replace_rows(dst, start: int, new) -> None:
    """dst[:, :, start:start + n] = new, skipped when `new` already is that window (both views of the
    shim's buffer: kv_replace="inplace" wrote the rows there)."""
    win = dst[:, :, start:start + new.shape[-2]]
    if (win.data_ptr() == new.data_ptr() and win.device == new.device and win.dtype == new.dtype
            and win.shape == new.shape and win.stride() == new.stride()):
        return
    win.copy_(new)


class CacheIO:
    """How the shim reads the past K/V of a call from the HF loop's cache objects and writes the
    returned rows back, through those objects' own API. The default is one transformers Cache passed
    as `past_key_values` (Llama/Qwen-style loops). A port whose loop keeps other caches subclasses it;
    that is cache plumbing, not arithmetic: the decoder still sees past K/V and returns new rows."""

    def start(self, call: Call) -> int:
        """Absolute position of the call's first row (default position_ids when the call has none)."""
        return call.past_len

    def past(self, call: Call, num_layers: int) -> tuple[list, list]:
        """Per-layer past K and V the call attends to (kinds with has_past)."""
        kv = [layer_kv(call.past_key_values, i) for i in range(num_layers)]
        return [k for k, _ in kv], [v for _, v in kv]

    def replaced(self, call: Call, num_layers: int) -> tuple[list, list]:
        """For a kind with writes="replace" under kv_replace="inplace": per layer, the whole K and V
        cache the call attends over, the rows it overwrites included, as a list of tensors that follow
        each other along the sequence axis. The window's first row is `start(call)`. Return the loop's
        own tensors, not copies: the shim runs without copying when they are views of its buffer."""
        ks, vs = CacheIO.past(self, call, num_layers)
        return [[k] for k in ks], [[v] for v in vs]

    def pieces(self, call: Call, num_layers: int) -> tuple[list, list] | None:
        """For an in-place call whose past is several of the loop's tensors (a segment call that sees
        a second cache): per layer, the tensors that follow
        each other along the sequence axis, as `replaced` gives them; the shim adopts them without a
        copy when they are views of its buffer. None (the default): the past is `past(call)`."""
        return None

    def repoint(self, call: Call, keys: list, values: list) -> bool:
        """The shim's in-place buffer grew (C1): make the loop's past, rows [0, past), the given views
        of the new buffer, which holds the same rows. Later stores then extend views instead of
        concatenating, and later calls adopt the past without copying it. Handles a transformers
        Cache and a legacy list of (k, v) per layer; anything else is left alone (False), which stays
        correct and only copies."""
        cache = call.past_key_values
        same = lambda t, k: t is not None and tuple(t.shape) == tuple(k.shape) and t.dtype == k.dtype  # noqa: E731
        layers = getattr(cache, "layers", None)
        if layers is not None:
            if len(layers) < len(keys) or not all(getattr(layers[i], "is_initialized", False)
                                                  and same(layers[i].keys, k) and same(layers[i].values, v)
                                                  for i, (k, v) in enumerate(zip(keys, values))):
                return False
            for i, (k, v) in enumerate(zip(keys, values)):
                layers[i].keys, layers[i].values = k, v
            return True
        if isinstance(cache, list) and len(cache) >= len(keys) and all(
                isinstance(cache[i], (tuple, list)) and same(cache[i][0], k) and same(cache[i][1], v)
                for i, (k, v) in enumerate(zip(keys, values))):
            for i, (k, v) in enumerate(zip(keys, values)):
                cache[i] = (k, v)
            return True
        return False

    def store(self, call: Call, route: Route, keys: list, values: list) -> dict:
        """Write the new rows; return the output fields the loop reads (past_key_values, ...)."""
        cache = call.past_key_values
        if route.store:
            if cache is None:
                from transformers import DynamicCache  # noqa: PLC0415

                cache = DynamicCache()
            for i, (k, v) in enumerate(zip(keys, values)):
                append_rows(cache, i, k, v)
        return {"past_key_values": cache}


# -- several states per forward ----------------------------
#
# A segment call carries `dlm_segments`: one dict per segment (the real state first, then the
# guesses), in row order. "rows": its row count; "past": [(a, b), ...] the past rows [0, past) it
# sees (default: all of them); "call": [(a, b), ...] the call rows [0, rows) it sees (default: its
# own). Each segment is the computation the reference call on its state would run, so no segment
# sees another unless the port's layout says so (Fast-dLLM v2: a guessed window sees the full
# block's rows outside it). Only segment 0 (the real state) is ever stored.

SEGMENTS = "dlm_segments"


def segments_of(call: Call) -> list | None:
    return call.kwargs.get(SEGMENTS)


# Built biases by (layout, rows, total, device): a loop repeats a layout within a block, so a bias is built
# and copied to the device once per block, not per call. The
# cached tensors are never written: consumers copy from them or pass them as read-only inputs.
_SEGMENT_BIAS: dict = {}
_SEGMENT_BIAS_MAX = 32


def _segment_layout(segs: list) -> tuple:
    def ranges(s, k):
        return tuple((int(a), int(b)) for a, b in s[k]) if k in s else None
    return tuple((int(s["rows"]), ranges(s, "past"), ranges(s, "call")) for s in segs)


def segment_bias(call: Call, rows: int, total: int):
    """The fp32 additive bias [1, 1, rows, total] of a segment call (see `SEGMENTS`). The same tensor is
    returned for the same layout, rows, total and device (built once; never to be written)."""
    key = (_segment_layout(segments_of(call)), int(rows), int(total), str(call.input_ids.device))
    bias = _SEGMENT_BIAS.get(key)
    if bias is None:
        bias = _build_segment_bias(call, rows, total)
        if len(_SEGMENT_BIAS) >= _SEGMENT_BIAS_MAX:
            _SEGMENT_BIAS.pop(next(iter(_SEGMENT_BIAS)))
        _SEGMENT_BIAS[key] = bias
    return bias


def _build_segment_bias(call: Call, rows: int, total: int):
    import torch  # noqa: PLC0415

    segs = segments_of(call)
    past = total - rows
    keep = torch.zeros(rows, total, dtype=torch.bool)
    q = 0
    for s in segs:
        r = int(s["rows"])
        for a, b in s.get("past", [(0, past)]):
            if not 0 <= a <= b <= past:
                raise ValueError(f"segment past range ({a}, {b}) outside [0, {past})")
            keep[q:q + r, a:b] = True
        for a, b in s.get("call", [(q, q + r)]):
            if not 0 <= a <= b <= rows:
                raise ValueError(f"segment call range ({a}, {b}) outside [0, {rows})")
            keep[q:q + r, past + a:past + b] = True
        q += r
    if q != rows:
        raise ValueError(f"segments cover {q} rows, the call has {rows}")
    bias = torch.zeros(rows, total, dtype=torch.float32).masked_fill_(~keep, float("-inf"))
    return bias.to(call.input_ids.device)[None, None]


def guesses_of(adaptations) -> int:
    """D from an adaptation "guesses:D" (export --guesses D); 0 without one."""
    for a in adaptations or ():
        if str(a).startswith("guesses:"):
            return int(str(a).split(":", 1)[1])
    return 0


def multi_kinds(base: CallKind, rows_per_guess: int, max_guesses: int) -> list[CallKind]:
    """`<base>_m{d}` for d = 1..max_guesses: the base kind's rows plus d guessed states, an explicit
    (segment) bias, appending after the past."""
    if not isinstance(base.rows, int):
        raise ValueError(f"multi_kinds: {base.name} has symbolic rows")
    return [CallKind(f"{base.name}_m{d}", base.rows + rows_per_guess * d, "explicit", has_past=True)
            for d in range(1, max_guesses + 1)]


def segment_kind(base: str, call: Call) -> str:
    """The kind name of a segment call on top of `base`: `<base>_m{guesses}`."""
    return f"{base}_m{len(segments_of(call)) - 1}"


@dataclasses.dataclass
class BareSpec:
    config: BareConfig
    kinds: list[CallKind]
    # (Call) -> Route
    route: Callable[[Call], Route]
    # decoder parameter name -> HF state_dict name (identity for Llama/Qwen naming)
    weight_name: Callable[[str], str] = lambda name: name
    # (Call, rows, total) -> torch fp32 additive bias [1, 1, rows, total], for "explicit" kinds;
    # default: dlmeval.run.bare_runner.default_bias (4-D bool / float masks, 2-D padding masks)
    bias: Callable | None = None
    # how past K/V are read from and new rows written to the loop's cache objects
    cache: CacheIO = dataclasses.field(default_factory=CacheIO)
    # notes recorded in artifact.json (model-specific deviations from the generic decoder)
    notes: tuple[str, ...] = ()
    # kinds whose route can return logits="last": export --last-logits builds `<kind>_last` for them
    last_logits: tuple[str, ...] = ()

    def kind(self, name: str) -> CallKind:
        for k in self.kinds:
            if k.name == name:
                return k
        raise KeyError(f"no call kind {name!r} (have {[k.name for k in self.kinds]})")
