"""The bare-TVM model: one generic naive decoder.

Written to the naive rule: each op of the HF Llama/Qwen forward becomes its `relax.frontend.nn`
equivalent, in HF order and dtype, and nothing is fused, hoisted or specialized by hand:
  - separate q/k/v/o projections (optional q/k/v bias), optional per-head QK RMSNorm (Qwen3);
  - RoPE tables computed in every layer from the call's position ids (default RoPE from
    rope_theta, or a static frequency table + cos/sin scale for YaRN-style variants);
  - dense attention: K/V repeated to every query head (`repeat_kv`), `q @ kᵀ · scale` in fp32,
    the mask, fp32 softmax, `@ v`. gqa="stack" (row K7) instead stacks the query heads sharing a
    KV head along the row axis, so each KV head serves its group in one batched matmul with no
    repeated K/V (the mask broadcast over the group);
  - a concat KV cache: each call takes the past K/V of every layer as inputs and returns the K/V
    rows it adds; attention reads `concat(past, new)`;
  - an LM head over every row, logits in the model dtype (as HF returns them).

Option `kv_cache="inplace"`: the call kinds that
append and are not explicitly masked instead take one fixed seq-major buffer per layer,
[1, cap, kv_heads, head_dim]. Each layer writes its new K/V rows in place at [past, past + rows)
(a TIR kernel through call_tir_inplace), then attends over rows [0, past + rows):
  - kv_attn="dense" (this class's default, and the bare-TVM baseline; the exporter's is "tir"): the same dense attention as the concat path, over a slice of the
    written buffer (the slice + transpose replaces the concat). Outputs are identical.
  - kv_attn="tir": the "op" graph, its attention calls then rewritten by
    `relax.backend.DispatchAttention`. TVM's
    default CUDA pipeline runs the pass itself, so on CUDA this equals "op"; on Metal it opts in;
  - kv_attn="op": Relax's `nn.attention` / `nn.attention_bias` (BSNH) over zero-copy views, causal
    kinds as `causal_mask="BottomRight"`. How it runs is TVM's business: its legalization, or a
    dispatched kernel. Unlike the other two, "op" also applies to the concat path
    (Q/K/V are transposed back to BSNH there).
Rows of a call that is not stored are scratch: the next call overwrites them. Kinds with an
explicit bias keep the concat path, and so do kinds with `writes="replace"` by default.

Option `kv_bias="inplace"`: appending kinds with an
explicit bias and a past also run on the buffers, their bias [1, 1, rows, past + rows] applied as on
the concat path (dense: added to the scores; op / tir: `nn.attention_bias`). This is the commit fold's
path (SDAR `fold`): its mask is the loop's own, passed as data. Explicit kinds without a past
(prefills) keep the concat path.

Option `kv_replace="inplace"`: unmasked kinds with
`writes="replace"` also run on the buffers. Each layer overwrites rows [start, start + rows) and
attends over [0, total), the rows around the window included, so nothing is copied. The concat path
attends over the same rows with the new ones last: the results agree up to the summation order.

Numerics follow HF where the bare build would otherwise drift by construction: RMSNorm normalizes
in fp32, casts, then multiplies by the weight; SiLU in fp32 (PyTorch's kernel upcasts); every
projection and the LM head accumulate in fp32 and cast once (`Linear`; cuBLAS does this for HF, and
the bf16 accumulation of `nn.Linear`'s default fails the rounding gate). These are
faithfulness, not optimization; they match the Fast-dLLM v2 port's conventions.

Parameter names are HF's (`model.layers.{i}.self_attn.q_proj.weight`, ...), so a Llama/Qwen
checkpoint maps by name; other naming goes through the port's weight-name map.

Functions: one per `CallKind` (the distinct model calls an HF decoding loop makes). The rows of a
kind are static or a named symbolic dim; the past length is symbolic ("past"). Signatures (packed
params appended by the VM):
    <kind>(input_ids [1, rows] i32, position_ids [1, rows] i32,
           [attn_bias [1, 1, rows, total] f32]                    mask == "explicit"
           [past_k (L x [1, kv_heads, past, head_dim]), past_v]) has_past
      -> (logits [1, rows, vocab], new_k (L x [1, kv_heads, rows, head_dim]), new_v)
  kv_cache="inplace", for the kinds it covers (`inplace_kind`):
    <kind>(input_ids, position_ids, k_cache (L x [1, cap, kv_heads, head_dim]), v_cache,
           [past: int]) has_past (else past = 0)
      -> logits [1, rows, vocab]; the K/V rows are written to the buffers at [past, past + rows)
    and for an explicit kind with a past (kv_bias="inplace"):
    <kind>(input_ids, position_ids, attn_bias [1, 1, rows, total] f32, k_cache, v_cache, past: int)
      -> logits; total = past + rows
    and for a kind with writes="replace" (kv_replace="inplace"):
    <kind>(input_ids, position_ids, k_cache, v_cache, start: int, total: int)
      -> logits; the K/V rows overwrite [start, start + rows), start + rows <= total
  `last_logits`: <kind>_last, the same signature as <kind>, returns
  logits [1, 1, vocab], the last row's. The final norm and the LM head see that row only (repeated
  `last_logits_rows` times for the LM head, to get a GEMM rather than a GEMV).
"""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np

from tvm import relax as rx
from tvm.relax.frontend import nn
from tvm.relax.frontend.nn import Tensor, op
from tvm.relax.frontend.nn.core import wrap_nested

MASKS = ("none", "causal", "explicit")


@dataclasses.dataclass(frozen=True)
class BareConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    qkv_bias: bool = False
    qk_norm: bool = False
    tie_word_embeddings: bool = False
    # RoPE variants with a static frequency table (YaRN, linear, llama3, ...): the inverse
    # frequencies [head_dim / 2] and the cos/sin scale (HF's `attention_scaling`), as the HF
    # rotary embedding computes them (transformers' ROPE_INIT_FUNCTIONS). None: default RoPE from
    # rope_theta.
    rope_inv_freq: tuple[float, ...] | None = None
    rope_attention_scaling: float = 1.0

    @property
    def kv_groups(self) -> int:
        return self.num_heads // self.num_kv_heads


@dataclasses.dataclass(frozen=True)
class CallKind:
    """One distinct model call of the HF loop.

    rows: static row count, or the name of a symbolic dim (e.g. "seq" for a prefill).
    mask: "none" (every row sees every column), "causal" (row r at absolute position past + r sees
          columns <= past + r; built in the graph), "explicit" (an additive fp32 bias input).
    has_past: takes and attends over the past K/V of every layer.
    """

    name: str
    rows: int | str
    mask: str = "explicit"
    has_past: bool = True
    # "append": the call's rows follow the past (they are written, if stored, at [past, past + rows)).
    # "replace": they overwrite rows inside the cache; kv_cache="inplace" keeps such kinds on the
    # concat path unless kv_replace="inplace".
    writes: str = "append"
    # "last": the function returns the logits of the last row only, [1, 1, vocab]
    logits: str = "all"

    def __post_init__(self):
        if self.mask not in MASKS:
            raise ValueError(f"{self.name}: mask must be one of {MASKS}, got {self.mask!r}")
        if self.writes not in ("append", "replace"):
            raise ValueError(f"{self.name}: writes must be 'append' or 'replace', got {self.writes!r}")
        if self.logits not in ("all", "last"):
            raise ValueError(f"{self.name}: logits must be 'all' or 'last', got {self.logits!r}")
        if not self.name.isidentifier() or self.name.startswith("_"):
            raise ValueError(f"call kind name {self.name!r} is not a public identifier")


# ---------------------------------------------------------------------------------------------
# building blocks (HF order and dtype)


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float, dtype: str):
        self.weight = nn.Parameter((size,), dtype=dtype)
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        xf = op.astype(x, "float32")
        variance = wrap_nested(rx.op.mean(op.square(xf)._expr, axis=-1, keepdims=True), "mean")
        xf = op.multiply(xf, wrap_nested(rx.op.rsqrt(op.add(variance, Tensor.from_scalar(self.eps, "float32"))._expr),
                                         "rsqrt"))
        return op.multiply(self.weight, op.astype(xf, x.dtype))


class Linear(nn.Module):
    """`nn.Linear` with the accumulation HF's reduced-precision linear gets: the per-call weight
    transpose `nn.Linear` emits, a matmul accumulating in fp32, the bias added in fp32, then one cast
    to the model dtype. This matches cuBLAS's bf16/fp16 GEMM with a bias epilogue. With
    `nn.Linear`'s default, the legalized matmul accumulates in the model dtype, and bf16 accumulation
    over K = 1536..12288 fails the rounding gate. Same parameter names (`weight`, `bias`).

    `direct_out`: the matmul and the bias
    add have the model dtype, for a build that hands every projection to cuBLAS. cuBLAS accumulates in
    fp32 and rounds once, after the bias, as HF's does; the next kernel then reads bf16, not fp32."""

    direct_out = False

    def __init__(self, in_features: int, out_features: int, bias: bool, dtype: str):
        self.weight = nn.Parameter((out_features, in_features), dtype=dtype)
        self.bias = nn.Parameter((out_features,), dtype=dtype) if bias else None
        self.dtype = dtype

    def forward(self, x: Tensor) -> Tensor:
        if self.direct_out:
            y = op.matmul(x, op.permute_dims(self.weight), out_dtype=self.dtype)
            return op.add(y, self.bias) if self.bias is not None else y
        y = op.matmul(x, op.permute_dims(self.weight), out_dtype="float32")
        if self.bias is not None:
            y = op.add(y, op.astype(self.bias, "float32"))
        return op.astype(y, self.dtype) if self.dtype != "float32" else y


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = op.split(x, 2, -1)
    return op.concat([op.multiply(x2, Tensor.from_scalar(-1.0, x.dtype)), x1], -1)


def _rope_tables(position_ids: Tensor, cfg: BareConfig, dtype: str) -> tuple[Tensor, Tensor]:
    """cos / sin [1, 1, rows, head_dim] (BHSD broadcast) for int32 position_ids [1, rows]."""
    half = cfg.head_dim // 2
    if cfg.rope_inv_freq is not None:
        if len(cfg.rope_inv_freq) != half:
            raise ValueError(f"rope_inv_freq has {len(cfg.rope_inv_freq)} entries, head_dim / 2 = {half}")
        inv_freq = rx.const(np.asarray(cfg.rope_inv_freq, dtype="float32"))
    else:
        inv_freq = rx.op.exp(rx.const(-math.log(cfg.rope_theta), "float32")
                             * rx.op.arange(0, half, 1, dtype="float32") / rx.const(half, "float32"))
    pos = rx.op.astype(position_ids._expr, "float32")  # [1, rows]
    freqs = rx.op.expand_dims(pos, 2) * rx.op.reshape(inv_freq, [1, 1, half])  # [1, rows, half]
    emb = rx.op.concat([freqs, freqs], axis=-1)
    cos, sin = rx.op.cos(emb), rx.op.sin(emb)
    if cfg.rope_attention_scaling != 1.0:
        scale = rx.const(cfg.rope_attention_scaling, "float32")
        cos, sin = cos * scale, sin * scale
    cos = wrap_nested(rx.op.astype(rx.op.expand_dims(cos, 1), dtype), "cos")
    sin = wrap_nested(rx.op.astype(rx.op.expand_dims(sin, 1), dtype), "sin")
    return cos, sin


def _silu_fp32(x: Tensor) -> Tensor:
    xf = op.astype(x, "float32")
    return op.astype(op.multiply(xf, op.sigmoid(xf)), x.dtype)


class MLP(nn.Module):
    def __init__(self, cfg: BareConfig, dtype: str):
        self.gate_proj = Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=dtype)
        self.up_proj = Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=dtype)
        self.down_proj = Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(op.multiply(_silu_fp32(self.gate_proj(x)), self.up_proj(x)))


# ---------------------------------------------------------------------------------------------
# kv_cache="inplace" (row C1)


def inplace_kind(kind: CallKind, kv_replace: str = "concat", kv_bias: str = "concat") -> bool:
    """Whether kv_cache="inplace" runs this kind on the in-place cache."""
    if kind.writes == "replace":  # causal: rows after the window would need their own mask
        return kv_replace == "inplace" and kind.mask == "none" and kind.has_past
    if kind.mask == "explicit":  # kv_bias="inplace": appending biased kinds with a past (the fold)
        return kv_bias == "inplace" and kind.has_past
    return True


def kv_append_kernel(num_kv_heads: int, head_dim: int, dtype: str):
    """cache[0, start + r] = rows[0, r] for k and v, r < rows; one layer's [1, cap, kv_heads, head_dim]
    buffers. Called through call_tir_inplace (caches are inputs and outputs; only the written rows
    move). Self-scheduled (a thread block per (row, kv head), a thread per head_dim element), GPU only.
    No bounds check: the runner sizes the buffers (cap >= past + rows)."""
    from tvm.s_tir import script as Ts  # noqa: PLC0415
    from tvm_tirx.script import tirx as T  # noqa: PLC0415

    n_heads, n_dim = T.int64(num_kv_heads), T.int64(head_dim)
    rows = T.dynamic("rows", "int64")
    cap = T.dynamic("cap", "int64")

    @Ts.function(private=True)
    def kv_append(
        k: T.Tensor((T.int64(1), rows, n_heads, n_dim), dtype),
        v: T.Tensor((T.int64(1), rows, n_heads, n_dim), dtype),
        k_cache: T.Tensor((T.int64(1), cap, n_heads, n_dim), dtype),
        v_cache: T.Tensor((T.int64(1), cap, n_heads, n_dim), dtype),
        start: T.int64,
    ):
        T.func_attr({"op_pattern": 8, "tirx.noalias": True, "tirx.is_scheduled": True})
        for bx in T.parallel(rows * n_heads, annotations={"thread_binding": "blockIdx.x"}):
            for tx in T.parallel(n_dim, annotations={"thread_binding": "threadIdx.x"}):
                with Ts.sblock("kv_append"):
                    vr = Ts.axis.spatial(rows, bx // n_heads)
                    vh = Ts.axis.spatial(n_heads, bx % n_heads)
                    vd = Ts.axis.spatial(n_dim, tx)
                    k_cache[0, start + vr, vh, vd] = k[0, vr, vh, vd]
                    v_cache[0, start + vr, vh, vd] = v[0, vr, vh, vd]

    return kv_append


def _rows_view(cache: Tensor, rows, name: str) -> Tensor:
    """Rows [0, rows) of a [1, cap, kv_heads, head_dim] buffer as a [1, rows, kv_heads, head_dim]
    view (the leading rows of a seq-major buffer are contiguous): no copy."""
    _, _, heads, dim = cache.shape
    return wrap_nested(rx.op.memory.view(cache._expr, shape=[1, rows, heads, dim]), name)


def _attention_op(q: Tensor, k: Tensor, v: Tensor, bias, causal: bool, scale: float) -> Tensor:
    """kv_attn="op": relax.nn.attention(_bias) in BSNH. q [1, rows, heads, d]; k / v [1, total,
    kv_heads, d] (GQA as is); bias None or broadcastable to [1, heads, rows, total]; causal is
    BottomRight (row i sees columns <= total - rows + i). Returns [1, rows, heads, d]."""
    from tvm_tirx.ir import FloatImm  # noqa: PLC0415

    expr = rx.op.nn.attention(q._expr, k._expr, v._expr, None if bias is None else bias._expr,
                              scale=FloatImm("float32", scale), causal_mask="BottomRight" if causal else None)
    return wrap_nested(expr, "attn")


def _rows_slice(cache: Tensor, rows, name: str) -> Tensor:
    """Rows [0, rows) of a [1, cap, kv_heads, head_dim] buffer as a new tensor (a copy).
    assume_inbound keeps the extent `rows` (FuseTIR cannot match the clamped form)."""
    return wrap_nested(rx.op.strided_slice(cache._expr, axes=[1], begin=[0], end=[rows], assume_inbound=True), name)


class Attention(nn.Module):
    def __init__(self, cfg: BareConfig, dtype: str):
        self.cfg = cfg
        self.dtype = dtype
        self.gqa = "repeat"  # or "stack" (row K7); set by NaiveDecoder
        self.kv_attn = "dense"  # or "op" (the concat path's attention); set by NaiveDecoder
        h, kv, d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_proj = Linear(cfg.hidden_size, h * d, bias=cfg.qkv_bias, dtype=dtype)
        self.k_proj = Linear(cfg.hidden_size, kv * d, bias=cfg.qkv_bias, dtype=dtype)
        self.v_proj = Linear(cfg.hidden_size, kv * d, bias=cfg.qkv_bias, dtype=dtype)
        self.o_proj = Linear(h * d, cfg.hidden_size, bias=False, dtype=dtype)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(d, cfg.rms_norm_eps, dtype)
            self.k_norm = RMSNorm(d, cfg.rms_norm_eps, dtype)

    def forward(self, x: Tensor, position_ids: Tensor, bias, past_k, past_v, causal: bool = False):
        """x [1, rows, hidden]; bias None or fp32 broadcastable to [1, heads, rows, total];
        past_k / past_v None or [1, kv_heads, past, head_dim]; causal (kv_attn="op" only: the
        causal kinds pass the flag instead of a bias). Returns (out, k_rows, v_rows)."""
        cfg = self.cfg
        b, rows, _ = x.shape
        h, kv, d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        q = op.reshape(self.q_proj(x), (b, rows, h, d))
        k = op.reshape(self.k_proj(x), (b, rows, kv, d))
        v = op.reshape(self.v_proj(x), (b, rows, kv, d))
        if cfg.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q = op.permute_dims(q, axes=[0, 2, 1, 3])  # BHSD, as HF
        k = op.permute_dims(k, axes=[0, 2, 1, 3])
        v = op.permute_dims(v, axes=[0, 2, 1, 3])
        cos, sin = _rope_tables(position_ids, cfg, self.dtype)
        q = op.add(op.multiply(q, cos), op.multiply(_rotate_half(q), sin))
        k = op.add(op.multiply(k, cos), op.multiply(_rotate_half(k), sin))
        full_k = k if past_k is None else op.concat([past_k, k], dim=2)
        full_v = v if past_v is None else op.concat([past_v, v], dim=2)
        if self.kv_attn == "op":
            q_s, k_s, v_s = (op.permute_dims(t, axes=[0, 2, 1, 3]) for t in (q, full_k, full_v))
            out = _attention_op(q_s, k_s, v_s, bias, causal, d**-0.5)
            return self.o_proj(op.reshape(out, (b, rows, h * d))), k, v
        return self.o_proj(self._attend(q, full_k, full_v, bias)), k, v

    def _attend(self, q: Tensor, full_k: Tensor, full_v: Tensor, bias) -> Tensor:
        """Dense attention, BHSD in: q [1, heads, rows, d], full_k / full_v [1, kv_heads, total, d].
        Returns [1, rows, heads * d]."""
        cfg = self.cfg
        b, _, rows, _ = q.shape
        h, d = cfg.num_heads, cfg.head_dim
        g, kv = cfg.kv_groups, cfg.num_kv_heads
        if g > 1 and self.gqa == "stack":  # K7: query group along rows, K/V read once per KV head
            q_g = op.reshape(q, (b, kv, g * rows, d))  # heads are kv-major: head = kv_head * g + j
            scores = op.matmul(q_g, op.permute_dims(full_k, axes=[0, 1, 3, 2]), out_dtype="float32")
            scores = op.multiply(scores, Tensor.from_scalar(d**-0.5, "float32"))
            if bias is not None:  # [1, 1, rows, total] over every group member
                total = scores.shape[-1]
                scores = op.reshape(op.add(op.reshape(scores, (b, kv, g, rows, total)),
                                           op.reshape(bias, (bias.shape[0], 1, 1, rows, total))),
                                    (b, kv, g * rows, total))
            probs = op.softmax(scores, axis=-1)
            out = op.astype(op.matmul(probs, op.astype(full_v, "float32"), out_dtype="float32"), self.dtype)
            out = op.reshape(out, (b, h, rows, d))
            return op.reshape(op.permute_dims(out, axes=[0, 2, 1, 3]), (b, rows, h * d))
        if g > 1:  # repeat_kv
            full_k_r = op.repeat(full_k, cfg.kv_groups, axis=1)
            full_v_r = op.repeat(full_v, cfg.kv_groups, axis=1)
        else:
            full_k_r, full_v_r = full_k, full_v
        scores = op.matmul(q, op.permute_dims(full_k_r, axes=[0, 1, 3, 2]), out_dtype="float32")
        scores = op.multiply(scores, Tensor.from_scalar(d**-0.5, "float32"))
        if bias is not None:
            scores = op.add(scores, bias)
        probs = op.softmax(scores, axis=-1)
        out = op.astype(op.matmul(probs, op.astype(full_v_r, "float32"), out_dtype="float32"), self.dtype)
        return op.reshape(op.permute_dims(out, axes=[0, 2, 1, 3]), (b, rows, h * d))

    def forward_inplace(self, x: Tensor, position_ids: Tensor, k_cache: Tensor, v_cache: Tensor, past,
                        kernels: dict, causal: bool, attn: str = "dense", bias=None, total=None):
        """kv_cache="inplace": write this call's K/V at rows [past, past + rows) of the layer's
        buffers, then attend over rows [0, total) of the written aliases (so the write is ordered
        before the read): dense over a slice, or op over views. total: default past + rows;
        a replace kind passes its own (`past` is then the window's first row). Returns (out, k_cache,
        v_cache)."""
        from tvm_tirx.ir import IntImm  # noqa: PLC0415

        cfg = self.cfg
        b, rows, _ = x.shape
        h, kv, d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        q = op.reshape(self.q_proj(x), (b, rows, h, d))
        k = op.reshape(self.k_proj(x), (b, rows, kv, d))
        v = op.reshape(self.v_proj(x), (b, rows, kv, d))
        if cfg.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = _rope_tables(position_ids, cfg, self.dtype)
        cos, sin = op.permute_dims(cos, axes=[0, 2, 1, 3]), op.permute_dims(sin, axes=[0, 2, 1, 3])  # BSHD
        q = op.add(op.multiply(q, cos), op.multiply(_rotate_half(q), sin))
        k = op.add(op.multiply(k, cos), op.multiply(_rotate_half(k), sin))
        start = IntImm("int64", past) if isinstance(past, int) else past
        k_cache, v_cache = op.tensor_ir_inplace_op(
            kernels["append"], "kv_append", args=[k, v, k_cache, v_cache, start], inplace_indices=[2, 3],
            out=[Tensor.placeholder(k_cache.shape, k_cache.dtype), Tensor.placeholder(v_cache.shape, v_cache.dtype)],
        )
        total = past + rows if total is None else total
        if attn == "dense":  # the concat path's attention over a slice of the written buffers
            q = op.permute_dims(q, axes=[0, 2, 1, 3])
            full_k, full_v = (op.permute_dims(_rows_slice(c, total, n), axes=[0, 2, 1, 3])
                              for c, n in ((k_cache, "k_rows"), (v_cache, "v_rows")))
            return self.o_proj(self._attend(q, full_k, full_v, bias)), k_cache, v_cache
        out = _attention_op(q, _rows_view(k_cache, total, "k_view"), _rows_view(v_cache, total, "v_view"),
                            bias, causal, d**-0.5)
        return self.o_proj(op.reshape(out, (b, rows, h * d))), k_cache, v_cache


class DecoderLayer(nn.Module):
    def __init__(self, cfg: BareConfig, dtype: str):
        self.self_attn = Attention(cfg, dtype)
        self.mlp = MLP(cfg, dtype)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype)

    def forward(self, x, position_ids, bias, past_k, past_v, causal=False):
        attn, k, v = self.self_attn(self.input_layernorm(x), position_ids, bias, past_k, past_v, causal)
        x = op.add(x, attn)
        return op.add(x, self.mlp(self.post_attention_layernorm(x))), k, v

    def forward_inplace(self, x, position_ids, k_cache, v_cache, past, kernels, causal, attn, bias, total=None):
        attn, k_cache, v_cache = self.self_attn.forward_inplace(
            self.input_layernorm(x), position_ids, k_cache, v_cache, past, kernels, causal, attn, bias, total)
        x = op.add(x, attn)
        return op.add(x, self.mlp(self.post_attention_layernorm(x))), k_cache, v_cache


class _Model(nn.Module):
    def __init__(self, cfg: BareConfig, dtype: str):
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList([DecoderLayer(cfg, dtype) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype)


def _causal_bias(rows, past) -> Tensor:
    """[1, 1, rows, past + rows] fp32: 0 where column <= past + row, else -inf."""
    start = 0 if past is None else past
    total = start + rows
    col = rx.op.reshape(rx.op.arange(0, total, 1, dtype="int64"), [1, total])
    row = rx.op.reshape(rx.op.arange(start, total, 1, dtype="int64"), [rows, 1])  # absolute positions
    bias = rx.op.where(rx.op.less_equal(col, row), rx.const(0.0, "float32"), rx.const(float("-inf"), "float32"))
    return wrap_nested(rx.op.reshape(bias, [1, 1, rows, total]), "causal_bias")


def last_kind(kind: CallKind) -> CallKind:
    """`kind`'s variant that returns the last row's logits only, named `<name>_last`."""
    return dataclasses.replace(kind, name=f"{kind.name}_last", logits="last")


class NaiveDecoder(nn.Module):
    """See the module docstring. Build with the call kinds the HF loop needs; each becomes an
    exported function of the same name."""

    def __init__(self, cfg: BareConfig, dtype: str, kinds: list[CallKind], kv_cache: str = "concat",
                 target=None, kv_attn: str = "dense", gqa: str = "repeat", kv_replace: str = "concat",
                 matmul_out: str = "fp32", last_logits: tuple = (), last_logits_rows: int = 1,
                 kv_bias: str = "concat"):
        """last_logits: kind names that also get a `<name>_last` function, the same call returning only
        the last row's logits.
        last_logits_rows: the LM head of a `<name>_last` call runs over the last row repeated this many
        times and returns row 0. A host whose cuBLAS runs one row as a slow GEMV (orin: gemv2N at 46
        GB/s) gets a GEMM instead.
        matmul_out="model": projections and the LM head write the model dtype (Linear.direct_out);
        only for builds whose projections all go to cuBLAS (pipeline.offload_cublas checks).
        kv_cache="inplace" (row C1) needs the GPU `target` (a tvm_tirx Target): the KV write is a
        GPU kernel."""
        names = [k.name for k in kinds]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate call kind names: {names}")
        if kv_cache not in ("concat", "inplace"):
            raise ValueError(f"kv_cache must be 'concat' or 'inplace', got {kv_cache!r}")
        if kv_replace not in ("concat", "inplace") or (kv_replace == "inplace" and kv_cache != "inplace"):
            raise ValueError(f"kv_replace must be 'concat', or 'inplace' with kv_cache='inplace', got {kv_replace!r}")
        if kv_bias not in ("concat", "inplace") or (kv_bias == "inplace" and kv_cache != "inplace"):
            raise ValueError(f"kv_bias must be 'concat', or 'inplace' with kv_cache='inplace', got {kv_bias!r}")
        if kv_attn not in ("dense", "op", "tir"):
            raise ValueError(f"kv_attn must be 'dense', 'op' or 'tir', got {kv_attn!r}")
        if matmul_out not in ("fp32", "model"):
            raise ValueError(f"matmul_out must be 'fp32' or 'model', got {matmul_out!r}")
        if gqa not in ("repeat", "stack"):
            raise ValueError(f"gqa must be 'repeat' or 'stack', got {gqa!r}")
        if int(last_logits_rows) < 1:
            raise ValueError(f"last_logits_rows must be >= 1, got {last_logits_rows}")
        if not set(last_logits) <= set(names):
            raise ValueError(f"last_logits {list(last_logits)}: not all in the call kinds {names}")
        kinds = [*kinds, *(last_kind(k) for k in kinds if k.name in last_logits)]
        # "tir" is the "op" graph; the caller then runs pipeline.dispatch_attention on the module
        self.attn_dispatch = kv_attn == "tir"
        kv_attn = "op" if kv_attn == "tir" else kv_attn
        self.kv_attn = kv_attn
        self.gqa = gqa
        self.cfg = cfg
        self.dtype = dtype
        self.kinds = list(kinds)
        self.kv_cache = kv_cache
        self.kv_replace = kv_replace
        self.kv_bias = kv_bias
        self._kernels = None
        if kv_cache == "inplace":
            if target is None or target.kind.name not in ("cuda", "metal", "rocm", "vulkan"):
                raise ValueError('kv_cache="inplace" needs a GPU target')
            self._kernels = {"append": kv_append_kernel(cfg.num_kv_heads, cfg.head_dim, dtype)}
        self.model = _Model(cfg, dtype)
        for layer in self.model.layers:
            layer.self_attn.gqa = gqa
            layer.self_attn.kv_attn = "op" if kv_attn == "op" else "dense"
        if not cfg.tie_word_embeddings:
            self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=dtype)
        self.matmul_out = matmul_out
        self.last_logits_rows = int(last_logits_rows)
        if matmul_out == "model":
            for layer in self.model.layers:
                for m in (*vars(layer.self_attn).values(), *vars(layer.mlp).values()):
                    if isinstance(m, Linear):
                        m.direct_out = True
            if not cfg.tie_word_embeddings:
                self.lm_head.direct_out = True
        for k in kinds:
            if self.inplace(k):
                template = (self._f_inplace_replace if k.writes == "replace"
                            else self._f_inplace_past_bias if k.mask == "explicit"
                            else self._f_inplace_past if k.has_past else self._f_inplace)
            else:
                template = {(True, True): self._f_past_bias, (True, False): self._f_past,
                            (False, True): self._f_bias, (False, False): self._f}[(k.has_past, k.mask == "explicit")]
            setattr(self, k.name, functools.partial(template, kind=k))

    def inplace(self, kind: CallKind) -> bool:
        """Whether this build runs `kind` on the in-place cache."""
        return self.kv_cache == "inplace" and inplace_kind(kind, self.kv_replace, self.kv_bias)

    # -- the forward -------------------------------------------------------------------------

    def _run(self, kind: CallKind, input_ids, position_ids, bias, past_k, past_v):
        cfg = self.cfg
        rows = input_ids.shape[1]
        past = past_k[0].shape[2] if kind.has_past else None
        causal = kind.mask == "causal" and self.kv_attn == "op"
        if kind.mask == "causal" and not causal:
            bias = _causal_bias(rows, past)
        elif kind.mask == "explicit":
            total = rows if past is None else past + rows
            bias = op.reshape(bias, (1, 1, rows, total))
        x = self.model.embed_tokens(input_ids)
        new_k, new_v = [], []
        for i, layer in enumerate(self.model.layers):
            x, k, v = layer(x, position_ids, bias, past_k[i] if kind.has_past else None,
                            past_v[i] if kind.has_past else None, causal)
            new_k.append(k)
            new_v.append(v)
        return self._logits(x, kind), tuple(new_k), tuple(new_v)

    def _logits(self, x, kind: CallKind):
        if kind.logits == "last":
            rows = x.shape[1]
            x = wrap_nested(rx.op.strided_slice(x._expr, axes=[1], begin=[rows - 1], end=[rows],
                                                assume_inbound=True), "last_row")
        x = self.model.norm(x)
        pad = self.last_logits_rows if kind.logits == "last" else 1
        if pad > 1:
            x = op.broadcast_to(x, [x.shape[0], pad, x.shape[2]])
        logits = self._lm_head(x)
        if pad > 1:
            logits = wrap_nested(rx.op.strided_slice(logits._expr, axes=[1], begin=[0], end=[1],
                                                     assume_inbound=True), "last_row_logits")
        return logits

    def _lm_head(self, x):
        if self.cfg.tie_word_embeddings:
            if self.matmul_out == "model":
                return op.matmul(x, op.permute_dims(self.model.embed_tokens.weight), out_dtype=self.dtype)
            logits = op.matmul(x, op.permute_dims(self.model.embed_tokens.weight), out_dtype="float32")
            return op.astype(logits, self.dtype) if self.dtype != "float32" else logits
        return self.lm_head(x)

    def _run_inplace(self, kind: CallKind, input_ids, position_ids, k_cache, v_cache, past, total=None,
                     attn_bias=None):
        """kv_cache="inplace": each layer writes its rows at [past, past + rows) of its buffers and
        attends over [0, total), default past + rows. attn_bias: an explicit kind's bias input
        (kv_bias="inplace"). Returns the logits (the K/V rows are in the buffers)."""
        rows = input_ids.shape[1]
        bias = _causal_bias(rows, past if kind.has_past else None) \
            if kind.mask == "causal" and self.kv_attn == "dense" else None
        if kind.mask == "explicit":
            bias = op.reshape(attn_bias, (1, 1, rows, past + rows))
        x = self.model.embed_tokens(input_ids)
        for i, layer in enumerate(self.model.layers):
            x, _k, _v = layer.forward_inplace(x, position_ids, k_cache[i], v_cache[i], past, self._kernels,
                                              kind.mask == "causal", self.kv_attn, bias, total)
        return self._logits(x, kind)

    def _f_inplace_past(self, input_ids, position_ids, k_cache, v_cache, past, *, kind):
        return self._run_inplace(kind, input_ids, position_ids, k_cache, v_cache, past)

    def _f_inplace_past_bias(self, input_ids, position_ids, attn_bias, k_cache, v_cache, past, *, kind):
        return self._run_inplace(kind, input_ids, position_ids, k_cache, v_cache, past, attn_bias=attn_bias)

    def _f_inplace_replace(self, input_ids, position_ids, k_cache, v_cache, start, total, *, kind):
        return self._run_inplace(kind, input_ids, position_ids, k_cache, v_cache, start, total)

    def _f_inplace(self, input_ids, position_ids, k_cache, v_cache, *, kind):
        return self._run_inplace(kind, input_ids, position_ids, k_cache, v_cache, 0)

    def _f_past_bias(self, input_ids, position_ids, attn_bias, past_k, past_v, *, kind):
        return self._run(kind, input_ids, position_ids, attn_bias, past_k, past_v)

    def _f_past(self, input_ids, position_ids, past_k, past_v, *, kind):
        return self._run(kind, input_ids, position_ids, None, past_k, past_v)

    def _f_bias(self, input_ids, position_ids, attn_bias, *, kind):
        return self._run(kind, input_ids, position_ids, attn_bias, None, None)

    def _f(self, input_ids, position_ids, *, kind):
        return self._run(kind, input_ids, position_ids, None, None, None)

    # -- export ------------------------------------------------------------------------------

    def get_default_spec(self):
        cfg = self.cfg
        packed = {"$": {"param_mode": "packed", "effect_mode": "none"}}
        past = [nn.spec.Tensor([1, cfg.num_kv_heads, "past", cfg.head_dim], self.dtype)
                for _ in range(cfg.num_layers)]
        spec = {}
        for k in self.kinds:
            s = {"input_ids": nn.spec.Tensor([1, k.rows], "int32"),
                 "position_ids": nn.spec.Tensor([1, k.rows], "int32")}
            if self.inplace(k):
                if k.mask == "explicit":  # kv_bias="inplace": the bias comes before the buffers
                    s["attn_bias"] = nn.spec.Tensor([1, 1, k.rows, "total"], "float32")
                buf = [nn.spec.Tensor([1, "cap", cfg.num_kv_heads, cfg.head_dim], self.dtype)
                       for _ in range(cfg.num_layers)]
                s["k_cache"], s["v_cache"] = list(buf), list(buf)
                if k.writes == "replace":
                    s["start"], s["total"] = nn.spec.Int(), nn.spec.Int()
                elif k.has_past:
                    s["past"] = nn.spec.Int()
                spec[k.name] = {**s, **packed}
                continue
            if k.mask == "explicit":
                s["attn_bias"] = nn.spec.Tensor([1, 1, k.rows, "total"], "float32")
            if k.has_past:
                s["past_k"] = list(past)
                s["past_v"] = list(past)
            spec[k.name] = {**s, **packed}
        return nn.spec.ModuleSpec.from_raw(spec, self)
