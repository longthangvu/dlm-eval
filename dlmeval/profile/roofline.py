"""Roofline floors of the ledger's cells.

    floors(cfg, peaks, rows=32, past=480, read_rows=8) -> {cell: ms}

A cell's floor is what its bytes and FLOPs cost at the host's measured peaks
(dlmeval/profile/peaks.py): max(bytes / bandwidth, flops / throughput). It is a lower bound on the
cell's time, and the ledger's headroom is measured - floor. Cells with no physically required work
(fusable elementwise, per-call weight transposes, the policy's kernels, host time, the LM head over
rows nobody reads) have floor 0.

The model is a dense decoder (BareConfig fields, or the same keys of artifact.json `bare_config` /
an HF config): per layer, q/k/v/o projections, a gated MLP (gate, up, down), attention over the
cache. The window's forward computes `rows` rows at positions [past, past + rows):

  gemm         weights read once + activations in and out; 2 * rows * in * out FLOPs per matmul
  attn_cache   K and V of every key position read once (past + rows; a causal prefill reads half on
               average); 4 * rows * keys * heads * head_dim FLOPs (QK^T and PV)
  kv_copy      the new rows' K and V written once (the append); copies beyond it are headroom
  lm_head_read LM head weights read once; 2 * read_rows * hidden * vocab FLOPs
"""

from __future__ import annotations

import dataclasses

ZERO_FLOOR = ("elementwise", "weight_copy", "lm_head_ignored", "policy_gpu", "host_launch", "host_policy",
              "other_gpu", "unattributed_gpu", "setup")

DTYPE_BYTES = {"bf16": 2, "fp16": 2, "float16": 2, "bfloat16": 2, "fp32": 4, "float32": 4}


@dataclasses.dataclass(frozen=True)
class Dims:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int

    @classmethod
    def of(cls, cfg) -> "Dims":
        """From a BareConfig, artifact.json's `bare_config` dict, or an HF config (object or dict)."""
        get = (lambda k: cfg.get(k)) if isinstance(cfg, dict) else (lambda k: getattr(cfg, k, None))

        def first(*keys):
            for k in keys:
                v = get(k)
                if v is not None:
                    return int(v)
            raise KeyError(f"config has none of {keys}")

        hidden, heads = first("hidden_size"), first("num_heads", "num_attention_heads")
        head_dim = get("head_dim")
        return cls(hidden=hidden, layers=first("num_layers", "num_hidden_layers"), heads=heads,
                   kv_heads=first("num_kv_heads", "num_key_value_heads", "num_heads", "num_attention_heads"),
                   head_dim=int(head_dim) if head_dim else hidden // heads,
                   intermediate=first("intermediate_size"), vocab=first("vocab_size"))

    def matmuls(self) -> list[tuple[int, int]]:
        """(in, out) of one layer's projections."""
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        h, i = self.hidden, self.intermediate
        return [(h, q), (h, kv), (h, kv), (q, h), (h, i), (h, i), (i, h)]


def _ms(nbytes: float, flops: float, peaks: dict) -> float:
    bw = float(peaks["bw_GBps"]) * 1e9
    fl = float(peaks["gemm_TFLOPs"]) * 1e12
    return max(nbytes / bw, flops / fl) * 1e3


def gemm_floor(d: Dims, rows: int, peaks: dict, b: int) -> float:
    mm = d.matmuls()
    nbytes = d.layers * sum(b * (i * o + rows * (i + o)) for i, o in mm)
    flops = d.layers * sum(2 * rows * i * o for i, o in mm)
    return _ms(nbytes, flops, peaks)


def attn_floor(d: Dims, rows: int, past: int, peaks: dict, b: int, causal_prefill: bool = False) -> float:
    keys = past + ((rows + 1) / 2 if causal_prefill else rows)
    kv_bytes = 2 * (past + rows) * d.kv_heads * d.head_dim * b
    qo_bytes = 2 * rows * d.heads * d.head_dim * b
    flops = 4 * rows * keys * d.heads * d.head_dim
    return _ms(d.layers * (kv_bytes + qo_bytes), d.layers * flops, peaks)


def kv_append_floor(d: Dims, rows: int, peaks: dict, b: int) -> float:
    return _ms(d.layers * 2 * rows * d.kv_heads * d.head_dim * b, 0.0, peaks)


def lm_head_floor(d: Dims, read_rows: int, peaks: dict, b: int) -> float:
    if read_rows <= 0:
        return 0.0
    return _ms(b * (d.vocab * d.hidden + read_rows * (d.hidden + d.vocab)), 2 * read_rows * d.hidden * d.vocab, peaks)


def floors(cfg, peaks: dict, rows: int, past: int, read_rows: int | None = None, dtype: str = "bf16",
           causal_prefill: bool = False) -> dict:
    """{cell: floor ms} for one forward window. `read_rows`: rows whose logits the policy reads
    (default all `rows`). Cells absent here have no floor model and are treated as 0 by the ledger."""
    d, b = Dims.of(cfg), DTYPE_BYTES[dtype]
    out = {c: 0.0 for c in ZERO_FLOOR}
    out["gemm"] = gemm_floor(d, rows, peaks, b)
    out["attn_cache"] = attn_floor(d, rows, past, peaks, b, causal_prefill)
    out["kv_copy"] = kv_append_floor(d, rows, peaks, b)
    out["lm_head_read"] = lm_head_floor(d, rows if read_rows is None else read_rows, peaks, b)
    return out
