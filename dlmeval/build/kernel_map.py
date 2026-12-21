"""Kernel classes of a bare-TVM build, by kernel name.

    python -m dlmeval.build.kernel_map --artifact-dir artifacts/sdar_bare_bf16_ws

The name-based table in dlmeval/profile/kernel_classes.py assumes that TVM generates only attention
matmuls, because the port hands projections to cuBLAS. In a bare build every projection and the LM
head is a TVM matmul too, so its kernels are classified here, from the fused module: the PrimFunc
names there are the kernel names in the trace (`<name>_kernel`). Writes <artifact>/kernel_classes.json:
{name: {"cls": attention|gemm|copy|weight_copy|lm_head|other, "group": ...}}. nsys_parse reads it
when the profiled run's artifact has one. The export writes it too.

Rules, per PrimFunc of the fused module:
- softmax, or a matmul whose operands are all rank >= 4 (per-head QK^T, PV): attention;
- relax.nn.attention(_bias) however it was lowered (kv_attn="op"): attention;
- DispatchAttention's kernels (kv_attn="tir"): attention;
- a matmul with a rank-2 operand (a weight): gemm, or lm_head when its output's last dim is the vocab;
- a transpose of a rank-2 parameter (nn.Linear's per-call weight `permute_dims`): weight_copy;
- concatenate (the concat cache), repeat (`repeat_kv`), other transposes and reshapes: copy;
- take (the embedding lookup), and the rest (norms, RoPE, casts, elementwise): other.

Library calls (K1: projections and the LM head on cuBLAS) have no PrimFunc and no TVM kernel name.
Their order is recorded instead, per Relax function, in <artifact>/library_calls.json:
{function: ["gemm" | "lm_head", ...]} in program order. Every call launches
one main GEMM kernel (plus split-K reduces), so nsys_parse names the forward's library GEMM kernels
by ordinal. `build` re-creates the export's module from artifact.json (K2, K0, K1, C1, K7 options).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FILE = "kernel_classes.json"
CALLS_FILE = "library_calls.json"
_COPY = re.compile(r"^(fused_)?((transpose|reshape|concatenate|repeat|take|squeeze|expand_dims|strided_slice|split|cast)\d*_?)+$")


def _rank(p) -> int:
    shape = getattr(p.ty, "shape", None)
    return len(shape) if shape is not None else 0


def _last_dim(p):
    shape = getattr(p.ty, "shape", None)
    try:
        return int(shape[-1]) if shape is not None and len(shape) else None
    except TypeError:  # symbolic
        return None


def classify_func(name: str, func, vocab: int) -> tuple[str, str]:
    params = list(func.params)
    ranks = [_rank(p) for p in params]
    if "softmax" in name:
        return "attention", "softmax"
    if name.startswith(("attn_sequence", "batch_sequence_prefill")):  # C1: TVM's fused sequence attention
        return "attention", "fused_attn"
    if name.startswith(("attention_split_kv", "attention_merge_splits")):  # kv_attn="tir": DispatchAttention
        return "attention", "attn_tir"
    if re.search(r"(^|_)attention(_bias)?(\d+|_|$)", name):  # kv_attn="op": relax.nn.attention(_bias)
        return "attention", "attn_op"
    if name.startswith("kv_append"):  # C1: the in-place cache write
        return "copy", "kv_append"
    if "matmul" in name:
        ins = ranks[:-1] or ranks  # the last param is the output buffer
        if any(r == 2 for r in ins):
            return ("lm_head", "lm_head") if _last_dim(params[-1]) == vocab else ("gemm", "projection")
        return "attention", "attn_matmul"
    if _COPY.match(name):
        if "concatenate" in name:
            return "copy", "kv_concat"
        if "repeat" in name:
            return "copy", "repeat_kv"
        if "take" in name:
            return "other", "embedding"
        if "transpose" in name and ranks and ranks[0] == 2 and len(params) == 2:
            return "weight_copy", "weight_transpose"
        if re.fullmatch(r"cast\d*", name):
            return "other", "cast"
        return "copy", "layout"
    if "sin" in name or "cos" in name or ("split" in name and "concatenate" in name):  # tables; rotate_half
        return "other", "rope"
    if "rsqrt" in name or "mean" in name or "square" in name:
        return "other", "norm"
    return "other", "elementwise"


def module(model: str, dtype: str, host: str, meta: dict | None = None):
    """(the fused module the export builds, vocab size). `meta`: the artifact's artifact.json, whose
    options (kv_cache, kv_replace, kv_attn, gqa, combine_matmul, lift_params, cublas, matmul_out,
    last_logits, last_logits_rows) are re-applied in the export's order; None: the plain bare decoder."""
    from dlmeval import hf  # noqa: PLC0415
    from dlmeval import presets  # noqa: PLC0415
    from dlmeval.port import get  # noqa: PLC0415
    from dlmeval.build import pipeline  # noqa: PLC0415
    from dlmeval.build.nn_decoder import NaiveDecoder  # noqa: PLC0415

    meta = meta or {}
    port = get(model)
    port.hf_runner()._before_load()
    spec = port.bare(hf.config(port.hf_id, port.hf_revision))
    target = presets.make_target(host)
    dec = NaiveDecoder(spec.config, dtype, spec.kinds, kv_cache=meta.get("kv_cache", "concat"),
                       target=target if meta.get("kv_cache") == "inplace" else None,
                       kv_attn=meta.get("kv_attn", "dense"), gqa=meta.get("gqa", "repeat"),
                       kv_replace=meta.get("kv_replace", "concat"),
                       matmul_out=meta.get("matmul_out", "fp32"),
                       last_logits=tuple(meta.get("last_logits", ())),
                       last_logits_rows=int(meta.get("last_logits_rows", 1)))
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    if dec.attn_dispatch:
        mod = pipeline.dispatch_attention(mod, target)
    if meta.get("combine_matmul"):
        mod, _ = pipeline.combine_parallel_matmul(mod)
    if meta.get("lift_params"):
        from dlmeval.build import lift  # noqa: PLC0415

        mod, _ = lift.lift(mod)
    if meta.get("cublas"):
        mod, _ = pipeline.offload_cublas(mod)
    return pipeline.fused(mod, target), int(spec.config.vocab_size)


def build(model: str, dtype: str, host: str, meta: dict | None = None) -> tuple[dict, dict]:
    """(kernel classes, library calls) of the artifact `meta` describes."""
    fused, vocab = module(model, dtype, host, meta)
    return from_module(fused, vocab), library_calls(fused, vocab)


def library_calls(fused, vocab: int) -> dict:
    """{Relax function: ["gemm" | "lm_head", ...]}: its cuBLAS calls (call_dps_packed to a `*cublas*`
    extern) in program order; "lm_head" for the last call whose output's last dim is the vocab (the LM
    head ends the forward; an MLP width equal to the vocab, as in tiny test models, stays "gemm").
    Functions with no library call are left out."""
    from tvm import relax  # noqa: PLC0415

    out = {}
    for gv, func in fused.functions.items():
        if not isinstance(func, relax.Function):
            continue
        calls = []

        def visit(e, calls=calls):
            if not isinstance(e, relax.Call) or getattr(e.op, "name", None) != "relax.call_dps_packed":
                return
            callee = e.args[0]
            name = str(getattr(callee, "global_symbol", None) or getattr(callee, "name_hint", None) or callee)
            if "cublas" not in name:
                return
            sinfo = e.ty_args[0] if e.ty_args else getattr(e, "ty", None)
            shape = getattr(sinfo, "shape", None)
            try:
                last = int(shape[-1]) if shape is not None else None
            except TypeError:  # symbolic
                last = None
            calls.append(last)

        relax.analysis.post_order_visit(func.body, visit)
        if calls:
            head = max((i for i, d in enumerate(calls) if d == vocab), default=None)
            out[gv.name_hint] = ["lm_head" if i == head else "gemm" for i in range(len(calls))]
    return out


def from_module(fused, vocab: int) -> dict:
    from tvm import relax  # noqa: PLC0415

    out = {}
    for gv, func in fused.functions.items():
        if not isinstance(func, relax.Function):  # a PrimFunc
            cls, group = classify_func(gv.name_hint, func, vocab)
            out[gv.name_hint] = {"cls": cls, "group": group}
    return out


def kernel_key(name: str) -> str:
    """The PrimFunc name of a CUDA / Metal kernel name (`<name>_kernel`, `<name>_kernel_1`, ...)."""
    return re.sub(r"_kernel(_?\d+)?$", "", name)


def load(artifact_dir) -> dict | None:
    p = Path(artifact_dir) / FILE if artifact_dir else None
    return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None


def load_calls(artifact_dir) -> dict | None:
    p = Path(artifact_dir) / CALLS_FILE if artifact_dir else None
    return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None


def write(out: Path, classes: dict, calls: dict) -> None:
    (Path(out) / FILE).write_text(json.dumps(classes, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (Path(out) / CALLS_FILE).write_text(json.dumps(calls, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--artifact-dir", required=True)
    args = p.parse_args(argv)

    from dlmeval import artifact  # noqa: PLC0415

    d = artifact.resolve(args.artifact_dir)
    meta = json.loads((d / "artifact.json").read_text(encoding="utf-8"))
    if meta.get("design") != "bare":
        raise SystemExit(f"{d}: not a bare build")
    m, calls = build(meta["model"], meta["dtype"], meta["runs_on"], meta)
    write(d, m, calls)
    counts = {}
    for v in m.values():
        counts[v["group"]] = counts.get(v["group"], 0) + 1
    print(f"{len(m)} kernels -> {d / FILE}: {counts}")
    print(f"library calls -> {d / CALLS_FILE}: {({f: len(c) for f, c in calls.items()})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
