"""Test helpers for bare-TVM specs: compile a spec's decoder with the bare pipeline and load it with
a given state dict (tiny random HF models in the per-model numerics tests)."""

from __future__ import annotations


def devices() -> list[str]:
    """"cpu", plus "cuda" when both torch and TVM see a CUDA device."""
    import torch  # noqa: PLC0415
    import tvm_tirx  # noqa: PLC0415

    out = ["cpu"]
    if torch.cuda.is_available() and tvm_tirx.cuda(0).exist:
        out.append("cuda")
    return out


#: build name -> compile_loaded options: the cache variants a model with writes="replace" kinds is
#: tested in (variants(): concat everywhere, the in-place ones on CUDA)
REPLACE_BUILDS = {
    "concat": {},
    "inplace": dict(kv_cache="inplace"),
    "replace": dict(kv_cache="inplace", kv_replace="inplace"),
    "replace_op": dict(kv_cache="inplace", kv_replace="inplace", kv_attn="op"),
    "replace_tir": dict(kv_cache="inplace", kv_replace="inplace", kv_attn="tir"),
    # the exporter's GPU stack: with `<kind>_last` for the spec's last_logits kinds (fix 2)
    "replace_tir_last": dict(kv_cache="inplace", kv_replace="inplace", kv_attn="tir", last_logits=True),
}


def variants() -> list[tuple[str, str]]:
    """(device, REPLACE_BUILDS name) pairs to test on this host, plus ("cuda", "replace_graph")."""
    out = [(d, "concat") for d in devices()]
    if len(out) > 1:
        out += [("cuda", b) for b in REPLACE_BUILDS if b != "concat"] + [("cuda", "replace_graph")]
    return out


def build_options(build: str, graph_kinds: list, kv_cap: int) -> dict:
    """compile_loaded's options for a `variants` build; "replace_graph" is R1 over `graph_kinds`."""
    if build == "replace_graph":
        return dict(REPLACE_BUILDS["replace_tir_last"], cuda_graph=graph_kinds, kv_cap=kv_cap)
    return REPLACE_BUILDS[build]


def compile_loaded(spec, state: dict, device: str, dtype: str = "float32", db_dir=None, lift: bool = False,
                   cublas: bool = False, combine: bool = False, kv_cache: str = "concat",
                   kv_attn: str = "dense", cuda_graph: list | None = None, kv_cap: int = 0,
                   gqa: str = "repeat", kv_replace: str = "concat",
                   matmul_out: str = "fp32", last_logits: bool = False, last_logits_rows: int = 1,
                   kv_bias: str = "concat", graph_twins: list | None = None):
    """The spec's NaiveDecoder compiled with dlmeval.build.pipeline.bare_pipeline (database `db_dir`,
    if any), with parameters from the HF `state` dict (through spec.weight_name), as artifact.Loaded.
    `lift`: K0, parameter-only work lifted out and run once (dlmeval.build.lift), as the export does.
    `cublas`: K1, projections partitioned to cuBLAS (pipeline.offload_cublas), CUDA only.
    `combine`: K2, parallel matmuls combined (pipeline.combine_parallel_matmul), before the lift.
    `kv_cache="inplace"`: C1, the in-place cache (GPU only); `kv_attn` its attention.
    `kv_replace="inplace"`: its writes="replace" kinds on that cache too.
    `kv_bias="inplace"`: its explicit kinds with a past on that cache too (the commit fold).
    `matmul_out="model"`: projections write `dtype`, not fp32 (with `cublas`).
    `last_logits`: also `<kind>_last` for the spec's `last_logits` kinds (export --last-logits), their
    LM head over `last_logits_rows` rows (export --last-logits-rows).
    `gqa="stack"`: K7, GQA without repeat_kv.
    `cuda_graph`: R1, CUDA graphs for these kinds, every symbolic dim bounded by `kv_cap`.
    `graph_twins`: graphed copies `<kind>__cg` of these kinds beside the plain ones, graph mode on."""
    import tvm  # noqa: PLC0415
    import tvm_tirx  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415

    from dlmeval import artifact  # noqa: PLC0415
    from dlmeval.build import pipeline  # noqa: PLC0415
    from dlmeval.build.nn_decoder import NaiveDecoder  # noqa: PLC0415

    target = (tvm_tirx.target.Target.from_device(tvm_tirx.cuda(0)) if device == "cuda"
              else tvm_tirx.target.Target({"kind": "llvm"}))
    dec = NaiveDecoder(spec.config, dtype, spec.kinds, kv_cache=kv_cache, target=target if kv_cache != "concat" else None,
                       kv_attn=kv_attn, gqa=gqa, kv_replace=kv_replace, matmul_out=matmul_out,
                       last_logits=spec.last_logits if last_logits else (), last_logits_rows=last_logits_rows,
                       kv_bias=kv_bias)
    mod, named = dec.export_tvm(spec=dec.get_default_spec())
    if dec.attn_dispatch:
        mod = pipeline.dispatch_attention(mod, target)
    dev = tvm_tirx.cuda(0) if device == "cuda" else tvm_tirx.cpu(0)
    host = [artifact.to_numpy(state[spec.weight_name(n)], dtype) for n in dict(named)]
    dtypes = [dtype] * len(host)
    if combine:
        mod, _ = pipeline.combine_parallel_matmul(mod)
    if lift:
        from dlmeval.build import lift as k0  # noqa: PLC0415

        mod, tf = k0.lift(mod)
        host, dtypes = k0.run_transform(tf, host, dtype, log=lambda *_: None)
    if cublas:
        mod, _ = pipeline.offload_cublas(mod)
    if cuda_graph and graph_twins:
        raise ValueError("compile_loaded: cuda_graph or graph_twins, not both")
    if cuda_graph:
        mod, _ = pipeline.mark_cuda_graph(mod, cuda_graph, kv_cap)
    if graph_twins:
        mod = pipeline.add_graph_twins(mod, graph_twins)
        mod, _ = pipeline.mark_cuda_graph(mod, [pipeline.graph_twin(k) for k in graph_twins], kv_cap)
    with tvm_tirx.ir.transform.PassContext(config={"relax.backend.use_cuda_graph": bool(cuda_graph or graph_twins)}):
        ex = tvm.compile(mod, target, relax_pipeline=pipeline.bare_pipeline(target, db_dir))
    params = [artifact.make_param(a, dt, dev) for a, dt in zip(host, dtypes)]
    vm = relax.VirtualMachine(ex, dev)
    meta = {"functions": [k.name for k in dec.kinds], "param_names": list(dict(named)), "dtype": dtype,
            "kv_cache": kv_cache, "kv_replace": kv_replace, "kv_bias": kv_bias,
            "kv_inplace_kinds": [k.name for k in dec.kinds if dec.inplace(k)],
            **({"last_logits": list(spec.last_logits)} if last_logits else {}),
            **({"last_logits_rows": last_logits_rows} if last_logits_rows != 1 else {}),
            **({"cuda_graph": {"kinds": list(cuda_graph), "kv_cap": kv_cap}} if cuda_graph else {}),
            **({"cuda_graph": {"kinds": list(graph_twins), "twins": True, "kv_cap": kv_cap}} if graph_twins else {})}
    loaded = artifact.Loaded(None, meta, dev, vm, params, ex)
    artifact._LOADED.add(loaded)
    return loaded
