"""K0, pre-transposed weights: parameter-only work runs once, at export.

    python -m dlmeval.build.export sdar --host ws --lift-params --suffix _k0

`nn.Linear` emits `matmul(x, permute_dims(W))`, and FuseOps leaves the `permute_dims` as its own
kernel, so every call copies every weight (57–77% of a bare step on ws, Phase 3). TVM's own
`relax.transform.LiftTransformParams` moves every binding that depends only on the parameters into a
`transform_params` function; `BundleModelParams` packs the remaining parameters back into one tuple,
so the artifact layout and the bare runner do not change. The export runs `transform_params` once on
the CPU and stores its outputs as the artifact's params.

Nothing here is model-specific: it is two stock Relax passes and a way to run their result. Running
`transform_params` whole needs inputs plus outputs in host memory (about 2× the weights: 32 GB for
LLaDA-8B), so `run_transform` splits it into chunks of outputs, each compiled with only the inputs it
reads, and drops an input after its last reader.
"""

from __future__ import annotations

import numpy as np

TRANSFORM = "transform_params"


def lift(mod):
    """(the module without `transform_params`, its params re-bundled; the `transform_params` function).
    `mod` is a NaiveDecoder export: functions with `num_input` and one packed parameter tuple."""
    from tvm import relax  # noqa: PLC0415

    lifted = relax.transform.LiftTransformParams(shared_transform=True)(mod)
    tf = lifted[TRANSFORM]
    main = relax.transform.BundleModelParams()(_without(lifted, TRANSFORM))
    return main, tf


def _without(mod, name):
    import tvm_tirx  # noqa: PLC0415

    return tvm_tirx.ir.IRModule({gv: f for gv, f in mod.functions.items() if gv.name_hint != name}, attrs=mod.attrs)


def _leaf_index(value, tuple_vars) -> int | None:
    """i, if `value` is `t[i]` for a parameter-tuple alias `t` and a tensor element."""
    from tvm import relax  # noqa: PLC0415

    if isinstance(value, relax.TupleGetItem) and value.tuple_value in tuple_vars:
        return int(value.index)
    return None


def _analyse(tf):
    """(bindings, tuple aliases, deps per var, output vars). Leaves are the parameter tuple's tensors,
    reached through `model_params[0]` aliases (the packed tuple)."""
    from tvm import relax  # noqa: PLC0415

    (block,) = tf.body.blocks
    tuple_vars = set(tf.params)
    deps: dict = {}
    for b in block.bindings:
        v = b.value
        i = _leaf_index(v, tuple_vars)
        if i is not None and isinstance(b.var.ty, relax.TupleType):
            tuple_vars.add(b.var)  # model_params[0]: the packed tuple itself
        elif i is not None:
            deps[b.var] = {i}
        elif isinstance(v, relax.Var) and v in tuple_vars:
            tuple_vars.add(b.var)
        else:
            deps[b.var] = set().union(*(deps.get(u, set()) for u in relax.analysis.free_vars(v)))
    out = tf.body.body
    if isinstance(out, relax.Var):  # `output_tuple = (...)`; return output_tuple
        out = next(b.value for b in block.bindings if b.var.same_as(out))
    return block.bindings, tuple_vars, deps, list(out.fields)


def _chunk_func(bindings, tuple_vars, deps, outs, leaves, leaf_sinfo):
    """A function of the leaves `leaves` returning `outs` (a dataflow block of the needed bindings)."""
    from tvm import relax  # noqa: PLC0415

    params = {i: relax.Var(f"p{i}", leaf_sinfo[i]) for i in leaves}
    keep = []
    for b in bindings:
        if b.var in tuple_vars:
            continue
        i = _leaf_index(b.value, tuple_vars)
        if i is not None:
            if i in params:
                keep.append(relax.VarBinding(b.var, params[i]))
            continue
        if deps.get(b.var, set()) <= set(leaves):
            keep.append(b)
    ret_ty = relax.TupleType([o.ty for o in outs])
    out_var = relax.Var("ret", ret_ty)
    keep.append(relax.VarBinding(out_var, relax.Tuple(outs)))
    body = relax.SeqExpr([relax.DataflowBlock(keep)], out_var)
    f = relax.Function([params[i] for i in leaves], body, ret_ty)
    return f.with_attr("global_symbol", "main")


def output_names(tf) -> list[str]:
    """A name per `transform_params` output: its binding's name (`<param>1` for passed-through
    params, `permute_dims<n>` / `astype<n>` for computed ones)."""
    *_, outs = _analyse(tf)
    return [o.name for o in outs]


def run_transform(tf, params: list[np.ndarray], dtype: str, *, chunk_bytes: int = 2 << 30, log=print):
    """`transform_params`' outputs, as numpy arrays in the artifact's storage format (bfloat16 as its
    uint16 bits), and their dtypes. `params` (the inputs, in the packed tuple's order) is consumed:
    an entry becomes None after its last reader."""
    import tvm  # noqa: PLC0415
    import tvm_tirx  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415

    from dlmeval import artifact  # noqa: PLC0415

    bindings, tuple_vars, deps, outs = _analyse(tf)
    (packed,) = tf.params
    leaf_sinfo = list(packed.ty.fields[0].fields)
    if len(leaf_sinfo) != len(params):
        raise ValueError(f"transform_params takes {len(leaf_sinfo)} params, got {len(params)}")
    need = [sorted(deps.get(o, set())) for o in outs]
    sizes = [int(np.prod([int(d) for d in o.ty.shape])) * 4 for o in outs]  # an upper bound
    chunks, cur, cur_b = [], [], 0
    for j, s in enumerate(sizes):
        if cur and cur_b + s > chunk_bytes:
            chunks.append(cur)
            cur, cur_b = [], 0
        cur.append(j)
        cur_b += s
    if cur:
        chunks.append(cur)
    last_reader = {}
    for c, js in enumerate(chunks):
        for j in js:
            for i in need[j]:
                last_reader[i] = c

    cpu = tvm_tirx.cpu(0)
    target = tvm_tirx.target.Target({"kind": "llvm"})
    results: list = [None] * len(outs)
    dtypes: list = [None] * len(outs)
    for c, js in enumerate(chunks):
        leaves = sorted({i for j in js for i in need[j]})
        f = _chunk_func(bindings, tuple_vars, deps, [outs[j] for j in js], leaves, leaf_sinfo)
        ex = tvm.compile(tvm_tirx.ir.IRModule({"main": f}), target)
        vm = relax.VirtualMachine(ex, cpu)
        got = vm["main"](*[artifact.make_param(params[i], dtype, cpu) for i in leaves])
        for k, j in enumerate(js):
            t = got[k]
            dtypes[j] = str(t.dtype)
            results[j] = _to_storage(t)
        del got, vm, ex
        for i in leaves:
            if last_reader[i] == c:
                params[i] = None
        log(f"  transform_params chunk {c + 1}/{len(chunks)}: {len(js)} outputs from {len(leaves)} params")
    return results, dtypes


def _to_storage(t) -> np.ndarray:
    """numpy in params.npz's format: bfloat16 (ml_dtypes, from Tensor.numpy) as its uint16 bits."""
    n = t.numpy()
    return n.view(np.uint16) if str(t.dtype) == "bfloat16" else n
