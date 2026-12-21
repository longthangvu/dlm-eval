"""The bare-TVM compile pipeline.

TVM's default Relax pipeline for the target (`relax.pipeline.{library_dispatch,legalize,
dataflow_lower,finalize}_passes`), with one insertion: after FuseTIR and before dlight's
`ApplyDefaultSchedule`, `MetaScheduleApplyDatabase` schedules every kernel the per-model, per-host
MetaSchedule database has a record for. ApplyDatabase marks those functions `tirx.is_scheduled`, so
dlight schedules only the rest: the kernels whose shapes depend on the context length, which
MetaSchedule cannot tune. No BYOC, no `dlm/compile` pass, no PassContext flags.

Tuning (`tune`) extracts the tasks of the fused module and tunes those with fully static shapes.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path


def _backend(target):
    """The target's default-pipeline module (relax/backend/<backend>/pipeline.py), as
    `relax.pipeline.get_default_pipeline` picks it. Its stage functions are called directly:
    `relax.pipeline.dataflow_lower_passes` fails for CUDA and CPU because `backend.cuda` and
    `backend.cpu_generic` don't export `dataflow_lower_passes` (upstream bug, recorded in
    dlm/compile/ADJUSTMENTS.md)."""
    import importlib  # noqa: PLC0415

    kind = target.kind.name
    name = {"cuda": "cuda", "rocm": "rocm", "metal": "gpu_generic", "llvm": "cpu_generic"}.get(kind)
    if name is None:
        raise ValueError(f"bare pipeline: unsupported target kind {kind!r}")
    return importlib.import_module(f"tvm.relax.backend.{name}.pipeline")


def _split_legalize(target):
    """(passes up to and including FuseTIR, the dlight schedule pass and anything after it). CPU
    targets have no dlight pass: the database then applies after FuseTIR."""
    legal = list(_backend(target).legalize_passes(target))
    idx = next((i for i, p in enumerate(legal) if "ApplyDefaultSchedule" in p.info.name), len(legal))
    return legal[:idx], legal[idx:]


def fused(mod, target):
    """The module after the default library dispatch, legalization and fusion (the tuning input)."""
    import tvm_tirx  # noqa: PLC0415

    before, _ = _split_legalize(target)
    with target:
        return tvm_tirx.ir.transform.Sequential(list(_backend(target).library_dispatch_passes(target)) + before)(mod)


def bare_pipeline(target, db_dir: str | Path | None = None):
    """TVM's default pipeline for `target`, with MetaScheduleApplyDatabase(db_dir) before dlight."""
    import tvm_tirx  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415

    before, after = _split_legalize(target)

    @tvm_tirx.ir.transform.module_pass(opt_level=0, name="BarePipeline")
    def _pipeline(mod, _ctx):
        with target:  # MetaScheduleApplyDatabase reads the current target when constructed
            apply_db = [relax.transform.MetaScheduleApplyDatabase(str(db_dir))] if db_dir else []
            b = _backend(target)
            seq = (list(b.library_dispatch_passes(target)) + before + apply_db + after
                   + list(b.dataflow_lower_passes(target)) + list(b.finalize_passes(target)))
            return tvm_tirx.ir.transform.Sequential(seq)(mod)

    return _pipeline


def dispatch_attention(mod, target):
    """kv_attn="tir": relax.backend.DispatchAttention, the GPU split-KV /
    tiled attention kernels in place of the legalized relax.nn.attention(_bias). A TVM pass, not a
    dlm/compile one; it runs before the bare pipeline (and before tuning: its kernels are
    `tirx.is_scheduled` and have symbolic KV lengths, so MetaSchedule leaves them). `min_ctas` from
    the target's device (presets.attention_min_ctas)."""
    from tvm import relax  # noqa: PLC0415

    from dlmeval import presets  # noqa: PLC0415

    min_ctas = presets.attention_min_ctas(target)
    with target:
        return relax.backend.DispatchAttention(**({} if min_ctas is None else {"min_ctas": min_ctas}))(mod)


def combine_parallel_matmul(mod):
    """K2: `relax.transform.CombineParallelMatmul` merges the matmuls that
    share an input (q/k/v, gate/up) into one matmul over concatenated weights, followed by a split.
    Applied to the exported module before K0, so the weight concat is parameter-only and lifted to
    export time. Returns (module, matmuls removed)."""
    from tvm import relax  # noqa: PLC0415

    def count(m):
        n = 0
        for _, f in m.functions.items():
            if isinstance(f, relax.Function):
                def visit(e):
                    nonlocal n
                    if isinstance(e, relax.Call) and getattr(e.op, "name", None) == "relax.matmul":
                        n += 1
                relax.analysis.post_order_visit(f.body, visit)
        return n

    out = relax.transform.CombineParallelMatmul()(mod)
    return out, count(mod) - count(out)


def offload_cublas(mod):
    """K1: the projection matmuls (one 2D operand: the projections and the
    LM head, with a fused bias where the pattern has one) partitioned to cuBLAS and code-generated,
    applied to the exported module before everything else. So tuning, kernel timing and the build
    all see the same module. Upstream `cublas.*` patterns, with the dlm/compile guard that keeps
    batched x batched (attention) matmuls off cuBLAS. RunCodegen leaves the cuBLAS modules in
    `external_mods`, which tvm.compile links. Returns (module, number of partitions)."""
    from tvm import relax  # noqa: PLC0415

    from dlmeval.build.patterns import projection_only_cublas_patterns  # noqa: PLC0415

    part = relax.transform.FuseOpsByPattern(projection_only_cublas_patterns(), bind_constants=False,
                                            annotate_codegen=True)(mod)
    n = sum(1 for _, f in part.functions.items() if (f.attrs or {}).get("Codegen") == "cublas")
    left = unclaimed_direct_matmuls(part)
    if left:
        raise ValueError(f"cuBLAS did not claim {len(left)} projection matmuls with a 16-bit output ({left[0]}, ...): "
                         "TVM's own kernel would accumulate them in that dtype, which fails the accuracy gate")
    return relax.transform.RunCodegen({"cublas": {}})(part), n


def unclaimed_direct_matmuls(part) -> list[str]:
    """In a partitioned module: the projection matmuls (a 2D operand) outside cuBLAS functions whose
    output is fp16 / bf16 (matmul_out="model"), as strings."""
    from tvm import relax  # noqa: PLC0415

    out = []

    def visit(e):
        if (isinstance(e, relax.Call) and getattr(e.op, "name", None) == "relax.matmul"
                and str(e.ty.dtype) in ("float16", "bfloat16") and min(a.ty.ndim for a in e.args) == 2):
            out.append(f"{e.args[0].ty} x {e.args[1].ty}")

    for _, f in part.functions.items():
        if isinstance(f, relax.Function) and (f.attrs or {}).get("Codegen") != "cublas":
            relax.analysis.post_order_visit(f.body, visit)
    return out


GRAPH_TWIN = "__cg"


def graph_twin(kind: str) -> str:
    """The graphed copy of `kind` in an artifact exported with --cuda-graph-twins."""
    return kind + GRAPH_TWIN


def add_graph_twins(mod, names):
    """Graphed twins: a copy of each Relax function in `names`
    as `<name>__cg` (fresh variables: a Relax var is bound once per module), for `mark_cuda_graph` to
    mark. The originals are unchanged, so an artifact holds both and the runner picks one per kind."""
    from tvm import relax  # noqa: PLC0415

    out = mod.clone()
    found = set()
    for gv in mod.get_global_vars():
        f = mod[gv]
        if gv.name_hint not in names or not isinstance(f, relax.Function):
            continue
        twin = relax.utils.copy_with_new_vars(f)
        if (f.attrs or {}).get("global_symbol") is not None:
            twin = twin.with_attr("global_symbol", graph_twin(gv.name_hint))
        out[graph_twin(gv.name_hint)] = twin
        found.add(gv.name_hint)
    missing = set(names) - found
    if missing:
        raise ValueError(f"graph twins: no relax function {sorted(missing)}")
    return out


def mark_cuda_graph(mod, names, bound: int):
    """R1: mark functions `names` for RewriteCUDAGraph.

    `num_input = 0` makes every parameter "fixed" to the pass, so kernels over the inputs are
    captured too. The runtime replays a graph with the addresses seen at capture, so the caller
    must pass the same buffers every call (A1 + C1's fixed KV buffer). Every symbolic var of the
    function is bounded by `bound` (`tir_var_upper_bound`), so StaticPlanBlockMemory gives static
    storage; RunOrCapture keeps one graph per value tuple of those vars. Returns (module, {name:
    [vars]})."""
    from tvm import relax  # noqa: PLC0415

    out, info = mod.clone(), {}
    for gv in mod.get_global_vars():
        if gv.name_hint not in names:
            continue
        f = mod[gv]
        if not isinstance(f, relax.Function):
            continue
        tvars = sorted({v.name for v in relax.analysis.defined_symbolic_vars(f)})
        f = f.with_attrs({"num_input": 0, "tir_var_upper_bound": {v: int(bound) for v in tvars}})
        out.update_func(gv, f)
        info[gv.name_hint] = tvars
    missing = set(names) - set(info)
    if missing:
        raise ValueError(f"cuda graph: no relax function {sorted(missing)}")
    return out, info


def is_static(prim_func) -> bool:
    """True if every buffer dimension of the kernel is a constant and it takes no scalar params."""
    from tvm_tirx.ir import IntImm  # noqa: PLC0415

    for p in prim_func.params:  # tirx Function params: TensorType (buffers) or PrimType (scalars)
        shape = getattr(p.ty, "shape", None)
        if shape is None or not all(isinstance(d, IntImm) for d in shape):
            return False
    return True


@dataclasses.dataclass
class TuneReport:
    cost_model: str
    tasks_total: int
    tasks_static: int
    tasks_dynamic: int
    trials_per_task: int
    tune_seconds: float
    static: list[dict]  # {name, weight, best_us}
    dynamic: list[dict]  # {name, weight}

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


def extract(mod, target):
    """(static tasks, dynamic tasks) of the fused module."""
    from tvm.s_tir import meta_schedule as ms  # noqa: PLC0415

    tasks = ms.relax_integration.extract_tasks(fused(mod, target), target)
    static = [t for t in tasks if is_static(t.dispatched[0]["main"])]
    dynamic = [t for t in tasks if not is_static(t.dispatched[0]["main"])]
    return static, dynamic


def tune(mod, target, work_dir: str | Path, trials_per_task: int, *, seed: int = 0,
         cost_model: str = "xgb", only=None) -> TuneReport:
    """Tune the static-shape kernels of `mod` into the JSON database in `work_dir`. cost_model is
    MetaSchedule's ("xgb", its default, needs the xgboost package; "random" for tests). `only`: task
    names to tune (the others are left out of the report)."""
    from tvm.s_tir import meta_schedule as ms  # noqa: PLC0415

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    static, dynamic = extract(mod, target)
    if only is not None:
        static, dynamic = [t for t in static if t.task_name in only], []
    t0 = time.perf_counter()
    db = None
    if static:
        ctxs, weights = ms.relax_integration.extracted_tasks_to_tune_contexts(static, str(work_dir), seed=seed)
        db = ms.tune_tasks(tasks=ctxs, task_weights=weights, work_dir=str(work_dir),
                           max_trials_global=trials_per_task * len(ctxs), max_trials_per_task=trials_per_task,
                           cost_model=cost_model, num_trials_per_iter=min(64, max(trials_per_task, 1)))
    seconds = time.perf_counter() - t0
    rows = []
    for t in static:
        best = None
        if db is not None:
            wl = db.commit_workload(t.dispatched[0]) if db.has_workload(t.dispatched[0]) else None
            top = db.get_top_k(wl, 1) if wl is not None else []
            if top and top[0].run_secs:
                best = round(float(sum(float(s) for s in top[0].run_secs) / len(top[0].run_secs)) * 1e6, 2)
        rows.append({"name": t.task_name, "weight": int(t.weight), "best_us": best})
    report = TuneReport(cost_model, len(static) + len(dynamic), len(static), len(dynamic), trials_per_task, round(seconds, 1),
                        rows, [{"name": t.task_name, "weight": int(t.weight)} for t in dynamic])
    (work_dir / "tune_report.json").write_text(json.dumps(report.to_json(), indent=2) + "\n", encoding="utf-8")
    return report
