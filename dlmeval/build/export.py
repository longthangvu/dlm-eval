"""Export a model's bare-TVM build (docs/03_builds.md).

    python -m dlmeval.build.export sdar --name sdar_ws_b2 --cublas --kv-replace concat --matmul-out fp32 --no-last-logits
    python -m dlmeval.build.export sdar --no-tune ...            # DLight only

Writes <DLMEVAL_ARTIFACTS>/<name>/ (layout: dlmeval/artifact.py). The decoder is
dlmeval.build.nn_decoder.NaiveDecoder configured by the port's `bare` spec; the pipeline is
dlmeval.build.pipeline.bare_pipeline. Every build combines parallel matmuls (q/k/v, gate/up), lifts
parameter-only work out of the functions (params.npz holds its outputs), keeps the KV cache in place
and stacks GQA query groups along the rows.

MetaSchedule: the database is <DLMEVAL_TUNE>/<preset>/<model>_<dtype>/. After tuning, every static
kernel is timed with its record and with DLight (dlmeval.build.kernels, <db>/kernels.json), and the
build applies only the records that win (<db>/selected/). `--reuse-selected` applies that selection
as it is, so builds that differ in one option share their kernels; kernels a build adds are tuned
and selected the same way and kept in <db>/selected_<row>/. Tuning measures on this machine, so
builds are made on the machine of the preset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dlmeval import artifact
from dlmeval import paths
from dlmeval import hf
from dlmeval import presets
from dlmeval.port import get as get_port


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--preset", default=None, help="machine preset (configs/presets.toml); default: this machine's")
    p.add_argument("--name", required=True, help="artifact directory name under DLMEVAL_ARTIFACTS")
    p.add_argument("--dtype", choices=["bfloat16", "float16"], help="default: bfloat16 on CUDA, float16 on Metal")
    p.add_argument("--no-tune", dest="tune", action="store_false", help="dlight only (no MetaSchedule)")
    p.add_argument("--trials-per-task", type=int, default=64)
    p.add_argument("--cost-model", default="xgb", help="MetaSchedule cost model (default xgb: needs xgboost)")
    p.add_argument("--db", help="MetaSchedule work dir (default <DLMEVAL_TUNE>/<preset>/<model>_<dtype>)")
    p.add_argument("--kernel-repeat", type=int, default=5, help="timing repeats per kernel when selecting records")
    p.add_argument("--cublas", action="store_true",
                   help="partition the projection matmuls to cuBLAS (pipeline.offload_cublas); CUDA only")
    p.add_argument("--reuse-selected", action="store_true",
                   help="apply the existing <db>/selected/ without timing again (variant rows)")
    p.add_argument("--selection-row", default=None,
                   help="with --reuse-selected: the row whose new-task selection (<db>/selected_<row>) to reuse "
                        "(default: --name). Gives a variant build (graphed twins, no graphs) the same kernels "
                        "as the row it varies")
    p.add_argument("--kv-replace", choices=["concat", "inplace"], default=None,
                   help="inplace (default): kinds that overwrite rows inside the cache (Fast-dLLM v2's "
                        "window) also run on the in-place cache; concat: they rebuild K/V by concatenation")
    p.add_argument("--kv-bias", choices=["concat", "inplace"], default="concat",
                   help="inplace: appending kinds with an explicit bias and a past also run on the in-place "
                        "cache, the bias passed as data (needed by --guesses and --fold)")
    p.add_argument("--guesses", type=int, default=0,
                   help="DLM adaptation: segment call kinds <kind>_m1..<kind>_mD for D guessed states per "
                        "denoising forward (exact guess-and-verify). Needs --kv-bias inplace. The run chooses "
                        "the width (runner arg guesses=d <= D)")
    p.add_argument("--fold", action="store_true",
                   help="DLM adaptation: the port's commit-fold call kind (SDAR `fold`: the finished "
                        "block's commit folded into the next block's first step). The run turns it on "
                        "(SDAR: runner arg merge_commit=True)")
    p.add_argument("--kv-attn", choices=["dense", "tir"], default="tir",
                   help="tir (default): Relax nn.attention(_bias), then relax.backend.DispatchAttention's "
                        "split-KV / tiled kernels (the patched TVM); dense: the decoder's own attention "
                        "(matmul, mask, softmax, matmul) over a slice of the cache")
    p.add_argument("--matmul-out", choices=["fp32", "model"], default=None,
                   help="what the projections and the LM head write: fp32 and a cast, or the model dtype directly "
                        "(needs --cublas, which accumulates in fp32 either way). Default: model with --cublas, "
                        "else fp32")
    p.add_argument("--last-logits", action=argparse.BooleanOptionalAction, default=None,
                   help="also build <kind>_last, the last row's logits only, for the port's `last_logits` kinds; "
                        "the runner calls it where the port's route says the loop reads nothing else. "
                        "Default: on for ports that declare such kinds")
    p.add_argument("--cuda-graph", action="store_true",
                   help="CUDA graphs for the in-place kinds with a past that append (CUDA). The runner then "
                        "keeps one KV buffer of --kv-cap rows and fixed input buffers")
    p.add_argument("--cuda-graph-twins", help="graphed twins: comma list of "
                                              "in-place kinds that get a graphed copy <kind>__cg beside the plain one, "
                                              "so the runner picks the graphed set at run time (model arg graph_kinds). "
                                              "Implies --cuda-graph's graph mode; the plain copies are treated as "
                                              "--cuda-graph treats unmarked kinds (static regions captured); "
                                              "`none`: graph mode with no twins")
    p.add_argument("--kv-cap", type=int, default=2048,
                   help="with --cuda-graph: the fixed KV buffer rows, and the upper bound of every symbolic "
                        "dim of the graphed functions")
    return p


# Fixed in every build (the bare decoder's options that the evaluation never varies).
KV_CACHE, GQA = "inplace", "stack"


def default_last_logits_rows(preset: str, cublas: bool, last_logits) -> int:
    """Rows the LM head of a <kind>_last call runs over (the last row repeated; row 0 is returned): >1
    where the preset's cuBLAS runs one row as a slow GEMV (configs/presets.toml last_logits_rows; orin:
    a 1-row GEMV 10.0 ms against the 2-row GEMM's 5.1 ms)."""
    return int(presets.get(preset).get("last_logits_rows", 1)) if cublas and last_logits else 1


def default_matmul_out(cublas: bool) -> str:
    return "model" if cublas else "fp32"


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    port = get_port(args.model)
    if port.bare is None:
        raise SystemExit(f"{args.model}: no bare-TVM spec (ModelPort.bare)")
    here = presets.current()
    args.host = args.preset or here
    if args.host != here:
        raise SystemExit(f"build {args.host} artifacts on that machine (this is {here}): tuning and kernel "
                         "selection measure on the machine they run on")
    cross = False
    args.kv_cache, args.gqa, args.lift_params, args.combine_matmul, args.select = KV_CACHE, GQA, True, True, "best"
    kind = presets.backend(args.host)
    dtype = args.dtype or presets.get(args.host)["dtype"]
    args.kv_replace = args.kv_replace or "inplace"
    args.matmul_out = args.matmul_out or default_matmul_out(args.cublas)

    import tvm  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415

    from dlmeval.build import pipeline  # noqa: PLC0415
    from dlmeval.build.nn_decoder import NaiveDecoder  # noqa: PLC0415

    if args.matmul_out == "model" and not args.cublas:
        raise SystemExit("--matmul-out model needs --cublas: TVM's own matmul accumulates in its output dtype")
    if args.kv_attn == "tir" and not hasattr(relax.backend, "DispatchAttention"):
        raise SystemExit("--kv-attn tir needs relax.backend.DispatchAttention: TVM without patches/tvm applied")
    target = presets.make_target(args.host)
    out = paths.artifacts() / args.name
    if (out / artifact.META).exists():
        raise SystemExit(f"{out} exists: artifacts are never overwritten (pick another --name or remove it)")
    db_dir = Path(args.db) if args.db else paths.tune() / args.host / f"{args.model}_{artifact.DTYPE_SHORT[dtype]}"
    print(f"Bare export {args.model}: host={args.host} dtype={dtype} tune={args.tune} (built on {here}) -> {out}")

    t0 = time.perf_counter()
    port.hf_runner()._before_load()  # the port's load-time compat patches (e.g. SDAR's flash_attn stubs)
    hf_config = hf.config(port.hf_id, port.hf_revision)
    adaptations = (("fold",) if args.fold else ()) + ((f"guesses:{args.guesses}",) if args.guesses else ())
    if args.guesses and args.kv_bias != "inplace":
        raise SystemExit("--guesses needs --kv-bias inplace (segment calls run on the in-place cache)")
    if args.kv_bias == "inplace" and args.kv_cache != "inplace":
        raise SystemExit("--kv-bias inplace needs --kv-cache inplace")
    spec = port.bare(hf_config, adaptations=adaptations) if adaptations else port.bare(hf_config)
    last_logits = spec.last_logits if args.last_logits is not False else ()
    if args.last_logits and not last_logits:
        raise SystemExit(f"--last-logits: {args.model}'s bare spec names no last_logits kinds")
    args.last_logits_rows = default_last_logits_rows(args.host, args.cublas, last_logits)
    model = NaiveDecoder(spec.config, dtype, spec.kinds, kv_cache=args.kv_cache, target=target,
                         kv_attn=args.kv_attn, gqa=args.gqa, kv_replace=args.kv_replace,
                         matmul_out=args.matmul_out, last_logits=last_logits,
                         last_logits_rows=args.last_logits_rows, kv_bias=args.kv_bias)
    if adaptations and args.kv_bias == "inplace":
        print(f"  adaptations {list(adaptations)}: in-place kinds {[k.name for k in model.kinds if model.inplace(k)]}")
    mod, named = model.export_tvm(spec=model.get_default_spec())
    if model.attn_dispatch:
        mod = pipeline.dispatch_attention(mod, target)
        n_attn = sum(gv.name_hint.startswith("attention_split_kv") for gv in mod.get_global_vars())
        print(f"  DispatchAttention: {n_attn} attention kernels")
    if args.kv_cache == "inplace":
        print(f"  C1: in-place cache for {[k.name for k in model.kinds if model.inplace(k)]}")
    if args.gqa == "stack":
        g = spec.config.kv_groups
        print(f"  K7: gqa=stack, {spec.config.num_heads} query heads over {spec.config.num_kv_heads} KV heads "
              f"(groups of {g}" + (", no-op: not a GQA model)" if g == 1 else ", no repeat_kv)"))
    named = dict(named)
    state = hf.checkpoint_tensors(port.hf_id, port.hf_revision, [spec.weight_name(n) for n in named])
    print(f"  checkpoint tensors read in {time.perf_counter() - t0:.1f}s")

    params = []
    for name, p in named.items():
        src = spec.weight_name(name)
        t = state[src]
        if tuple(t.shape) != tuple(int(d) for d in p.shape):
            raise ValueError(f"{name} <- {src}: shape {tuple(t.shape)} != {tuple(p.shape)}")
        params.append(artifact.to_numpy(t, dtype))
    del state
    param_names, param_dtypes = list(named), None
    lift_meta = None
    combine_meta = None
    if args.combine_matmul:
        mod, removed = pipeline.combine_parallel_matmul(mod)
        if removed == 0:
            raise SystemExit("--combine-matmul: no parallel matmuls combined")
        combine_meta = {"pass": "CombineParallelMatmul", "matmuls_removed": removed}
        print(f"  K2: CombineParallelMatmul removed {removed} matmuls")
    if args.lift_params:
        from dlmeval.build import lift  # noqa: PLC0415

        t2 = time.perf_counter()
        mod, tf = lift.lift(mod)
        params, dtypes = lift.run_transform(tf, params, dtype)
        param_names = lift.output_names(tf)
        if any(d != dtype for d in dtypes):
            param_dtypes = dtypes
        import re  # noqa: PLC0415

        kinds = {}
        for n in param_names:  # computed outputs are named after their op (permute_dims3, astype2, ...)
            k = "passed" if n.rstrip("0123456789") + "" in {f"{q.replace('.', '_')}" for q in named} else re.sub(r"\d+$", "", n)
            kinds[k] = kinds.get(k, 0) + 1
        lift_meta = {"pass": "LiftTransformParams(shared_transform=True) + BundleModelParams", "params_in": len(named), "outputs": kinds,
                     "params_out": len(params), "bytes_out": int(sum(a.nbytes for a in params)),
                     "seconds": round(time.perf_counter() - t2, 1)}
        print(f"  K0: transform_params {len(named)} -> {len(params)} params, {lift_meta['bytes_out'] / 2**30:.2f} GiB, "
              f"{lift_meta['seconds']}s; {kinds}")
    cublas_meta = None
    if args.cublas:
        if kind != "cuda":
            raise SystemExit("--cublas: CUDA targets only")
        mod, n_cublas = pipeline.offload_cublas(mod)
        if n_cublas == 0:
            raise SystemExit("--cublas: the patterns claimed no matmul")
        cublas_meta = {"partitions": n_cublas, "patterns": "upstream cublas.* + projection-only guard (dlmeval.build.patterns)"}
        print(f"  K1: {n_cublas} matmul partitions to cuBLAS")
    graph_meta = None
    if args.cuda_graph_twins:
        if args.cuda_graph:
            raise SystemExit("--cuda-graph-twins: give it instead of --cuda-graph, not with it")
        if kind != "cuda":
            raise SystemExit("--cuda-graph-twins: CUDA only")
        # `none`: graph mode with no graphed copy (static regions captured, the fixed KV buffer): the
        # selector's graph set {} on a CUDA preset
        twins = [] if args.cuda_graph_twins == "none" else args.cuda_graph_twins.split(",")
        if not set(twins) <= {k.name for k in model.kinds if model.inplace(k) and k.has_past}:
            raise SystemExit(f"--cuda-graph-twins: {twins} are not all in-place kinds with a past")
        mod = pipeline.add_graph_twins(mod, twins)
        mod, gvars = pipeline.mark_cuda_graph(mod, [pipeline.graph_twin(t) for t in twins], args.kv_cap)
        graph_meta = {"kinds": twins, "twins": True, "symbolic_vars": gvars, "kv_cap": args.kv_cap}
        args.cuda_graph = True  # graph mode (RewriteCUDAGraph) for the build below
        print(f"  R1 twins: graphed copies of {twins} (vars {gvars}, bound {args.kv_cap})")
    elif args.cuda_graph:
        if kind != "cuda":
            raise SystemExit("--cuda-graph: CUDA only")
        names = [k.name for k in model.kinds if model.inplace(k) and k.has_past and k.writes != "replace"
                 and k.mask != "explicit"]  # a biased kind (the fold) runs once per past length: no replay
        mod, gvars = pipeline.mark_cuda_graph(mod, names, args.kv_cap)
        graph_meta = {"kinds": names, "symbolic_vars": gvars, "kv_cap": args.kv_cap}
        print(f"  R1: CUDA graphs for {names} (vars {gvars}, bound {args.kv_cap})")
    functions = sorted(gv.name_hint for gv in mod.get_global_vars() if isinstance(mod[gv], relax.Function))
    print(f"  {len(functions)} functions ({', '.join(functions)}), {len(params)} params")

    tune_meta = {"enabled": bool(args.tune)}
    apply_db = None
    if args.tune:
        if not args.reuse_selected and (db_dir / "selected" / "selected.json").exists():
            raise SystemExit(f"{db_dir}/selected exists: pass --reuse-selected to apply it (a new selection "
                             "would overwrite it; use another --db for a new tuning)")
        report_path = db_dir / "tune_report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            print(f"  reusing the finished tune in {db_dir} ({report['tasks_static']} static tasks)")
        else:
            report = pipeline.tune(mod, target, db_dir, args.trials_per_task, cost_model=args.cost_model).to_json()
            print(f"  tuned {report['tasks_static']} static tasks ({report['tasks_dynamic']} dynamic, dlight) "
                  f"in {report['tune_seconds']:.0f}s")
        tune_meta.update(db=paths.rel(db_dir), select=args.select,
                         **{k: v for k, v in report.items() if k not in ("static", "dynamic")})
        apply_db = db_dir
        if args.reuse_selected:
            from tvm.s_tir import meta_schedule as ms  # noqa: PLC0415

            apply_db = db_dir / "selected"
            if not (apply_db / "selected.json").exists():
                raise SystemExit(f"--reuse-selected: {apply_db} has no selected.json (export the baseline first)")
            sel = ms.database.JSONDatabase(work_dir=str(apply_db))
            static, _ = pipeline.extract(mod, target)
            matched = sorted(t.task_name for t in static if sel.has_workload(t.dispatched[0]))
            had = json.loads((apply_db / "selected.json").read_text(encoding="utf-8"))["records"]
            print(f"  reusing {apply_db}: {len(matched)} of its {had} records match this module's static tasks")
            tune_meta.update(reused_selected=True, selected_matched=matched, selected_records=had)
            # kernels this row adds or changes (no workload in the full database; gathers can't be tuned):
            # tuned and selected the baseline's way, then merged with the baseline's selection
            full = ms.database.JSONDatabase(work_dir=str(db_dir))
            new = sorted(t.task_name for t in static if not full.has_workload(t.dispatched[0]) and "take" not in t.task_name)
            row = args.selection_row or args.name
            rows_dir = paths.tune_rows(db_dir)
            merged = next((d / f"selected_{row}" for d in (db_dir, rows_dir) if (d / f"selected_{row}" / "selected.json").exists()),
                          rows_dir / f"selected_{row}")
            if new and (merged / "selected.json").exists():  # this row was selected before: rebuild it exactly
                apply_db = merged
                print(f"  new static tasks {new}: reusing the earlier selection {merged}")
                tune_meta.update(new_tasks=new, reused_row_selection=True)
            elif new:
                from dlmeval.build import kernels  # noqa: PLC0415

                new_dir = rows_dir / f"new_{row}"
                if not (new_dir / "tune_report.json").exists():
                    pipeline.tune(mod, target, new_dir, args.trials_per_task, cost_model=args.cost_model, only=set(new))
                cmp, _ = kernels.compare(mod, target, new_dir, repeat=args.kernel_repeat, only=set(new))
                (new_dir / "kernels.json").write_text(json.dumps(cmp, indent=2) + "\n", encoding="utf-8")
                new_sel = kernels.select(new_dir, static, cmp)
                apply_db = kernels.merge([apply_db, new_sel], rows_dir / f"selected_{row}")
                print(f"  new static tasks {new}: kept {cmp['selected_tuned']} -> {apply_db}")
                tune_meta.update(new_tasks=new, new_selected_tuned=cmp["selected_tuned"], new_weighted_us=cmp["weighted_us"])
            tune_meta.update(applied_db=paths.rel(apply_db))
        elif args.select == "best":
            from dlmeval.build import kernels  # noqa: PLC0415

            cmp, static = kernels.compare(mod, target, db_dir, repeat=args.kernel_repeat)
            cmp = {"model": args.model, "host": args.host, "dtype": dtype, **cmp}
            (db_dir / "kernels.json").write_text(json.dumps(cmp, indent=2) + "\n", encoding="utf-8")
            apply_db = kernels.select(db_dir, static, cmp)
            print(f"  kept {len(cmp['selected_tuned'])}/{cmp['measured']} records (beat dlight); weighted us "
                  f"{cmp['weighted_us']} -> {apply_db}")
            tune_meta.update(applied_db=paths.rel(apply_db), selected_tuned=cmp["selected_tuned"],
                             weighted_us=cmp["weighted_us"])
    else:
        static, dynamic = pipeline.extract(mod, target)
        tune_meta.update(tasks_static=len(static), tasks_dynamic=len(dynamic))

    t1 = time.perf_counter()
    import tvm_tirx  # noqa: PLC0415

    with tvm_tirx.ir.transform.PassContext(config={"relax.backend.use_cuda_graph": bool(args.cuda_graph)}):
        ex = tvm.compile(mod, target, relax_pipeline=pipeline.bare_pipeline(target, apply_db))
    compile_s = time.perf_counter() - t1
    print(f"  compiled in {compile_s:.1f}s")

    meta = {
        "model": args.model,
        "design": "bare",
        "backend": "bare",
        "dtype": dtype,
        "runs_on": args.host,
        "built_on": here,
        "cross_compiled": cross,
        "export_args": list(argv) if argv is not None else sys.argv[1:],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hf_model": port.hf_id,
        "hf_revision": port.hf_revision,
        "functions": functions,
        "param_names": param_names,
        **({"param_dtypes": param_dtypes} if param_dtypes else {}),
        **({"lift_params": lift_meta} if lift_meta else {}),
        "kv_cache": args.kv_cache,
        **({"kv_attn": args.kv_attn} if args.kv_cache == "inplace" or args.kv_attn in ("op", "tir") else {}),
        **({"kv_inplace_kinds": [k.name for k in model.kinds if model.inplace(k)]} if args.kv_cache == "inplace" else {}),
        **({"last_logits": list(last_logits)} if last_logits else {}),
        **({"last_logits_rows": args.last_logits_rows} if args.last_logits_rows != 1 else {}),
        **({"kv_replace": args.kv_replace} if args.kv_replace != "concat" else {}),
        **({"kv_bias": args.kv_bias} if args.kv_bias != "concat" else {}),
        **({"adaptations": list(adaptations)} if adaptations else {}),
        **({"cublas": cublas_meta} if cublas_meta else {}),
        **({"matmul_out": args.matmul_out} if args.matmul_out != "fp32" else {}),
        **({"cuda_graph": graph_meta} if graph_meta else {}),
        "gqa": args.gqa,
        **({"combine_matmul": combine_meta} if combine_meta else {}),
        "bare_config": json.loads(json.dumps(spec.config.__dict__)),
        "call_kinds": [k.__dict__ for k in spec.kinds],
        "bare_notes": list(spec.notes),
        "target": str(target),
        "pipeline": ("bare_default" + ({"best": "+meta_schedule_best", "all": "+meta_schedule"}[args.select] if args.tune else "")
                     + ("+lift_params" if args.lift_params else "") + ("+cublas" if args.cublas else "") + ("+matmul_out_model" if args.matmul_out == "model" else "") + ("+combine_matmul" if args.combine_matmul else "")
                     + (f"+kv_inplace_{args.kv_attn}" if args.kv_cache == "inplace" else "")
                     + ("+kv_replace_inplace" if args.kv_replace == "inplace" else "")
                     + ("+kv_bias_inplace" if args.kv_bias == "inplace" else "") + "".join(f"+{a.replace(':', '')}" for a in adaptations)
                     + ("+last_logits" if last_logits else "") + (f"_r{args.last_logits_rows}" if args.last_logits_rows != 1 else "")
                     + (f"+attn_{args.kv_attn}" if args.kv_attn in ("op", "tir") and args.kv_cache != "inplace" else "")
                     + ("+cuda_graph" if args.cuda_graph else "") + ("_twins" if args.cuda_graph_twins else "")
                     + ("+gqa_stack" if args.gqa == "stack" else "")),
        "tune": tune_meta,
        "compile_seconds": round(compile_s, 1),
        **presets.provenance(),
    }
    lib = artifact.save(out, ex, params, meta, cross=cross)
    from dlmeval.build import kernel_map  # noqa: PLC0415  (kernel classes for the profiler: bare matmuls are not classifiable by name)

    fused_mod = pipeline.fused(mod, target)
    kernel_map.write(out, kernel_map.from_module(fused_mod, int(spec.config.vocab_size)),
                     kernel_map.library_calls(fused_mod, int(spec.config.vocab_size)))
    print(f"  saved {lib.name} + {artifact.PARAMS} to {out}")
    print(f"  pipeline {meta['pipeline']}")


if __name__ == "__main__":
    main()
