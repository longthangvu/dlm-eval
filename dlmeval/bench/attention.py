"""Attention microbenchmark: one attention call per shape, the TVM stack's
attention against torch SDPA, on this host.

    python -m dlmeval.bench.attention --host ws --models fast_dllm_v2,sdar,nemotron_diffusion,llada
    python -m dlmeval.bench.attention --host orin --models fast_dllm_v2,sdar,nemotron_diffusion
    python -m dlmeval.bench.attention --host ws --models sdar --quick          # a few shapes

Implementations (`impl`):
  - `dense`: the generic stack's attention as it runs today. `nn_decoder.Attention._attend` with the
    host stack's GQA mode (K7 "stack"), built with `bare_pipeline` (dlight; attention tasks have a
    symbolic length, so the stack has no MetaSchedule record for them). Step kinds read C1's
    seq-major buffer through the same slice + transpose copy; masked steps build `_causal_bias`.
  - `op`: the stack's `kv_attn="op"`: `relax.nn.attention(_bias)` in BSNH over views
    of the buffer, causal as `causal_mask="BottomRight"`, lowered however this TVM lowers it (Phase 1:
    the generic legalization; Phase 2: DispatchAttention's kernels).
  - `tir`: `op` with `relax.backend.DispatchAttention` applied first: the
    split-KV kernel for few-row windows, the tiled kernel for prefill. TVM's default CUDA pipeline
    runs that pass itself (`dlm/attn-dispatch`), so on CUDA `op` and `tir` build the same kernels;
    on Metal only `tir` dispatches.
  - `sdpa`: torch `scaled_dot_product_attention` in the same dtype, called the way HF's sdpa path
    calls it: no mask -> `enable_gqa` (flash split-KV on CUDA); a mask -> `repeat_kv` and the mask
    (mem-efficient); prefill causal -> `is_causal`. On CUDA the kernels it ran are recorded.

Cases per model (the masks its stack kinds use):
  - `step`: rows 1, 4, 8, 16, 32, 64 over KV length `--kv` (total = past + rows), mask none;
  - `commit`: Nemotron's causal block over the cache (rows 32);
  - `fold` (`--fold`): the commit fold's call, 2B rows over the cache with its explicit
    bias (the finished block's B rows do not see the next block's B rows). Compare with `step` at the
    same rows (no mask): the difference is the cost of reading the bias;
  - `prefill`: seq `--seq`, mask = the model's prefill mask (explicit block-causal bias for
    Fast-dLLM v2 and SDAR, causal for Nemotron, none for LLaDA).

Timing: TVM `time_evaluator` and torch device events (MPS: synchronize), median over `--repeat`
runs of `--number` calls after warm-up. A TVM case whose single probe call takes longer than
`--budget-ms` (default 50 ms; 0 = no budget) is not timed further: it is recorded as
`<impl>_skipped` with the probe time (`<impl>_probe_us`). SDPA is always timed. Writes results/bench/attn_<host>.json and .md (µs per call,
<impl> ÷ sdpa).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import types
from pathlib import Path

from dlmeval import artifact
from dlmeval import presets

ROWS = (1, 4, 8, 16, 32, 64)
KV = (256, 1024, 2048, 4096, 8192)
SEQ = (256, 1024, 2048, 4096)
PREFILL_MASK = {"fast_dllm_v2": "bias", "sdar": "bias", "nemotron_diffusion": "causal", "llada": "none"}
BLOCK = {"fast_dllm_v2": 32, "sdar": 4, "nemotron_diffusion": 32, "llada": 32}  # bias block (block-causal)
COMMIT_ROWS = {"nemotron_diffusion": 32}


# -- shapes ----------------------------------------------------------------------------------------

def model_shape(name: str) -> dict:
    """(heads, kv_heads, head_dim) of the port's bare config."""
    from dlmeval import hf  # noqa: PLC0415
    from dlmeval import port as ports  # noqa: PLC0415

    p = ports.get(name)
    p.hf_runner()._before_load()
    cfg = p.bare(hf.config(p.hf_id, p.hf_revision)).config
    return {"h": cfg.num_heads, "kv": cfg.num_kv_heads, "d": cfg.head_dim}


def cases(model: str, kvs, seqs, rows=ROWS, fold: bool = False, fold_rows=None) -> list[dict]:
    out = [{"case": "step", "mask": "none", "rows": r, "total": t} for t in kvs for r in rows if r < t]
    if fold:  # the fold call and its unmasked twin (fold_rows: other widths with the same bias read)
        for r in fold_rows or [2 * BLOCK[model]]:
            out += [{"case": c, "mask": m, "rows": r, "total": t} for t in kvs if r < t
                    for c, m in (("step", "none"), ("fold", "bias")) if c == "fold" or r not in rows]
    if model in COMMIT_ROWS and rows:  # the causal commit goes with the steps
        r = COMMIT_ROWS[model]
        out += [{"case": "commit", "mask": "causal", "rows": r, "total": t} for t in kvs if r < t]
    out += [{"case": "prefill", "mask": PREFILL_MASK[model], "rows": s, "total": s} for s in seqs]
    return out


def fold_keep(rows: int, total: int):
    """[rows, total] bool keep-mask of the fold call (rows = 2B over a past of total - rows): the first
    B rows see the past and themselves, the last B rows see everything."""
    import numpy as np  # noqa: PLC0415

    b = rows // 2
    keep = np.ones((rows, total), dtype=bool)
    keep[:b, total - b:] = False
    return keep


def block_causal_keep(rows: int, block: int):
    """[rows, rows] bool keep-mask: row i sees column j when j's block <= i's block."""
    import numpy as np  # noqa: PLC0415

    b = np.arange(rows) // block
    return b[None, :] <= b[:, None]


# -- TVM: the stack's attention ---------------------------------------------------------------------

TVM_IMPLS = ("dense", "op", "tir")


def build_tvm(impl: str, shape: dict, dtype: str, target, step_rows: list[int], commit_rows: list[int],
              prefill_mask: str | None, gqa: str = "stack", fold_rows: list[int] = ()):
    """One module: `step_r<rows>` (q BSNH, C1 buffers [1, cap, kv, d], past), `commit_r<rows>` (the
    same, causal) and, unless `prefill_mask` is None, `prefill` (q/k/v BSNH, [bias]). `impl` "dense"
    is `_attend` (with `_causal_bias` for causal), "op" is `_attention_op`."""
    import tvm  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415
    from tvm.relax.frontend import nn  # noqa: PLC0415
    from tvm.relax.frontend.nn import op  # noqa: PLC0415

    from dlmeval.build import nn_decoder as nd  # noqa: PLC0415
    from dlmeval.build.pipeline import bare_pipeline, dispatch_attention  # noqa: PLC0415

    h, kv, d = shape["h"], shape["kv"], shape["d"]
    cfg = types.SimpleNamespace(num_heads=h, num_kv_heads=kv, head_dim=d, kv_groups=h // kv)
    me = types.SimpleNamespace(cfg=cfg, gqa=gqa if h != kv else "repeat", dtype=dtype)

    def attend(q, k, v, bias):
        return nd.Attention._attend(me, q, k, v, bias)

    def step(q, k_cache, v_cache, past, causal, bias=None):
        rows = q.shape[1]
        total = past + rows
        if bias is not None:
            bias = op.reshape(bias, (1, 1, rows, total))
        if impl in ("op", "tir"):
            return nd._attention_op(q, nd._rows_view(k_cache, total, "k_view"),
                                    nd._rows_view(v_cache, total, "v_view"), bias, causal, d**-0.5)
        if causal:
            bias = nd._causal_bias(rows, past)
        q = op.permute_dims(q, axes=[0, 2, 1, 3])
        k, v = (op.permute_dims(nd._rows_slice(c, total, n), axes=[0, 2, 1, 3])
                for c, n in ((k_cache, "k_rows"), (v_cache, "v_rows")))
        return attend(q, k, v, bias)

    class Bench(nn.Module):
        pass

    def prefill_core(q, k, v, bias):
        if impl in ("op", "tir"):
            return nd._attention_op(q, k, v, bias, prefill_mask == "causal", d**-0.5)
        if prefill_mask == "causal":
            bias = nd._causal_bias(q.shape[1], None)
        return attend(*(op.permute_dims(t, axes=[0, 2, 1, 3]) for t in (q, k, v)), bias)

    if prefill_mask == "bias":
        def prefill(self, q, k, v, bias):
            return prefill_core(q, k, v, bias)
    else:
        def prefill(self, q, k, v):
            return prefill_core(q, k, v, None)

    none = {"$": {"param_mode": "none", "effect_mode": "none"}}
    buf = lambda: nn.spec.Tensor([1, "cap", kv, d], dtype)  # noqa: E731
    spec = {}
    for causal, rows_list in ((False, step_rows), (True, commit_rows)):
        for r in rows_list:
            name = f"{'commit' if causal else 'step'}_r{r}"
            setattr(Bench, name, (lambda c: lambda self, q, k_cache, v_cache, past: step(q, k_cache, v_cache, past, c))(causal))
            spec[name] = {"q": nn.spec.Tensor([1, r, h, d], dtype), "k_cache": buf(), "v_cache": buf(),
                          "past": nn.spec.Int(), **none}
    for r in fold_rows:
        setattr(Bench, f"fold_r{r}", lambda self, q, k_cache, v_cache, past, bias: step(q, k_cache, v_cache, past, False, bias))
        spec[f"fold_r{r}"] = {"q": nn.spec.Tensor([1, r, h, d], dtype), "k_cache": buf(), "v_cache": buf(),
                              "past": nn.spec.Int(), "bias": nn.spec.Tensor([1, 1, r, "total"], "float32"), **none}
    if prefill_mask is not None:
        Bench.prefill = prefill
        spec["prefill"] = {"q": nn.spec.Tensor([1, "seq", h, d], dtype),
                           "k": nn.spec.Tensor([1, "seq", kv, d], dtype), "v": nn.spec.Tensor([1, "seq", kv, d], dtype),
                           **({"bias": nn.spec.Tensor([1, 1, "seq", "seq"], "float32")} if prefill_mask == "bias" else {}),
                           **none}
    m = Bench()
    mod, _ = m.export_tvm(spec=nn.spec.ModuleSpec.from_raw(spec, m))
    if impl == "tir":
        mod = dispatch_attention(mod, target)
    ex = tvm.compile(mod, target, relax_pipeline=bare_pipeline(target))
    return ex


def tvm_device(host: str):
    import tvm_tirx  # noqa: PLC0415

    return tvm_tirx.metal(0) if presets.backend(host) == "metal" else tvm_tirx.cuda(0)


class TooSlow(Exception):
    """A TVM case over the per-call budget; args[0] is the probe time in µs."""


def time_tvm(vm, dev, shape, c, dtype, rng, number, repeat, cap, block, budget_ms: float = 0.0):
    import numpy as np  # noqa: PLC0415
    import tvm_tirx  # noqa: PLC0415

    h, kv, d = shape["h"], shape["kv"], shape["d"]
    import torch  # noqa: PLC0415

    r, t = c["rows"], c["total"]

    def arr(*s):
        x = artifact.to_numpy(torch.from_numpy(rng.standard_normal(s).astype("float32")), dtype)
        return artifact.make_param(x, dtype, dev)

    if c["case"] == "prefill":
        args = [arr(1, r, h, d), arr(1, r, kv, d), arr(1, r, kv, d)]
        if c["mask"] == "bias":
            keep = block_causal_keep(r, block)
            args.append(tvm_tirx.runtime.tensor(np.where(keep, 0.0, -np.inf).astype("float32")[None, None], dev))
        fn = "prefill"
    else:
        import tvm_ffi  # noqa: PLC0415

        args = [arr(1, r, h, d), arr(1, cap, kv, d), arr(1, cap, kv, d), tvm_ffi.Shape([t - r])]
        if c["case"] == "fold":
            bias = np.where(fold_keep(r, t), 0.0, -np.inf).astype("float32")[None, None]
            args.append(tvm_tirx.runtime.tensor(bias, dev))
        fn = f"{c['case']}_r{r}"
    if budget_ms > 0:  # one probe call (after time_evaluator's own warm-up) before the full loop
        probe = vm.time_evaluator(fn, dev, number=1, repeat=1, min_repeat_ms=0)(*args).results[0] * 1e6
        if probe > budget_ms * 1e3:
            raise TooSlow(probe)
    te = vm.time_evaluator(fn, dev, number=number, repeat=repeat, min_repeat_ms=0)
    res = te(*args)
    return statistics.median(res.results) * 1e6


# -- torch SDPA ------------------------------------------------------------------------------------

def time_sdpa(shape, c, dtype, number, repeat, block, profile_kernels: bool):
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    dev = "mps" if torch.backends.mps.is_available() and not torch.cuda.is_available() else "cuda"
    tdt = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    h, kv, d = shape["h"], shape["kv"], shape["d"]
    g = h // kv
    r, t = c["rows"], c["total"]
    q = torch.randn(1, h, r, d, device=dev, dtype=tdt)
    k = torch.randn(1, kv, t, d, device=dev, dtype=tdt)
    v = torch.randn(1, kv, t, d, device=dev, dtype=tdt)

    def rep(x):
        return x if g == 1 else x.repeat_interleave(g, dim=1)

    if c["mask"] == "none":
        fn = lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=g > 1)  # noqa: E731
    elif c["mask"] == "causal" and c["case"] == "prefill":
        fn = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=g > 1)  # noqa: E731
    else:
        if c["mask"] == "causal":  # bottom-right: row i (absolute t - r + i) sees columns <= it
            keep = torch.arange(t, device=dev)[None, :] <= (torch.arange(r, device=dev)[:, None] + t - r)
        elif c["case"] == "fold":
            keep = torch.from_numpy(fold_keep(r, t)).to(dev)
        else:
            keep = torch.from_numpy(block_causal_keep(r, block)).to(dev)
        mask = keep[None, None]

        def fn():  # HF's sdpa path with a mask: repeat_kv, then SDPA with the mask
            return F.scaled_dot_product_attention(q, rep(k), rep(v), attn_mask=mask)

    sync = torch.mps.synchronize if dev == "mps" else torch.cuda.synchronize
    for _ in range(3):
        fn()
    sync()
    kernels = None
    if profile_kernels and dev == "cuda":
        from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            sync()
        kernels = sorted({e.name[:60] for e in prof.events() if e.device_type.name == "CUDA"
                          and "elementwise" not in e.name})
    times = []
    for _ in range(repeat):
        if dev == "cuda":
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(number):
                fn()
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e) * 1e3 / number)
        else:
            sync()
            t0 = time.perf_counter()
            for _ in range(number):
                fn()
            sync()
            times.append((time.perf_counter() - t0) * 1e6 / number)
    return statistics.median(times), kernels


# -- driver ----------------------------------------------------------------------------------------

def _first_line(e: Exception) -> str:
    """The error's message, without TVM's traceback: its 'Check failed' / last line, 200 chars."""
    lines = [x.strip() for x in str(e).splitlines() if x.strip()]
    for x in lines:
        if "Check failed" in x or x.startswith(("RuntimeError", "ValueError", "TVMError")):
            return x[:200]
    return (lines[-1] if lines else "")[:200]


def number_for(c) -> int:
    return 5 if c["case"] == "prefill" and c["rows"] >= 2048 else 20


def markdown(rows: list[dict], meta: dict) -> str:
    out = [f"# Attention microbenchmark: {meta['host']} ({meta['dtype']}, tvm {meta['tvm_commit']})", "",
           f"µs per call (median; TVM cases over {meta.get('budget_ms', 0):g} ms per call are skipped). "
           "`dense` = the stack today; `op` = `kv_attn=\"op\"`; "
           "`sdpa` = torch SDPA as HF calls it.", ""]
    by_model: dict = {}
    for x in rows:
        by_model.setdefault(x["model"], []).append(x)
    impls = [i for i in TVM_IMPLS if any(f"{i}_us" in x or f"{i}_error" in x or f"{i}_skipped" in x for x in rows)]
    fmt = lambda v: f"{v:.1f}" if isinstance(v, float) else (v or "–")  # noqa: E731
    for model, xs in by_model.items():
        s = xs[0]["shape"]
        out += [f"## {model} (h {s['h']}, kv {s['kv']}, d {s['d']})", "",
                "| case | mask | rows | total | " + " | ".join(f"{i} µs" for i in impls) + " | sdpa µs | "
                + " | ".join(f"{i} ÷ sdpa" for i in impls) + " | sdpa kernels |",
                "|---|---|---|---|" + "---|" * (2 * len(impls) + 2)]
        for x in xs:
            ratios = [f"{x[f'{i}_us'] / x['sdpa_us']:.2f}" if x.get(f"{i}_us") and x.get("sdpa_us") else "–"
                      for i in impls]
            k = ", ".join(x.get("sdpa_kernels") or [])[:80]
            out.append(f"| {x['case']} | {x['mask']} | {x['rows']} | {x['total']} | "
                       + " | ".join(fmt(x.get(f"{i}_us")) if f"{i}_probe_us" not in x
                                    else f"skipped (probe {x[f'{i}_probe_us'] / 1e3:.1f} ms)" for i in impls) + f" | {fmt(x.get('sdpa_us'))} | "
                       + " | ".join(ratios) + f" | {k} |")
        out.append("")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=presets.current(), choices=presets.names())
    p.add_argument("--models", default="fast_dllm_v2,sdar,nemotron_diffusion")
    p.add_argument("--dtype", choices=["bfloat16", "float16"], help="default: bfloat16 on CUDA, float16 on Metal")
    p.add_argument("--kv", default=None, help="comma list of KV lengths (default 256..4096; ws adds 8192)")
    p.add_argument("--seq", default=None, help="comma list of prefill lengths (default 256..4096; none: no prefill)")
    p.add_argument("--rows", default=None, help="comma list of step rows (default 1..64; none: no steps)")
    p.add_argument("--impls", default="dense,sdpa")
    p.add_argument("--quick", action="store_true", help="rows 4/32, kv 1024/4096, seq 1024")
    p.add_argument("--fold", action="store_true",
                   help="add the commit fold's call (2B rows, explicit bias) and its unmasked twin")
    p.add_argument("--fold-rows", default=None,
                   help="with --fold: these widths instead of 2B (comma list), e.g. a segment call's rows: the "
                   "bias read at that width")
    p.add_argument("--repeat", type=int, default=7)
    p.add_argument("--budget-ms", type=float, default=50.0,
                   help="skip timing a TVM case whose probe call exceeds this (0: time everything)")
    p.add_argument("--out", default=None, help="default results/bench/attn_<host>[_quick]")
    a = p.parse_args(argv)

    import numpy as np  # noqa: PLC0415

    kind = presets.backend(a.host)
    dtype = a.dtype or ("float16" if kind == "metal" else "bfloat16")
    kvs = [int(x) for x in a.kv.split(",")] if a.kv else [k for k in KV if k < 8192 or a.host == "ws"]
    seqs = [] if a.seq == "none" else [int(x) for x in a.seq.split(",")] if a.seq else list(SEQ)
    rows = () if a.rows == "none" else tuple(int(x) for x in a.rows.split(",")) if a.rows else ROWS
    if a.quick:
        kvs, seqs, rows = [1024, 4096], [1024], (4, 32)
    impls = a.impls.split(",")
    out = artifact.resolve(a.out or f"results/bench/attn_{a.host}{'_quick' if a.quick else ''}")
    out.parent.mkdir(parents=True, exist_ok=True)
    import subprocess  # noqa: PLC0415

    commit = subprocess.run(["git", "-C", str(hosts.ROOT / "tvm"), "rev-parse", "--short=12", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    meta = {"host": a.host, "dtype": dtype, "tvm_commit": commit, "kv": kvs, "seq": seqs, "rows": list(rows),
            "budget_ms": a.budget_ms, "attn_min_ctas": presets.attention_min_ctas(presets.make_target(a.host))}
    results = []
    rng = np.random.default_rng(0)
    for model in a.models.split(","):
        shape = model_shape(model)
        cs = cases(model, kvs, seqs, rows, fold=a.fold,
                   fold_rows=[int(x) for x in a.fold_rows.split(",")] if a.fold_rows else None)
        block = BLOCK[model]
        print(f"{model}: {shape}, {len(cs)} cases", flush=True)
        built: dict = {}  # one module per (impl, case, rows): a shape TVM cannot build is a result
        tvm_impls = [i for i in TVM_IMPLS if i in impls]
        target = presets.make_target(a.host) if tvm_impls else None
        dev = tvm_device(a.host) if tvm_impls else None

        def module(impl, c):
            key = (impl, "prefill", 0) if c["case"] == "prefill" else (impl, c["case"], c["rows"])
            if key not in built:
                from tvm import relax  # noqa: PLC0415

                t0 = time.time()
                try:
                    ex = build_tvm(impl, shape, dtype, target, [key[2]] if key[1] == "step" else [],
                                   [key[2]] if key[1] == "commit" else [],
                                   PREFILL_MASK[model] if key[1] == "prefill" else None,
                                   fold_rows=[key[2]] if key[1] == "fold" else [])
                    built[key] = relax.VirtualMachine(ex, dev)
                    print(f"  built {key} in {time.time() - t0:.0f} s", flush=True)
                except Exception as e:  # noqa: BLE001
                    built[key] = f"build: {type(e).__name__}: {_first_line(e)}"
                    print(f"  {key} does not build: {built[key]}", flush=True)
            return built[key]
        cap = max(kvs + seqs)
        for c in cs:
            row = {"model": model, "shape": shape, **c}
            n = number_for(c)
            for impl in tvm_impls:
                vm = module(impl, c)
                if isinstance(vm, str):
                    row[f"{impl}_error"] = vm
                else:
                    try:
                        row[f"{impl}_us"] = time_tvm(vm, dev, shape, c, dtype, rng, n, a.repeat, cap, block,
                                                     a.budget_ms)
                    except TooSlow as e:
                        row[f"{impl}_skipped"] = f"over {a.budget_ms:g} ms per call"
                        row[f"{impl}_probe_us"] = e.args[0]
                    except Exception as e:  # noqa: BLE001 (OOM etc.: record and go on)
                        row[f"{impl}_error"] = f"{type(e).__name__}: {_first_line(e)}"
            if "sdpa" in impls:
                try:
                    row["sdpa_us"], row["sdpa_kernels"] = time_sdpa(shape, c, dtype, n, a.repeat, block, True)
                except Exception as e:  # noqa: BLE001
                    row["sdpa_error"] = f"{type(e).__name__}: {_first_line(e)}"
            results.append(row)
            times = "  ".join(f"{i} {row.get(f'{i}_us', float('nan')):9.1f}" for i in [*tvm_impls, "sdpa"])
            print(f"  {c['case']:7s} {c['mask']:6s} rows {c['rows']:5d} total {c['total']:5d}  {times} µs", flush=True)
        built.clear()
    out.with_suffix(".json").write_text(json.dumps({"meta": meta, "rows": results}, indent=1))
    out.with_suffix(".md").write_text(markdown(results, meta))
    print(f"wrote {out}.json / .md")


if __name__ == "__main__":
    main()
