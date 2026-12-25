"""ms per forward of each compiled call kind of a bare artifact: the measured cost of rows that `dlmeval.run.width` turns into the width per host.

    python -m dlmeval.select.kind_bench <model> <artifact> --past 256,1024,2048,4096 \
        --out <C>/kinds_<model>.json      # <C>: the host's calibration directory

Every in-place kind with a past and a static row count (the denoising kinds and their `_m{d}`
variants; not the prefill) runs through the runner's in-place path: the persistent ids / positions
buffers (A1), a zero bias for explicit kinds, the in-place K/V buffer and the VM function, CUDA graph
replay included where the artifact has one. Inputs are random token ids; the cache rows are whatever
the buffer holds (the cost doesn't depend on values). Per (kind, past): `--warmup` calls (the graph
capture among them), then `--iters` calls timed between device synchronizations; the median of
`--repeats` such means is reported. A `writes="replace"` kind writes its rows at [past, past + rows).
The host work of the HF loop around a call (and the shim's routing) is not included.

The kinds that run the concat path instead (not in-place: e.g. a `writes="replace"` kind on an artifact exported with
`--kv-replace concat`) are timed too, with `"path": "concat"`: `ms` is the VM call alone, on persistent past K/V
tensors of `past` rows (comparable with an in-place kind's `ms`); `ms_assembled` adds what the runner does before each
such call, the past concatenated anew per layer (two pieces, K and V) and wrapped for TVM. Their K/V outputs are not
stored anywhere (the loop's own cache update is request-level work).

Selection-build options:
- On an artifact exported with --cuda-graph-twins, `ms` times the *plain* functions (graphs off for
  every kind), the estimator's ungraphed cost.
- `--graph-keys N` (twin artifacts; run one process per kind with `--kinds k`: the driver keeps graph-exec
  memory after a kind's graphs are freed, and the next kind in the process reuses it): per twin kind, in a
  fresh VM, N distinct pasts from
  `--graph-past0` (step: the kind's rows). Per key, the plain ms, the graphed first call (warm-up +
  capture + instantiate, one call between synchronizations), the graphed replay ms, and the device
  device memory taken since the first graphed call (`torch.cuda.mem_get_info`, cumulative). Derived:
  capture_overhead = first - plain, replay_saving = plain - replay (medians over keys), F (static storage
  of the graphed function) and m (per key): intercept and slope of cumulative memory against keys.
- `--prefill L,...`: the prefill kinds (`prefill`, `prefill_last` where exported) at prompt lengths L
  (random ids, zero bias for explicit kinds, a fresh cache per call).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time

from dlmeval import presets



def bench(model: str, artifact_dir: str, pasts: list[int], device: str = "cuda:0", warmup: int = 5,
          iters: int = 20, repeats: int = 5, kinds: list[str] | None = None, graph_keys: int = 0,
          graph_past0: int = 256, prefill: list[int] | None = None) -> dict:
    import torch  # noqa: PLC0415

    from dlmeval import artifact  # noqa: PLC0415
    from dlmeval import hf  # noqa: PLC0415
    from dlmeval.port import get  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    port = get(model)
    dev_spec = "metal:0" if device.startswith("mps") else device
    loaded = artifact.load(artifact.resolve(artifact_dir), dev_spec)
    adaptations = tuple((loaded.meta or {}).get("adaptations", ()))
    cfg = hf.config(port.hf_id, port.hf_revision)
    spec = port.bare(cfg, adaptations=adaptations) if adaptations else port.bare(cfg)
    fwd = BareForward(loaded, spec, device, reuse_inputs=True, kv_headroom=0)
    if fwd.kv is None:
        raise SystemExit("kind_bench: needs an in-place artifact (export --kv-cache inplace)")
    todo = [k for k in spec.kinds if k.name in fwd.inplace_kinds and k.has_past and isinstance(k.rows, int)
            and (kinds is None or k.name in kinds)]
    concat = [k for k in spec.kinds if k.name not in fwd.inplace_kinds and k.has_past and isinstance(k.rows, int)
              and (kinds is None or k.name in kinds)]
    twins = sorted(fwd.graph_kinds) if fwd.graph_twins else []
    if fwd.graph_twins:
        fwd.graph_kinds = set()  # `ms`: the plain functions

    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        elif device.startswith("mps"):
            torch.mps.synchronize()
        loaded.dev.sync()

    from dlmeval import envrecord  # noqa: PLC0415

    env_start = envrecord.record()  # clocks and thermal state: a back-to-back benchmark can run hotter than requests
    gen = torch.Generator().manual_seed(0)
    vocab = int(spec.config.vocab_size)
    out: dict = {}
    for k in todo:
        rows = int(k.rows)
        res = out[k.name] = {"rows": rows, "mask": k.mask, "writes": k.writes, "graph": k.name in fwd.graph_kinds,
                             "path": "inplace", "ms": {}}
        for past in pasts:
            # a CUDA-graph build allocates the cache once at kv_cap rows, and every in-place kind writes into it
            # (twin builds too, whose plain functions `ms` times): a past beyond it is the build's limit, recorded
            if fwd.kv.fixed and past + rows > fwd.kv.fixed:
                res.setdefault("skipped", {})[str(past)] = f"past + rows > kv_cap {fwd.kv.fixed}"
                continue
            fwd.kv.ensure(past + rows, 0)
            ids = torch.randint(0, vocab, (1, rows), generator=gen).to(device)
            args = list(fwd._inputs(k.name, ids, None, past))
            if k.mask == "explicit":
                args.append(fwd._bias_input(k.name, torch.zeros(1, 1, rows, past + rows, device=device)))
            ints = [past, past + rows] if k.writes == "replace" else [past]  # as BareForward passes them
            for _ in range(warmup):
                fwd._run_inplace(k, rows, args, ints)
            sync()
            means = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                for _ in range(iters):
                    fwd._run_inplace(k, rows, args, ints)
                sync()
                means.append((time.perf_counter() - t0) * 1e3 / iters)
            res["ms"][str(past)] = round(statistics.median(means), 4)
            res.setdefault("spread", {})[str(past)] = round(max(means) - min(means), 4)
    for k in concat:
        out[k.name] = _concat_kind(fwd, loaded, k, pasts, device, warmup, iters, repeats, sync, gen, vocab)
    res = {"model": model, "artifact": str(artifact_dir), "device": device, "pasts": pasts,
           "warmup": warmup, "iters": iters, "repeats": repeats, "adaptations": list(adaptations),
           "kinds": out, "twins": twins, "kv_cap": fwd.kv.fixed or None,
           "kv_bytes_per_row": _kv_bytes_per_row(fwd), "env_start": env_start, "env_end": envrecord.record(),
           **presets.provenance()}
    if prefill:
        res["prefill"] = _prefill(fwd, spec, prefill, device, warmup, iters, repeats, sync, gen, vocab)
    if graph_keys:
        if not twins:
            raise SystemExit("kind_bench --graph-keys: needs an artifact exported with --cuda-graph-twins")
        res["graph"] = {k.name: _graph_keys(fwd, loaded, k, graph_keys, graph_past0, device, iters, sync, gen, vocab)
                        for k in todo if k.name in twins}
    return res


def _timed(run, warmup: int, iters: int, repeats: int, sync) -> tuple[float, float]:
    """(median of `repeats` means over `iters` calls, their spread), ms, after `warmup` calls."""
    for _ in range(warmup):
        run()
    sync()
    means = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(iters):
            run()
        sync()
        means.append((time.perf_counter() - t0) * 1e3 / iters)
    return round(statistics.median(means), 4), round(max(means) - min(means), 4)


def _concat_kind(fwd, loaded, k, pasts, device: str, warmup: int, iters: int, repeats: int, sync, gen,
                 vocab: int) -> dict:
    """A concat-path kind: the VM call on persistent past K/V (`ms`), and with the past assembled per call
    (`ms_assembled`: torch.cat of two pieces per layer, K and V, then the TVM wrappers), as BareForward runs it."""
    import torch  # noqa: PLC0415

    rows, kv, n = int(k.rows), fwd.kv, fwd.spec.config.num_layers
    res = {"rows": rows, "mask": k.mask, "writes": k.writes, "graph": False, "path": "concat", "ms": {},
           "ms_assembled": {}}

    def call(args, kvw):
        if fwd.metal:
            torch.mps.synchronize()  # torch and TVM use different Metal command queues
        fwd.loaded.vm[fwd._fn(k.name)](*args, kvw[:n], kvw[n:], loaded.params)
        if fwd.metal:
            loaded.dev.sync()

    for past in pasts:
        ids = torch.randint(0, vocab, (1, rows), generator=gen).to(device)
        args = list(fwd._inputs(k.name, ids, None, past))
        if k.mask == "explicit":
            args.append(fwd._bias_input(k.name, torch.zeros(1, 1, rows, past + rows, device=device)))
        half = past // 2
        pieces = [[torch.randn(1, kv.heads, m, kv.dim, dtype=kv.dtype, device=device) for m in (half, past - half)]
                  for _ in range(2 * n)]
        whole = [torch.cat(p, dim=-2) for p in pieces]
        res["ms"][str(past)], res.setdefault("spread", {})[str(past)] = _timed(
            lambda: call(args, fwd._kv_inputs(whole)), warmup, iters, repeats, sync)
        res["ms_assembled"][str(past)], _ = _timed(
            lambda: call(args, fwd._kv_inputs([torch.cat(p, dim=-2) for p in pieces])), warmup, iters, repeats, sync)
        del pieces, whole
    return res


def _kv_bytes_per_row(fwd) -> int:
    """Bytes of one cache row over all layers, K and V (the fixed KV buffer is kv_cap rows of this)."""
    import torch  # noqa: PLC0415

    kv = fwd.kv
    return 2 * kv.layers * kv.heads * kv.dim * torch.empty((), dtype=kv.dtype).element_size()


def _free(device: str) -> int:
    import torch  # noqa: PLC0415

    return torch.cuda.mem_get_info(torch.device(device))[0]


def _call(fwd, k, rows: int, past: int, device: str, gen, vocab: int):
    """Inputs of kind k at `past` (as the main loop builds them), and a function that runs one call."""
    import torch  # noqa: PLC0415

    fwd.kv.ensure(past + rows, 0)
    ids = torch.randint(0, vocab, (1, rows), generator=gen).to(device)
    args = list(fwd._inputs(k.name, ids, None, past))
    if k.mask == "explicit":
        args.append(fwd._bias_input(k.name, torch.zeros(1, 1, rows, past + rows, device=device)))
    ints = [past, past + rows] if k.writes == "replace" else [past]
    return lambda: fwd._run_inplace(k, rows, args, ints)


def _fresh_vm(fwd, loaded) -> None:
    """A new VM, the old one (and its pool, its captures) released now: the R1 guard's records hold the
    VM they belong to, and would keep it alive until the next graphed call (freeing memory mid-measure)."""
    import gc  # noqa: PLC0415

    fwd._graph_vm, fwd._graph_ptrs = None, {}
    loaded.graph_guard = None
    loaded.reset_vm()
    gc.collect()


def _graph_keys(fwd, loaded, k, n: int, past0: int, device: str, iters: int, sync, gen, vocab: int) -> dict:
    """Capture overhead, replay saving and memory of kind k's graphed twin over n keys, in a fresh VM.

    All n keys run plain first (so the VM's pool already holds what the plain calls need), then graphed:
    per key one first call (warm-up + capture + instantiate) and `iters` replays. Memory is cumulative
    from before the first graphed call (the driver's 2 MiB granularity makes single-key deltas noisy);
    F (static storage) and m (per key) are the least-squares intercept and slope of cumulative bytes
    against keys captured."""
    import statistics as st  # noqa: PLC0415

    import gc  # noqa: PLC0415

    rows = int(k.rows)
    pasts = [past0 + i * rows for i in range(n)]
    _fresh_vm(fwd, loaded)
    fwd.graph_kinds = set()
    plain = []
    for past in pasts:
        run = _call(fwd, k, rows, past, device, gen, vocab)
        for _ in range(3):
            run()
        sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            run()
        sync()
        plain.append((time.perf_counter() - t0) * 1e3 / iters)
    fwd.graph_kinds = {k.name}
    keys = []
    gc.collect()
    sync()
    base = _free(device)
    for past, pl in zip(pasts, plain):
        run = _call(fwd, k, rows, past, device, gen, vocab)
        sync()
        t0 = time.perf_counter()
        run()
        sync()
        first = (time.perf_counter() - t0) * 1e3
        cum = base - _free(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            run()
        sync()
        replay = (time.perf_counter() - t0) * 1e3 / iters
        keys.append({"past": past, "plain_ms": round(pl, 4), "first_ms": round(first, 4),
                     "replay_ms": round(replay, 4), "cum_bytes": int(cum)})
    fwd.graph_kinds = set()
    _fresh_vm(fwd, loaded)
    xs, ys = list(range(1, n + 1)), [x["cum_bytes"] for x in keys]
    if n > 1:
        mx, my = st.mean(xs), st.mean(ys)
        m = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        f = my - m * mx
    else:
        m, f = float("nan"), float(ys[0])
    return {"rows": rows, "keys": keys,
            "capture_overhead_ms": round(st.median(x["first_ms"] - x["plain_ms"] for x in keys), 4),
            "replay_saving_ms": round(st.median(x["plain_ms"] - x["replay_ms"] for x in keys), 4),
            "static_bytes": int(f), "per_key_bytes": int(m) if n > 1 else None,
            "total_bytes": ys[-1]}


def _prefill(fwd, spec, lengths: list[int], device: str, warmup: int, iters: int, repeats: int, sync, gen,
             vocab: int) -> dict:
    """ms of the prefill kinds (no past) at each prompt length; in place where the artifact runs them so."""
    import torch  # noqa: PLC0415

    out: dict = {}
    for name, k in fwd.kinds.items():
        if k.has_past or isinstance(k.rows, int) or not fwd.loaded.has(name):
            continue
        res = out[name] = {"mask": k.mask, "ms": {}}
        for n in lengths:
            ids = torch.randint(0, vocab, (1, n), generator=gen).to(device)
            args = list(fwd._inputs(name, ids, None, 0))
            if k.mask == "explicit":
                args.append(fwd._bias_input(name, torch.zeros(1, 1, n, n, device=device)))
            if name in fwd.inplace_kinds:
                def run(k=k, n=n, args=args):
                    fwd.kv.fresh(n)
                    fwd._run_inplace(k, n, args, [])
            else:
                def run(name=name, args=args):
                    fwd.loaded.vm[name](*args, fwd.loaded.params)
            for _ in range(warmup):
                run()
            sync()
            means = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                for _ in range(iters):
                    run()
                sync()
                means.append((time.perf_counter() - t0) * 1e3 / iters)
            res["ms"][str(n)] = round(statistics.median(means), 4)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("artifact")
    p.add_argument("--past", default="256,1024,2048,4096", help="past lengths (comma-separated)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--kinds", default=None, help="only these kinds (comma-separated)")
    p.add_argument("--graph-keys", type=int, default=0, help="twin artifacts: graph cost and memory over N keys per kind")
    p.add_argument("--graph-past0", type=int, default=256)
    p.add_argument("--prefill", default=None, help="prompt lengths for the prefill kinds (comma-separated)")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    res = bench(args.model, args.artifact, [int(x) for x in args.past.split(",")], args.device, args.warmup,
                args.iters, args.repeats, args.kinds.split(",") if args.kinds else None, args.graph_keys,
                args.graph_past0, [int(x) for x in args.prefill.split(",")] if args.prefill else None)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for name, k in res["kinds"].items():
        print(f"{name:14s} rows {k['rows']:4d}  " + "  ".join(f"past {p}: {ms:.3f} ms" for p, ms in k["ms"].items()))
    for name, g in res.get("graph", {}).items():
        print(f"{name:14s} graph: capture +{g['capture_overhead_ms']:.3f} ms, replay -{g['replay_saving_ms']:.3f} ms, "
              f"static {g['static_bytes']} B, per key {g['per_key_bytes']} B")
    for name, pf in res.get("prefill", {}).items():
        print(f"{name:14s} prefill  " + "  ".join(f"L {n}: {ms:.3f} ms" for n, ms in pf["ms"].items()))


if __name__ == "__main__":
    main()
