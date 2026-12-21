"""Nsight Systems SQLite export -> per-forward-window times (dlmeval.profile.run --kind traced, CUDA).

    python -m dlmeval.profile.nsys_parse <out>/traced/trace.sqlite [--json windows.json]

Ranges come from the main thread's NVTX push/pop ranges ("PROFILE" > "req|id" > "fwd|i,k" >
"lm_head" / "attn"). GPU work (kernels, memcpy, memset) is joined to its launching runtime call by
correlation id and attributed by *launch* time:
  window   forward i's window [fwd_i.start, fwd_{i+1}.start), the last one to the request end
  part     lm_head range at launch (anywhere in the window: TVM runs get_logits after the forward)
           > attn > fwd ("forward") > none ("policy")
  class    kernel_classes.classify(demangled name); memcpy is "copy", memset "other"
gpu_busy_ms is the union of GPU activity intervals clipped to the window (wall-clock overlap), so
exposed_host_ms = wall_ms - gpu_busy_ms is the time the GPU sat idle during the window. Syncs are the
CUPTI synchronization records (stream / event / context syncs) whose host call starts in the window;
d2h counts device-to-host memcpys launched there.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
import sqlite3

from dlmeval.profile import kernel_classes
from dlmeval.profile import ranges

PUSHPOP, STARTEND = 59, 60
MS = 1e-6


class _Intervals(list):
    """Start-sorted (start, end) intervals with bisect keys, so a clipped union scans only the intervals
    that can overlap the window (start in [lo - longest, hi))."""

    def __init__(self, items):
        super().__init__(sorted(items))
        self.starts = [s for s, _ in self]
        self.longest = max((e - s for s, e in self), default=0)


def _union_clipped(intervals: list[tuple[int, int]], lo: int, hi: int) -> int:
    if isinstance(intervals, _Intervals):
        intervals = intervals[bisect.bisect_left(intervals.starts, lo - intervals.longest):
                              bisect.bisect_left(intervals.starts, hi)]
    total, cur_s, cur_e = 0, None, None
    for s, e in intervals:
        s, e = max(s, lo), min(e, hi)
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def _tables(c) -> set[str]:
    return {r[0] for r in c.execute("select name from sqlite_master where type='table'")}


def load(path: str) -> dict:
    import pathlib  # noqa: PLC0415

    if not pathlib.Path(path).is_file():  # sqlite3.connect would create an empty file
        raise SystemExit(f"{path}: no such trace")
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = _tables(c)
    strings = dict(c.execute("select id, value from StringIds"))
    nv = []
    for start, end, text, text_id, tid, etype in c.execute(
            "select start, end, text, textId, globalTid, eventType from NVTX_EVENTS where eventType in (?, ?)",
            (PUSHPOP, STARTEND)):
        msg = text if text is not None else strings.get(text_id, "")
        if end is None:
            continue
        nv.append((start, end, msg, tid))
    prof = [r for r in nv if r[2] == "PROFILE"]
    if not prof:
        raise SystemExit(f"{path}: no PROFILE range")
    main_tid = prof[0][3]
    nv = sorted((r for r in nv if r[3] == main_tid), key=lambda r: r[0])

    launch = {}
    api = []  # (start, end, "launch" | "wait") host API calls the per-forward host split needs
    graph = []  # (start, "capture" | "graph_launch"): CUDA-graph captures and replays
    for corr, start, end, name_id in c.execute("select correlationId, start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME"):
        launch[corr] = start
        name = strings.get(name_id, "")
        cat = api_class(name)
        if cat:
            api.append((start, end, cat))
        if name.startswith(("cudaStreamBeginCapture", "cuStreamBeginCapture")):
            graph.append((start, "capture"))
        elif name.startswith(("cudaGraphLaunch", "cuGraphLaunch")):
            graph.append((start, "graph_launch"))
    gpu = []  # (launch, start, end, name, kind)
    for s, e, corr, dn, sn in c.execute("select start, end, correlationId, demangledName, shortName "
                                        "from CUPTI_ACTIVITY_KIND_KERNEL"):
        gpu.append((launch.get(corr, s), s, e, strings.get(dn) or strings.get(sn, ""), "kernel"))
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for s, e, corr, kind in c.execute("select start, end, correlationId, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY"):
            gpu.append((launch.get(corr, s), s, e, f"memcpy_kind{kind}", "d2h" if kind == 2 else "memcpy"))
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        for s, e, corr in c.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_MEMSET"):
            gpu.append((launch.get(corr, s), s, e, "memset", "memset"))
    syncs = []
    if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables:
        for s, e, st in c.execute("select start, end, syncType from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"):
            syncs.append((s, e, st))
    return {"nvtx": nv, "gpu": sorted(gpu), "syncs": sorted(syncs), "api": sorted(api), "graph": sorted(graph)}


_LAUNCH = ("cuLaunchKernel", "cudaLaunchKernel", "cuLaunchCooperativeKernel", "cudaLaunchCooperativeKernel",
           "cuGraphLaunch", "cudaGraphLaunch")
# host calls that block until the device (or the stream) drains: frees, explicit syncs, synchronous copies
_WAIT = ("cudaFree", "cuMemFree", "cudaStreamSynchronize", "cuStreamSynchronize", "cudaDeviceSynchronize",
         "cuCtxSynchronize", "cudaEventSynchronize", "cuEventSynchronize", "cudaMemcpy_", "cuMemcpyDtoH_",
         "cuMemcpyHtoD_")
GAP_SPLIT_NS = 20_000  # gaps up to 20 us: dependent-launch latency; above: the host fell behind


def api_class(name: str) -> str | None:
    """"launch" / "wait" for the runtime / driver API calls the host split counts, else None."""
    if name.startswith(_LAUNCH):
        return "launch"
    if name.startswith(_WAIT) or name in ("cudaMemcpy", "cuMemcpyDtoH", "cuMemcpyHtoD"):
        return "wait"
    return None


def host_split(api: list, gpu: list, fs: int, fe: int, api_starts: list | None = None,
               gpu_launch: list | None = None) -> dict:
    """Host side of one forward range [fs, fe]: launches issued, time to issue them, blocking waits after
    the last launch (e.g. the cudaFree of a per-call input tensor), and the GPU's idle gaps between the
    kernels launched in the range (split at GAP_SPLIT_NS)."""
    starts = api_starts if api_starts is not None else [a[0] for a in api]
    calls = api[bisect.bisect_left(starts, fs):bisect.bisect_right(starts, fe)]
    launches = [a for a in calls if a[2] == "launch"]
    last = launches[-1][1] if launches else fs
    tail = sum(e - s for s, e, cat in calls if cat == "wait" and s >= last)
    lts = gpu_launch if gpu_launch is not None else [g[0] for g in gpu]
    ks = sorted((g[1], g[2]) for g in gpu[bisect.bisect_left(lts, fs):bisect.bisect_right(lts, fe)] if g[4] == "kernel")
    small = large = 0
    end = None
    for s, e in ks:
        if end is not None and s > end:
            if s - end <= GAP_SPLIT_NS:
                small += s - end
            else:
                large += s - end
        end = e if end is None else max(end, e)
    return {"fwd_launches": len(launches), "fwd_launch_ms": (last - fs) * MS, "fwd_tail_wait_ms": tail * MS,
            "fwd_gpu_gaps_ms": (small + large) * MS, "fwd_gpu_gaps_small_ms": small * MS,
            "fwd_gpu_gaps_large_ms": large * MS}


def library_classes(kernels: list, bare: dict, calls: dict | None, where: str) -> dict:
    """{index into `kernels`: class} for the library kernels of one forward of a bare build (K1:
    cuBLAS, whose kernels the bare kernel map cannot name). `kernels` is the forward's in-range GPU
    work ((launch, start, end, name, kind)). The library GEMM kernels (GEMM-class names the kernel map
    doesn't know), by GPU start (graph-node kernels share their graph's launch time), are the
    module's library calls in program order (kernel_map.library_calls): one main kernel per call; a
    split-K reduce takes the class of the kernel before it. `calls` holds each Relax function's
    sequence; the forward's is the one with as many calls as it has main kernels. No sequence of that
    length, or two different ones, is an error (`where` names the forward): there is no fallback."""
    from dlmeval.build.kernel_map import kernel_key  # noqa: PLC0415

    lib = sorted((s, i, name) for i, (_lt, s, _e, name, kind) in enumerate(kernels)
                 if kind == "kernel" and bare.get(kernel_key(name)) is None and kernel_classes.classify(name) == "gemm")
    if not lib:
        return {}
    main = [x for x in lib if "splitKreduce" not in x[2]]
    seqs = {tuple(v) for v in (calls or {}).values() if len(v) == len(main)}
    if len(seqs) != 1:
        have = sorted({len(v) for v in (calls or {}).values()})
        raise SystemExit(f"{where}: {len(main)} library GEMM kernels, but the artifact's library calls have "
                         f"{'no sequence of that length' if not seqs else 'different sequences of that length'} "
                         f"(lengths {have}; re-run python -m dlmeval.build.kernel_map --artifact-dir <artifact>)")
    seq = next(iter(seqs))
    out, k, last = {}, 0, None
    for _s, i, name in lib:
        if "splitKreduce" in name and last is not None:
            out[i] = last
            continue
        last = seq[k]
        out[i] = last
        k += 1
    return out


def _bare_map(path: str) -> dict | None:
    """The kernel map of a bare-TVM run's artifact (dlmeval/build/kernel_map.py), read through the
    profile_summary_extra.json next to the trace; None for other runs."""
    import pathlib  # noqa: PLC0415

    return bare_map(pathlib.Path(path).parent)


def bare_map(traced_dir) -> dict | None:
    """{PrimFunc name: class} of a bare-TVM run whose traced/ dir is `traced_dir` (its
    profile_summary_extra.json names the artifact); None for other runs. Also used by xctrace_parse."""
    import json  # noqa: PLC0415
    import pathlib  # noqa: PLC0415

    extra = pathlib.Path(traced_dir) / "profile_summary_extra.json"
    if not extra.exists():
        return None
    m = json.loads(extra.read_text())
    if (m.get("profile") or {}).get("backend") != "bare" or not m.get("artifact_dir"):
        return None
    from dlmeval.build import kernel_map  # noqa: PLC0415

    from dlmeval import artifact  # noqa: PLC0415

    # the run's own copy first (run.py writes it; the artifact may be deleted or on another host)
    found = kernel_map.load(traced_dir) or kernel_map.load(artifact.resolve(m["artifact_dir"]))
    if found is None:
        raise SystemExit(f"{m['artifact_dir']}: no {kernel_map.FILE}; run python -m dlmeval.build.kernel_map "
                         f"--artifact-dir {m['artifact_dir']} (bare matmuls are not classifiable by name)")
    return {k: v["cls"] for k, v in found.items()}


def bare_calls(traced_dir) -> dict | None:
    """The library call sequences (kernel_map.CALLS_FILE) of a bare run's artifact; None when absent."""
    import json  # noqa: PLC0415
    import pathlib  # noqa: PLC0415

    extra = pathlib.Path(traced_dir) / "profile_summary_extra.json"
    if not extra.exists():
        return None
    m = json.loads(extra.read_text())
    if (m.get("profile") or {}).get("backend") != "bare" or not m.get("artifact_dir"):
        return None
    from dlmeval import artifact  # noqa: PLC0415
    from dlmeval.build import kernel_map  # noqa: PLC0415

    return kernel_map.load_calls(traced_dir) or kernel_map.load_calls(artifact.resolve(m["artifact_dir"]))


def windows(path: str) -> dict:
    d = load(path)
    bare = _bare_map(path)
    import pathlib  # noqa: PLC0415

    calls = bare_calls(pathlib.Path(path).parent) if bare is not None else None
    nv, gpu, syncs, api = d["nvtx"], d["gpu"], d["syncs"], d["api"]
    reqs = [(s, e, ranges.parse(m)[1].get("id")) for s, e, m, _ in nv if ranges.parse(m)[0] == "req"]
    fwds = [(s, e, ranges.parse(m)[1]) for s, e, m, _ in nv if ranges.parse(m)[0] == "fwd"]
    subs = {n: sorted((s, e) for s, e, m, _ in nv if ranges.parse(m)[0] == n) for n in ("lm_head", "attn", "attn_core")}
    sub_starts = {n: [s for s, _ in v] for n, v in subs.items()}
    gpu_launch = [g[0] for g in gpu]
    api_starts = [a[0] for a in api]
    by_start = _Intervals((g[1], g[2]) for g in gpu)
    sync_starts = [s[0] for s in syncs]
    fwd_starts = [f[0] for f in fwds]
    graph = d.get("graph", [])
    graph_starts = {k: [t for t, kind in graph if kind == k] for k in ("capture", "graph_launch")}

    def count(kind, lo_t, hi_t):
        ts = graph_starts[kind]
        return bisect.bisect_left(ts, hi_t) - bisect.bisect_left(ts, lo_t)

    def inside(name, t):
        k = bisect.bisect_right(sub_starts[name], t) - 1
        return k >= 0 and subs[name][k][1] >= t

    out_w, out_r, other_names = [], [], collections.Counter()
    for rs, re_, rid in reqs:
        lo, hi = bisect.bisect_left(fwd_starts, rs), bisect.bisect_right(fwd_starts, re_)
        fw = fwds[lo:hi]
        first = fw[0][0] if fw else re_
        out_r.append({"request_id": rid, "wall_ms": (re_ - rs) * MS, "setup_ms": (first - rs) * MS,
                      "forwards": len(fw),
                      "gpu_busy_ms": _union_clipped(by_start, rs, re_) * MS,
                      "syncs": bisect.bisect_left(sync_starts, re_) - bisect.bisect_left(sync_starts, rs),
                      "graph_captures": count("capture", rs, re_), "graph_launches": count("graph_launch", rs, re_)})
        for j, (fs, fe, attrs) in enumerate(fw):
            ws_, we = fs, (fw[j + 1][0] if j + 1 < len(fw) else re_)
            acc = collections.defaultdict(float)
            k0, k1 = bisect.bisect_left(gpu_launch, ws_), bisect.bisect_left(gpu_launch, we)
            lib_cls = {}
            if bare is not None:
                in_fwd = [(i, g) for i, g in enumerate(gpu[k0:k1]) if fs <= g[0] <= fe]
                found = library_classes([g for _, g in in_fwd], bare, calls,
                                        f"{path}: request {rid} forward {attrs.get('i', j)} ({attrs.get('k')})")
                lib_cls = {in_fwd[jj][0]: c for jj, c in found.items()}
            for gi, (lt, s, e, name, kind) in enumerate(gpu[k0:k1]):
                dur = (e - s) * MS
                # lm_head first and anywhere in the window: TVM calls get_logits after the forward range
                if inside("lm_head", lt):
                    part = "lm_head"
                elif fs <= lt <= fe:
                    part = "attn" if inside("attn", lt) else "forward"
                else:
                    part = "policy"
                if kind == "kernel":
                    cls = kernel_classes.classify_in(name, part)
                    if bare is not None:  # bare build: classes from its fused module, LM head as its own part
                        from dlmeval.build.kernel_map import kernel_key  # noqa: PLC0415

                        mapped = bare.get(kernel_key(name)) or lib_cls.get(gi)
                        cls = mapped or cls
                        if cls == "lm_head":
                            part, cls = "lm_head", "gemm"
                        elif mapped and cls == "other":  # the kernel map's norms, RoPE, casts, embedding
                            cls = "elementwise"
                    if (cls == "other" and part != "policy" and (bare is None or not mapped)
                            and not inside("attn_core", lt)):
                        other_names[name[:120]] += dur
                elif kind in ("memcpy", "d2h"):
                    cls = "copy"
                else:
                    cls = "other"
                if part in ("forward", "attn") and inside("attn_core", lt):  # HF attention core: QK^T, softmax, PV
                    part, cls = "attn", "attention"
                acc[f"{part}.{cls}"] += dur
                if kind == "d2h":
                    acc["d2h"] += 1
            # lo/hi of the sync scan
            n_sync = bisect.bisect_left(sync_starts, we) - bisect.bisect_left(sync_starts, ws_)
            wall = (we - ws_) * MS
            busy = _union_clipped(by_start, ws_, we) * MS
            fwd_busy = _union_clipped(by_start, fs, fe) * MS
            launched = [g for g in gpu[k0:k1] if fs <= g[0] <= fe]  # the forward's own GPU work
            fwd_span = ((max(g[2] for g in launched) - min(g[1] for g in launched)) * MS) if launched else 0.0
            fwd_gpu_busy = (_union_clipped(_Intervals((g[1], g[2]) for g in launched), -(1 << 62), 1 << 62) * MS
                            if launched else 0.0)
            pol_busy = _union_clipped(by_start, fe, we) * MS if we > fe else 0.0
            row = {"request_id": rid, "i": int(attrs.get("i", j)), "kind": attrs.get("k"),
                   "rows": int(attrs.get("rows", 0)), "past": int(attrs.get("past", 0)),
                   "wall_ms": wall, "fwd_host_ms": (fe - fs) * MS, "policy_host_ms": (we - fe) * MS,
                   "gpu_busy_ms": busy, "exposed_host_ms": max(wall - busy, 0.0), "syncs": n_sync,
                   "fwd_idle_ms": max((fe - fs) * MS - fwd_busy, 0.0),
                   "fwd_gpu_span_ms": fwd_span, "fwd_gpu_busy_ms": fwd_gpu_busy,
                   "policy_idle_ms": max((we - fe) * MS - pol_busy, 0.0) if we > fe else 0.0,
                   "d2h": int(acc.pop("d2h", 0)), **host_split(api, gpu, fs, fe, api_starts, gpu_launch)}
            row.update({k: v for k, v in acc.items()})
            out_w.append(row)
    return {"windows": out_w, "requests": out_r,
            "unclassified": [{"name": n, "ms": round(v, 3)} for n, v in other_names.most_common(40)]}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sqlite")
    p.add_argument("--json")
    a = p.parse_args(argv)
    w = windows(a.sqlite)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(w, f)
    print(json.dumps({"windows": len(w["windows"]), "requests": len(w["requests"]),
                      "top_unclassified": w["unclassified"][:5]}, indent=1))


if __name__ == "__main__":
    main()
