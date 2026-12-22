"""Count the host work of a port's decoding loop per model call. CUDA only.

    python -m dlmeval.profile.hostcount sdar --artifact artifacts/<dir> --arg reuse_inputs=True \
        --arg merge_commit=True --arg guesses=2 --out <DLMEVAL_OUT>/hostcount/<preset>/sdar_g2.json

One warm-up request, then `--n` GSM8K requests (the prompts of dlmeval.profile.run) under torch.profiler
(CPU and CUDA). Every event is put in one region, by time on the calling thread:
  - `fwd`: inside the model's top-level forward (the runner: inputs, bias, the VM call, outputs);
    `bias` is the part of it in the segment / explicit bias construction;
  - `chain`: inside dlmeval.run.multistep_driver.chain (building the guesses);
  - `loop`: everything else in the request (the transition, verification, stop checks, the loop's
    own tensor work).
Per region: host syncs (cudaStreamSynchronize + cudaDeviceSynchronize), torch kernel launches
(cudaLaunchKernel), D2H memcpys, torch ops (top-level `aten::` calls: the host dispatch cost, which
needs no CUPTI) and CPU ms (region wall on the host). Where CUPTI is unavailable (orin: the profiler gets no
CUDA runtime events) syncs / launches / d2h are reported as null with "cuda_counts": "unavailable" and a
warning, never as 0; ops and CPU ms still hold. The counts don't depend on the
host; times are ws's. The regions are added by wrapping (model.forward, driver.chain, the runner's bias
functions) here, so the loops are unchanged. The profiler slows the host; use the counts, and the CPU ms
only as ratios between rows.
"""

from __future__ import annotations

import argparse
import bisect
import functools
import json
import pathlib
import time

from dlmeval import presets
from dlmeval.profile import run as prun

SYNCS = ("cudaStreamSynchronize", "cudaDeviceSynchronize")
LAUNCHES = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC")
D2H = ("Memcpy DtoH",)
REGIONS = ("fwd", "bias", "chain", "loop")


def _wrap(obj, name: str, label: str) -> None:
    import torch  # noqa: PLC0415

    orig = getattr(obj, name)

    @functools.wraps(orig)
    def f(*a, **k):
        with torch.profiler.record_function(label):
            return orig(*a, **k)

    setattr(obj, name, f)


def _intervals(events, label: str) -> list[tuple[float, float]]:
    out = sorted((e.time_range.start, e.time_range.end) for e in events  # CPU ranges only: record_function
                 if e.name == label and str(e.device_type).endswith("CPU"))  # also emits a CUDA-side annotation
    merged: list[tuple[float, float]] = []
    for a, b in out:  # a call nested in another of the same label counts once; back-to-back calls stay apart
        if merged and b <= merged[-1][1]:
            continue
        else:
            merged.append((a, b))
    return merged


def _inside(iv: list[tuple[float, float]], t: float) -> bool:
    i = bisect.bisect_right(iv, (t, float("inf"))) - 1
    return i >= 0 and iv[i][0] <= t <= iv[i][1]


def count(events, wall_ms: float) -> dict:
    iv = {r: _intervals(events, r) for r in ("fwd", "bias", "chain")}
    out = {r: {"syncs": 0, "launches": 0, "d2h": 0, "ops": 0} for r in REGIONS}
    for e in events:
        if e.name.startswith("aten::") and str(e.device_type).endswith("CPU"):
            par = getattr(e, "cpu_parent", None)
            if par is not None and par.name.startswith("aten::"):
                continue  # count a torch op once, not the ops it calls
            key = "ops"
        elif e.name in SYNCS:
            key = "syncs"
        elif e.name in LAUNCHES:
            key = "launches"
        elif e.name.startswith(D2H):
            key = "d2h"
        else:
            continue
        t = e.time_range.start
        if str(e.device_type).endswith("CUDA"):  # a device memcpy: its CPU-side call isn't linked here; use the
            r = "loop"  # runtime memcpy instead (counted under syncs); keep the total only
        elif _inside(iv["bias"], t):
            r = "bias"
        elif _inside(iv["fwd"], t):
            r = "fwd"
        elif _inside(iv["chain"], t):
            r = "chain"
        else:
            r = "loop"
        out[r][key] += 1
    ms = {r: sum(b - a for a, b in iv[r]) / 1e3 for r in ("fwd", "bias", "chain")}
    ms["fwd"] -= ms["bias"]
    ms["loop"] = wall_ms - ms["fwd"] - ms["bias"] - ms["chain"]
    for r in REGIONS:
        out[r]["cpu_ms"] = round(ms[r], 3)
    out["calls"] = len(iv["fwd"])
    return out


def main(argv=None) -> None:
    import torch  # noqa: PLC0415
    from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--artifact", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--arg", action="append", default=[], metavar="K=V", help="runner argument (repeatable)")
    p.add_argument("--task", default="gsm8k", choices=sorted(prun.TASK_YAML))
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    args.backend, args.artifact_dir, args.context_tokens = "bare", args.artifact, 0
    if pathlib.Path(args.out).exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")

    port, runner = prun.make_runner(args)
    runner.load()
    from dlmeval.run import bare_runner  # noqa: PLC0415
    from dlmeval.run import multistep_driver as driver  # noqa: PLC0415

    _wrap(driver, "chain", "chain")
    if hasattr(driver, "chain_dev"):  # the loop before E3.4 round 1 (history/e34/round0.patch) has only `chain`
        _wrap(driver, "chain_dev", "chain")
    _wrap(bare_runner, "segment_bias", "bias")
    _wrap(bare_runner, "default_bias", "bias")
    fwd = runner.model.forward
    if getattr(fwd, "spec", None) is not None and getattr(fwd.spec, "bias", None) is not None:
        _wrap(fwd.spec, "bias", "bias")
    _wrap(runner.model, "forward", "fwd")

    texts = prun.task_texts(args.task, args.n + 1)
    prompts = [prun.chat_text(runner, t) for t in texts]
    runner.generate(prompts[0], request_id="warmup")
    torch.cuda.synchronize()
    reqs = []
    for i, prompt in enumerate(prompts[1:]):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            res = runner.generate(prompt, request_id=str(i))
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) * 1e3
        c = count(prof.events(), wall)
        c.update({"request_id": str(i), "wall_ms": round(wall, 2), "generated": res.generated_tokens,
                  "multistep": res.metrics.get("multistep")})
        reqs.append(c)
    keys = ("syncs", "launches", "d2h", "ops", "cpu_ms")
    tot = {r: {k: sum(q[r][k] for q in reqs) for k in keys} for r in REGIONS}
    calls = sum(q["calls"] for q in reqs)
    per_call = {r: {k: round(v / calls, 3) for k, v in tot[r].items()} for r in REGIONS}
    cuda_ok = any(tot[r][k] for r in REGIONS for k in ("syncs", "launches"))
    if not cuda_ok:  # no CUDA runtime event at all: CUPTI is unavailable, the counts are unknown, not 0
        import sys  # noqa: PLC0415

        print("[hostcount] WARNING: no CUDA runtime events (CUPTI unavailable?): syncs / launches / d2h are "
              "reported as null; ops and cpu_ms still hold. Count syncs with nsys instead.", file=sys.stderr)
        for d in (*tot.values(), *per_call.values(), *(q[r] for q in reqs for r in REGIONS)):
            d.update(syncs=None, launches=None, d2h=None)
    logical = sum((q["multistep"] or {}).get("forwards", 0) for q in reqs)
    out = {"model": port.name, "artifact": args.artifact, "args": args.arg, "n": len(reqs), "calls": calls,
           "cuda_counts": "ok" if cuda_ok else "unavailable",
           "logical_forwards": logical, "wall_ms": round(sum(q["wall_ms"] for q in reqs), 2),
           "total": tot, "per_call": per_call, "requests": reqs,
           "tvm_commit": prun._tvm_commit(), "code_commit": presets.code_commit()}
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({"out": str(path), "calls": calls, "per_call": per_call}))


if __name__ == "__main__":
    main()
