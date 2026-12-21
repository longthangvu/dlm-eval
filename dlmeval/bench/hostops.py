"""Host-side unit costs of a decoding loop. CUDA or MPS.

    python -m dlmeval.bench.hostops --host ws [--model sdar --artifact artifacts/<dir>] \
        --out results/costmodel/ws/hostops.json

The unit costs the estimator multiplies with dlmeval.profile.hostcount's counts per forward:

    e_host(c) = ops(c)·t_op + launches(c)·t_launch + syncs(c)·t_sync + d2h(c)·t_d2h

  - `t_op`: the dispatch of one top-level `aten::` op (a 1-element add on a CPU tensor: no kernel);
  - `t_launch`: what a device op costs the host beyond its dispatch (the same add on a 1-element device
    tensor, enqueue only, minus t_op), so ops and launches don't count the dispatch twice;
  - `t_sync`: a device synchronize with nothing queued;
  - `t_d2h`: `.item()` of a 1-element device tensor with nothing queued (copy + its sync);
  - `t_vm` (with --artifact): the host wall of one in-place VM call of the artifact's smallest kind
    (fewest rows), the call alone, synchronized before and after but timed without the device wait:
    the runner's per-forward host cost the kind bench's wall already holds (reported, not added).

Each value is the median over `--repeats` of the mean over `--iters` calls, after `--warmup` calls.
Enqueue-only loops synchronize every `--batch` calls (untimed) so the launch queue never fills.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time


def _sync_fn(device: str):
    import torch  # noqa: PLC0415

    if device.startswith("cuda"):
        return lambda: torch.cuda.synchronize(device)
    if device.startswith("mps"):
        return torch.mps.synchronize
    raise SystemExit(f"hostops: device {device!r} is not cuda or mps")


def _time(fn, sync, iters: int, repeats: int, warmup: int, batch: int = 0) -> float:
    """us per call: the median over repeats of the mean host time of `iters` calls. batch > 0: the calls
    are timed in groups of `batch`, with an untimed synchronize between groups."""
    for _ in range(warmup):
        fn()
    sync()
    means = []
    for _ in range(repeats):
        total, done = 0.0, 0
        while done < iters:
            n = min(batch or iters, iters - done)
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            total += time.perf_counter() - t0
            sync()
            done += n
        means.append(total * 1e6 / iters)
    return statistics.median(means)


def unit_costs(device: str, iters: int = 2000, repeats: int = 5, warmup: int = 200, batch: int = 200) -> dict:
    import torch  # noqa: PLC0415

    sync = _sync_fn(device)
    cpu = torch.zeros(1)
    dev = torch.zeros(1, device=device)
    t_op = _time(lambda: cpu.add_(1), lambda: None, iters, repeats, warmup)
    t_dev = _time(lambda: dev.add_(1), sync, iters, repeats, warmup, batch)
    t_sync = _time(sync, lambda: None, iters, repeats, warmup)
    t_d2h = _time(lambda: dev.item(), lambda: None, iters, repeats, warmup)
    return {"t_op_us": round(t_op, 3), "t_launch_us": round(max(0.0, t_dev - t_op), 3),
            "t_dev_op_us": round(t_dev, 3), "t_sync_us": round(t_sync, 3), "t_d2h_us": round(t_d2h, 3)}


def vm_call(model: str, artifact_dir: str, device: str, iters: int = 200, repeats: int = 5,
            warmup: int = 20) -> dict:
    """Host wall of one in-place VM call of the smallest kind (synchronized around it, not inside)."""
    import torch  # noqa: PLC0415

    from dlmeval import artifact  # noqa: PLC0415
    from dlmeval import hf  # noqa: PLC0415
    from dlmeval.select import kind_bench  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415
    from dlmeval.port import get  # noqa: PLC0415

    port = get(model)
    loaded = artifact.load(artifact.resolve(artifact_dir), "metal:0" if device.startswith("mps") else device)
    adaptations = tuple((loaded.meta or {}).get("adaptations", ()))
    cfg = hf.config(port.hf_id, port.hf_revision)
    spec = port.bare(cfg, adaptations=adaptations) if adaptations else port.bare(cfg)
    fwd = BareForward(loaded, spec, device, reuse_inputs=True, kv_headroom=0)
    if fwd.kv is None:
        raise SystemExit("hostops --artifact: needs an in-place artifact")
    if fwd.graph_twins:
        fwd.graph_kinds = set()
    kinds = [k for k in spec.kinds if k.name in fwd.inplace_kinds and k.has_past and isinstance(k.rows, int)]
    k = min(kinds, key=lambda k: (k.rows, k.name))
    sync = _sync_fn(device)
    run = kind_bench._call(fwd, k, int(k.rows), 256, device, torch.Generator().manual_seed(0),
                           int(spec.config.vocab_size))
    us = _time(run, sync, iters, repeats, warmup, batch=1)
    graphed = bool(fwd.graph_kinds) and k.name in fwd.graph_kinds
    return {"kind": k.name, "rows": int(k.rows), "past": 256, "graphed": graphed, "t_vm_us": round(us, 3)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True)
    p.add_argument("--device", default=None, help="default: cuda:0, or mps on macOS")
    p.add_argument("--model", default=None)
    p.add_argument("--artifact", default=None)
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    import torch  # noqa: PLC0415

    from dlmeval.select.kind_bench import _git  # noqa: PLC0415

    device = args.device or ("mps" if torch.backends.mps.is_available() and not torch.cuda.is_available()
                             else "cuda:0")
    res = {"host": args.host, "device": device, "torch": torch.__version__, **unit_costs(device, args.iters,
                                                                                           args.repeats)}
    if args.artifact:
        if not args.model:
            raise SystemExit("hostops --artifact needs --model")
        res["vm"] = {"model": args.model, "artifact": args.artifact,
                     **vm_call(args.model, args.artifact, device, repeats=args.repeats)}
    res.update(workspace_commit=_git("rev-parse", "--short=12", "HEAD"),
               tvm_commit=_git("-C", "tvm", "rev-parse", "--short=12", "HEAD"))
    for k, v in res.items():
        print(f"{k:18s} {v}")
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
