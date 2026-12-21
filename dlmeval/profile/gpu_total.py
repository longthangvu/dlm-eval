"""Device-timer check for: does tracing stretch kernel durations?

    DLM_GPU_EVENTS=1 python -m dlmeval.profile.run ... --kind untraced --kind-dir untraced_events
    python -m dlmeval.profile.gpu_total <config dir>

The ledger takes GPU cells from the traced run (kernel durations, absolute ms) and wall times from
the untraced run. That is unbiased only if the tracer adds host time and not kernel time. With
DLM_GPU_EVENTS=1 an untraced run records a CUDA event before and after every forward (no sync until
the request ends) and writes gpu_events.jsonl: the forward's GPU span. `compare` sets it against the
traced forward's GPU busy, on forwards the trace shows GPU-bound (busy >= 95% of the span: the
events then measure kernel time, not launch gaps). Expected ratio 1.00 +- 0.03.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics


class Events:
    """Wraps model.forward (outermost) with CUDA events; `flush(rid)` syncs and returns the spans."""

    def __init__(self, model):
        import torch  # noqa: PLC0415

        self.torch, self.model, self.pending = torch, model, []
        inner = model.forward

        depth = [0]

        def forward(*a, **k):
            if depth[0]:  # a forward calling self.forward: one window, as hooks.install counts it
                return inner(*a, **k)
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            depth[0] += 1
            try:
                return inner(*a, **k)
            finally:
                depth[0] -= 1
                e.record()
                self.pending.append((s, e))

        self._inner = inner
        model.forward = forward

    def flush(self, rid) -> list[dict]:
        self.torch.cuda.synchronize()
        out = [{"request_id": str(rid), "i": i, "span_ms": s.elapsed_time(e)} for i, (s, e) in enumerate(self.pending)]
        self.pending = []
        return out

    def uninstall(self):
        self.model.forward = self._inner


def compare(cfg: pathlib.Path, events_dir: str = "untraced_events", bound: float = 0.95) -> dict:
    ev = {(r["request_id"], int(r["i"])): r["span_ms"]
          for r in map(json.loads, (cfg / events_dir / "gpu_events.jsonl").read_text().splitlines()) if r}
    tw = json.loads((cfg / "traced" / "windows.json").read_text()) if (cfg / "traced" / "windows.json").exists() else None
    if tw is None:
        from dlmeval.profile.nsys_parse import windows  # noqa: PLC0415

        tw = windows(str(cfg / "traced" / "trace.sqlite"))
    ratios, kinds = [], {}
    for w in tw["windows"]:
        span, busy = w.get("fwd_gpu_span_ms"), w.get("fwd_gpu_busy_ms")
        e = ev.get((w["request_id"], int(w["i"])))
        if not span or not busy or e is None or busy < bound * span:
            continue
        ratios.append(busy / e)
        kinds.setdefault(w["kind"], []).append(busy / e)
    q = sorted(ratios)
    return {"config": str(cfg), "gpu_bound_forwards": len(q), "forwards": len(tw["windows"]),
            "ratio_median": statistics.median(q) if q else None,
            "ratio_p05": q[len(q) // 20] if q else None, "ratio_p95": q[(len(q) * 19) // 20] if q else None,
            "by_kind": {k: round(statistics.median(v), 4) for k, v in kinds.items()}}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("configs", nargs="+")
    p.add_argument("--events-dir", default="untraced_events")
    a = p.parse_args(argv)
    for c in a.configs:
        print(json.dumps(compare(pathlib.Path(c), a.events_dir)))


if __name__ == "__main__":
    main()
