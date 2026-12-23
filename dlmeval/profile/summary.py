"""Ledger summaries: the input of the remaining-cost report (dlmeval.report.remaining), one per (model, config).

    python -m dlmeval.profile.summary <analyze out dir> --preset <preset> [--context 0] [--root DIR] \\
        [--config <profile row>=<evaluation config>]... --out <new dir>

Reads what dlmeval.profile.analyze wrote (ledger.csv, ledger_requests.csv, checks.json) and the untraced runs of the
config dirs it analyzed, found under --root (default: the analyze dir's parent, as in <root>/summary next to
<root>/<row>/<backend>_<task>_<len>). Requests of every task of a row are pooled; --context keeps one context length
(default 0: the generation-length runs, not the long-context ones).

Writes <out>/<model>.<preset>.<config>.json and provenance.json. Each summary:

    model, preset, config        config: the profile row (cfg.parent), renamed by --config <row>=<name>
    run, configs                 the analyze dir and the config dirs pooled (workspace-relative, see dlmeval.paths.rel)
    tasks, context
    requests, wall_ms            ledger requests and their summed untraced wall (ms)
    closure_min, overflow_ms     the ledger's partition check: min over requests of (sum of cells / wall), summed
                                 overflow
    bare_config                  the decoder dimensions (the port's bare spec; HF config of the pinned revision)
    dtype_bytes                  2 for float16 / bfloat16 builds
    peak_gib, peak_source        peak device memory, max over the pooled untraced runs, and the key it came from:
                                 device_used_delta_peak_gib (bare: device memory above the pre-load baseline), else
                                 mps_driver_allocated_peak_gib (Metal: the process's driver allocation, sampled every
                                 8 requests; 0 = not sampled, skipped), else peak_reserved_gib (torch, CUDA)
    cells_ms                     {role: {cell: ms}} over all ledger groups (floor and headroom together), roles
                                 step | commit | refresh | prefill, plus {"request": {"setup": ms}}
    forwards                     [{kind, role, rows, past, segments, count}], one entry per distinct (kind, role, rows,
                                 past, segments); segments = 1 + the guesses the forward carried

Cells map to the report's categories in docs/06_analysis.md (dlmeval.report.remaining.CATEGORY).
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

from dlmeval import paths
from dlmeval.report import prov

DIMS = ("hidden_size", "num_layers", "num_heads", "num_kv_heads", "head_dim", "intermediate_size", "vocab_size")
PEAK_KEYS = ("device_used_delta_peak_gib", "mps_driver_allocated_peak_gib", "peak_reserved_gib")
DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}


def bare_config(model: str) -> dict:
    from dlmeval import hf  # noqa: PLC0415
    from dlmeval.port import get  # noqa: PLC0415

    port = get(model)
    port.hf_runner()._before_load()
    cfg = port.bare(hf.config(port.hf_id, port.hf_revision)).config
    return {k: int(getattr(cfg, k)) for k in DIMS}


def _csv(p: Path) -> list[dict]:
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def peak(extra: dict) -> tuple[float | None, str | None]:
    mem = extra.get("memory") or {}
    for k in PEAK_KEYS:
        if mem.get(k):  # 0: not sampled (the Metal figure is sampled every 8 requests; a shorter run records 0)
            return float(mem[k]), k
    return None, None


def summarize(analyze_dir: Path, preset: str, context: int = 0, root: Path | None = None,
              rename: dict | None = None, dims=None) -> list[dict]:
    dims = dims or bare_config
    analyze_dir = Path(analyze_dir)
    root = Path(root) if root else analyze_dir.parent
    rename = rename or {}
    keep = lambda r: int(r.get("context") or 0) == context  # noqa: E731
    reqs = [r for r in _csv(analyze_dir / "ledger_requests.csv") if keep(r)]
    cells = [r for r in _csv(analyze_dir / "ledger.csv") if keep(r)]
    by_req, by_cell = collections.defaultdict(list), collections.defaultdict(list)
    for r in reqs:
        by_req[(r["model"], r["name"])].append(r)
    for r in cells:
        by_cell[(r["model"], r["name"])].append(r)
    out, dims_cache = [], {}
    for (model, name), rq in sorted(by_req.items()):
        cfg_dirs = sorted({root / name / r["config"] for r in rq})
        cms: dict = collections.defaultdict(lambda: collections.defaultdict(float))
        fwd: dict = {}
        for r in by_cell[(model, name)]:
            cms[r["role"]][r["cell"]] += float(r["ms"])
            fwd[(r["config"], r["request_id"], r["i"])] = (r["kind"], r["role"], int(r["rows"]), int(r["past"]),
                                                           int(r.get("segments") or 1))
        cms["request"]["setup"] = sum(float(r["setup_ms"]) for r in rq)
        counts = collections.Counter(fwd.values())
        peaks, dtypes = [], set()
        for d in cfg_dirs:
            p = d / "untraced" / "profile_summary_extra.json"
            if not p.exists():
                raise SystemExit(f"{p}: missing (summary needs the untraced run of every analyzed config)")
            extra = json.loads(p.read_text(encoding="utf-8"))
            peaks.append(peak(extra))
            dtypes.add((extra.get("artifact") or {}).get("dtype") or str(extra.get("torch_dtype", "")).removeprefix("torch."))
        got = [p for p in peaks if p[0] is not None]
        pk = max(got) if got else (None, None)
        if model not in dims_cache:
            dims_cache[model] = dims(model)
        widths = {DTYPE_BYTES.get(t) for t in dtypes}
        if len(widths) != 1 or None in widths:
            raise SystemExit(f"{model}/{name}: dtypes {sorted(dtypes)}: expected one of {sorted(DTYPE_BYTES)}")
        out.append({
            "model": model, "preset": preset, "config": rename.get(name, name),
            "run": paths.rel(analyze_dir), "configs": [paths.rel(d) for d in cfg_dirs],
            "tasks": sorted({r["task"] for r in rq}), "context": context,
            "requests": len(rq), "wall_ms": sum(float(r["wall_ms"]) for r in rq),
            "closure_min": min(float(r["closure"]) for r in rq),
            "overflow_ms": sum(float(r["overflow_ms"]) for r in rq),
            "bare_config": dims_cache[model], "dtype_bytes": widths.pop(),
            "peak_gib": pk[0], "peak_source": pk[1],
            "cells_ms": {role: dict(c) for role, c in cms.items()},
            "forwards": [{"kind": k, "role": ro, "rows": rw, "past": pa, "segments": sg, "count": n}
                         for (k, ro, rw, pa, sg), n in sorted(counts.items(), key=lambda kv: (kv[0][1], kv[0][0], *kv[0][2:]))],
        })
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("analyze_dir")
    p.add_argument("--preset", required=True)
    p.add_argument("--context", type=int, default=0)
    p.add_argument("--root", help="where the analyzed config dirs live (default: the analyze dir's parent)")
    p.add_argument("--config", action="append", default=[], metavar="ROW=NAME",
                   help="name the profile row's summary by its evaluation config (repeatable)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rename = dict(c.split("=", 1) for c in a.config)
    rows = summarize(Path(a.analyze_dir), a.preset, a.context, Path(a.root) if a.root else None, rename)
    if not rows:
        raise SystemExit(f"{a.analyze_dir}: no ledger requests with context {a.context}")
    out = prov.new_dir(Path(a.out))
    for s in rows:
        (out / f"{s['model']}.{s['preset']}.{s['config']}.json").write_text(json.dumps(s, indent=1) + "\n",
                                                                          encoding="utf-8")
    d = Path(a.analyze_dir)
    root = Path(a.root) if a.root else d.parent
    extras = {root / r["name"] / r["config"] / "untraced" / "profile_summary_extra.json"
              for r in _csv(d / "ledger_requests.csv") if int(r.get("context") or 0) == a.context}
    prov.write(out, "dlmeval.profile.summary", [d / "ledger.csv", d / "ledger_requests.csv", *extras],
               preset=a.preset, context=a.context, rename=rename)
    print(json.dumps({"out": str(out), "summaries": [f"{s['model']}.{s['config']}" for s in rows]}))


if __name__ == "__main__":
    main()
