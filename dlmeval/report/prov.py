"""Provenance of a report: what it read and which revision of the report script wrote it.

Every report writes `provenance.json` next to its tables: the script, this repository's commit, the creation time, and
one entry per input file (path as `dlmeval.paths.rel` gives it, or `repo/...` inside this repository, sha256, and `historical` when it lies under
DLMEVAL_HISTORY). Run inputs also carry their run id when they sit in a run directory with a manifest.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

from dlmeval import paths, presets


def _rel(p: Path) -> str:
    """paths.rel, and a file of this repository (configs/, data/) or beside DLMEVAL_HISTORY (the development logs)
    relative to it, so no record holds a home path."""
    rel = paths.rel(p)
    h = paths.history()
    for root, tag in ((paths.REPO, "repo"), (h.parent if h is not None else None, "history/..")):
        if rel.startswith("/") and root is not None:
            try:
                return f"{tag}/{Path(p).resolve().relative_to(root)}"
            except ValueError:
                pass
    return rel


def source(p: str | Path) -> dict:
    p = Path(p)
    rel = _rel(p)
    out = {"path": rel, "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None,
           "historical": rel.startswith("history/")}
    for d in (p, *p.parents):
        m = d / "manifest.json"
        if m.is_file():
            out["run_id"] = json.loads(m.read_text(encoding="utf-8")).get("run_id")
            break
        if d == paths.out() or d.parent == d:
            break
    return out


def new_dir(d: Path) -> Path:
    """An output directory that does not exist yet, or is empty: reports never overwrite."""
    if d.exists() and any(d.iterdir()):
        raise SystemExit(f"{d} exists and is not empty; reports never overwrite: pick a new --out")
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_files(run: str | Path) -> list[Path]:
    """The record files of one eval run: its requests, slices, manifest, completion marker, summary and lm-eval's
    results and samples."""
    run = Path(run)
    names = ("lm_eval_requests.jsonl", "slices.jsonl", "manifest.json", "done.json", "lm_eval_summary.json")
    lm = run / "lm_eval_results.json"
    extra = sorted(lm.rglob("*.json*")) if lm.is_dir() else ([lm] if lm.is_file() else [])
    return [run / n for n in names if (run / n).is_file()] + extra


def write(out: Path, script: str, inputs, name: str = "provenance.json", **extra) -> dict:
    rec = {"script": script, "code_commit": presets.code_commit(),
           "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": [source(p) for p in sorted({Path(x) for x in inputs})], **extra}
    (out / name).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    return rec
