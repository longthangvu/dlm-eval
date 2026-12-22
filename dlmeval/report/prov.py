"""Provenance of a report: what it read and which revision of the report script wrote it.

Every report writes `provenance.json` next to its tables: the script, this repository's commit, the creation time, and
one entry per input file (path as `dlmeval.paths.rel` gives it, sha256, and `historical` when it lies under
DLMEVAL_HISTORY). Run inputs also carry their run id when they sit in a run directory with a manifest.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

from dlmeval import paths, presets


def source(p: str | Path) -> dict:
    p = Path(p)
    rel = paths.rel(p)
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


def write(out: Path, script: str, inputs, **extra) -> dict:
    rec = {"script": script, "code_commit": presets.code_commit(),
           "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": [source(p) for p in sorted({Path(x) for x in inputs})], **extra}
    (out / "provenance.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    return rec
