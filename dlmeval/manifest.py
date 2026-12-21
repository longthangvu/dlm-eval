"""Run identity: run ids, immutable manifests, and match-or-new-run resume.

A run is one (model, preset, config, task, request set) evaluation. Its directory is

    <DLMEVAL_OUT>/<model>/<preset>/<config>/<run id>/
        manifest.json   written once when the run starts, never modified
        done.json       written when it finishes: end time, stage timings, failures
        ...             the run's outputs (lm-eval results, per-request records, log.txt)

run id = <model>.<preset>.<config>.<task>_<n>.<UTC yyyymmddThhmmss>.<6 hex>

Resume or skip happens only when an existing run's manifest equals the requested one in every field
except `run_id` and `created_utc`. Any difference starts a new run id, so nothing is overwritten.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from pathlib import Path

from dlmeval import paths, presets

VOLATILE = ("run_id", "created_utc")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def file_sha256(path: str | Path) -> str | None:
    p = Path(path)
    return sha256_bytes(p.read_bytes()) if p.is_file() else None


def patchset_sha256() -> str:
    files = sorted((paths.REPO / "patches").glob("*/*.patch"))
    return sha256_bytes(b"".join(f.read_bytes() for f in files))


def protocol_sha256() -> str | None:
    return file_sha256(paths.REPO / "configs" / "protocol.toml")


def code_state(allow_dirty: bool) -> dict:
    commit = presets.code_commit()
    if commit.endswith("(dirty)") and not allow_dirty:
        raise SystemExit(f"this repository has uncommitted changes ({commit}): commit them, or pass --allow-dirty "
                         "(recorded in the manifest)")
    return {"code_commit": commit, "allow_dirty": bool(allow_dirty and commit.endswith("(dirty)"))}


def new_run_id(model: str, preset: str, config: str, task: str, n) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    return f"{model}.{preset}.{config}.{task}_{'full' if n is None else n}.{stamp}.{secrets.token_hex(3)}"


def comparable(m: dict) -> dict:
    return {k: v for k, v in m.items() if k not in VOLATILE}


def config_dir(model: str, preset: str, config: str) -> Path:
    return paths.out() / model / preset / config


def find(model: str, preset: str, config: str, task: str, n, manifest: dict) -> Path | None:
    """An existing run directory whose manifest matches `manifest` (all fields but VOLATILE), newest
    first; None if there is none."""
    d = config_dir(model, preset, config)
    prefix = f"{model}.{preset}.{config}.{task}_{'full' if n is None else n}."
    want = comparable(manifest)
    for run in sorted(d.glob(prefix + "*"), reverse=True):
        mf = run / "manifest.json"
        if mf.is_file() and comparable(json.loads(mf.read_text(encoding="utf-8"))) == want:
            return run
    return None


def start(model: str, preset: str, config: str, task: str, n, manifest: dict) -> tuple[Path, bool]:
    """The run directory for `manifest`: an existing matching one (resume), or a new run id. Returns
    (directory, done)."""
    run = find(model, preset, config, task, n, manifest)
    if run is not None:
        return run, (run / "done.json").is_file()
    run_id = new_run_id(model, preset, config, task, n)
    run = config_dir(model, preset, config) / run_id
    run.mkdir(parents=True, exist_ok=False)
    m = {"run_id": run_id, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **manifest}
    _write_once(run / "manifest.json", m)
    return run, False


def finish(run: Path, *, ok: bool, timings: dict | None = None, failures: list | None = None, **extra) -> None:
    rec = {"ok": ok, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "timings": timings or {}, "failures": failures or [], **extra}
    if ok:
        _write_once(run / "done.json", rec)
    else:  # a failed attempt is kept beside the run; a later matching start resumes it
        n = len(list(run.glob("failed*.json")))
        _write_once(run / f"failed{n}.json", rec)


def _write_once(path: Path, obj) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, sort_keys=True) + "\n")
