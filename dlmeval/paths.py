"""Where things are. Every location can be moved with an environment variable.

    DLMEVAL_OUT        new results (default <repo>/runs). Written only through run ids (dlmeval.manifest).
    DLMEVAL_ARTIFACTS  compiled artifacts (default <repo>/artifacts)
    DLMEVAL_TUNE       MetaSchedule tuning records (default <repo>/tune)
    DLMEVAL_TUNE_READONLY=1  never write under DLMEVAL_TUNE: selection rows a build adds go to
                       <DLMEVAL_OUT>/tune/ instead (the development workspace keeps its history)
    DLMEVAL_HISTORY    earlier results to pair with or compare against; read only (default: none)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASKS = REPO / "dlmeval" / "run" / "tasks"  # lm-eval task YAMLs (--include_path)


def _env(name: str, default: Path | None) -> Path | None:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


def out() -> Path:
    return _env("DLMEVAL_OUT", REPO / "runs")


def artifacts() -> Path:
    return _env("DLMEVAL_ARTIFACTS", REPO / "artifacts")


def tune() -> Path:
    return _env("DLMEVAL_TUNE", REPO / "tune")


def tune_rows(db_dir: Path) -> Path:
    """Where a build writes the selection rows it adds to the database `db_dir`."""
    if os.environ.get("DLMEVAL_TUNE_READONLY") == "1":
        try:
            return out() / "tune" / db_dir.resolve().relative_to(tune())
        except ValueError:
            pass
    return db_dir


def history() -> Path | None:
    return _env("DLMEVAL_HISTORY", None)


def out_for(preset: str) -> Path:
    """Where `preset`'s new results are: DLMEVAL_OUT on its own machine. Elsewhere, its pulled copy
    <DLMEVAL_HISTORY>/<preset>/dlmeval when that exists (the workspace keeps the devices' outputs there), else
    DLMEVAL_OUT."""
    here = os.environ.get("DLMEVAL_PRESET") or os.environ.get("DLM_HOST_PRESET")
    h = history()
    if preset != here and h is not None and (h / preset / "dlmeval").is_dir():
        return h / preset / "dlmeval"
    return out()


def artifact(path: str | Path) -> Path:
    """An artifact directory: absolute, relative to the working directory if it exists there, or a
    name (optionally "artifacts/<name>") under DLMEVAL_ARTIFACTS."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p.resolve()
    parts = p.parts[1:] if p.parts and p.parts[0] == "artifacts" else p.parts
    return artifacts().joinpath(*parts)


def rel(p: str | Path) -> str:
    """`p` for records: relative to the artifacts / out / history root it lives under, else as given."""
    p = Path(p).resolve()
    for root, tag in ((artifacts(), "artifacts"), (out(), "out"), (tune(), "tune"), (history(), "history")):
        if root is not None:
            try:
                return f"{tag}/{p.relative_to(root)}"
            except ValueError:
                pass
    return str(p)
