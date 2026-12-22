"""Where a configuration's runs are, for the reports: new runs first, historical runs as the fallback.

A configuration (model, preset, name as in configs/<model>.toml) has, per task, at most one run:
  - new:        <DLMEVAL_OUT>/<model>/<preset>/<name>/<run id>/ (the completed one covering the most documents; for
                another preset on the workspace, its pulled copy: dlmeval.paths.out_for), or
  - historical: under <DLMEVAL_HISTORY>/{<model>/ws | <host>/<model>/<host>, on a device <model>/<host>}/:
      - the directory configs/history.toml names: B0, B1, B2 (paper_hf, paper_tc_*, paper_tir[_cg]), and
        per model where a run sits elsewhere;
      - a grid cell `grid_[nofold_]<build>_d<d>[_<graph set>]`, and a named bare configuration that is one under
        another name (c0, B3, B4; dlmeval.configs.grid_equivalent): the development grid's
        p{6,7}_<key>_<build>_d<d>[_<graph set>]/<task>_50/ (key: the model, or sdar_nofold);
      - any name given in `extra` ({name: [historical root, ...]}), which wins.
"""

from __future__ import annotations

import functools
import json
import re
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (JetPack 6)
    import tomli as tomllib
from pathlib import Path

from dlmeval import configs, paths
from dlmeval.report.accuracy import task_dir

TASKS = ("gsm8k", "math500", "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "ifeval")
GRID = re.compile(r"grid_(?P<nofold>nofold_)?(?P<rest>(?:tw|ng|pl)_d\d(?:_[a-z0-9_+-]+)?)$")


def history_base(model: str, preset: str) -> Path | None:
    h = paths.history()
    if h is None:
        return None
    # ws keeps its own runs at <model>/ws and the devices' pulled runs at <host>/<model>/<host>; on a device its own
    # history is <model>/<host>
    cands = [h / model / preset] if preset == "ws" else [h / preset / model / preset, h / model / preset]
    return next((c for c in cands if c.is_dir()), cands[0])


@functools.cache
def aliases() -> dict:
    return tomllib.loads((paths.REPO / "configs" / "history.toml").read_text(encoding="utf-8"))


def historical_roots(model: str, preset: str, name: str, extra: dict | None = None) -> list[Path]:
    base = history_base(model, preset)
    if base is None:
        return []
    if extra and name in extra:
        return [Path(r) if Path(r).is_absolute() else paths.history() / r for r in extra[name]]
    table = aliases().get(preset, {})
    if alias := table.get(model, {}).get(name) or (table.get(name) if isinstance(table.get(name), str) else None):
        return [base / alias]
    cell = name if name.startswith("grid_") else _equivalent(model, preset, name)
    m = GRID.match(cell or "")
    if not m:
        return []
    key = "sdar_nofold" if m["nofold"] else model
    return [base / f"p{p}_{key}_{m['rest']}" for p in (6, 7)]


def _equivalent(model: str, preset: str, name: str) -> str | None:
    try:
        return configs.grid_equivalent(model, preset, name)
    except (KeyError, SystemExit):  # a model or preset the configs don't have
        return None


def documents(run: Path) -> float:
    """How many documents a run covers, from its name: `<task>_<n|full>` or a run id `...<task>_<n|full>.<time>.<hex>`
    (full: infinity)."""
    part = run.name.split(".")[3] if run.name.count(".") >= 5 else run.name
    n = part.rsplit("_", 1)[-1]
    return float("inf") if n == "full" else float(n) if n.isdigit() else 0.0


def task_runs(model: str, preset: str, name: str, tasks=TASKS, extra: dict | None = None) -> dict[str, Path]:
    """{task: run directory}: the run covering the most documents; on a tie a new run wins over a historical one (a
    short new run, a smoke or equivalence check, never hides a 50-document or full-set historical one)."""
    out: dict[str, Path] = {}
    roots = [r for r in historical_roots(model, preset, name, extra) if r.is_dir()]
    new = paths.out_for(preset) / model / preset / name
    for root in roots + ([new] if new.is_dir() else []):
        for t in tasks:
            if (r := task_dir(root, t)) is not None and (t not in out or documents(r) >= documents(out[t])):
                out[t] = r
    return out


def requests(run: Path) -> dict[int, dict]:
    with (run / "lm_eval_requests.jsonl").open(encoding="utf-8") as f:
        return {int(r["request_id"]): r for r in map(json.loads, f)}
