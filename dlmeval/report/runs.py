"""Where a configuration's runs are, for the reports: new runs first, historical runs as the fallback.

A configuration (model, preset, name as in configs/<model>.toml) has, per task, at most one run:
  - new:        <DLMEVAL_OUT>/<model>/<preset>/<name>/<run id>/ (the newest completed one), else
  - historical: for a grid cell `grid_[nofold_]<build>_d<d>[_<graph set>]`, the development grid's
                <DLMEVAL_HISTORY>/{<model>/ws | <host>/<model>/<host>}/p{6,7}_<key>_<build>_d<d>[_<graph set>]/<task>_50/
                (key: the model, or sdar_nofold). Other names have no historical alias, except those given in
                `extra` ({name: [historical root, ...]}).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from dlmeval import paths
from dlmeval.report.accuracy import task_dir

TASKS = ("gsm8k", "math500", "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "ifeval")
GRID = re.compile(r"grid_(?P<nofold>nofold_)?(?P<rest>(?:tw|ng|pl)_d\d(?:_[a-z0-9_+-]+)?)$")


def history_base(model: str, preset: str) -> Path | None:
    h = paths.history()
    if h is None:
        return None
    return h / (f"{model}/{preset}" if preset == "ws" else f"{preset}/{model}/{preset}")


def historical_roots(model: str, preset: str, name: str, extra: dict | None = None) -> list[Path]:
    base = history_base(model, preset)
    if base is None:
        return []
    if extra and name in extra:
        return [Path(r) if Path(r).is_absolute() else paths.history() / r for r in extra[name]]
    m = GRID.match(name)
    if not m:
        return []
    key = "sdar_nofold" if m["nofold"] else model
    return [base / f"p{p}_{key}_{m['rest']}" for p in (6, 7)]


def task_runs(model: str, preset: str, name: str, tasks=TASKS, extra: dict | None = None) -> dict[str, Path]:
    """{task: run directory}; a new run of a task wins over a historical one."""
    out: dict[str, Path] = {}
    for root in historical_roots(model, preset, name, extra):
        if root.is_dir():
            for t in tasks:
                if (r := task_dir(root, t)) is not None:
                    out[t] = r
    new = paths.out() / model / preset / name
    if new.is_dir():
        for t in tasks:
            if (r := task_dir(new, t)) is not None:
                out[t] = r
    return out


def requests(run: Path) -> dict[int, dict]:
    with (run / "lm_eval_requests.jsonl").open(encoding="utf-8") as f:
        return {int(r["request_id"]): r for r in map(json.loads, f)}
