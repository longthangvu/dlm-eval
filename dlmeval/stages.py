"""Stage timings of the configuration workflow, for dlmeval.report.config_cost.

    python -m dlmeval.stages <stage> --host <preset> [--model <m>] [--candidates N] -- <command...>

Runs the command, then appends one JSON line to <DLMEVAL_OUT>/stages/<host>.jsonl: stage, host, model, the command,
wall seconds, exit code, candidate runs, start and end (UTC), and this repository's commit. The exit code is passed
through; a failed stage is recorded with its code and not counted by the report.

Stages (config_cost groups them): traces, replay, export, tuning, microbench, profile, select, grid, validation.
Run records (manifest.json / done.json) already carry their own timings and need no wrapper.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time

from dlmeval import paths, presets

STAGES = ("traces", "replay", "export", "tuning", "microbench", "profile", "select", "grid", "validation")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def record(stage: str, host: str, wall_s: float, rc: int = 0, **kw) -> dict:
    if stage not in STAGES:
        raise ValueError(f"stage {stage!r} is not one of {STAGES}")
    rec = {"stage": stage, "host": host, "wall_s": wall_s, "rc": rc, "code_commit": presets.code_commit(), **kw}
    d = paths.out() / "stages"
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{host}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--host", required=True)
    p.add_argument("--model")
    p.add_argument("--candidates", type=int)
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        p.error("no command after --")
    i = argv.index("--")
    a, cmd = p.parse_args(argv[:i]), argv[i + 1:]
    if not cmd:
        p.error("no command after --")
    start, t = _now(), time.monotonic()
    rc = subprocess.call(cmd)
    record(a.stage, a.host, time.monotonic() - t, rc, model=a.model, candidates=a.candidates, cmd=cmd, start=start,
           end=_now())
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
