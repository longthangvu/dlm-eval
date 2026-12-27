"""B4 is the frozen choice: per (preset, model), the configured B4 and every run the tables report for it.

    python -m dlmeval.report.b4check --eval <selector eval.json> [--hosts ws orin m4] --out <new dir>

Per pair of the selector evaluation (dlmeval.select.evaluate):
  - config: the grid cell the frozen `cost` choice names (dlmeval.report.completion.grid_name) must be the cell
    configs/<model>.toml's B4 runs (dlmeval.configs.grid_equivalent: the same build and runner arguments);
  - runs: each task's B4 run (dlmeval.report.runs.task_runs, what the latency and accuracy reports read) must run it.
    A new run's manifest names the artifact and runner arguments, which must equal B4's; a historical run must lie
    in that grid cell's development directory (dlmeval.report.runs.historical_roots).
Exits 1 if any pair fails.

Writes b4check.json, b4check.md and provenance.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dlmeval import configs, paths
from dlmeval.report import prov, runs
from dlmeval.report.completion import grid_name

HOSTS = ("ws", "orin", "m4")


def check_pair(pr: dict) -> tuple[dict, list[Path]]:
    m, h = pr["model"], pr["host"]
    label = pr["choices"]["cost"]
    expected = grid_name(m, label)
    configured = configs.grid_equivalent(m, h, "B4")
    b4 = configs.resolve(m, h, "B4")
    args = set(filter(None, (b4.args or "").split(",")))
    roots = {r.resolve() for r in runs.historical_roots(m, h, expected)}
    rows, inputs = [], []
    for task, run in sorted(runs.task_runs(m, h, "B4").items()):
        man = run / "manifest.json"
        if man.is_file():
            j = json.loads(man.read_text(encoding="utf-8"))
            got = {"artifact": j["build"].get("artifact"), "runner_args": j.get("runner_args")}
            ok = got["artifact"] == b4.build.artifact and set(filter(None, (got["runner_args"] or "").split(","))) == args
            rows.append({"task": task, "run": paths.rel(run), "kind": "new", **got, "ok": ok})
            inputs.append(man)
        else:
            ok = run.parent.resolve() in roots
            rows.append({"task": task, "run": paths.rel(run), "kind": "historical", "cell_dir": run.parent.name, "ok": ok})
            inputs.append(run / "lm_eval_requests.jsonl")
    out = {"host": h, "model": m, "cost_choice": label, "expected_cell": expected, "configured_cell": configured,
           "build": b4.build.key, "artifact": b4.build.artifact, "args": b4.args, "config_ok": expected == configured,
           "runs": rows, "runs_ok": bool(rows) and all(r["ok"] for r in rows)}
    out["ok"] = out["config_ok"] and out["runs_ok"]
    return out, inputs


def render(rep: dict) -> str:
    out = ["# B4 is the frozen choice", "", f"Selector evaluation: `{rep['eval']}`.", "",
           "| host | model | frozen `cost` choice | its grid cell | configured B4 | build : runner args | runs | ok |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rep["pairs"]:
        n_new = sum(x["kind"] == "new" for x in r["runs"])
        bad = [x["task"] for x in r["runs"] if not x["ok"]]
        out.append(f"| {r['host']} | {r['model']} | {r['cost_choice']} | {r['expected_cell']} | {r['configured_cell']} | "
                   f"{r['build']} : {r['args']} | {len(r['runs'])} ({n_new} new, {len(r['runs']) - n_new} historical)"
                   f"{'; wrong: ' + ', '.join(bad) if bad else ''} | {'yes' if r['ok'] else '**no**'} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", required=True, type=Path)
    p.add_argument("--hosts", nargs="+", default=list(HOSTS))
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    ev = json.loads(a.eval.read_text(encoding="utf-8"))
    pairs, inputs = [], [a.eval]
    for pr in ev["pairs"]:
        if pr["host"] in a.hosts:
            r, i = check_pair(pr)
            pairs.append(r)
            inputs += i
    rep = {"eval": paths.rel(a.eval), "pairs": pairs, "ok": all(r["ok"] for r in pairs)}
    out = prov.new_dir(a.out)
    (out / "b4check.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "b4check.md").write_text(render(rep), encoding="utf-8")
    prov.write(out, "dlmeval.report.b4check", inputs)
    print(render(rep))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
