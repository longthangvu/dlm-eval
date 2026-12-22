"""Paired request latency of the paper's configurations, per model and task, from eval runs.

    python -m dlmeval.report.latency --out results/report/<date>_paper_latency_<host> [--first 50] \\
        --model sdar --config hf=results/sdar/orin/paper_hf --config tir=results/sdar/orin/paper_tir \\
        --config sys=results/sdar/orin/paper_sys --config tc=results/sdar/orin/paper_tc_dyn [--model ...]

A run root holds `<task>_<limit|full>/lm_eval_requests.jsonl` (dlmeval/run/suite.py); `name=@<preset>/<config>` takes
each task's run from dlmeval.report.runs.task_runs instead. Per (model, task) the
requests are paired over every config's runs: same request id, in all of them. Dropped, in every config:
request 0 (first-call effects: CUDA-graph capture, lazy init), the first request of every later slice of a
sliced process (`slices.jsonl`), and any request in which torch.compile compiled a graph
(`backend_metrics.dynamo_graphs_compiled > 0`; recompiles count as compile time, not steady state).
--first N keeps request ids < N (the ws full runs against the devices' first-N runs).

Per cell: n paired, mean request wall (s), the ratio of summed walls to `hf` and to `tir`, mean forwards
(`nfe`), generated tokens per second over the paired requests, and accuracy on the paired docs. Per config
and model, the geometric mean of the per-task ratios. Writes latency.json and tables.md. Plan.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from dlmeval.report.gate import per_doc
from dlmeval.report.accuracy import TASKS, resolve_root, root_exists, task_dir


def _records(run: Path) -> dict[str, dict]:
    with (run / "lm_eval_requests.jsonl").open(encoding="utf-8") as f:
        return {str(r["request_id"]): r for r in map(json.loads, f)}


def _slice_starts(run: Path) -> set[str]:
    """Request ids that began a later process of a sliced task: each slice's cumulative `answered` count
    (slices.jsonl, dlmeval/run/lm_eval.py) is the id of the next slice's first request."""
    p = run / "slices.jsonl"
    if not p.exists():
        return set()
    counts = [int(json.loads(line)["answered"]) for line in p.read_text().splitlines() if line.strip()]
    return {str(c) for c in counts[:-1]}


def _compiled(r: dict) -> bool:
    return int((r.get("backend_metrics") or {}).get("dynamo_graphs_compiled") or 0) > 0


def build(groups: dict[str, dict[str, Path]], tasks, first: int | None) -> dict:
    rows, pooled = [], []
    for model, configs in groups.items():
        for task in tasks:
            runs = {c: task_dir(root, task) for c, root in configs.items()}
            if any(r is None for r in runs.values()):
                rows.append({"model": model, "task": task, "missing": sorted(c for c, r in runs.items() if r is None)})
                continue
            recs = {c: _records(r) for c, r in runs.items()}
            ids = set.intersection(*(set(v) for v in recs.values()))
            if first is not None:
                ids = {i for i in ids if int(i) < first}
            dropped = {"first": "0" in ids, "slice": 0, "compile": 0}
            ids.discard("0")
            for c, r in runs.items():
                s = _slice_starts(r) & ids
                dropped["slice"] += len(s)
                ids -= s
                comp = {i for i in ids if _compiled(recs[c][i])}
                dropped["compile"] += len(comp)
                ids -= comp
            ids = sorted(ids, key=int)
            wall = {c: sum(recs[c][i]["latency_s"] for i in ids) for c in runs}
            for c in runs:
                acc = None
                try:  # request id = lm-eval doc id (one request per doc, in doc order)
                    d = per_doc(task, runs[c], "boxed")
                    keys = [i for i in ids if i in d]
                    acc = sum(d[i] for i in keys) / len(keys) if keys else None
                except (FileNotFoundError, KeyError):
                    pass
                gen = sum(recs[c][i]["generated_tokens"] for i in ids)
                nfe = [(recs[c][i].get("backend_metrics") or {}).get("nfe") for i in ids]
                nfe = [x for x in nfe if x is not None]
                row = {"model": model, "task": task, "config": c, "n": len(ids), "dropped": dropped,
                       "mean_wall_s": wall[c] / len(ids) if ids else None,
                       "vs_hf": wall[c] / wall["hf"] if ids and "hf" in wall and wall["hf"] else None,
                       "vs_tir": wall[c] / wall["tir"] if ids and "tir" in wall and wall["tir"] else None,
                       "mean_nfe": sum(nfe) / len(nfe) if nfe else None,
                       "gen_tok_s": gen / wall[c] if ids and wall[c] else None, "acc": acc, "run": str(runs[c])}
                rows.append(row)
    for model in groups:
        for c in groups[model]:
            for key in ("vs_hf", "vs_tir"):
                xs = [r[key] for r in rows if r.get("model") == model and r.get("config") == c and r.get(key)]
                if xs:
                    pooled.append({"model": model, "config": c, "ratio": key, "tasks": len(xs),
                                   "geomean": math.exp(sum(map(math.log, xs)) / len(xs))})
    return {"first": first, "tasks": list(tasks), "rows": rows, "pooled": pooled}


def _f(x, fmt):
    return "–" if x is None else format(x, fmt)


def tables(rep: dict) -> str:
    out = ["# Paired request latency" + (f" (request ids < {rep['first']})" if rep["first"] else ""), "",
           "Request 0, later slices' first requests and torch.compile requests that compiled are dropped in every config.",
           "", "## A. Per task", "",
           "| model | task | config | n | mean wall s | ÷ hf | ÷ tir | mean nfe | gen tok/s | acc % | dropped (first / slice / compile) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        if "missing" in r:
            out.append(f"| {r['model']} | {r['task']} | missing: {', '.join(r['missing'])} | | | | | | | | |")
            continue
        d = r["dropped"]
        out.append(f"| {r['model']} | {r['task']} | {r['config']} | {r['n']} | {_f(r['mean_wall_s'], '.2f')} | "
                   f"{_f(r['vs_hf'], '.3f')} | {_f(r['vs_tir'], '.3f')} | {_f(r['mean_nfe'], '.1f')} | "
                   f"{_f(r['gen_tok_s'], '.1f')} | {_f(None if r['acc'] is None else 100 * r['acc'], '.1f')} | "
                   f"{int(d['first'])} / {d['slice']} / {d['compile']} |")
    out += ["", "## B. Geometric mean over tasks", "", "| model | config | ratio | tasks | geomean |", "|---|---|---|---|---|"]
    out += [f"| {p['model']} | {p['config']} | {p['ratio']} | {p['tasks']} | {p['geomean']:.3f} |" for p in rep["pooled"]]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    groups, cur, rest, i = {}, None, [], 0
    while i < len(argv):
        if argv[i] == "--model":
            cur_model = argv[i + 1]
            cur = groups.setdefault(cur_model, {})
            i += 2
        elif argv[i] == "--config":
            if cur is None:
                raise SystemExit("--config before --model")
            name, root = argv[i + 1].split("=", 1)
            cur[name] = resolve_root(cur_model, root)
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--first", type=int, default=None)
    a = p.parse_args(rest)
    absent = [f"{m}:{c}={r}" for m, cs in groups.items() for c, r in cs.items() if not root_exists(r)]
    if absent:  # a missing run root is a typo, not a missing task: refuse rather than write a half table
        raise SystemExit(f"run root not found: {', '.join(absent)}")
    rep = build(groups, a.tasks.split(","), a.first)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "latency.json").write_text(json.dumps(rep, indent=1) + "\n")
    (a.out / "tables.md").write_text(tables(rep))
    print(tables(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
