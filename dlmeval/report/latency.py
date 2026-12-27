"""Paired request latency of the paper's configurations, per model and task, from eval runs (Tables 1-2).

    python -m dlmeval.report.latency --out results/report/<date>_paper_latency_<host> [--first 50] \\
        --model sdar --config hf=results/sdar/orin/paper_hf --config tir=results/sdar/orin/paper_tir \\
        --config sys=results/sdar/orin/paper_sys --config tc=results/sdar/orin/paper_tc_dyn [--model ...]

A run root holds `<task>_<limit|full>/lm_eval_requests.jsonl` (dlmeval/run/suite.py); `name=@<preset>/<config>` takes
each task's run from dlmeval.report.runs.task_runs instead. Per (model, task) the requests are paired over every
config's runs: same request id, in all of them. Dropped, in every config (protocol [warm-up and exclusions]; the union
over the compared configs, applied to all of them, each config's own list kept in latency.json):
  - request 0 (first-call effects: CUDA-graph capture, lazy init);
  - the first request of every later slice of a sliced process (`slices.jsonl`);
  - any request in which torch.compile compiled a graph (`backend_metrics.dynamo_graphs_compiled > 0`).
--first N keeps request ids < N (the ws full runs against the devices' first-N runs).

Per cell (protocol [aggregation], [paired statistics], [generated lengths]):
  - n paired, mean request wall (s), the ratio of summed walls to `hf` and to `tir`, each with its 95% paired-bootstrap
    interval (dlmeval.report.stats.paired: 2000 resamples, seed 0);
  - mean forwards (`nfe`), generated tokens per second, mean generated tokens and its ratio to `tir`'s;
  - against `tir`: the identical-output subset (response and generated-token count equal), its share and the wall
    ratio on it with its interval, and the per-forward cost ratio (Σ wall / Σ nfe);
  - accuracy on the paired docs.
B1 (protocol [torch.compile latency]): request 0's latency (initial compilation; the cold compile with an empty
Inductor cache is item 11's), the steady-state cell above, and the observed latency, which keeps the requests that
compiled and drops only request 0 and slice starts. Reported for every config that compiled a graph (`compiled`
counts the requests after request 0 that did).

Across tasks, per config and model: the geometric mean of the per-task ratios with a 95% bootstrap interval (each
task's requests resampled, 2000 resamples, seed 0), over
  - the protocol's task groups: HumanEval+ folded into HumanEval and MBPP+ counted once on prompts shared with MBPP
    (a group's requests: the base task's, then the plus task's whose prompt the base task's paired requests lack);
  - and, for continuity with the earlier tables, the 7 tasks as they are.
Peak memory and the prefill / decode split come from the instrumented runs (dlmeval.report.instrumentation).

Writes latency.json, tables.md and provenance.json (every run's record files).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from dlmeval.report import prov, stats
from dlmeval.report.gate import per_doc
from dlmeval.report.accuracy import TASKS, resolve_root, root_exists, task_dir

GROUPS = {"humaneval": ("humaneval", "humaneval_plus"), "mbpp": ("mbpp", "mbpp_plus")}  # base: (base, plus)
REFS = ("hf", "tir")
BOOT, SEED = 2000, 0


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


def _nfe(r: dict):
    return (r.get("backend_metrics") or {}).get("nfe")


def _same(a: dict, b: dict) -> bool:
    return a.get("response") == b.get("response") and a.get("generated_tokens") == b.get("generated_tokens")


def _ratio(recs: dict, c: str, ref: str, ids) -> dict | None:
    """Σ wall(c) ÷ Σ wall(ref) over ids, with its paired-bootstrap interval."""
    if ref not in recs or not ids:
        return None
    p = stats.paired({i: recs[c][i]["latency_s"] for i in ids}, {i: recs[ref][i]["latency_s"] for i in ids},
                     n=BOOT, seed=SEED)
    return {"ratio": 1 + p["delta"], "ci": [1 + p["ci"][0], 1 + p["ci"][1]], "n": p["n"]}


def _pair(configs: dict[str, Path], task: str, first: int | None):
    """(runs, records, paired ids, exclusions) of one (model, task), or (runs, None, ...) when a config lacks the task."""
    runs = {c: task_dir(root, task) for c, root in configs.items()}
    if any(r is None for r in runs.values()):
        return runs, None, None, None
    recs = {c: _records(r) for c, r in runs.items()}
    ids = set.intersection(*(set(v) for v in recs.values()))
    if first is not None:
        ids = {i for i in ids if int(i) < first}
    excl = {c: {"slice": sorted(_slice_starts(runs[c]) & ids, key=int),
                "compile": sorted((i for i in ids - {"0"} if _compiled(recs[c][i])), key=int)} for c in runs}
    return runs, recs, ids, excl


def build(groups: dict[str, dict[str, Path]], tasks, first: int | None) -> dict:
    rows, cells = [], {}  # cells[(model, task)] = (records, paired ids) for the pooled geomeans
    for model, configs in groups.items():
        for task in tasks:
            runs, recs, ids, excl = _pair(configs, task, first)
            if recs is None:
                rows.append({"model": model, "task": task, "missing": sorted(c for c, r in runs.items() if r is None)})
                continue
            dropped = {"first": "0" in ids, "slice": 0, "compile": 0}
            ids = ids - {"0"}
            observed = ids - {i for c in runs for i in excl[c]["slice"]}  # protocol: B1's observed latency
            for c in runs:  # counted in config order, each request once
                s = set(excl[c]["slice"]) & ids
                dropped["slice"] += len(s)
                ids -= s
            for c in runs:
                comp = set(excl[c]["compile"]) & ids
                dropped["compile"] += len(comp)
                ids -= comp
            ids = sorted(ids, key=int)
            observed = sorted(observed, key=int)
            cells[(model, task)] = (recs, ids)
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
                nfe = [x for x in (_nfe(recs[c][i]) for i in ids) if x is not None]
                row = {"model": model, "task": task, "config": c, "n": len(ids), "dropped": dropped,
                       "excluded": excl[c],
                       "mean_wall_s": wall[c] / len(ids) if ids else None,
                       "vs_hf": wall[c] / wall["hf"] if ids and "hf" in wall and wall["hf"] else None,
                       "vs_tir": wall[c] / wall["tir"] if ids and "tir" in wall and wall["tir"] else None,
                       "ci_hf": (_ratio(recs, c, "hf", ids) or {}).get("ci") if c != "hf" else None,
                       "ci_tir": (_ratio(recs, c, "tir", ids) or {}).get("ci") if c != "tir" else None,
                       "mean_nfe": sum(nfe) / len(nfe) if nfe else None,
                       "gen_tok_s": gen / wall[c] if ids and wall[c] else None,
                       "mean_gen_tokens": gen / len(ids) if ids else None, "acc": acc, "run": str(runs[c])}
                if "tir" in runs and c != "tir" and ids:
                    t = recs["tir"]
                    row["gen_vs_tir"] = gen / sum(t[i]["generated_tokens"] for i in ids) or None
                    same = [i for i in ids if _same(recs[c][i], t[i])]
                    row["identical"] = {"n": len(same), "share": len(same) / len(ids), **(_ratio(recs, c, "tir", same) or {})}
                    both = [i for i in ids if _nfe(recs[c][i]) and _nfe(t[i])]
                    if both:
                        pf = (sum(recs[c][i]["latency_s"] for i in both) / sum(_nfe(recs[c][i]) for i in both)) / (
                            sum(t[i]["latency_s"] for i in both) / sum(_nfe(t[i]) for i in both))
                        row["per_forward_vs_tir"] = pf
                if excl[c]["compile"] or ("0" in recs[c] and _compiled(recs[c]["0"])):  # B1: the protocol's three numbers
                    ow = {x: sum(recs[x][i]["latency_s"] for i in observed) for x in runs}
                    row["b1"] = {"request0_s": recs[c]["0"]["latency_s"] if "0" in recs[c] else None,
                                 "compiled": len(excl[c]["compile"]), "observed_n": len(observed),
                                 "observed_mean_wall_s": ow[c] / len(observed) if observed else None,
                                 **{f"observed_vs_{r}": ow[c] / ow[r] for r in REFS if r in ow and ow[r]}}
                rows.append(row)
    return {"first": first, "tasks": list(tasks), "rows": rows, "pooled": pooled(groups, tasks, cells)}


def _units(model: str, tasks, cells) -> dict[str, tuple[dict, list[tuple[str, str]]]]:
    """The protocol's task groups of one model: {group: (records by task, [(task, request id)])}."""
    units = {}
    for task in tasks:
        if (model, task) not in cells or any(task == plus for _, plus in GROUPS.values()):
            continue
        recs, ids = cells[(model, task)]
        members = [(task, recs, ids)]
        if task in GROUPS and (model, GROUPS[task][1]) in cells:
            precs, pids = cells[(model, GROUPS[task][1])]
            members.append((GROUPS[task][1], precs, pids))
        seen, keys, by = set(), [], {}
        for t, recs_t, ids_t in members:
            by[t] = recs_t
            any_c = next(iter(recs_t))
            for i in ids_t:
                prompt = recs_t[any_c][i].get("prompt")
                if prompt is not None and prompt in seen:
                    continue
                seen.add(prompt)
                keys.append((t, i))
        units[task] = (by, keys)
    return units


def _geomean_ci(units, c: str, ref: str) -> tuple[float, list[float]] | None:
    """Geometric mean over units of Σ wall(c) / Σ wall(ref), with each unit's requests resampled (paired)."""
    arrs = []
    for by, keys in units.values():
        if not keys or any(c not in recs or ref not in recs for recs in by.values()):
            return None
        a = np.array([by[t][c][i]["latency_s"] for t, i in keys])
        b = np.array([by[t][ref][i]["latency_s"] for t, i in keys])
        arrs.append((a, b))
    if not arrs:
        return None
    point = math.exp(sum(math.log(a.sum() / b.sum()) for a, b in arrs) / len(arrs))
    rng = np.random.default_rng(SEED)
    logs = np.zeros(BOOT)
    for a, b in arrs:
        idx = rng.integers(0, len(a), size=(BOOT, len(a)))
        logs += np.log(a[idx].sum(axis=1) / b[idx].sum(axis=1))
    g = np.sort(np.exp(logs / len(arrs)))
    return point, [float(g[int(0.025 * BOOT)]), float(g[int(0.975 * BOOT)])]


def pooled(groups, tasks, cells) -> list[dict]:
    out = []
    for model, configs in groups.items():
        grouped = _units(model, tasks, cells)
        flat = {t: ({t: cells[(model, t)][0]}, [(t, i) for i in cells[(model, t)][1]]) for t in tasks if (model, t) in cells}
        for c in configs:
            for ref in REFS:
                if ref not in configs or c == ref:
                    continue
                for scope, units in (("groups", grouped), ("tasks", flat)):
                    r = _geomean_ci(units, c, ref)
                    if r:
                        out.append({"model": model, "config": c, "ratio": f"vs_{ref}", "scope": scope,
                                    "units": sorted(units), "requests": sum(len(k) for _, k in units.values()),
                                    "geomean": r[0], "ci": r[1]})
    return out


def _f(x, fmt):
    return "–" if x is None else format(x, fmt)


def _ci(r, key="ratio", ci="ci"):
    if not r or r.get(key) is None:
        return "–"
    lo, hi = r[ci] if r.get(ci) else (None, None)
    return f"{r[key]:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if lo is not None else "")


def tables(rep: dict) -> str:
    out = ["# Paired request latency" + (f" (request ids < {rep['first']})" if rep["first"] else ""), "",
           "Request 0, later slices' first requests and torch.compile requests that compiled are dropped in every config.",
           "Ratios are Σ wall ÷ Σ wall of the reference over the paired requests, with 95% paired-bootstrap intervals.", "",
           "## A. Per task", "",
           "| model | task | config | n | mean wall s | ÷ hf | ÷ tir | mean nfe | gen tok/s | mean gen tokens (÷ tir) | acc % | dropped (first / slice / compile) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        if "missing" in r:
            out.append(f"| {r['model']} | {r['task']} | missing: {', '.join(r['missing'])} | | | | | | | | | |")
            continue
        d = r["dropped"]
        gen = _f(r["mean_gen_tokens"], ".1f") + (f" ({r['gen_vs_tir']:.3f})" if r.get("gen_vs_tir") else "")
        out.append(f"| {r['model']} | {r['task']} | {r['config']} | {r['n']} | {_f(r['mean_wall_s'], '.2f')} | "
                   f"{_ci({'ratio': r['vs_hf'], 'ci': r['ci_hf']})} | {_ci({'ratio': r['vs_tir'], 'ci': r['ci_tir']})} | "
                   f"{_f(r['mean_nfe'], '.1f')} | {_f(r['gen_tok_s'], '.1f')} | {gen} | "
                   f"{_f(None if r['acc'] is None else 100 * r['acc'], '.1f')} | "
                   f"{int(d['first'])} / {d['slice']} / {d['compile']} |")
    out += ["", "## B. Geometric mean over tasks", "",
            "`groups`: the protocol's task groups (HumanEval+ folded into HumanEval, MBPP+ counted once on prompts "
            "shared with MBPP); `tasks`: the 7 tasks as they are. 95% bootstrap interval, each task's requests resampled.",
            "", "| model | config | ratio | scope | units | requests | geomean [95% CI] |", "|---|---|---|---|---|---|---|"]
    out += [f"| {p['model']} | {p['config']} | {p['ratio']} | {p['scope']} | {len(p['units'])} | {p['requests']} | "
            f"{_ci({'ratio': p['geomean'], 'ci': p['ci']})} |" for p in rep["pooled"]]
    ident = [r for r in rep["rows"] if r.get("identical")]
    if ident:
        out += ["", "## C. Against tir: identical outputs and per-forward cost", "",
                "| model | task | config | identical n (share) | ÷ tir on identical [95% CI] | per-forward cost ÷ tir |",
                "|---|---|---|---|---|---|"]
        out += [f"| {r['model']} | {r['task']} | {r['config']} | {r['identical']['n']} ({100 * r['identical']['share']:.0f}%) | "
                f"{_ci(r['identical'])} | {_f(r.get('per_forward_vs_tir'), '.3f')} |" for r in ident]
    b1 = [r for r in rep["rows"] if r.get("b1")]
    if b1:
        out += ["", "## D. torch.compile: initial, steady-state and observed latency", "",
                "Steady state is table A. Observed keeps the requests that compiled (drops only request 0 and slice "
                "starts). The cold compile with an empty Inductor cache is item 11's.", "",
                "| model | task | config | request 0 s | requests that compiled | steady mean wall s | observed n | observed mean wall s | observed ÷ hf | observed ÷ tir |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        out += [f"| {r['model']} | {r['task']} | {r['config']} | {_f(r['b1']['request0_s'], '.2f')} | {r['b1']['compiled']} | "
                f"{_f(r['mean_wall_s'], '.2f')} | {r['b1']['observed_n']} | {_f(r['b1']['observed_mean_wall_s'], '.2f')} | "
                f"{_f(r['b1'].get('observed_vs_hf'), '.3f')} | {_f(r['b1'].get('observed_vs_tir'), '.3f')} |" for r in b1]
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
    prov.write(a.out, "dlmeval.report.latency", [f for r in rep["rows"] if r.get("run") for f in prov.run_files(r["run"])])
    print(tables(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
