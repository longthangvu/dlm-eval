"""Accuracy table for the paper: model x task x config, each compiled config against the HF reference.

    python -m dlmeval.report.accuracy --out results/report/<date>_paper_accuracy \\
        --model sdar --config hf=results/sdar/ws/paper_hf --config tir=results/sdar/ws/paper_tir ... \\
        [--model nemotron_diffusion --config ...] [--ref hf] [--tasks gsm8k,math500,...] [--alpha 0.05]

`--model` starts a model's group; the `--config name=run_root` options that follow belong to it. A run
root holds one directory per task, `<task>_<limit|full>` (dlmeval/run/suite.py). `name=@<preset>/<config>` instead
takes each task's run from dlmeval.report.runs.task_runs (new runs and the historical ones configs/history.toml and
the grid name). Per cell:
accuracy (dlmeval/report/gate.py per_doc; gsm8k boxed-aware), Wilson 95% CI, n, the paired exact
McNemar p against the reference config (raw, and Holm-adjusted over every compiled cell), the share
of identical responses, the mean wall time per request, a secondary metric from lm-eval's results,
the artifact's tvm_commit, torch / transformers, and the torch.compile record. Writes
`accuracy.json`, `tables.md` and `provenance.json` (every run's record files).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from dlmeval.report import prov
from dlmeval.report.gate import _gsm8k_records, _results_json, _summary, mcnemar_p, per_doc

TASKS = ("gsm8k", "math500", "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "ifeval")
SECONDARY = {"gsm8k": "exact_match,flexible-extract", "math500": "exact_match,none", "ifeval": "inst_level_loose_acc,none"}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def holm(ps: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def _is_task(name: str, task: str) -> bool:
    # `<task>_<limit|full>`; the suffix has no underscore, so humaneval_* does not pick humaneval_plus_full
    return name.startswith(f"{task}_") and name[len(task) + 1:].replace(".", "").isalnum()


def task_dir(root, task: str) -> Path | None:
    """The run of `task` under a configuration root: the historical layout `<root>/<task>_<limit|full>/`, else the
    completed run id `<root>/<model>.<preset>.<config>.<task>_<n>.<time>.<hex>/` (dlmeval.manifest) covering the most
    documents, the newest among those. A dict root ({task: run dir}, from `resolve_root`) is looked up."""
    if isinstance(root, dict):
        return root.get(task)
    hits = sorted(p for p in root.glob(f"{task}_*") if p.is_dir() and _is_task(p.name, task))
    if hits:  # the most documents (full first); among equals, the first by name
        return sorted(hits, key=lambda p: -_documents(p.name))[0]
    ids = sorted((p for p in root.glob("*.*.*.*.*.*") if p.is_dir() and _is_task(p.name.split(".")[3], task)
                  and (p / "done.json").is_file() and json.loads((p / "done.json").read_text()).get("ok")
                  and not instrumented(p) and not repeated(p)),
                 key=lambda p: (_documents(p.name.split(".")[3]), p.name.split(".")[4]))
    return ids[-1] if ids else None


def repeated(run: Path) -> bool:
    """A protocol repeat (item 13: manifest `repeat` > 0), run in a later session to measure drift. It is never a
    configuration's run here: the first session's run stays the one reported; the repeats are read by path."""
    mf = run / "manifest.json"
    return mf.is_file() and int(json.loads(mf.read_text()).get("repeat", 0) or 0) > 0


def instrumented(run: Path) -> bool:
    """A run made with the runner argument instrumented=1 (prefill timing, dlmeval.run.prefill). Its latency carries
    the instrumentation's syncs, so it is never a configuration's run here; its own report reads it by path."""
    mf = run / "manifest.json"
    if not mf.is_file():
        return False
    from dlmeval.run.runner import flag  # noqa: PLC0415

    args = dict(a.split("=", 1) for a in json.loads(mf.read_text()).get("runner_args", "").split(",") if "=" in a)
    return flag(args.get("instrumented", False))


def _documents(task_n: str) -> float:
    n = task_n.rsplit("_", 1)[-1]
    return float("inf") if n == "full" else float(n) if n.isdigit() else 0.0


def _secondary(task: str, run: Path) -> float | None:
    key = SECONDARY.get(task)
    if not key:
        return None
    for name, m in _results_json(run).get("results", {}).items():
        if key in m:
            return m[key]
    return None


def cell(task: str, run: Path) -> dict:
    d = per_doc(task, run, "boxed")
    k, n = sum(d.values()), len(d)
    s = _summary(run)
    art = s.get("artifact") or {}
    comp = s.get("compile") or {}
    lo, hi = wilson(k, n)
    return {"run": str(run), "n": n, "correct": k, "acc": k / n if n else None, "ci95": [lo, hi],
            "secondary": _secondary(task, run), "secondary_metric": SECONDARY.get(task),
            "mean_request_s": (s["total_elapsed_s"] / s["num_requests"]) if s.get("num_requests") else None,
            "tvm_commit": art.get("tvm_commit"), "artifact_dir": s.get("artifact_dir"),
            "torch": s.get("torch"), "transformers": s.get("transformers"),
            "compile": {k2: comp.get(k2) for k2 in ("name", "dynamo_graphs_compiled", "graph_breaks")} | (
                {"recompile_limit_hits": len(comp.get("recompile_limit_hits") or [])} if comp else {}) if comp else None}


def compare(task: str, run: Path, ref: Path) -> dict:
    a, b = per_doc(task, run, "boxed"), per_doc(task, ref, "boxed")
    ids = sorted(set(a) & set(b), key=int)
    only_run = sum(a[i] and not b[i] for i in ids)
    only_ref = sum(b[i] and not a[i] for i in ids)
    ra, rb = _gsm8k_records(run), _gsm8k_records(ref)
    common = set(ra) & set(rb)
    same = sum(ra[r]["response"] == rb[r]["response"] for r in common)
    return {"paired": len(ids), "ref_n": len(b), "only_run_right": only_run, "only_ref_right": only_ref,
            "mcnemar_p": mcnemar_p(only_run, only_ref), "identical_share": same / len(common) if common else None}


def resolve_root(model: str, root: str):
    """A run root path, or `@<preset>/<config>`: {task: run dir} from dlmeval.report.runs.task_runs."""
    if not root.startswith("@"):
        return Path(root)
    from dlmeval.report import runs  # noqa: PLC0415 (runs imports this module)

    preset, config = root[1:].split("/", 1)
    return runs.task_runs(model, preset, config)


def root_exists(root) -> bool:
    return bool(root) if isinstance(root, dict) else Path(root).is_dir()


def parse_groups(argv_models: list[tuple[str, list[str]]]) -> dict[str, dict]:
    out = {}
    for model, configs in argv_models:
        out[model] = {}
        for c in configs:
            name, root = c.split("=", 1)
            out[model][name] = resolve_root(model, root)
    return out


def build(groups: dict[str, dict[str, Path]], tasks, ref: str, alpha: float) -> dict:
    rows = []
    for model, configs in groups.items():
        if ref not in configs:
            raise SystemExit(f"{model}: no `{ref}` config")
        for task in tasks:
            ref_dir = task_dir(configs[ref], task)
            for name, root in configs.items():
                run = task_dir(root, task)
                row = {"model": model, "task": task, "config": name}
                if run is None:
                    rows.append(row | {"missing": True})
                    continue
                row |= cell(task, run)
                if name != ref and ref_dir is not None:
                    row |= compare(task, run, ref_dir)
                rows.append(row)
    tested = [r for r in rows if "mcnemar_p" in r]
    for r, p in zip(tested, holm([r["mcnemar_p"] for r in tested])):
        r["mcnemar_p_holm"] = p
        r["pass_raw"] = r["mcnemar_p"] > alpha and r["paired"] == r["ref_n"] == r["n"]
        r["pass_holm"] = p > alpha and r["paired"] == r["ref_n"] == r["n"]
    return {"ref": ref, "alpha": alpha, "tasks": list(tasks), "comparisons": len(tested), "rows": rows}


def _fmt(x, nd=1):
    return "–" if x is None else f"{100 * x:.{nd}f}"


def tables(rep: dict) -> str:
    out = [f"# Paper accuracy (reference `{rep['ref']}`, alpha {rep['alpha']}, {rep['comparisons']} comparisons, Holm)", ""]
    models = list(dict.fromkeys(r["model"] for r in rep["rows"]))
    configs = list(dict.fromkeys(r["config"] for r in rep["rows"]))
    out += ["## A. Accuracy, % (95% CI); `*` raw p <= alpha, `**` Holm p <= alpha (McNemar against the reference on the "
            "documents both ran); `†` the run covers only part of the reference's documents (no pass)", "",
            "| model | task | " + " | ".join(configs) + " |", "|---|---|" + "---|" * len(configs)]
    by = {(r["model"], r["task"], r["config"]): r for r in rep["rows"]}
    for m in models:
        for t in rep["tasks"]:
            cells = []
            for c in configs:
                r = by.get((m, t, c), {})
                if not r or r.get("missing"):
                    cells.append("missing")
                    continue
                mark = "" if "mcnemar_p" not in r else (
                    ("**" if r["mcnemar_p_holm"] <= rep["alpha"] else "*" if r["mcnemar_p"] <= rep["alpha"] else "")
                    + ("†" if not r["paired"] == r["ref_n"] == r["n"] else ""))
                cells.append(f"{_fmt(r['acc'])} ({_fmt(r['ci95'][0])}–{_fmt(r['ci95'][1])}){mark}")
            out.append(f"| {m} | {t} | " + " | ".join(cells) + " |")
    out += ["", "## B. Paired comparison against the reference", "",
            "| model | task | config | n | only run right / only ref right | McNemar p | Holm p | identical responses | "
            "mean s/request | secondary |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        if r.get("missing"):
            continue
        if "mcnemar_p" in r:
            out.append(f"| {r['model']} | {r['task']} | {r['config']} | {r['n']} | {r['only_run_right']} / "
                       f"{r['only_ref_right']} | {r['mcnemar_p']:.3g} | {r['mcnemar_p_holm']:.3g} | "
                       f"{_fmt(r['identical_share'])}% | {r['mean_request_s'] or 0:.2f} | {_fmt(r['secondary'])} |")
        else:
            out.append(f"| {r['model']} | {r['task']} | {r['config']} (ref) | {r['n']} | – | – | – | – | "
                       f"{r['mean_request_s'] or 0:.2f} | {_fmt(r['secondary'])} |")
    prov = sorted({(r["model"], r["config"], r.get("tvm_commit"), r.get("artifact_dir"), r.get("torch"),
                    r.get("transformers")) for r in rep["rows"] if not r.get("missing")}, key=str)
    out += ["", "## C. Provenance", "", "| model | config | tvm_commit | artifact | torch | transformers |",
            "|---|---|---|---|---|---|"]
    out += [f"| {' | '.join(str(x) if x else '–' for x in p)} |" for p in prov]
    comp = [r for r in rep["rows"] if r.get("compile")]
    if comp:
        out += ["", "## D. torch.compile record", "", "| model | task | config | graphs | breaks | recompile-limit hits |",
                "|---|---|---|---|---|---|"]
        out += [f"| {r['model']} | {r['task']} | {r['config']} | {r['compile'].get('dynamo_graphs_compiled')} | "
                f"{r['compile'].get('graph_breaks')} | {r['compile'].get('recompile_limit_hits')} |" for r in comp]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    groups, cur, rest = [], None, []
    i = 0
    while i < len(argv):
        if argv[i] == "--model":
            cur = (argv[i + 1], [])
            groups.append(cur)
            i += 2
        elif argv[i] == "--config":
            if cur is None:
                raise SystemExit("--config before --model")
            cur[1].append(argv[i + 1])
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ref", default="hf")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--alpha", type=float, default=0.05)
    a = p.parse_args(rest)
    rep = build(parse_groups(groups), a.tasks.split(","), a.ref, a.alpha)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "accuracy.json").write_text(json.dumps(rep, indent=1) + "\n")
    (a.out / "tables.md").write_text(tables(rep))
    prov.write(a.out, "dlmeval.report.accuracy", [f for r in rep["rows"] if r.get("run") for f in prov.run_files(r["run"])])
    print(tables(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
