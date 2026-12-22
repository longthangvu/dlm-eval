"""The evaluation report of the configuration selector over the measured grids.

    python -m dlmeval.select.evaluate [--hosts ws orin m4] [--logs <dir>] --out <new dir>

Analysis only: it reads the measured grids, the frozen choices and the frozen inputs, and runs no model code. Choices come
from the calibration freeze (data/selector/freeze.json; modes cost, argmax_g, gpu_only, host_width and fixed:tir). The
frozen selector is run once more only to list its screens, and must reproduce that table.

  - Grids: the historical results (DLMEVAL_HISTORY): <m>/ws/p{6,7}_* and <h>/<m>/<h>/p{6,7}_*, one run per
    (configuration, task) of 50 documents.
  - Splits: `calibration` = gsm8k, humaneval; `heldout` = math500, mbpp, mbpp_plus, ifeval (the headline,
    fixed by the calibration protocol); `heldout3` = the same without mbpp_plus.
  - Latency: request ids 1..49 of each task (request 0, the warm-up, is dropped); pairs are by request, and intervals are
    95% paired bootstraps. c0 = the choice of `fixed:tir`. net = 1 - T / T(c0).
  - Regret: T(choice) / T(best) - 1, best = the fastest gate-passing configuration of that split. The best is picked on the
    data it is scored on, so noise makes regret larger, never smaller.
  - Harmful: slower than c0 on a task. `_ci`: the interval excludes 0.
  - Gate: one-sided exact McNemar loss against c0 on the same 50 docs of each task, alpha 0.05 (gsm8k: `boxed` scorer).
  - Same output: only the requests whose output equals c0's; not a random sample (short outputs are over-represented).
  - Predictions: the frozen estimator on the calibration requests. Held-out workloads are never replayed, so on held-out
    tasks only the net can be compared.

  - Cost of selecting (section 6): only with --logs, the development step logs that timed the exports and benches;
    dlmeval.report.config_cost reports the cost from the run records instead.

Writes eval.json (everything), numbers.json ({key: {value, unit, source}}), report.md and per_doc.json (a cache of the
per-document scores; delete it to score again).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import random
import re

from dlmeval import paths as PATHS
from dlmeval import presets
from dlmeval.select import configure as C
from dlmeval.select import estimate as E

HOSTS = ("ws", "orin", "m4")
KEYS = {"sdar": ("sdar", "sdar_nofold"), "nemotron_diffusion": ("nemotron_diffusion",), "fast_dllm_v2": ("fast_dllm_v2",)}
NICE = {"sdar": "SDAR", "nemotron_diffusion": "Nemotron", "fast_dllm_v2": "Fast-dLLM v2"}
SPLITS = {"calibration": ("gsm8k", "humaneval"), "heldout": ("math500", "mbpp", "mbpp_plus", "ifeval"),
          "heldout3": ("math500", "mbpp", "ifeval")}
TASKS = SPLITS["calibration"] + SPLITS["heldout"]
FULL_TASKS = ("gsm8k", "math500", "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "ifeval")
MODES = ("cost", "argmax_g", "gpu_only", "host_width", "fixed:tir")
PEAK = {"ws": "device_used_delta_peak_gib", "orin": "device_used_peak_gib", "m4": "mps_driver_allocated_peak_gib"}
NAME = re.compile(r"p[67]_(?P<key>.+?)_(?P<b>tw|ng|pl)_d(?P<d>\d)(?:_(?P<g>[a-z0-9_+-]+))?$")
BUILD = {"tw": "twin", "ng": "ng", "pl": "plain"}


# --- pure functions (tests/test_select_evaluate.py) ------------------------------------------------------------------
def parse_run(name: str, model: str) -> dict | None:
    """A grid run's configuration; None for another model's run and for repeats."""
    m = NAME.match(name)
    if not m or m["key"] not in KEYS[model] or (m["g"] or "").endswith(("rep", "rep7")):
        return None
    g = () if m["g"] in (None, "none") else tuple(m["g"].split("-"))
    return {"fold": model == "sdar" and m["key"] == "sdar", "d": int(m["d"]), "graphs": g, "build": BUILD[m["b"]]}


def load_freeze(data: pathlib.Path | None = None) -> tuple[dt.datetime, dict]:
    """(acceptance time, {(host, model): {mode: label}}) of the calibration freeze."""
    fz = json.loads(((data or PATHS.REPO / "data" / "selector") / "freeze.json").read_text(encoding="utf-8"))
    return (dt.datetime.fromisoformat(fz["accepted_at"]),
            {(h, m): dict(c) for h, ms in fz["choices"].items() for m, c in ms.items()})


def mean(x) -> float:
    x = list(x)
    return sum(x) / len(x)


def paired(a: dict, b: dict, n: int = 2000, seed: int = 0) -> dict:
    """mean(a) / mean(b) - 1 over the common requests, with its 95% paired-bootstrap interval."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"delta": None, "ci": [None, None], "n": 0}
    rng, v = random.Random(seed), []
    for _ in range(n):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        v.append(sum(a[i] for i in s) / sum(b[i] for i in s) - 1)
    v.sort()
    return {"delta": sum(a[i] for i in ids) / sum(b[i] for i in ids) - 1, "ci": [v[int(0.025 * n)], v[int(0.975 * n)]],
            "n": len(ids)}


def neg(p: dict) -> dict:
    """A latency change as a net reduction."""
    if p["delta"] is None:
        return {"net": None, "ci": [None, None], "n": 0}
    return {"net": -p["delta"], "ci": [-p["ci"][1], -p["ci"][0]], "n": p["n"]}


def restrict(per: dict, tasks) -> dict:
    return {k: v for k, v in per.items() if k[0] in tasks}


def score_modes(cells: dict, choices: dict, tasks, gate_pass: dict) -> dict:
    """One (model, host, split). cells: {label: {(task, id): ms}}; choices: {mode: label}; gate_pass: {label: bool}.
    The best is the fastest gate-passing configuration."""
    lat = {c: restrict(p, tasks) for c, p in cells.items()}
    T = {c: mean(p.values()) for c, p in lat.items()}
    c0 = choices["fixed:tir"]
    best = min((c for c in T if gate_pass[c]), key=T.get)
    out = {"c0": c0, "c0_ms": T[c0], "best": best, "best_ms": T[best], "modes": {}}
    for mode, c in choices.items():
        if c not in T:
            out["modes"][mode] = {"config": c, "measured": False}
            continue
        per_task = {t: paired(restrict(lat[c], (t,)), restrict(lat[c0], (t,))) for t in tasks}
        r = paired(lat[c], lat[best])
        out["modes"][mode] = {
            "config": c, "measured": True, "T_ms": T[c], **neg(paired(lat[c], lat[c0])), "regret": r["delta"],
            "regret_ci": r["ci"], "gate_pass": gate_pass[c], "task_net": {t: -v["delta"] for t, v in per_task.items()},
            "harmful": [t for t, v in per_task.items() if v["delta"] > 0],
            "harmful_ci": [t for t, v in per_task.items() if v["ci"][0] > 0]}
    return out


def summarize(scores: list[dict], modes=MODES) -> dict:
    """Over pairs of one split, per mode."""
    out = {}
    for m in modes:
        s = [x["modes"][m] for x in scores if x["modes"].get(m, {}).get("measured")]
        if s:
            out[m] = {"pairs": len(s), "mean_net": mean(x["net"] for x in s), "mean_regret": mean(x["regret"] for x in s),
                      "max_regret": max(x["regret"] for x in s), "harmful": sum(len(x["harmful"]) for x in s),
                      "harmful_ci": sum(len(x["harmful_ci"]) for x in s), "cells": sum(len(x["task_net"]) for x in s)}
    return out


def step_seconds(text: str) -> dict:
    """{step: wall seconds} from `=== <step> [start] <ISO>` / `=== <step> exit <rc> <ISO>` markers. A failed step raises."""
    start, out = {}, {}
    for line in text.splitlines():
        m = re.match(r"\s*=== (\S+)(?: (start|exit (\d+)))? (\d{4}-\d\d-\d\dT[\d:]+[+-][\d:]+)\s*$", line)
        if not m:
            continue
        t = dt.datetime.fromisoformat(m[4])
        if m[3] is None:
            start[m[1]] = t
        elif m[3] != "0":
            raise ValueError(f"evaluate: step {m[1]} exited {m[3]}")
        elif m[1] in start:
            out[m[1]] = out.get(m[1], 0.0) + (t - start.pop(m[1])).total_seconds()
    return out


def mcnemar(a: dict, b: dict) -> dict:
    """Documents both runs scored: accuracies, lost (b right, a wrong), gained, and C.one_sided's loss test of a against b."""
    ids = set(a) & set(b)
    g, l_ = sum(a[i] and not b[i] for i in ids), sum(b[i] and not a[i] for i in ids)
    r = C.one_sided({"only_run_right": g, "only_ref_right": l_, "compared": len(ids)})
    return {"acc": mean(a[i] for i in ids), "acc_ref": mean(b[i] for i in ids), "docs": len(ids), "lost": l_, "gained": g,
            "p_loss": r["p_loss"], "pass": r["pass"]}


# --- loading ---------------------------------------------------------------------------------------------------------
def history() -> pathlib.Path:
    h = PATHS.history()
    if h is None:
        raise SystemExit("evaluate: set DLMEVAL_HISTORY to the historical results directory")
    return h


def base_dir(host: str, model: str) -> pathlib.Path:
    return history() / (f"{model}/{host}" if host == "ws" else f"{host}/{model}/{host}")


def load_grid(host: str, model: str, at: dt.datetime) -> dict:
    """{label: cell}. A task's run may sit in p6_* or p7_*; held-out runs must have started after the freeze.
    Configurations with calibration runs only (other graph sets) are not part of the grid."""
    out: dict = {}
    for p in sorted(base_dir(host, model).glob("p[67]_*")):
        c = parse_run(p.name, model)
        if c is None:
            continue
        cell = out.setdefault(C.label(c), {"config": c, "ms": {}, "out": {}, "tokens": {}, "keys": {}, "runs": {}, "peaks": [],
                                           "wall_s": {}})
        for t in TASKS:
            d = p / f"{t}_50"
            if not (d / "lm_eval_summary.json").exists():
                continue
            s = json.loads((d / "lm_eval_summary.json").read_text(encoding="utf-8"))
            if t in SPLITS["heldout"] and dt.datetime.fromisoformat(s["run_started_at"]) <= at:
                raise ValueError(f"evaluate: held-out run {d} started before the freeze")
            if t in cell["runs"]:
                raise ValueError(f"evaluate: {t} of {p.name} measured twice ({cell['runs'][t]})")
            rows = [json.loads(x) for x in (d / "lm_eval_requests.jsonl").read_text(encoding="utf-8").splitlines()]
            if len(rows) != 50:
                raise ValueError(f"evaluate: {d} has {len(rows)} requests")
            cell["runs"][t] = str(d.relative_to(history()))
            cell["peaks"].append(s["memory"].get(PEAK[host]))
            cell["wall_s"][t] = s["total_elapsed_s"] + (s.get("load_latency_s") or 0.0)
            for r in rows:
                i = int(r["request_id"])
                cell["out"][t, i] = (r["prompt"], r["response"], r["generated_tokens"])
                if i:
                    cell["ms"][t, i] = 1e3 * r["latency_s"]
                    cell["tokens"][t, i] = r["generated_tokens"]
                    cell["keys"][t, i] = (r.get("backend_metrics") or {}).get("bare_keys", {})
    out = {k: v for k, v in out.items() if set(v["runs"]) - set(SPLITS["calibration"])}  # calibration-only graph sets
    bad = {k: sorted(set(TASKS) - set(v["runs"])) for k, v in out.items() if set(TASKS) - set(v["runs"])}
    if bad:
        raise ValueError(f"evaluate: {host} {model}: incomplete cells {bad}")
    return out


class Scores:
    """Per-document correctness, cached in <out>/per_doc.json."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def get(self, task: str, run: str) -> dict:
        if run not in self.d:
            from dlmeval.report.gate import per_doc  # noqa: PLC0415

            self.d[run] = {k: int(v) for k, v in per_doc(task, history() / run, "boxed").items()}
        return self.d[run]

    def save(self):
        self.path.write_text(json.dumps(self.d) + "\n", encoding="utf-8")


def predictions(sp: C.Space, cells: dict) -> dict:
    """Per configuration, the frozen estimator on the calibration requests ids 1..49 of each task."""
    out = {}
    for lab, cell in cells.items():
        c, per, parts = cell["config"], [], {}
        for t in SPLITS["calibration"]:
            w = E.subset(E.pick(sp.reps[c["fold"]], c["d"], [f"/{t}_2048"]), list(range(1, 50)))
            e = E.estimate(w, sp.profile(c["fold"], c["build"]), graphs=c["graphs"], nograph=c["build"] == "ng",
                           key_period=sp.kp)
            per += e["per_request_ms"]
            for k, v in e["parts_ms"].items():
                parts[k] = parts.get(k, 0.0) + v / len(SPLITS["calibration"])
        p = sp.predict(c)
        out[lab] = {"T_ms": mean(per), "parts_ms": parts, "forwards": p["forwards_per_request"], "sigma": p["sigma"],
                    "memory": p["memory"]}
    return out


# --- evaluation ------------------------------------------------------------------------------------------------------
def evaluate_pair(host: str, model: str, choices: dict, at: dt.datetime, scores: Scores) -> dict:
    cells = load_grid(host, model, at)
    sp, _ = C.load_space(model, host)
    c0 = choices["fixed:tir"]
    if C.label(sp.tir()) != c0:
        raise ValueError(f"evaluate: {host} {model}: c0 {C.label(sp.tir())} is not the frozen {c0}")
    for mode, lab in choices.items():
        if (now := C.label(sp.select(mode)[0])) != lab:
            raise ValueError(f"evaluate: {host} {model} {mode}: the selector gives {now}, the freeze has {lab}")
    screens = [x for x in sp.screens if x["screen"] != "structural_kind"]  # G = {} is fixed: the kind screen is moot
    pred = predictions(sp, cells)
    configs = {}
    for lab, cell in cells.items():
        ref = cells[c0]
        q = {t: mcnemar(scores.get(t, cell["runs"][t]), scores.get(t, ref["runs"][t])) for t in TASKS}
        eq = {i for i in cell["ms"] if i[0] in SPLITS["heldout"] and cell["out"][i] == ref["out"][i]}
        graphs = cell["config"]["graphs"]
        peaks = [p for p in cell["peaks"] if p is not None]
        split = {}
        for s, tasks in SPLITS.items():
            ms, tok = restrict(cell["ms"], tasks), restrict(cell["tokens"], tasks)
            split[s] = {"T_ms": mean(ms.values()), **neg(paired(ms, restrict(ref["ms"], tasks))),
                        "tok_s": 1e3 * sum(tok.values()) / sum(ms.values()), "tokens": mean(tok.values()),
                        "captures": mean(sum(cell["keys"][i].get(k, {}).get("K", 0) for k in graphs) for i in ms),
                        "task_ms": {t: mean(restrict(ms, (t,)).values()) for t in tasks}}
        configs[lab] = {
            "config": {**cell["config"], "graphs": list(graphs)}, "splits": split, "quality": q,
            "gate_pass": all(v["pass"] for v in q.values()), "peak_gib": max(peaks) if peaks else None,
            "same_output": neg(paired({i: cell["ms"][i] for i in eq}, {i: ref["ms"][i] for i in eq})),
            "pred": {**pred[lab], "net": 1 - pred[lab]["T_ms"] / pred[c0]["T_ms"]},
            "grid_s": {s: sum(cell["wall_s"][t] for t in SPLITS[s]) for s in ("calibration", "heldout")}}
    gp = {k: v["gate_pass"] for k, v in configs.items()}
    ms = {k: v["ms"] for k, v in cells.items()}
    res = {"host": host, "model": model, "c0": c0, "choices": choices, "configs": configs, "screens": screens,
           "splits": {s: score_modes(ms, choices, tasks, gp) for s, tasks in SPLITS.items()}}
    res["interactions"] = interactions(res, ms)
    res["borrowed_cells"] = ms  # dropped before writing
    return res


WHY = {"argmax_g": "fewest forwards: ignores that wider ones cost more"}


def why(mode: str, a: dict, b: dict) -> str:
    """What separates choice b from cost's choice a."""
    if (a["fold"], a["d"]) != (b["fold"], b["d"]):
        return WHY.get(mode, "another width")
    if tuple(a["graphs"]) != tuple(b["graphs"]):
        return "same width, captures the default graphs"
    return f"same width, {b['build']} build: " + ("no graph mode" if b["build"] == "ng" else "the mode has no no-graph candidate")


def interactions(res: dict, ms: dict) -> list[dict]:
    """Where a mode's choice differs from cost's: the predicted difference by term and the measured one."""
    out, a = [], res["choices"]["cost"]
    for mode in MODES:
        b = res["choices"][mode]
        if mode in ("cost", "fixed:tir") or b == a or b not in ms:
            continue
        pa, pb = res["configs"][a]["pred"], res["configs"][b]["pred"]
        terms = {k: pb["parts_ms"][k] - pa["parts_ms"][k] for k in pa["parts_ms"]}
        m = paired(restrict(ms[b], SPLITS["heldout"]), restrict(ms[a], SPLITS["heldout"]))
        out.append({"mode": mode, "cost": a, "other": b, "why": why(mode, res["configs"][a]["config"], res["configs"][b]["config"]), "terms_ms": terms,
                    "largest": max(terms, key=lambda k: abs(terms[k])), "forwards": [pa["forwards"], pb["forwards"]],
                    "pred_delta": pb["T_ms"] / pa["T_ms"] - 1, "heldout_delta": m["delta"], "heldout_ci": m["ci"]})
    return out


def borrowed(pairs: list[dict]) -> list[dict]:
    """The (fold, d) that cost picks on one host, run on another host's graph-mode (or plain) build with G = {}."""
    by, out = {(p["host"], p["model"]): p for p in pairs}, []
    for (h, m), p in by.items():
        for h2 in HOSTS:
            if h2 == h or (h2, m) not in by:
                continue
            src = by[h2, m]["configs"][by[h2, m]["choices"]["cost"]]["config"]
            lab = C.label({**src, "graphs": (), "build": "plain" if h == "m4" else "twin"})
            own = p["choices"]["cost"]
            cell = p["borrowed_cells"].get(lab)
            e = {"model": m, "host": h, "from": h2, "config": lab, "measured": cell is not None}
            if cell is not None:
                a, b = restrict(cell, SPLITS["heldout"]), restrict(p["borrowed_cells"][own], SPLITS["heldout"])
                x = paired(a, b)
                e.update(slower=x["delta"], ci=x["ci"],
                         net=-paired(a, restrict(p["borrowed_cells"][p["c0"]], SPLITS["heldout"]))["delta"])
            out.append(e)
    return out


def prediction_error(pairs: list[dict]) -> list[dict]:
    out = []
    for p in pairs:
        rows = {k: v for k, v in p["configs"].items() if k != p["c0"]}
        T = [v["pred"]["T_ms"] / v["splits"]["calibration"]["T_ms"] - 1 for v in p["configs"].values()]
        e = {"host": p["host"], "model": p["model"], "configs": len(rows),
             "T_calibration": {"mean_abs": mean(map(abs, T)), "min": min(T), "max": max(T)}}
        for s in SPLITS:
            d = [v["pred"]["net"] - v["splits"][s]["net"] for v in rows.values()]
            e[f"net_{s}"] = {"mean_abs": mean(map(abs, d)), "min": min(d), "max": max(d)}
        d = [v["pred"]["memory"]["total_gib"] - v["peak_gib"] for v in p["configs"].values()
             if v["pred"]["memory"]["total_gib"] and v["peak_gib"]]
        e["memory_gib"] = {"mean_abs": mean(map(abs, d)), "min": min(d), "max": max(d)} if d else None
        out.append(e)
    return out


def full_accuracy(scores: Scores) -> list[dict]:
    """ws, the full task sets (historical): the paper's `sys` rows (cost's fold and width, default graphs) against its tir
    rows and HF."""
    out = []
    for m in KEYS:
        for t in FULL_TASKS:
            r = {x: f"{m}/ws/paper_{x}/{t}_full" for x in ("sys", "tir", "hf")}
            if not all((history() / v / "lm_eval_summary.json").exists() for v in r.values()):
                continue
            s = {x: scores.get(t, v) for x, v in r.items()}
            out.append({"model": m, "task": t, "vs_tir": mcnemar(s["sys"], s["tir"]), "vs_hf": mcnemar(s["sys"], s["hf"]),
                        "two_sided_p": two_sided(s["sys"], s["tir"]), "two_sided_p_hf": two_sided(s["sys"], s["hf"]),
                        "runs": r})
    return out


def pooled_quality(rows: list[dict]) -> list[dict]:
    """Lost and gained over the tasks with distinct documents (humaneval_plus repeats humaneval's generations)."""
    from dlmeval.report.gate import mcnemar_p  # noqa: PLC0415

    out = []
    for m in KEYS:
        for ref in ("vs_tir", "vs_hf"):
            q = [x[ref] for x in rows if x["model"] == m and x["task"] != "humaneval_plus"]
            if q:
                l_, g = sum(x["lost"] for x in q), sum(x["gained"] for x in q)
                out.append({"model": m, "ref": ref, "docs": sum(x["docs"] for x in q), "lost": l_, "gained": g,
                            "two_sided_p": mcnemar_p(g, l_)})
    return out


def two_sided(a: dict, b: dict) -> float:
    from dlmeval.report.gate import mcnemar_p  # noqa: PLC0415

    ids = set(a) & set(b)
    return mcnemar_p(sum(a[i] and not b[i] for i in ids), sum(b[i] and not a[i] for i in ids))


def costs(pairs: list[dict], ROOT: pathlib.Path) -> dict:
    """Wall seconds of the selector's inputs per host, from the development step logs under ROOT (the directory that
    holds logs/); None where a step was not timed."""
    def steps(*paths):
        out: dict = {}
        for p in paths:
            for k, v in step_seconds((ROOT / p).read_text(encoding="utf-8")).items():
                out[k] = out.get(k, 0.0) + v
        return out

    L = "logs/costmodel"
    ex = steps(f"{L}/p2_exports.log")
    tr = steps(f"{L}/p3_all.log")
    rp = steps(f"{L}/p8_replay_time.log")
    end = [dt.datetime.fromisoformat(re.findall(r"=== all done (\S+)", (ROOT / p).read_text(encoding="utf-8"))[-1])
           for p in (f"{L}/p2_exports.log", f"{L}/p2_bench.log")]
    logs = [f"logs/orin/costmodel/orin_p2_{k}.log" for k in ("fast_dllm_v2", "sdar", "sdar_nofold", "nemotron_diffusion")]
    o = steps(*logs)
    pick = lambda d, *pre: sum(v for k, v in d.items() if k.startswith(pre))  # noqa: E731
    pol = (ROOT / "logs/m4/costmodel/m4_policy.log").read_text(encoding="utf-8")
    t = [dt.datetime.fromisoformat(re.search(rf"\[profile\] {w} (\S+)", pol)[1]) for w in ("start", "finished")]
    tune = {}
    for p in pairs:
        prof = json.loads((PATHS.REPO / f"data/selector/{p['host']}/{p['model']}.json").read_text(encoding="utf-8"))
        tune[p["host"], p["model"]] = max((a.get("db_tune_s") or 0 for a in prof["compile"]["artifacts"]), default=0)
    out = {"shared": {"traces_hf_s": sum(v for k, v in tr.items() if k.endswith("_hf")),
                      "traces_compiled_s": sum(v for k, v in tr.items() if not k.endswith("_hf")),
                      "replay_s": sum(rp.values()), "source": [f"{L}/p3_all.log", f"{L}/p8_replay_time.log"]},
           "ws": {"exports_s": sum(ex.values()), "benches_s": (end[1] - end[0]).total_seconds(),
                  "source": [f"{L}/p2_exports.log", f"{L}/p2_bench.log"],
                  "note": "benches: the whole bench script, from the end of the exports (graph, kind, host and policy)"},
           "orin": {"exports_s": pick(o, "export_"), "benches_s": pick(o, "kinds_", "graph_", "hostcount_", "policy_"),
                    "kinds_s": pick(o, "kinds_"), "graph_s": pick(o, "graph_"), "hostcount_s": pick(o, "hostcount_"),
                    "policy_s": pick(o, "policy_"), "source": logs},
           "m4": {"exports_s": None, "benches_s": None, "nemotron_g1_export_s": float(re.search(
                      r"([\d.]+) real", (ROOT / "logs/m4/costmodel/m4_export_nemotron_g1.log").read_text(encoding="utf-8"))[1]), "policy_s": (t[1] - t[0]).total_seconds(),
                  "source": ["logs/m4/costmodel/m4_policy.log", "logs/m4/costmodel/m4_export_nemotron_g1.log"],
                  "note": "the kind benches were not timed; the g3 exports predate this plan"}}
    for h in HOSTS:
        ps = [p for p in pairs if p["host"] == h]
        if ps:
            out[h]["tuning_s"] = {p["model"]: tune[h, p["model"]] for p in ps}
            out[h]["grid_calibration_s"] = sum(c["grid_s"]["calibration"] for p in ps for c in p["configs"].values())
            out[h]["grid_heldout_s"] = sum(c["grid_s"]["heldout"] for p in ps for c in p["configs"].values())
            out[h]["grid_configs"] = sum(len(p["configs"]) for p in ps)
    out["selected_width_export"] = [  # measured once by hand on the device (development validation notes)
        {"host": "orin", "model": "nemotron_diffusion", "wall_s": [268.6, 334.4], "relax_s": [54.4, 72.4],
         "new_tasks": [31, 63], "source": "orin calibration validation"},
        {"host": "m4", "model": "fast_dllm_v2", "wall_s": [57, 92], "relax_s": [12.5, 20.3], "new_tasks": [64, 124],
         "source": "cross-host calibration validation"}]
    return out


# --- report ----------------------------------------------------------------------------------------------------------
def pc(x, s="+.1%"):
    """None as a dash; -0.0 and values that round to it as 0."""
    return "-" if x is None else re.sub(r"^[+-](0(?:\.0+)?%?)$", r"\1", format(x, s))


def over(peak, m: dict) -> str:
    if peak is None:
        return "-"
    if m["budget_gib"] and peak > m["budget_gib"]:
        return "OVER BUDGET"
    return f"over by {peak - m['total_gib']:.2f}" if m["total_gib"] and peak > m["total_gib"] else "within"


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def render(ev: dict) -> str:
    P, md = ev["pairs"], ["# Evaluation of the hardware-aware configuration selector", "",
                          f"tvm_commit: `{ev['tvm_commit']}`. Freeze accepted {ev['freeze_at']}. Written by "
                          "`dlmeval/select/evaluate.py`; its docstring defines every term.", ""]
    md += ["## 1. Selector modes over the nine (model, host) pairs", ""]
    for s in SPLITS:
        md += [f"**{s}** ({', '.join(SPLITS[s])})", ""]
        md += table(["mode", "mean net", "mean regret", "max regret", "harmful tasks", "beyond the CI"],
                    [[f"`{m}`", pc(v["mean_net"]), pc(v["mean_regret"], ".2%"), pc(v["max_regret"], ".2%"),
                      f"{v['harmful']} of {v['cells']}", v["harmful_ci"]] for m, v in ev["summary"][s].items()])
    md += ["## 2. Per pair and mode", ""]
    for s in ("heldout", "calibration"):
        rows = []
        for p in P:
            for m, v in p["splits"][s]["modes"].items():
                rows.append([p["host"], NICE[p["model"]], f"`{m}`", v["config"],
                             f"{pc(v['net'])} [{pc(v['ci'][0])}, {pc(v['ci'][1])}]",
                             f"{pc(v['regret'], '.2%')} [{pc(v['regret_ci'][0])}, {pc(v['regret_ci'][1])}]",
                             ", ".join(t + ("*" if t in v["harmful_ci"] else "") for t in v["harmful"]) or "none"])
        md += [f"**{s}** (* beyond the CI)", ""]
        md += table(["host", "model", "mode", "choice", "net", "regret", "harmful"], rows)
    md += ["## 3. Latency and throughput, held-out", "",
           "Throughput: generated tokens over request latency. It also moves with the output length.", ""]
    rows = []
    for p in P:
        s = p["splits"]["heldout"]
        picks = (("c0", p["c0"]), ("selected", p["choices"]["cost"]), ("best", s["best"]))
        for who, c in picks:
            x, so = p["configs"][c]["splits"]["heldout"], p["configs"][c]["same_output"]
            rows.append([p["host"], NICE[p["model"]], who, c, f"{x['T_ms']:.0f}", f"{x['tok_s']:.1f}", f"{x['tokens']:.0f}",
                         pc(x["net"]), f"{pc(so['net'])} ({so['n']})"])
    md += table(["host", "model", "", "configuration", "ms/request", "tokens/s", "tokens/request", "net",
                 "net, same output (n of 196)"], rows)
    md += ["## 4. Prediction error", "", "Predicted minus measured: mean absolute error and range. Net errors are in percentage points, without c0.", ""]
    f3 = lambda e, s: f"{e['mean_abs']:{s[1:]}} ({e['min']:{s}} to {e['max']:{s}})"  # noqa: E731
    md += table(["host", "model", "latency, calibration", "net, calibration", "net, held-out", "peak memory GiB"],
                [[e["host"], NICE[e["model"]], f3(e["T_calibration"], "+.1%"), f3(e["net_calibration"], "+.1%"),
                  f3(e["net_heldout"], "+.1%"), f3(e["memory_gib"], "+.2f") if e["memory_gib"] else "-"]
                 for e in ev["prediction_error"]])
    md += ["## 5. Memory and graph captures", "",
           "Peak: the largest over six tasks. orin counts the whole unified memory, page cache and OS included. M-hat uses the "
           "structural key count for graph sets, but it is an estimate, not a bound. `over` marks a measured peak above M-hat, and OVER "
           "BUDGET one above the host's budget. Captures: whole-call graphs recorded per held-out request.",
           ""]
    rows = []
    for p in P:
        for lab, c in sorted(p["configs"].items(), key=lambda kv: kv[1]["splits"]["heldout"]["T_ms"]):
            m = c["pred"]["memory"]
            rows.append([p["host"], NICE[p["model"]], lab, "-" if c["peak_gib"] is None else f"{c['peak_gib']:.2f}",
                         "-" if m["total_gib"] is None else f"{m['total_gib']:.2f}", m["budget_gib"] or "-",
                         "INFEASIBLE" if m["feasible"] is False else "yes",
                         over(c["peak_gib"], m), f"{c['splits']['heldout']['captures']:.1f}"])
    md += table(["host", "model", "configuration", "peak GiB", "M-hat GiB", "budget", "predicted feasible", "measured",
                 "captures/request"], rows)
    if ev["costs"] is not None:
        md += ["## 6. Cost of selecting", ""]
        co, h_ = ev["costs"], lambda x: "not timed" if x is None else f"{x / 3600:.2f}"
        md += table(["host", "exports h", "benches and profiles h", "calibration grid h (configurations)", "held-out grid h",
                     "kernel tuning h (any configuration needs it)"],
                    [[h, h_(co[h]["exports_s"]), h_(co[h]["benches_s"]) + (
                        f"; policy profile {h_(co[h]['policy_s'])}" if h == "m4" else ""),
                      f"{h_(co[h]['grid_calibration_s'])} ({co[h]['grid_configs']})", h_(co[h]["grid_heldout_s"]),
                      ", ".join(f"{NICE[m]} {h_(v)}" for m, v in co[h]["tuning_s"].items())] for h in ev["hosts"]])
        sh = co["shared"]
        md += [f"Once for all hosts, on ws: HF traces {sh['traces_hf_s'] / 60:.1f} min, compiled traces (for sigma only) "
               f"{sh['traces_compiled_s'] / 60:.1f} min, replay {sh['replay_s'] / 60:.1f} min.", "",
               *([f"m4: {co['m4']['note']}. Nemotron's guesses = 1 build was exported for it, "
                  f"{h_(co['m4']['nemotron_g1_export_s'])} h with the kernel selection.", ""] if "m4" in ev["hosts"] else []),
               "Exporting only the selected width, against guesses = 3:", ""]
        md += table(["host", "model", "export wall s", "Relax compile s", "static tasks new to the tuning database"],
                    [[x["host"], NICE[x["model"]], *(f"{x[k][0]} / {x[k][1]} ({x[k][0] / x[k][1]:.2f})"
                                                     for k in ("wall_s", "relax_s", "new_tasks"))]
                     for x in co["selected_width_export"]])
    md += ["## 7. Generation quality", "", "50 documents per task, lost / gained against c0. The gate has little power at this size.",
           ""]
    rows = []
    for p in P:
        seen = set()
        for lab, c in p["configs"].items():
            k = (c["config"]["fold"], c["config"]["d"])
            if k in seen:
                continue
            seen.add(k)
            same = [x for x in p["configs"].values() if (x["config"]["fold"], x["config"]["d"]) == k]
            q = c["quality"]
            rows.append([p["host"], NICE[p["model"]], f"fold={int(k[0])} d={k[1]}",
                         *(f"{q[t]['acc']:.0%} ({q[t]['lost']}/{q[t]['gained']})" for t in TASKS),
                         f"{min(v['p_loss'] for x in same for v in x['quality'].values()):.3f}",
                         "pass" if all(x["gate_pass"] for x in same) else "FAIL"])
    md += table(["host", "model", "", *TASKS, "smallest p", "gate"], rows)
    md += ["Full task sets on ws: the paper's `sys` rows (the selected fold and width, default graphs) against `tir` and HF.", ""]
    md += table(["model", "task", "docs", "sys", "tir", "HF", "lost / gained vs tir", "two-sided p vs tir",
                 "one-sided loss p vs tir", "two-sided p vs HF"],
                [[NICE[x["model"]], x["task"], x["vs_tir"]["docs"], f"{x['vs_tir']['acc']:.1%}", f"{x['vs_tir']['acc_ref']:.1%}",
                  f"{x['vs_hf']['acc_ref']:.1%}", f"{x['vs_tir']['lost']} / {x['vs_tir']['gained']}", f"{x['two_sided_p']:.3f}",
                  f"{x['vs_tir']['p_loss']:.3f}", f"{x['two_sided_p_hf']:.3f}"] for x in ev["full_accuracy"]])
    md += ["Pooled over the six tasks with distinct generations (without humaneval_plus):", ""]
    md += table(["model", "against", "docs", "lost / gained", "two-sided p"],
                [[NICE[x["model"]], x["ref"][3:], x["docs"], f"{x['lost']} / {x['gained']}", f"{x['two_sided_p']:.3f}"]
                 for x in ev["pooled_quality"]])
    md += ["## 8. Where the optimizations interact", "",
           "Each row: a mode that chose differently from `cost`. Terms: predicted ms per calibration request, the other choice minus "
           "cost's.", ""]
    md += table(["host", "model", "mode", "cost's choice", "its choice", "why", "forwards/request", "prefill", "device",
                 "policy", "host", "graph", "predicted slower", "held-out slower"],
                [[p["host"], NICE[p["model"]], f"`{x['mode']}`", x["cost"], x["other"], x["why"],
                  f"{x['forwards'][0]:.1f} to {x['forwards'][1]:.1f}",
                  *(f"{x['terms_ms'][k]:+.0f}" for k in ("prefill", "device", "policy", "host", "graph")),
                  pc(x["pred_delta"]), f"{pc(x['heldout_delta'])} [{pc(x['heldout_ci'][0])}, {pc(x['heldout_ci'][1])}]"]
                 for p in P for x in p["interactions"]])
    md += ["Another host's selected fold and width, against the host's own choice (held-out):", ""]
    md += table(["model", "run on", "chosen on", "configuration", "slower than own choice", "net against c0"],
                [[NICE[x["model"]], x["host"], x["from"], x["config"],
                  f"{pc(x['slower'])} [{pc(x['ci'][0])}, {pc(x['ci'][1])}]" if x["measured"] else "not measured",
                  pc(x.get("net"))] for x in ev["borrowed"]])
    md += ["Screens that removed a configuration before any objective saw it:", ""]
    md += table(["host", "model", "screen", "what", "reason"],
                [[p["host"], NICE[p["model"]], x["screen"],
                  x.get("config") or f"fold={int(x['fold'])} " + (f"d={x['d']}" if "d" in x else f"kind={x['kind']}"),
                  x["reason"]] for p in P for x in p["screens"]])
    return "\n".join(md)


def numbers(ev: dict, src: str) -> dict:
    """The flat list the paper cites from."""
    n: dict = {}

    def put(key, value, unit, source=src):
        n[key] = {"value": value, "unit": unit, "source": source}

    for s, modes in ev["summary"].items():
        for m, v in modes.items():
            for k in ("mean_net", "mean_regret", "max_regret", "harmful", "harmful_ci", "cells"):
                put(f"{s}.{m}.{k}", v[k], "count" if k in ("harmful", "harmful_ci", "cells") else "fraction")
    for p in ev["pairs"]:
        pre = f"{p['host']}.{p['model']}"
        for s in SPLITS:
            v = p["splits"][s]["modes"]["cost"]
            put(f"{pre}.{s}.net", v["net"], "fraction")
            put(f"{pre}.{s}.net_ci", v["ci"], "fraction")
            put(f"{pre}.{s}.regret", v["regret"], "fraction")
        for who, c in (("c0", p["c0"]), ("selected", p["choices"]["cost"])):
            x = p["configs"][c]
            put(f"{pre}.{who}.config", c, "label")
            put(f"{pre}.{who}.heldout_ms", x["splits"]["heldout"]["T_ms"], "ms")
            put(f"{pre}.{who}.heldout_tok_s", x["splits"]["heldout"]["tok_s"], "tokens/s")
            put(f"{pre}.{who}.peak_gib", x["peak_gib"], "GiB")
        put(f"{pre}.selected.same_output_net", p["configs"][p["choices"]["cost"]]["same_output"]["net"], "fraction")
    for e in ev["prediction_error"]:
        for k in ("T_calibration", "net_calibration", "net_heldout"):
            put(f"{e['host']}.{e['model']}.error.{k}", e[k]["mean_abs"], "fraction, mean absolute")
    for x in ev["full_accuracy"]:
        put(f"ws.{x['model']}.full.{x['task']}", {"sys": x["vs_tir"]["acc"], "tir": x["vs_tir"]["acc_ref"], "hf": x["vs_hf"]["acc_ref"],
                                                  "two_sided_p": x["two_sided_p"], "two_sided_p_hf": x["two_sided_p_hf"]}, "accuracy")
    for x in ev["pooled_quality"]:
        put(f"ws.{x['model']}.full.pooled_{x['ref']}", {k: x[k] for k in ("docs", "lost", "gained", "two_sided_p")}, "accuracy")
    for x in ev["borrowed"]:
        if x["measured"]:
            put(f"{x['host']}.{x['model']}.borrowed_from_{x['from']}", {k: x[k] for k in ("slower", "ci", "net")}, "fraction")
    if ev["costs"] is not None:
        for h in ev["hosts"]:
            for k in ("exports_s", "benches_s", "grid_calibration_s", "grid_heldout_s"):
                put(f"{h}.cost.{k}", ev["costs"][h][k], "s")
        for k in ("traces_hf_s", "traces_compiled_s", "replay_s"):
            put(f"shared.cost.{k}", ev["costs"]["shared"][k], "s")
    return n


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hosts", nargs="+", default=list(HOSTS), choices=HOSTS)
    p.add_argument("--data", default=None, help="selector data directory (default: data/selector)")
    p.add_argument("--logs", default=None, help="the directory holding the development logs/ (section 6)")
    p.add_argument("--out", required=True, help="a new directory (or one holding only per_doc.json)")
    a = p.parse_args(argv)
    out = pathlib.Path(a.out)
    if (out / "eval.json").exists():
        raise SystemExit(f"evaluate: {out}/eval.json exists (results are never overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    at, ch = load_freeze(pathlib.Path(a.data) if a.data else None)
    scores = Scores(out / "per_doc.json")
    pairs = []
    for h in a.hosts:
        for m in KEYS:
            pairs.append(evaluate_pair(h, m, ch[h, m], at, scores))
            scores.save()
            print(f"{h} {m}: {len(pairs[-1]['configs'])} configurations", flush=True)
    bor = borrowed(pairs)
    for q in pairs:
        del q["borrowed_cells"]
    ev = {"tvm_commit": presets.provenance()["tvm_commit"], "freeze": "data/selector/freeze.json",
          "freeze_at": at.isoformat(), "hosts": a.hosts, "pairs": pairs,
          "summary": {s: summarize([q["splits"][s] for q in pairs]) for s in SPLITS},
          "prediction_error": prediction_error(pairs), "borrowed": bor, "full_accuracy": (fa := full_accuracy(scores)),
          "pooled_quality": pooled_quality(fa),
          "costs": costs(pairs, pathlib.Path(a.logs)) if a.logs else None, **presets.provenance()}
    scores.save()
    (out / "eval.json").write_text(json.dumps(ev, indent=1) + "\n", encoding="utf-8")
    (out / "numbers.json").write_text(json.dumps(numbers(ev, f"{out.name}/eval.json"), indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render(ev) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
