"""The protocol's repeats (item 13): how far a cell's latency moved between its first session and a later one.

    python -m dlmeval.report.repeats [--presets ws orin m4] --out <new dir>

The repeat cells are item 13's (configs/runs.toml, per preset and model: B4 and the cell it was compared with, as
dlmeval.report.completion names them from the frozen selector evaluation). Per cell and task of the protocol's
[repeats] (gsm8k and humaneval, ids 0-49), the first session's run is the one the tables report
(dlmeval.report.runs.task_runs, which never picks a repeat) and the repeat is the newest finished run whose manifest
has `repeat` > 0, under `<DLMEVAL_OUT for the preset>/<model>/<preset>/<config>/`. Request 0 is excluded (the warm-up
rule), so a cell compares ids 1-49 of both sessions.

Per cell and task: identical responses, Σ latency of each session, and the drift (repeat ÷ first − 1) with its 95%
paired-bootstrap interval (dlmeval.report.stats.paired, 2000 resamples, seed 0); per cell, the same pooled over both
tasks. Per preset and model, the margin that decided B4 (1 − B4 ÷ compared cell) in each session, per task and pooled,
and whether its sign held. The temperatures each run recorded at its start and end (env_start / env_end: orin's GPU
and junction zones and GPU clock, ws's nvidia-smi GPU temperature and SM clock, m4's pmset thermal warning) are listed
beside it; a historical first-session run recorded none.

Writes repeats.json, repeats.md and provenance.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dlmeval import paths, protocol
from dlmeval.report import prov, runs, stats
from dlmeval.report.accuracy import _is_task, repeated
from dlmeval.report.completion import repeat_item

PRESETS = ("ws", "orin", "m4")
BOOT, SEED = 2000, 0


def repeat_run(preset: str, model: str, config: str, task: str) -> Path | None:
    d = paths.out_for(preset) / model / preset / config
    hits = [p for p in sorted(d.iterdir()) if p.is_dir() and p.name.count(".") >= 5
            and _is_task(p.name.split(".")[3], task) and repeated(p) and (p / "done.json").is_file()] if d.is_dir() else []
    return max(hits, key=lambda p: p.name.split(".")[4]) if hits else None


def temperature(run: Path) -> dict | None:
    """{start, end}: the run's recorded temperature fields, or None when it recorded no environment."""
    out = {}
    for side in ("start", "end"):
        fs = sorted(run.glob(f"env_{side}_*.json"))
        if not fs:
            continue
        e = json.loads(fs[-1].read_text(encoding="utf-8"))
        t = {}
        if (j := e.get("jetson")):
            th = j.get("thermal_mC") or {}
            t |= {k: int(th[z]) / 1000 for k, z in (("gpu_C", "gpu-thermal"), ("tj_C", "tj-thermal")) if th.get(z)}
            if j.get("gpu_cur_freq"):
                t["gpu_MHz"] = int(j["gpu_cur_freq"]) / 1e6
        if (n := e.get("nvidia")):
            if n.get("temperature.gpu"):
                t["gpu_C"] = float(n["temperature.gpu"])
            if n.get("clocks.sm"):
                t["sm_MHz"] = float(n["clocks.sm"].split()[0])
        if (m := e.get("mac")) and m.get("pmset_therm") is not None:
            t["thermal_warning"] = "none" if "No thermal warning level has been recorded" in m["pmset_therm"] \
                else m["pmset_therm"].strip()
        out[side] = t
    return out or None


def _env_files(run: Path) -> list[Path]:
    return sorted(run.glob("env_start_*.json"))[-1:] + sorted(run.glob("env_end_*.json"))[-1:]


def build(presets_) -> tuple[dict, list[Path]]:
    pr = protocol.load()["repeats"]
    lo, hi = pr["ids"]
    ids = [i for i in range(lo, hi + 1) if i != 0]
    it = repeat_item() or {}
    cells, margins, inputs = [], [], []
    for p in presets_:
        for model, cfgs in (it.get("configs", {}).get(p) or {}).items():
            tot = {}
            for c in cfgs:
                for task in pr["tasks"]:
                    first = runs.task_runs(model, p, c, tasks=(task,)).get(task)
                    rep = repeat_run(p, model, c, task)
                    row = {"preset": p, "model": model, "config": c, "task": task,
                           "first": paths.rel(first) if first else None, "repeat": paths.rel(rep) if rep else None}
                    if first is None or rep is None:
                        cells.append(row | {"missing": "first" if first is None else "repeat"})
                        continue
                    inputs += prov.run_files(first) + prov.run_files(rep) + _env_files(first) + _env_files(rep)
                    a, b = runs.requests(first), runs.requests(rep)
                    common = [i for i in ids if i in a and i in b]
                    la = {i: a[i]["latency_s"] for i in common}
                    lb = {i: b[i]["latency_s"] for i in common}
                    d = stats.paired(lb, la, n=BOOT, seed=SEED)
                    tot[(c, task)] = (la, lb)
                    cells.append(row | {"n": len(common), "identical": sum(a[i]["response"] == b[i]["response"] for i in common),
                                        "first_s": sum(la.values()), "repeat_s": sum(lb.values()),
                                        "drift": d["delta"], "ci": d["ci"],
                                        "temperature": {"first": temperature(first), "repeat": temperature(rep)}})
                if all((c, t) in tot for t in pr["tasks"]):
                    la = {(t, i): v for t in pr["tasks"] for i, v in tot[(c, t)][0].items()}
                    lb = {(t, i): v for t in pr["tasks"] for i, v in tot[(c, t)][1].items()}
                    d = stats.paired(lb, la, n=BOOT, seed=SEED)
                    cells.append({"preset": p, "model": model, "config": c, "task": "pooled", "n": len(la),
                                  "first_s": sum(la.values()), "repeat_s": sum(lb.values()), "drift": d["delta"], "ci": d["ci"]})
            if len(cfgs) == 2:
                b4, other = cfgs
                for scope in (*pr["tasks"], "pooled"):
                    ts = pr["tasks"] if scope == "pooled" else [scope]
                    if not all((c, t) in tot for c in cfgs for t in ts):
                        continue
                    s = {(c, k): sum(sum(tot[(c, t)][k].values()) for t in ts) for c in cfgs for k in (0, 1)}
                    m1, m2 = 1 - s[(b4, 0)] / s[(other, 0)], 1 - s[(b4, 1)] / s[(other, 1)]
                    margins.append({"preset": p, "model": model, "b4": b4, "compared": other, "task": scope,
                                    "first": m1, "repeat": m2, "sign_held": (m1 > 0) == (m2 > 0)})
    return {"protocol": pr, "ids": [ids[0], ids[-1]], "cells": cells, "margins": margins}, inputs


def _pct(x, nd=1):
    return "–" if x is None else f"{100 * x:+.{nd}f}%"


def _temp(t: dict | None) -> str:
    if not t:
        return "–"
    parts = []
    for side in ("start", "end"):
        v = t.get(side) or {}
        s = "/".join(f"{v[k]:.0f}" for k in ("gpu_C", "tj_C") if k in v)
        s = s + " °C" if s else v.get("thermal_warning", "")
        mhz = v.get("gpu_MHz") or v.get("sm_MHz")
        parts.append(s + (f" @ {mhz:.0f} MHz" if mhz else ""))
    return " → ".join(parts)


def render(rep: dict) -> str:
    pr = rep["protocol"]
    out = ["# Repeats (item 13): drift between the first session and a later one", "",
           f"Rule: {pr['rule']} (margin {pr['margin']:.0%}). Tasks {', '.join(pr['tasks'])}, ids "
           f"{rep['ids'][0]}–{rep['ids'][1]} (request 0 excluded). Drift = repeat ÷ first − 1 with its 95% paired-bootstrap "
           "interval. Temperatures: orin GPU / junction °C and GPU clock, ws GPU °C and SM clock, m4 pmset thermal "
           "warning; start → end of the run.", "",
           "## A. Drift per cell", "",
           "| preset | model | config | task | n | identical | first s | repeat s | drift [95% CI] | first run temperature | repeat run temperature |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["cells"]:
        if r.get("missing"):
            out.append(f"| {r['preset']} | {r['model']} | {r['config']} | {r['task']} | missing {r['missing']} run |"
                       + " |" * 6)
            continue
        t = r.get("temperature") or {}
        out.append(f"| {r['preset']} | {r['model']} | {r['config']} | {r['task']} | {r['n']} | {r.get('identical', '–')} | "
                   f"{r['first_s']:.1f} | {r['repeat_s']:.1f} | {_pct(r['drift'])} [{_pct(r['ci'][0])}, {_pct(r['ci'][1])}] | "
                   f"{_temp(t.get('first')) if t else ''} | {_temp(t.get('repeat')) if t else ''} |")
    out += ["", "## B. The margin that decided B4 (1 − B4 ÷ compared cell)", "",
            "| preset | model | B4 | compared | task | first session | repeat session | sign held |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {m['preset']} | {m['model']} | {m['b4']} | {m['compared']} | {m['task']} | {_pct(m['first'], 2)} | "
            f"{_pct(m['repeat'], 2)} | {'yes' if m['sign_held'] else '**no**'} |" for m in rep["margins"]]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--presets", nargs="+", default=list(PRESETS))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rep, inputs = build(a.presets)
    out = prov.new_dir(Path(a.out))
    (out / "repeats.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "repeats.md").write_text(render(rep), encoding="utf-8")
    prov.write(out, "dlmeval.report.repeats", inputs)
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
