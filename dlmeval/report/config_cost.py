"""What configuring costs: the proposed workflow against exhaustive end-to-end tuning, with the shared costs apart.

    python -m dlmeval.report.config_cost --eval <selector eval.json> [--hosts ws orin m4] [--no-runs] --out <new dir>

Inputs:
  - the selector evaluation (`dlmeval.select.evaluate`; its `costs` section needs `--logs`). Its pairs give every grid
    configuration's wall time on the calibration and held-out tasks, the frozen choices and the gate.
  - the run records under DLMEVAL_OUT (manifest.json + done.json), the artifacts they name (artifact.json:
    compile_seconds, tune.tune_seconds) and the stage timings `<OUT>/stages/<host>.jsonl` (`python -m dlmeval.stages`).
    Skipped with --no-runs.

Per host, three columns, never summed across:
  - shared: what deploying any configuration costs whichever way it is chosen: the kernel-tuning database (B2 and the
    selection builds share it) and the final validation of the chosen configuration on the held-out tasks.
  - proposed (additional): traces, replay, the selection-build exports, the microbenchmarks and profiles, and the
    selection compute itself.
  - exhaustive (additional): the same selection-build exports, counted once per distinct required export (candidates
    that differ only in runtime arguments, d, fold or graph set on one twin build, reuse one artifact), plus every
    grid candidate run end to end on the calibration tasks.
The traces and the replay ran once, on ws, for all hosts; they are listed under ws.

Selection-build exports the selector logs did not time (m4) are taken from the stage log's `build` records of those
artifacts (item 12 retimes every m4 build; `<name>.retime` is `<name>`), the newest successful record of each.

Microbenchmarks and profiles: one timed total (ws, orin), or where the selector logs timed only some of them (m4)
its parts: the policy profile (timed), the kind microbenchmarks (an estimate from configs/cost_estimates.toml, which
says how it was derived) and the host-overhead count (not timed).

Every value carries a status: `measured` (timed), `not timed` (shown as –) or `estimate` (derived; never presented as
measured). On orin and m4 the grid was not exhaustive: the exhaustive column is the grid that was run, and says so.

Final selection regret on the held-out tasks: the frozen `cost` choice against the configuration exhaustive tuning
would have picked (the fastest gate-passing one on the calibration tasks), both against the held-out best.
Regret here is a ratio of mean request times over the cell's requests (the evaluation's paired regret uses the same
requests in every cell of a pair).

Writes config_cost.json, config_cost.md and provenance.json.
"""

from __future__ import annotations

import argparse
import json
import time
import tomllib
from pathlib import Path

from dlmeval import configs, paths
from dlmeval.report import prov
from dlmeval.select import configure as C

HOSTS = ("ws", "orin", "m4")
VALIDATION = ("B0", "B1", "B2", "c0", "B3", "B4")  # the baselines and the final configurations


def M(v, src, status="measured", note=None) -> dict:
    return {"s": v, "status": status if v is not None else "not timed", "source": src, **({"note": note} if note else {})}


# --- from the selector evaluation ------------------------------------------------------------------------------------
def regret(pairs: list[dict]) -> list[dict]:
    out = []
    for p in pairs:
        cfg, ho = p["configs"], p["splits"]["heldout"]
        ok = [k for k, v in cfg.items() if v["gate_pass"]]
        ex = min(ok, key=lambda k: cfg[k]["splits"]["calibration"]["T_ms"])
        cost = p["choices"]["cost"]
        out.append({"host": p["host"], "model": p["model"], "heldout_best": ho["best"], "cost_choice": cost,
                    "cost_regret": cfg[cost]["splits"]["heldout"]["T_ms"] / ho["best_ms"] - 1,
                    "exhaustive_choice": ex,
                    "exhaustive_regret": cfg[ex]["splits"]["heldout"]["T_ms"] / ho["best_ms"] - 1})
    return out


def selection_compute(pairs: list[dict], reps: int = 3) -> dict:
    """Seconds to load the frozen inputs and run every shipped mode, per host, timed now on this machine (CPU)."""
    out: dict = {}
    for p in pairs:
        best = None
        for _ in range(reps):
            t = time.perf_counter()
            sp, _ = C.load_space(p["model"], p["host"])
            for mode in C.MODES:
                sp.select(mode)
            best = min(best or 1e9, time.perf_counter() - t)
        out[p["host"]] = out.get(p["host"], 0.0) + best
    return out


def selection_artifacts(host: str) -> set[str]:
    """The artifacts the host's measured grid ran on: the selection builds."""
    out = set()
    for m in configs.MODELS:
        for n in configs.names(m, host):
            if n.startswith("grid_") and (b := configs.resolve(m, host, n).build) is not None and b.artifact:
                out.add(b.artifact)
    return out


def stage_builds(host: str) -> tuple[dict[str, dict], Path | None]:
    """{artifact: the newest successful `build` stage record}, from the host's stage log (a retime counts as its build)."""
    p = paths.out_for(host) / "stages" / f"{host}.jsonl"
    if not p.is_file():
        return {}, None
    out = {}
    for s in (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()):
        cmd = s.get("cmd") or []
        if s.get("stage") == "build" and s.get("rc") == 0 and "--name" in cmd:
            name = cmd[cmd.index("--name") + 1].removesuffix(".retime")
            if name not in out or s.get("end", "") >= out[name].get("end", ""):
                out[name] = s
    return out, p


def retimed_exports(host: str) -> tuple[float | None, str | None, list]:
    """Σ export wall over the host's selection builds, when the stage log times every one of them."""
    builds, p = stage_builds(host)
    arts = selection_artifacts(host)
    if not arts or not all(a in builds for a in arts):
        return None, None, []
    return sum(builds[a]["wall_s"] for a in arts), paths.rel(p), sorted(arts)


ESTIMATES = paths.REPO / "configs" / "cost_estimates.toml"


def estimate(host: str, part: str) -> dict:
    """An untimed part's after-the-fact estimate from configs/cost_estimates.toml, or `not timed`."""
    e = (tomllib.loads(ESTIMATES.read_text(encoding="utf-8")) if ESTIMATES.is_file() else {}).get(host, {}).get(part)
    if not e:
        return M(None, None)
    return M(e["s"], [f"repo/{ESTIMATES.relative_to(paths.REPO)}", *e.get("source", [])], status="estimate",
             note=e.get("method"))


def benches(host: str, c: dict, srcs: list) -> dict:
    """The microbenchmarks and profiles: one timed total, or (m4) its parts, each timed, estimated or not timed."""
    if c.get("benches_s") is not None or c.get("policy_s") is None:
        return {"microbenchmarks and profiles": M(c.get("benches_s"), srcs, note=c.get("note"))}
    return {"policy profile": M(c["policy_s"], srcs),
            "kind microbenchmarks (selection builds)": M(c["kinds_s"], srcs) if c.get("kinds_s") is not None
            else estimate(host, "kind_benches"),
            "host-overhead count": M(c.get("hostcount_s"), srcs)}


def historical(ev: dict, hosts, src: str) -> dict:
    costs, pairs = ev.get("costs"), ev["pairs"]
    if not costs:
        raise SystemExit("config_cost: the evaluation has no costs section; run dlmeval.select.evaluate with --logs")
    sel = selection_compute([p for p in pairs if p["host"] in hosts])
    out = {}
    for h in hosts:
        c, ps = costs.get(h), [p for p in pairs if p["host"] == h]
        if not c or not ps:
            continue
        srcs = [src] + [str(s) for s in c.get("source", [])]
        val = sum(p["configs"][p["choices"]["cost"]]["grid_s"]["heldout"] for p in ps)
        shared = {"kernel tuning (database; B2 and selection builds)": M(sum(c["tuning_s"].values()), src),
                  "final validation (cost choice; held-out grid runs)": M(val, src)}
        exports = M(c.get("exports_s"), srcs, note=c.get("note"))
        if exports["s"] is None and (rt := retimed_exports(h))[0] is not None:
            exports = M(rt[0], [rt[1]], note=f"stage log build records of the {len(rt[2])} selection builds "
                        f"(reusing the tuning database): {', '.join(rt[2])}")
        proposed = {"selection-build exports": exports,
                    **benches(h, c, srcs),
                    "selection compute (now, on this machine)": M(sel.get(h), "dlmeval.report.config_cost")}
        if h == "ws":
            sh = costs["shared"]
            proposed = {"traces (HF eager; once, all hosts)": M(sh["traces_hf_s"], sh["source"]),
                        "traces (compiled; once, all hosts)": M(sh["traces_compiled_s"], sh["source"]),
                        "replay (once, all hosts)": M(sh["replay_s"], sh["source"]), **proposed}
        exhaustive = {"selection-build exports (distinct)": exports,
                      "grid candidates end to end (calibration tasks)": M(c["grid_calibration_s"], src)}
        n = {"grid_candidates": c["grid_configs"], "grid_exhaustive": h == "ws",
             "note": None if h == "ws" else "the grid run on this host was not exhaustive; only it is reported"}
        out[h] = {"shared": shared, "proposed": proposed, "exhaustive": exhaustive, **n}
    return out


# --- from the run records --------------------------------------------------------------------------------------------
def run_records(root: Path) -> list[dict]:
    out = []
    for m in sorted(root.glob("*/*/*/*/manifest.json")):
        d = m.parent
        if not (d / "done.json").is_file():
            continue
        man, done = (json.loads(p.read_text(encoding="utf-8")) for p in (m, d / "done.json"))
        if not done.get("ok"):
            continue
        out.append({"dir": d, "host": man["preset"], "model": man["model"], "config": man["config"],
                    "wall_s": done.get("timings", {}).get("wall_s"), "build": man.get("build") or {}})
    return out


def artifact_costs(arts: set[str]) -> dict:
    out = {}
    for a in sorted(arts):
        p = paths.artifact(a) / "artifact.json"
        if p.is_file():
            j = json.loads(p.read_text(encoding="utf-8"))
            t = j.get("tune") or {}
            out[a] = {"compile_s": j.get("compile_seconds"), "tune_s": t.get("tune_seconds"), "tune_db": t.get("db"),
                      "path": p}
    return out


def from_runs(root: Path | None, hosts) -> tuple[dict, list[Path]]:
    """Run records and stage logs per host: under `root`, or (None) under each host's own output
    (paths.out_for: a device's pulled copy on ws)."""
    where = {h: root if root is not None else paths.out_for(h) for h in hosts}
    recs = [r for base in dict.fromkeys(where.values()) for r in run_records(base) if r["host"] in hosts]
    stages = {}
    for h in hosts:
        p = where[h] / "stages" / f"{h}.jsonl"
        if p.is_file():
            stages[h] = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not recs and not stages:
        return {}, []
    arts = artifact_costs({r["build"]["artifact"] for r in recs if r["build"].get("artifact")})
    inputs = [r["dir"] / f for r in recs for f in ("manifest.json", "done.json")] + [a["path"] for a in arts.values()]
    inputs += [where[h] / "stages" / f"{h}.jsonl" for h in stages]
    out = {}
    for h in hosts:
        rs = [r for r in recs if r["host"] == h]
        hs = [s for s in stages.get(h, []) if s.get("rc") == 0 and s.get("stage") != "build"]  # build: inventory
        if not rs and not hs:
            continue
        by_stage: dict = {}
        for s in hs:
            by_stage.setdefault(s["stage"], [0.0, 0, 0.0, 0])
            by_stage[s["stage"]][0] += s["wall_s"]
            by_stage[s["stage"]][1] += s.get("candidates") or 0
            if s.get("device_busy_s") is not None:  # dlmeval.devtime: sampled utilization, an estimate
                by_stage[s["stage"]][2] += s["device_busy_s"]
                by_stage[s["stage"]][3] += 1
        builds: dict = {}
        for r in rs:
            b = r["build"]
            if b.get("artifact") in arts:
                builds.setdefault(b.get("key"), {})[b["artifact"]] = arts[b["artifact"]]
        out[h] = {
            "runs": {"grid": sum(r["wall_s"] or 0 for r in rs if r["config"].startswith("grid_")),
                     "baselines_and_final": sum(r["wall_s"] or 0 for r in rs if r["config"] in VALIDATION),
                     "other": sum(r["wall_s"] or 0 for r in rs if not r["config"].startswith("grid_")
                                  and r["config"] not in VALIDATION),
                     "grid_candidates": len({(r["model"], r["config"]) for r in rs if r["config"].startswith("grid_")}),
                     "runs": len(rs)},
            "builds": {k: {"distinct_exports": len(v), "compile_s": sum(a["compile_s"] or 0 for a in v.values())}
                       for k, v in builds.items()},
            # a tuning database's time is recorded in every artifact built from it: count each database once
            "tuning": {db: s for db, s in {a["tune_db"]: a["tune_s"] or 0 for v in builds.values()
                                            for a in v.values() if a["tune_db"]}.items()},
            "stages": {k: {"wall_s": v[0], "candidates": v[1],
                           "device_busy_s": {"s": v[2] if v[3] else None, "status": "estimate" if v[3] else "not timed",
                                             "records": v[3]}} for k, v in by_stage.items()}}
    return out, inputs


# --- output ----------------------------------------------------------------------------------------------------------
def _fmt(v: dict) -> str:
    if v["s"] is None:
        return "–"
    s = f"{v['s'] / 60:.1f} min" if v["s"] >= 60 else f"{v['s']:.2f} s"
    return s + (" (estimate)" if v["status"] == "estimate" else "")


def render(rep: dict) -> str:
    out = ["# Configuration cost", "", f"Selector evaluation: `{rep['eval']}`.", "",
           "Shared costs are paid whichever way the configuration is chosen; the two other columns are each one "
           "workflow's additional cost. Columns are not summed across.", ""]
    for h, v in rep["historical"].items():
        out += [f"## {h}" + ("" if v["grid_exhaustive"] else " (grid not exhaustive)"), ""]
        if v.get("note"):
            out += [v["note"] + ".", ""]
        out += ["| cost | shared | proposed | exhaustive |", "|---|---|---|---|"]
        for col in ("shared", "proposed", "exhaustive"):
            for k, x in v[col].items():
                cells = [_fmt(x) if c == col else "" for c in ("shared", "proposed", "exhaustive")]
                out.append(f"| {k} | " + " | ".join(cells) + " |")
        tot = {c: sum(x["s"] for x in v[c].values() if x["s"] is not None) for c in ("proposed", "exhaustive")}
        gaps = {c: [k for k, x in v[c].items() if x["s"] is None] for c in ("proposed", "exhaustive")}
        est = {c: any(x["status"] == "estimate" for x in v[c].values()) for c in ("proposed", "exhaustive")}
        out.append("| **additional total** (timed and estimated parts) | | "
                   + " | ".join(f"{tot[c] / 60:.1f} min" + (" (incl. estimates)" if est[c] else "")
                                + (f" + not timed: {', '.join(gaps[c])}" if gaps[c] else "")
                                for c in ("proposed", "exhaustive")) + " |")
        out += ["", f"Grid candidates run end to end: {v['grid_candidates']}.", ""]
    out += ["## Final selection regret (held-out tasks)", "",
            "| host | model | held-out best | cost choice | regret | exhaustive choice (calibration) | regret |",
            "|---|---|---|---|---|---|---|"]
    out += [f"| {r['host']} | {r['model']} | {r['heldout_best']} | {r['cost_choice']} | {r['cost_regret']:+.1%} | "
            f"{r['exhaustive_choice']} | {r['exhaustive_regret']:+.1%} |" for r in rep["regret"]]
    if rep.get("runs"):
        out += ["", "## From the run records (DLMEVAL_OUT)", "",
                "| host | grid runs | grid candidates | B0–B4, c0 runs | other runs | exports (distinct) | export | "
                "tuning (per database) | stages |", "|---|---|---|---|---|---|---|---|---|"]
        for h, v in rep["runs"].items():
            r, b = v["runs"], v["builds"]
            st = ", ".join(f"{k} {s['wall_s'] / 60:.1f} min" + (
                f" (device ≈{s['device_busy_s']['s'] / 60:.1f} min, estimate)" if s["device_busy_s"]["s"] is not None
                else "") for k, s in v["stages"].items()) or "–"
            out.append(f"| {h} | {r['grid'] / 60:.1f} min | {r['grid_candidates']} | {r['baselines_and_final'] / 60:.1f} min | "
                       f"{r['other'] / 60:.1f} min | {sum(x['distinct_exports'] for x in b.values())} | "
                       f"{sum(x['compile_s'] for x in b.values()) / 60:.1f} min | "
                       f"{sum(v['tuning'].values()) / 60:.1f} min ({len(v['tuning'])}) | {st} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", required=True, type=Path)
    p.add_argument("--hosts", nargs="+", default=list(HOSTS))
    p.add_argument("--no-runs", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    ev = json.loads(a.eval.read_text(encoding="utf-8"))
    rep = {"eval": paths.rel(a.eval), "historical": historical(ev, a.hosts, paths.rel(a.eval)),
           "regret": [r for r in regret(ev["pairs"]) if r["host"] in a.hosts]}
    inputs = [a.eval]
    if not a.no_runs:
        rep["runs"], more = from_runs(None, a.hosts)
        inputs += more
    out = prov.new_dir(a.out)
    (out / "config_cost.json").write_text(json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8")
    (out / "config_cost.md").write_text(render(rep), encoding="utf-8")
    prov.write(out, "dlmeval.report.config_cost", inputs, outputs=["config_cost.json", "config_cost.md"])
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
