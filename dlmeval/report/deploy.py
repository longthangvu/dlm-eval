"""Deployment cost: what it takes to build and start each deployed configuration, per host and model.

    python -m dlmeval.report.deploy [--presets ws orin m4] --out <new dir>

Per preset, model and TVM configuration (B2, c0, B4; configurations sharing one artifact share a row):
  - export: the newest successful `build` record of the artifact in the host's stage log (`<OUT>/stages/<host>.jsonl`,
    dlmeval.stages; m4's item-12 retimes `<name>.retime` count as the build), with its wall time and peak RSS of the
    export's process tree, and how many successful records there are; else the artifact's own `compile_seconds`
    (artifact.json: the compile step only, not the whole export) where the artifact is on this machine, without RSS;
    else not timed. Exports reuse the host's kernel
    tuning database (`--reuse-selected`): tuning is a configuration cost (dlmeval.report.config_cost), not counted here;
  - size: the compiled library (`model.so` or `model.tar`) and the parameters (`params.npz`) where the artifact is on
    this machine;
  - load: the mean `load_latency_s` (model and weights to ready) over the configuration's headline runs.
B0 and B1 rows give their load time. B1's cold start (item 11, a fresh process and an empty Inductor cache,
`<OUT>/cold/<host>/<model>/<stamp>/untraced/`): the first request (the profile's unrecorded warm-up,
`profile_summary_extra.json` `profile.warmup`, 2048 new tokens at most), the graphs it compiled, graph breaks and
torch.compile recompile-limit hits, and the mean of the recorded requests after it, for comparison.

Writes deploy.json, deploy.md and provenance.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dlmeval import configs, paths
from dlmeval.report import prov
from dlmeval.report.config_cost import stage_builds
from dlmeval.report.runs import task_runs

PRESETS = ("ws", "orin", "m4")
TVM = ("B2", "c0", "B4")


def _load(model: str, preset: str, config: str) -> tuple[float | None, int, list[Path]]:
    vals, files = [], []
    for d in task_runs(model, preset, config).values():
        f = d / "lm_eval_summary.json"
        if f.is_file() and (v := json.loads(f.read_text(encoding="utf-8")).get("load_latency_s")) is not None:
            vals.append(v)
            files.append(f)
    return (sum(vals) / len(vals) if vals else None), len(vals), files


def _size(artifact: str) -> dict | None:
    d = paths.artifact(artifact)
    lib = next((d / n for n in ("model.so", "model.tar") if (d / n).is_file()), None)
    par = d / "params.npz"
    if lib is None and not par.is_file():
        return None
    return {"library_mib": lib.stat().st_size / 2**20 if lib else None,
            "params_gib": par.stat().st_size / 2**30 if par.is_file() else None}


def _export(artifact: str, builds: dict, every: dict) -> dict:
    if (s := builds.get(artifact)) is not None:
        return {"wall_s": s["wall_s"], "peak_rss_gib": (s.get("peak_rss_mib") or 0) / 1024 or None,
                "records": every.get(artifact, 1), "source": "stage log", "retime": "--name" in (s.get("cmd") or [])
                and s["cmd"][s["cmd"].index("--name") + 1].endswith(".retime")}
    aj = paths.artifact(artifact) / "artifact.json"
    if aj.is_file() and (c := json.loads(aj.read_text(encoding="utf-8")).get("compile_seconds")) is not None:
        return {"wall_s": c, "peak_rss_gib": None, "records": 1, "source": "compile step only, artifact.json"}
    return {"wall_s": None, "source": "not timed"}


def _cold(model: str, preset: str) -> tuple[dict | None, list[Path]]:
    root = paths.out_for(preset) / "cold" / preset / model
    runs = sorted(d / "untraced" for d in (root.iterdir() if root.is_dir() else [])
                  if (d / "untraced" / "profile_summary.json").is_file())
    if not runs:
        return None, []
    un = runs[-1]
    s = json.loads((un / "profile_summary.json").read_text(encoding="utf-8"))
    extra = un / "profile_summary_extra.json"
    warm = json.loads(extra.read_text(encoding="utf-8")).get("profile", {}).get("warmup") if extra.is_file() else None
    if not warm:
        return None, []
    w = warm.get("metrics") or {}
    after = [json.loads(x) for x in (un / "profile_requests.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return {"dir": paths.rel(un.parent), "load_s": s.get("load_latency_s"), "first_request_s": warm["latency_s"],
            "after_mean_s": sum(r["latency_s"] for r in after) / len(after) if after else None,
            "after_requests": len(after), "dynamo_graphs_compiled": w.get("dynamo_graphs_compiled"),
            "graph_breaks": w.get("graph_breaks"), "recompile_limit_hits": w.get("recompile_limit_hits")}, [
        un / "profile_summary.json", extra, un / "profile_requests.jsonl"]


def build(presets) -> tuple[dict, list[Path]]:
    rows, inputs = [], []
    for p in presets:
        builds, log = stage_builds(p)
        if log is not None:
            inputs.append(log)
            every: dict = {}
            for s in (json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()):
                cmd = s.get("cmd") or []
                if s.get("stage") == "build" and s.get("rc") == 0 and "--name" in cmd:
                    n = cmd[cmd.index("--name") + 1].removesuffix(".retime")
                    every[n] = every.get(n, 0) + 1
        else:
            every = {}
        for m in configs.MODELS:
            names = configs.names(m, p)
            for c in ("B0", "B1"):
                if c in names:
                    load, n, files = _load(m, p, c)
                    inputs += files
                    row = {"preset": p, "model": m, "configs": [c], "artifact": None, "load_s": load, "load_runs": n}
                    if c == "B1":
                        cold, f = _cold(m, p)
                        inputs += f
                        row["cold"] = cold
                    rows.append(row)
            seen: dict[str, dict] = {}
            for c in TVM:
                if c not in names or (b := configs.resolve(m, p, c).build) is None or not b.artifact:
                    continue
                if b.artifact in seen:
                    seen[b.artifact]["configs"].append(c)
                    continue
                load, n, files = _load(m, p, c)
                inputs += files
                seen[b.artifact] = row = {"preset": p, "model": m, "configs": [c], "artifact": b.artifact,
                                          "build_key": b.key, "export": _export(b.artifact, builds, every),
                                          "size": _size(b.artifact), "load_s": load, "load_runs": n}
                rows.append(row)
    return {"rows": rows}, inputs


def _f(x, fmt, unit=""):
    return "–" if x is None else format(x, fmt) + unit


def render(rep: dict) -> str:
    out = ["# Deployment cost", "",
           "Export: the newest successful build of the artifact (stage log; m4: item 12 retimes), reusing the host's "
           "tuning database; peak RSS of the export's process tree. Size: where the artifact is on this machine. Load: "
           "mean over the configuration's headline runs.", "",
           "| preset | model | configs | build | export min | peak RSS GiB | builds timed | library MiB | params GiB | load s |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        cfg = ", ".join(r["configs"])
        if r["artifact"] is None:
            out.append(f"| {r['preset']} | {r['model']} | {cfg} | – | | | | | | {_f(r['load_s'], '.1f')} |")
            continue
        e, s = r["export"], r["size"] or {}
        src = "" if e["source"] == "stage log" else f" ({e['source']})"
        out.append(f"| {r['preset']} | {r['model']} | {cfg} | `{r['build_key']}` | "
                   f"{_f(None if e['wall_s'] is None else e['wall_s'] / 60, '.1f')}{src} | {_f(e.get('peak_rss_gib'), '.1f')} | "
                   f"{e.get('records', '–') if e['wall_s'] is not None else '–'} | {_f(s.get('library_mib'), '.1f')} | "
                   f"{_f(s.get('params_gib'), '.2f')} | {_f(r['load_s'], '.1f')} |")
    cold = [r for r in rep["rows"] if r.get("cold")]
    if cold:
        out += ["", "## B1 cold start (item 11: fresh process, empty Inductor cache)", "",
                "| preset | model | load s | first request s | later requests, mean s (n) | graphs compiled | graph breaks | recompile-limit hits |",
                "|---|---|---|---|---|---|---|---|"]
        out += [f"| {r['preset']} | {r['model']} | {_f(r['cold']['load_s'], '.1f')} | {_f(r['cold']['first_request_s'], '.1f')} | "
                f"{_f(r['cold']['after_mean_s'], '.1f')} ({r['cold']['after_requests']}) | "
                f"{r['cold']['dynamo_graphs_compiled']} | {r['cold']['graph_breaks']} | {r['cold']['recompile_limit_hits']} |"
                for r in cold]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--presets", nargs="+", default=list(PRESETS))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rep, inputs = build(a.presets)
    out = prov.new_dir(Path(a.out))
    (out / "deploy.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "deploy.md").write_text(render(rep), encoding="utf-8")
    prov.write(out, "dlmeval.report.deploy", inputs)
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
