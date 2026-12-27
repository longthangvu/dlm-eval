"""Every report from the runs that exist: one new directory, each report in its own subdirectory.

    python -m dlmeval.report.all [--only name,...] [--presets ws orin m4] [--paper-dir <paper>] [--dry-run]

Writes <DLMEVAL_OUT>/report/<UTC stamp>_all/<name>/ for each report below whose inputs exist; a report without
inputs is skipped with the reason (index.json lists what ran, what was skipped and every command):

  latency_<preset>   dlmeval.report.latency over B0 (hf), B1 (tc), B2 (tir), c0, B3, B4 per model
  accuracy           dlmeval.report.accuracy on ws (the full sets): B0 (hf, the reference), B1, B2, B4
  selector           dlmeval.select.evaluate (modes, oracle, regret; its cost section where the development logs
                     are, <DLMEVAL_HISTORY>/../logs)
  b4check            dlmeval.report.b4check on the selector evaluation: every B4, configured and run, is the frozen choice
  config_cost        dlmeval.report.config_cost on the selector evaluation and the run records
  completion         dlmeval.report.completion on the selector evaluation: the completion matrix (protocol 1.0)
  instrumentation    dlmeval.report.instrumentation --presets: item 1's instrumented runs, the prefill / decode split
                     and peak memory per preset, model and config, against the headline runs
  sweeps             dlmeval.report.sweeps: items 10c / 10g, latency, throughput and peak memory against context and budget
  deploy             dlmeval.report.deploy: export time, peak RSS and size per deployed build, load time, B1's cold start
  repeats            dlmeval.report.repeats: item 13, each repeat cell's drift between sessions, the deciding margin in
                     each session, and the temperatures the runs recorded
  replay, saturation dlmeval.select.replay at d = 0..6 with --max-useful over each model's 2048-token HF logs
                     (<HISTORY>/loop/<m>/*_2048 and <OUT>/loops/<m>/*_2048), then dlmeval.report.saturation
  ablation           dlmeval.report.ablation
  ledger_<p>_<m>     dlmeval.profile.analyze of <OUT>/profile/<preset>/<model>/*/* (peaks: <OUT>/peaks/peaks_<p>.json,
                     else configs/history.toml [peaks]), then dlmeval.profile.summary per model
  remaining          dlmeval.report.remaining over the summaries; the reference kernels are <OUT>/kinds/<p>/<m>_<build>.json
  principles         dlmeval.paper.principles analyze, peaks_check and figures (the analytical figures)

Every report writes provenance.json (dlmeval.report.prov). The steps that find their own inputs (selector, replay_*,
ledger_*, summary_*, principles*) run through dlmeval.report.traced, which records the files they read: selector/ and
principles/provenance*.json, replay/<m>_2048.provenance.json, provenance/{ledger,summary}_<p>_<m>.json.

--paper-dir (the workspace paper tree, ../paper): each report's JSON is snapshotted into <paper>/data/ with
PROVENANCE.tsv (dlmeval.paper.snapshot, name `<report>`); then dlmeval.paper.motivation and dlmeval.paper.hardware
regenerate their figures and macro files, and the principles figures go to <paper>/figures/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from dlmeval import configs, paths, presets
from dlmeval.report import runs as R

PY = sys.executable
PRESETS = ("ws", "orin", "m4")
NAMES = {"B0": "hf", "B1": "tc", "B2": "tir", "c0": "c0", "B3": "B3", "B4": "B4"}
REPORTS = ("latency", "accuracy", "selector", "b4check", "config_cost", "completion", "instrumentation", "sweeps", "deploy",
           "repeats", "saturation", "ablation", "remaining", "principles")


class Plan:
    def __init__(self, root: Path, dry: bool):
        self.root, self.dry, self.index = root, dry, {"ran": [], "skipped": [], "failed": []}

    def run(self, name: str, cmd: list[str], prov: Path | None = None) -> bool:
        """Run one step; with `prov`, through dlmeval.report.traced, which writes that provenance file from the
        files the step read (for modules that find their own inputs)."""
        if prov is not None:
            assert cmd[:2] == [PY, "-m"], cmd
            cmd = [PY, "-m", "dlmeval.report.traced", "--prov", str(prov), "--", *cmd[2:]]
        print(f"[all] {name}: {' '.join(cmd)}", flush=True)
        if self.dry:
            self.index["ran"].append({"name": name, "cmd": cmd, "rc": None})
            return True
        rc = subprocess.call(cmd, cwd=paths.REPO)
        self.index["ran" if rc == 0 else "failed"].append({"name": name, "cmd": cmd, "rc": rc})
        return rc == 0

    def skip(self, name: str, why: str) -> None:
        print(f"[all] {name}: skipped ({why})", flush=True)
        self.index["skipped"].append({"name": name, "why": why})


def latency(plan: Plan, preset: str) -> None:
    args = []
    for m in configs.MODELS:
        group = [f"{NAMES[c]}=@{preset}/{c}" for c in NAMES if c in configs.names(m, preset) and R.task_runs(m, preset, c)]
        if any(g.startswith("hf=") for g in group) and any(g.startswith("tir=") for g in group):
            args += ["--model", m] + [x for g in group for x in ("--config", g)]
    if not args:
        return plan.skip(f"latency_{preset}", "no B0 and B2 runs")
    plan.run(f"latency_{preset}", [PY, "-m", "dlmeval.report.latency", *args, "--out", str(plan.root / f"latency_{preset}")])


def accuracy(plan: Plan) -> None:
    args = []
    for m in configs.MODELS:
        group = [f"{NAMES[c]}=@ws/{c}" for c in ("B0", "B1", "B2", "B4") if R.task_runs(m, "ws", c)]
        if group and group[0].startswith("hf="):
            args += ["--model", m] + [x for g in group for x in ("--config", g)]
    if not args:
        return plan.skip("accuracy", "no ws B0 runs")
    plan.run("accuracy", [PY, "-m", "dlmeval.report.accuracy", *args, "--ref", "hf", "--out", str(plan.root / "accuracy")])


def selector(plan: Plan) -> Path:
    out = plan.root / "selector"
    h = paths.history()
    logs = h.parent if h is not None and (h.parent / "logs").is_dir() else None
    plan.run("selector", [PY, "-m", "dlmeval.select.evaluate", *(["--logs", str(logs)] if logs else []),
                          "--out", str(out)], prov=out / "provenance.json")
    return out / "eval.json"


def saturation(plan: Plan) -> None:
    replays = []
    h = paths.history()
    for m in configs.MODELS:
        logs = sorted(p for base in ([h / "loop" / m] if h else []) + [paths.out() / "loops" / m]
                      for p in (base.glob("*_2048") if base.is_dir() else []) if (p / "meta.json").is_file()
                      and "5shot" not in p.name)
        if not logs:
            plan.skip(f"replay_{m}", "no 2048-token HF logs")
            continue
        out = plan.root / "replay" / f"{m}_2048.json"
        if not plan.dry:
            out.parent.mkdir(parents=True, exist_ok=True)
        if plan.run(f"replay_{m}", [PY, "-m", "dlmeval.select.replay", m, *[x for p in logs for x in ("--log", str(p))],
                                    "--guesses", "0", "1", "2", "3", "4", "5", "6", "--max-useful", "--out", str(out)],
                    prov=out.with_suffix(".provenance.json")):
            replays.append(out)
    if not replays:
        return plan.skip("saturation", "no replays")
    plan.run("saturation", [PY, "-m", "dlmeval.report.saturation", "--replay", *map(str, replays),
                            "--out", str(plan.root / "saturation")])


def peaks_file(preset: str) -> Path | None:
    new = paths.out_for(preset) / "peaks" / f"peaks_{preset}.json"
    if new.is_file():
        return new
    rel = R.aliases().get("peaks", {}).get(preset)
    h = paths.history()
    return h / rel if rel and h is not None and (h / rel).is_file() else None


def traced_complete(t: Path) -> bool:
    """A finished traced kind: its marker, or (copies written before the nsys path wrote one) the nsys export with
    its kernel classes, or the merged Metal windows. A recording still running, or killed, has none of these."""
    return ((t / "export.done").is_file() or (t / "windows.json").is_file()
            or ((t / "trace.sqlite").is_file() and (t / "kernel_classes.json").is_file()))


def ledgers(plan: Plan, presets_: list[str]) -> list[Path]:
    """analyze + summary per (preset, model); returns the summary directories."""
    out = []
    for p in presets_:
        for m in configs.MODELS:
            root = paths.out_for(p) / "profile" / p / m  # a device's pulled copy on ws (paths.out_for)
            dirs = sorted(d for d in root.glob("*/*") if (d / "untraced").is_dir() and (d / "count").is_dir()
                          and traced_complete(d / "traced")) if root.is_dir() else []
            if not dirs:
                plan.skip(f"ledger_{p}_{m}", f"no complete profiles under {paths.rel(root)}")
                continue
            an = plan.root / f"ledger_{p}_{m}"
            pk = peaks_file(p)
            if not plan.run(f"ledger_{p}_{m}", [PY, "-m", "dlmeval.profile.analyze", *map(str, dirs), "--host", p,
                                                *(["--peaks", str(pk)] if pk else []), "--out", str(an)],
                            prov=plan.root / "provenance" / f"ledger_{p}_{m}.json"):
                continue
            sm = plan.root / f"summary_{p}_{m}"
            if plan.run(f"summary_{p}_{m}", [PY, "-m", "dlmeval.profile.summary", str(an), "--preset", p,
                                             "--root", str(root), "--out", str(sm)],
                        prov=plan.root / "provenance" / f"summary_{p}_{m}.json"):
                out.append(sm)
    return out


def remaining(plan: Plan, summaries: list[Path]) -> None:
    if not summaries:
        return plan.skip("remaining", "no ledger summaries")
    from dlmeval.full import _executable  # noqa: PLC0415

    files, refs = [], []
    for sm in summaries:
        p, m = sm.name.split("_", 2)[1:]
        for c in ("B2", "c0", "B4"):
            f = sm / f"{m}.{p}.{c}.json"
            twin = next((o for o in ("B4", "B2") if o != c and _executable(m, p, o, "") == _executable(m, p, c, "")), None)
            if not f.is_file() and twin and (sm / f"{m}.{p}.{twin}.json").is_file() and not plan.dry:
                row = json.loads((sm / f"{m}.{p}.{twin}.json").read_text(encoding="utf-8"))  # profiled once (dlmeval.full)
                row.update(config=c, same_executable_as=twin)
                f.write_text(json.dumps(row, indent=1) + "\n")
            files.append(f)
            b = configs.resolve(m, p, c).build
            k = paths.out_for(p) / "kinds" / p / f"{m}_{b.key}.json" if b else None
            if k is not None and k.is_file():
                refs += ["--reference", f"{m}/{p}/{c}={k}"]
    files = [f for f in files if plan.dry or f.is_file()]
    plan.run("remaining", [PY, "-m", "dlmeval.report.remaining", *map(str, files), *refs,
                           "--hardware", str(paths.REPO / "configs" / "hardware.toml"), "--out", str(plan.root / "remaining")])


def principles(plan: Plan, paper: Path | None) -> None:
    out = plan.root / "principles"
    if plan.run("principles", [PY, "-m", "dlmeval.paper.principles.analyze", "--out", str(out)],
                prov=out / "provenance.json"):
        plan.run("principles_peaks", [PY, "-m", "dlmeval.paper.principles.peaks_check", "--out", str(out)],
                 prov=out / "provenance_peaks_check.json")
        plan.run("principles_figures", [PY, "-m", "dlmeval.paper.principles.figures", "--out", str(out),
                                        *(["--figures", str(paper / "figures")] if paper else [])],
                 prov=out / "provenance_figures.json")


def paper_outputs(plan: Plan, paper: Path) -> None:
    tvm = presets.provenance()["tvm_commit"]
    for d in sorted(plan.root.iterdir()) if not plan.dry else []:
        for j in sorted(d.glob("*.json")) if d.is_dir() else []:
            if (j.name.startswith("provenance") or j.name == "per_doc.json"
                    or d.name.startswith(("ledger_", "summary_", "replay", "provenance"))):
                continue
            plan.run(f"snapshot_{d.name}", [PY, "-m", "dlmeval.paper.snapshot", "--paper-dir", str(paper), str(j),
                                            f"{d.name}_{j.stem}" if j.stem != d.name else d.name,
                                            "--host", d.name.rsplit("_", 1)[-1] if d.name.startswith("latency_") else "all",
                                            "--tvm-commit", tvm, "--doc", paths.rel(plan.root), "--force"])
    plan.run("motivation", [PY, "-m", "dlmeval.paper.motivation", "--paper-dir", str(paper)])
    plan.run("hardware", [PY, "-m", "dlmeval.paper.hardware", "--paper-dir", str(paper)])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default=",".join(REPORTS), help=f"comma-separated: {','.join(REPORTS)}")
    p.add_argument("--presets", nargs="+", default=list(PRESETS))
    p.add_argument("--paper-dir", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    only = set(a.only.split(","))
    if bad := only - set(REPORTS):
        raise SystemExit(f"unknown reports {sorted(bad)}")
    root = paths.out() / "report" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_all"
    if not a.dry_run:
        root.mkdir(parents=True, exist_ok=False)
    plan = Plan(root, a.dry_run)
    paper = a.paper_dir.resolve() if a.paper_dir else None
    if "latency" in only:
        for pr in a.presets:
            latency(plan, pr)
    if "accuracy" in only:
        accuracy(plan)
    ev = selector(plan) if only & {"selector", "b4check", "config_cost", "completion"} else None
    if "b4check" in only and ev is not None and (a.dry_run or ev.is_file()):
        plan.run("b4check", [PY, "-m", "dlmeval.report.b4check", "--eval", str(ev), "--hosts", *a.presets,
                             "--out", str(root / "b4check")])
    if "config_cost" in only and ev is not None and (a.dry_run or ev.is_file()):
        plan.run("config_cost", [PY, "-m", "dlmeval.report.config_cost", "--eval", str(ev), "--hosts", *a.presets,
                                 "--out", str(root / "config_cost")])
    if "completion" in only and ev is not None and (a.dry_run or ev.is_file()):
        plan.run("completion", [PY, "-m", "dlmeval.report.completion", "--eval", str(ev), "--hosts", *a.presets,
                                "--out", str(root / "completion")])
    if "instrumentation" in only:
        plan.run("instrumentation", [PY, "-m", "dlmeval.report.instrumentation", "--presets", *a.presets,
                                     "--out", str(root / "instrumentation")])
    for name in ("sweeps", "deploy", "repeats"):
        if name in only:
            plan.run(name, [PY, "-m", f"dlmeval.report.{name}", "--presets", *a.presets, "--out", str(root / name)])
    if "saturation" in only:
        saturation(plan)
    if "ablation" in only:
        plan.run("ablation", [PY, "-m", "dlmeval.report.ablation", "--presets", *a.presets, "--out", str(root / "ablation")])
    if "remaining" in only:
        remaining(plan, ledgers(plan, a.presets))
    if "principles" in only:
        principles(plan, paper)
    if paper is not None:
        paper_outputs(plan, paper)
    if not a.dry_run:
        (root / "index.json").write_text(json.dumps({"code_commit": presets.code_commit(), **plan.index}, indent=1) + "\n")
    print(f"[all] {paths.rel(root)}: {len(plan.index['ran'])} ran, {len(plan.index['skipped'])} skipped, "
          f"{len(plan.index['failed'])} failed" + (" (dry run)" if a.dry_run else ""))
    return 1 if plan.index["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
