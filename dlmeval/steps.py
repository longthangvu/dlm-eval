"""One measurement step: the commands it runs, where it writes and whether it is done.

    python -m dlmeval.steps <kind> <model> [...] [--dry-run]     # scripts/05_run.sh and 03_build.sh call this

scripts/07_full.sh (dlmeval.full) expands configs/runs.toml into these steps. Every step writes under
DLMEVAL_OUT only and skips what is already finished, so a rerun resumes.

  suite <model> <config> --tasks T[,T] [--n N] [--args A] [--repeat K]
        dlmeval.run.suite: one run id per task (manifests decide resume / skip). A config `<name>@round1` or
        `@round0` runs from history/e34/copy.sh's patched copy.
  profile <model> <config> [--n 10] [--tokens 256] [--task gsm8k] [--context 0] [--args A] [--as NAME]
        dlmeval.profile.run three times (untraced, count, traced) into
        <OUT>/profile/<preset>/<model>/<NAME>/<backend>_<task>_<tokens | ctx<context>>/ (docs/06_analysis.md)
  sweep <model> <config> --axis context|budget --value V [--n 5]
        dlmeval.profile.run untraced: context = padded GSM8K of V tokens with 256 new tokens, budget = V new
        tokens. <OUT>/sweep/<preset>/<model>/<config>/{ctx|gen}<V>/
  cold <model>
        B1's cold compile: dlmeval.profile.run untraced, 1 request at 2048 tokens, with a new empty Inductor
        cache. The warm-up record (request 0) is the cold compile. <OUT>/cold/<preset>/<model>/<UTC stamp>/
  hostcount <model> [--round current|round1|round0]
        history/e34/hostcount.sh (CUDA): <OUT>/hostcount/<preset>/<model>/{B4,B4_base}@<round>.json
  log <model> --task <lm-eval task> [--n 50] [--tokens 2048]
        dlmeval.select.log on the HF loop: <OUT>/loops/<model>/<task>_<tokens>/
  kind_bench <model> <build> [--past 256,1024,2048,4096]
        dlmeval.select.kind_bench: <OUT>/kinds/<preset>/<model>_<build>.json
  microbench [--models m,...]
        dlmeval.bench.shape_invariance: <OUT>/bench/<preset>/shapeinv_<preset>.json
  build <model> <build> [--retime] [--remove]
        dlmeval.build.export with the build's flags (configs/<model>.toml), timed by dlmeval.stages (stage build).
        --retime exports an existing build again under a temporary name, records its library size and removes
        it (the timed exports of the configuration cost). --remove deletes a build this repository made (never
        a historical one) to free disk.
Builds are timed by dlmeval.stages (stage `build`: the export inventory). The configuration workflow's own stages
are scripts/04_calibrate.sh's.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dlmeval import configs, paths, presets, protocol

PY = sys.executable
CALIB = ("gsm8k", "humaneval")
SUITE_TASKS = ("gsm8k", "math500", "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "ifeval")
COMPILE = {"cuda": "compile=dyn", "rocm": "compile=dyn", "metal": "compile=auto"}  # B1 (configs/<model>.toml)


@dataclasses.dataclass
class Step:
    kind: str
    label: str
    cmds: list[list[str]]          # run in order; an empty list: nothing left to run
    out: Path | None
    done: bool
    cwd: Path = paths.REPO
    env: dict = dataclasses.field(default_factory=dict)
    note: str = ""
    after: object = None           # a callable run after the commands succeed (retime: size and cleanup)


def _rel(p: Path | None) -> str:
    return "-" if p is None else paths.rel(p)


def _stage(stage: str, preset: str, model: str | None, cmd: list[str]) -> list[str]:
    return [PY, "-m", "dlmeval.stages", stage, "--host", preset, *(["--model", model] if model else []), "--", *cmd]


def source_for(config: str) -> Path:
    """Where a configuration's runs execute: this repository, or history/e34's patched copy for `@round*`."""
    tag = config.partition("@")[2]
    if tag in ("round1", "round0"):
        return paths.out() / "e34" / "src" / f"{tag}_{presets.code_commit()[:12]}"
    return paths.REPO


def _copy_cmd(config: str) -> list[list[str]]:
    tag = config.partition("@")[2]
    if tag in ("round1", "round0") and not source_for(config).is_dir():
        return [["bash", str(paths.REPO / "history" / "e34" / "copy.sh"), tag]]
    return []


# ---- suite ------------------------------------------------------------------------------------------------------

def suite_state(model: str, preset: str, config: str, task: str, n, extra_args: str = "", repeat: int = 0) -> str:
    """'done <run id>', 'limit <run id>' (a recorded limit: finished, not rerun), 'partial <run id>' or 'new': from
    the run directories' manifests (runner arguments, request set and repeat; the artifact and code identity are
    checked by the suite when it runs)."""
    cfg = configs.resolve(model, preset, config)
    args = ",".join(x for x in (cfg.args, extra_args) if x)
    d = paths.out_for(preset) / model / preset / config
    best = "new"
    for run in sorted(d.glob(f"{model}.{preset}.{config}.{task}_{'full' if n is None else n}.*"), reverse=True):
        mf = run / "manifest.json"
        if not mf.is_file():
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        if m.get("runner_args") != args or int(m.get("repeat", 0)) != int(repeat):
            continue
        if (run / "done.json").is_file():
            return f"done {run.name}"
        if limit_record(run) is not None:
            return f"limit {run.name}"
        best = f"partial {run.name}"
    return best


def limit_record(run: Path) -> dict | None:
    """The failure record that marks a run as its configuration's limit (dlmeval.run.suite: out of memory on every
    attempt of a long-generation task), or None."""
    for f in sorted(run.glob("failed*.json"), reverse=True):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("limit"):
            return rec
    return None


def suite(model: str, preset: str, config: str, tasks, n=None, args: str = "", repeat: int = 0) -> list[Step]:
    out = []
    src = source_for(config)
    for t in tasks:
        state = suite_state(model, preset, config, t, n, args, repeat)
        cmd = [PY, "-m", "dlmeval.run.suite", model, config, "--tasks", t, *(["--n", str(n)] if n else ["--full"]),
               *(["--args", args] if args else []), *(["--repeat", str(repeat)] if repeat else [])]
        label = f"suite {model} {config} {t} n={n or 'full'}" + (f" args={args}" if args else "") + \
            (f" repeat={repeat}" if repeat else "")
        done = state.startswith(("done", "limit"))
        out.append(Step("suite", label, [] if done else [*_copy_cmd(config), cmd],
                        paths.out_for(preset) / model / preset / config, done, cwd=src, note=state))
    return out


# ---- profiles and sweeps -------------------------------------------------------------------------------------------

def _bare_or_hf(model: str, preset: str, config: str, extra_args: str) -> tuple[list[str], str]:
    cfg = configs.resolve(model, preset, config)
    args = [a for a in ",".join(x for x in (cfg.args, extra_args) if x).split(",") if a]
    flags = ["--backend", cfg.backend, "--device", cfg.device]
    if cfg.build is not None:
        flags += ["--artifact-dir", str(paths.artifact(cfg.build.artifact))]
    for a in args:
        flags += ["--arg", a]
    return flags, cfg.backend


def _kind_done(d: Path, kind: str) -> bool:
    return (d / kind / ("export.done" if kind == "traced" else "profile_summary_extra.json")).is_file()


def profile(model: str, preset: str, config: str, n: int = 10, tokens: int = 256, task: str = "gsm8k",
            context: int = 0, args: str = "", as_: str | None = None) -> Step:
    flags, backend = _bare_or_hf(model, preset, config, args)
    leaf = f"{backend}_{task}_" + (f"ctx{context}" if context else str(tokens))
    out = paths.out_for(preset) / "profile" / preset / model / (as_ or config) / leaf
    cmds = []
    split = presets.get(preset).get("trace_split")  # Metal: one Instruments recording per `split` requests
    # count before traced: a failed traced kind ends the step, and should not take the count kind with it
    for kind in ("untraced", "count", "traced"):
        if not _kind_done(out, kind):
            cmd = [PY, "-m", "dlmeval.profile.run", model, *flags, "--task", task, "--n", str(n),
                   "--max-new-tokens", str(tokens), "--kind", kind, "--out", str(out),
                   *(["--context-tokens", str(context)] if context else []),
                   *(["--trace-split", str(split)] if kind == "traced" and split else [])]
            cmds.append(cmd)
    label = f"profile {model} {as_ or config} {task} n={n} {leaf.split('_')[-1]}" + (f" args={args}" if args else "")
    done = not cmds
    return Step("profile", label, [*_copy_cmd(config), *cmds] if cmds else [], out, done, cwd=source_for(config),
                note="done" if done else f"{3 - len(cmds)}/3 kinds")


def sweep(model: str, preset: str, config: str, axis: str, value: int, n: int = 5) -> Step:
    flags, _ = _bare_or_hf(model, preset, config, "")
    if axis == "context":
        leaf, extra = f"ctx{value}", ["--context-tokens", str(value), "--max-new-tokens", "256"]
    elif axis == "budget":
        leaf, extra = f"gen{value}", ["--max-new-tokens", str(value)]
    else:
        raise SystemExit(f"sweep axis {axis!r}: context or budget")
    out = paths.out_for(preset) / "sweep" / preset / model / config / leaf
    limit = out / "untraced" / "limit.json"  # beyond the host's measured maximum (dlmeval.profile.run --limit-ok)
    hit = limit.is_file()
    done = _kind_done(out, "untraced") or hit
    # peak memory at the protocol's interval: profile runs leave the sampler off unless asked (dlmeval.profile.run)
    mem = ["--arg", f"mem_sample_ms={protocol.load()['memory']['sample_interval_ms']}"]
    cmd = [PY, "-m", "dlmeval.profile.run", model, *flags, *mem, "--task", "gsm8k", "--n", str(n), *extra,
           "--kind", "untraced", "--limit-ok", "--out", str(out)]
    return Step("sweep", f"sweep {model} {config} {leaf} n={n}", [] if done else [cmd], out, done,
                note=(f"limit: {json.loads(limit.read_text()).get('reason', '?')}" if hit else "done") if done else "new")


def cold(model: str, preset: str) -> Step:
    """B1's cold compile: a new directory (and so an empty Inductor cache) every time it runs."""
    root = paths.out_for(preset) / "cold" / preset / model
    prior = sorted(p for p in root.glob("*") if _kind_done(p, "untraced")) if root.is_dir() else []
    out = root / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    cache = out / "inductor"
    cmd = [PY, "-m", "dlmeval.profile.run", model, "--backend", "hf", "--device", presets.get(preset)["device"],
           "--arg", COMPILE[presets.backend(preset)], "--task", "gsm8k", "--n", "2", "--max-new-tokens", "2048",
           "--kind", "untraced", "--out", str(out)]
    env = {"TORCHINDUCTOR_CACHE_DIR": str(cache), "TRITON_CACHE_DIR": str(cache / "triton")}
    done = bool(prior)
    return Step("cold", f"cold {model} B1 2048", [] if done else [cmd], prior[-1] if done else out, done, env=env,
                note=f"done {prior[-1].name}" if done else "new")


# ---- host work, loop logs, microbenchmarks -----------------------------------------------------------------------

def hostcount(model: str, preset: str, round_: str = "current") -> Step:
    d = paths.out_for(preset) / "hostcount" / preset / model
    outs = [d / f"B4@{round_}.json", d / f"B4_base@{round_}.json"]
    done = all(p.is_file() for p in outs)
    partial = [p for p in outs if p.is_file()]
    cmd = ["bash", str(paths.REPO / "history" / "e34" / "hostcount.sh"), round_, model]
    note = "done" if done else ("partial: move " + ", ".join(p.name for p in partial) + " aside" if partial else "new")
    return Step("hostcount", f"hostcount {model} B4 + base @{round_}", [] if done else [cmd], d, done, note=note)


def log(model: str, preset: str, task: str, n: int = 50, tokens: int = 2048) -> Step:
    short = task.removesuffix("_local").removeprefix("minerva_")
    out = paths.out() / "loops" / model / f"{short}_{tokens}"
    done = (out / "meta.json").is_file()
    cmd = [PY, "-m", "dlmeval.select.log", model, "--lm-eval-task", task, "--n", str(n), "--max-new-tokens",
           str(tokens), "--device", presets.get(preset)["device"], "--out", str(out)]
    return Step("log", f"log {model} {short} n={n} {tokens}", [] if done else [cmd],
                out, done, note="done" if done else "new")


def kind_bench(model: str, preset: str, build: str, past: str = "256,1024,2048,4096") -> Step:
    b = configs.builds(model, preset)[build]
    out = paths.out_for(preset) / "kinds" / preset / f"{model}_{build}.json"
    done = out.is_file()
    cmd = [PY, "-m", "dlmeval.select.kind_bench", model, str(paths.artifact(b.artifact)), "--past", past,
           "--device", presets.get(preset)["device"], "--out", str(out)]
    return Step("kind_bench", f"kind_bench {model} {build}", [] if done else [cmd],
                out, done, note="done" if done else "new")


def microbench(preset: str, models: list[str]) -> Step:
    out = paths.out_for(preset) / "bench" / preset
    done = (out / f"shapeinv_{preset}.json").is_file()
    cmd = [PY, "-m", "dlmeval.bench.shape_invariance", "--host", preset, "--models", ",".join(models), "--out", str(out)]
    return Step("microbench", f"shape_invariance {','.join(models)}",
                [] if done else [cmd], out, done, note="done" if done else "new")


# ---- builds -------------------------------------------------------------------------------------------------------

def _dir_mib(d: Path) -> float:
    return round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / (1 << 20), 1)


def build(model: str, preset: str, key: str, retime: bool = False) -> Step:
    b = configs.builds(model, preset)[key]
    art = paths.artifacts() / b.artifact
    present = (art / "artifact.json").is_file()
    if not retime:
        cmd = _stage("build", preset, model, b.export_cmd(model))
        return Step("build", f"build {model} {key} ({b.artifact})", [] if present else [cmd], art, present,
                    note="present" if present else ("missing: historical, export reproduces it" if b.historical else "new"))
    rec = paths.out_for(preset) / "exports" / preset / f"{model}_{key}.json"
    tmp = f"{b.artifact}.retime"
    cmd = _stage("build", preset, model, [PY, "-m", "dlmeval.build.export", model, "--name", tmp, *b.export])

    def after():
        d = paths.artifacts() / tmp
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(json.dumps({"model": model, "preset": preset, "build": key, "artifact": b.artifact,
                                   "export": list(b.export), "dir_mib": _dir_mib(d),
                                   "library_mib": round((d / "model.so").stat().st_size / (1 << 20), 1)
                                   if (d / "model.so").is_file() else None,
                                   "code_commit": presets.code_commit()}, indent=1) + "\n")
        shutil.rmtree(d)

    done = rec.is_file()
    return Step("retime", f"retime {model} {key}", [] if done else [cmd], rec, done, after=None if done else after,
                note="done" if done else "new (wall and peak RSS: <OUT>/stages/<preset>.jsonl)")


def remove(model: str, preset: str, key: str) -> None:
    b = configs.builds(model, preset)[key]
    if b.historical:
        raise SystemExit(f"{model} {key}: {b.artifact} is a historical build; it is never removed here")
    art = paths.artifacts() / b.artifact
    if art.is_dir():
        shutil.rmtree(art)
        print(f"[steps] removed {art}")


# ---- running ------------------------------------------------------------------------------------------------------

def run(step: Step, dry_run: bool = False, show: bool = True) -> int:
    print(f"[steps] {step.label}: {step.note} -> {_rel(step.out)}", flush=True)
    if step.done or dry_run:
        for c in step.cmds if show else ():
            print("   ", " ".join(c), flush=True)
        return 0
    import os  # noqa: PLC0415

    for c in step.cmds:  # a patched copy's first command makes the copy: it starts from this repository
        cwd = step.cwd if step.cwd.is_dir() else paths.REPO
        rc = subprocess.call(c, cwd=cwd, env={**os.environ, **step.env})
        if rc:
            print(f"[steps] {step.label}: exit {rc}", flush=True)
            return rc
    if step.after is not None:
        step.after()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["suite", "profile", "sweep", "cold", "hostcount", "log", "kind_bench",
                                    "microbench", "build"])
    p.add_argument("rest", nargs="*")
    p.add_argument("--preset", default=None)
    p.add_argument("--tasks", default=",".join(CALIB))
    p.add_argument("--task", default="gsm8k")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--tokens", type=int, default=None)
    p.add_argument("--context", type=int, default=0)
    p.add_argument("--args", default="")
    p.add_argument("--as", dest="as_", default=None)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--axis", default=None)
    p.add_argument("--value", type=int, default=None)
    p.add_argument("--round", default="current")
    p.add_argument("--past", default="256,1024,2048,4096")
    p.add_argument("--models", default=",".join(configs.MODELS))
    p.add_argument("--retime", action="store_true")
    p.add_argument("--remove", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_intermixed_args(argv)
    preset = a.preset or presets.current()
    r = a.rest

    def need(k: int, what: str) -> None:
        if len(r) != k:
            p.error(f"{a.kind}: {what}")

    if a.kind == "suite":
        need(2, "<model> <config>")
        tasks = SUITE_TASKS if a.tasks == "all" else a.tasks.split(",")
        steps = suite(r[0], preset, r[1], tasks, a.n, a.args, a.repeat)
    elif a.kind == "profile":
        need(2, "<model> <config>")
        steps = [profile(r[0], preset, r[1], a.n or 10, a.tokens or 256, a.task, a.context, a.args, a.as_)]
    elif a.kind == "sweep":
        need(2, "<model> <config>")
        steps = [sweep(r[0], preset, r[1], a.axis, a.value, a.n or 5)]
    elif a.kind == "cold":
        need(1, "<model>")
        steps = [cold(r[0], preset)]
    elif a.kind == "hostcount":
        need(1, "<model>")
        steps = [hostcount(r[0], preset, a.round)]
    elif a.kind == "log":
        need(1, "<model>")
        steps = [log(r[0], preset, a.task, a.n or 50, a.tokens or 2048)]
    elif a.kind == "kind_bench":
        need(2, "<model> <build>")
        steps = [kind_bench(r[0], preset, r[1], a.past)]
    elif a.kind == "microbench":
        steps = [microbench(preset, a.models.split(","))]
    else:  # build
        if len(r) == 1 or (len(r) == 2 and r[1] == "--all"):
            keys = list(configs.builds(r[0], preset))
        elif len(r) >= 2:
            keys = r[1:]
        else:
            p.error("build: <model> <build>... | <model> (every build of the preset)")
        if a.remove:
            if a.dry_run:
                print("\n".join(f"[steps] would remove {r[0]} {k}" for k in keys))
                return 0
            for k in keys:
                remove(r[0], preset, k)
            return 0
        steps = [build(r[0], preset, k, a.retime) for k in keys]
    rc = 0
    for s in steps:
        rc = run(s, a.dry_run) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
