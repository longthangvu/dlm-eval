"""Run one configuration of a model on a set of tasks, one run per task (docs/05_end_to_end.md).

    python -m dlmeval.run.suite sdar B4 --tasks gsm8k,math500 --n 50
    python -m dlmeval.run.suite sdar B0 --tasks gsm8k --full
    python -m dlmeval.run.suite sdar B2 --tasks gsm8k --n 10 --args max_new_tokens=256 --dry-run

The configuration (configs/<model>.toml, resolved for this machine's preset) gives the backend, the
artifact and the runner arguments; --args appends runner arguments (sweeps). Each task is one run
(dlmeval.manifest): <DLMEVAL_OUT>/<model>/<preset>/<config>/<run id>/ with manifest.json, the lm-eval
outputs (lm_eval_results.json/, lm_eval_requests.jsonl, lm_eval_summary.json), log.txt and
done.json. A run whose manifest matches an existing finished run is skipped; a matching unfinished
one is resumed in its directory; anything else gets a new run id. Nothing is overwritten.

Every run passes --log_samples, so each document's metrics are kept. The preset's quirks apply:
`retries` reruns a task after a transient out-of-memory error (the failed log is kept as
log.txt.oom<k>); an out-of-memory error on every attempt of a long-generation task (protocol 1.1
[long_generation]) is recorded as the configuration's limit: failed<k>.json has `limit: "oom"` and, per attempt, the
request in flight and the requests finished (progress.json); .requests_partial.jsonl keeps the finished requests'
records. `slice_hours` runs a task as a chain of processes that resume from the request cache
(dlmeval.run.lm_eval). B1 (torch.compile) keeps one Inductor cache per (model, preset) under
<DLMEVAL_OUT>/<model>/<preset>/B1/inductor.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from dlmeval import artifact, configs, devtime, envrecord, manifest, paths, presets

TASKS = ("gsm8k", "math500", "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "ifeval")
LONGGEN_TASKS = ("gsm8k_multi18", "gsm8k_multi24", "longgen_essay")  # protocol 1.1 [long_generation]
LM_EVAL_TASK = {"gsm8k": "gsm8k/gsm8k_local.yaml", "math500": "minerva_math/minerva_math500_local.yaml",
                "humaneval": "humaneval/humaneval_local.yaml", "humaneval_plus": "humaneval/humaneval_plus_local.yaml",
                "mbpp": "mbpp/mbpp_local.yaml", "mbpp_plus": "mbpp/mbpp_plus_local.yaml", "ifeval": None,
                "gsm8k_multi18": "longgen/gsm8k_multi18_local.yaml", "gsm8k_multi24": "longgen/gsm8k_multi24_local.yaml",
                "longgen_essay": "longgen/longgen_essay_local.yaml"}
EVAL_SH = paths.REPO / "dlmeval" / "run" / "eval.sh"
OOM_MARKERS = ("NvMap", "NVML_SUCCESS == r", "CUDA out of memory", "cudaErrorMemoryAllocation", "OutOfMemoryError")
SLICE_CACHE = ".slice_cache.jsonl"
SLICE_MARKER = ".slice_incomplete"
PROGRESS = "progress.json"  # dlmeval.run.lm_eval: the request in flight and the requests finished
PARTIAL = ".requests_partial.jsonl"  # dlmeval.run.lm_eval: each finished request's record, until the run succeeds


def is_done(results_dir: Path) -> bool:
    return results_dir.is_dir() and any(results_dir.glob("lm_eval_results.json/**/results_*.json"))


def is_oom(log: Path) -> bool:
    text = log.read_text(errors="replace")[-200_000:]
    return any(m in text for m in OOM_MARKERS)


def oom_failure(out: Path, attempt: int) -> dict:
    """The record of one attempt that ended out of memory: the request in flight and the requests finished before it
    (from the run's progress file; None where the run had not reached a request)."""
    prog = out / PROGRESS
    p = json.loads(prog.read_text()) if prog.is_file() else {}
    return {"kind": "oom", "attempt": attempt, "request": p.get("request"), "completed": p.get("completed"),
            "total": p.get("total")}


def task_files_sha256(task: str) -> str | None:
    """The task definition this run uses: its YAML and the scorer module beside it."""
    rel = LM_EVAL_TASK[task]
    if rel is None:
        return None
    y = paths.TASKS / rel
    files = [y, *sorted(y.parent.glob("*.py"))]
    if "include:" in y.read_text():
        files += [y.parent / line.split(":", 1)[1].strip() for line in y.read_text().splitlines() if line.startswith("include:")]
    return manifest.sha256_bytes(b"".join(f.read_bytes() for f in files))


def artifact_identity(art_dir: Path) -> dict:
    """What identifies an executable: artifact.json and the compiled library (sha256)."""
    meta = art_dir / artifact.META
    if not meta.is_file():
        raise SystemExit(f"{art_dir}: no {artifact.META} (export it first: scripts/03_build.sh)")
    lib = art_dir / f"{artifact.LIB}.so"
    return {"artifact": art_dir.name, "artifact_json_sha256": manifest.file_sha256(meta),
            "library_sha256": artifact.sha256(lib) if lib.is_file() else None}


def build_manifest(cfg: configs.Config, task: str, n, extra_args: str, allow_dirty: bool, repeat: int = 0) -> dict:
    args = ",".join(x for x in (cfg.args, extra_args) if x)
    m = {
        "model": cfg.model, "preset": cfg.preset, "config": cfg.name, "backend": cfg.backend,
        "runner_args": args, "device": cfg.device,
        "request_set": {"task": task, "limit": n, "ids": "all" if n is None else f"0..{n - 1}",
                        "task_files_sha256": task_files_sha256(task)},
        "patchset_sha256": manifest.patchset_sha256(), "protocol_sha256": manifest.protocol_sha256(),
        **manifest.code_state(allow_dirty),
    }
    if repeat:  # an independent repeat of a finished run (the protocol's repeats; a session's d = 0 rerun)
        m["repeat"] = int(repeat)
    if cfg.build is not None:
        m["build"] = {"key": cfg.build.key, "export": list(cfg.build.export), "historical": cfg.build.historical,
                      **artifact_identity(paths.artifact(cfg.build.artifact))}
    return m


def run_slices(env: dict, log: Path, out: Path, max_slices: int) -> int:
    """Run eval.sh, starting it again while the last process stopped at its time slice."""
    for k in range(max_slices):
        with open(log, "w" if k == 0 else "a") as f:
            if k:
                f.write(f"\n[suite] slice {k + 1} {time.strftime('%F %T')}\n")
                f.flush()
            # later slices start offline: the first one cached the datasets and the model
            offline = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"} if k else {}
            rc = subprocess.call(["bash", str(EVAL_SH)], cwd=paths.REPO, env={**env, **offline}, stdout=f,
                                 stderr=subprocess.STDOUT)
        if not (out / SLICE_MARKER).exists():
            return rc
        print(f"[suite] {time.strftime('%F %T')} slice {k + 1} ended ({(out / SLICE_MARKER).read_text().strip()})", flush=True)
    return 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=configs.MODELS)
    p.add_argument("config", help="configuration name (python -m dlmeval.configs <model> lists them)")
    p.add_argument("--tasks", required=True, help=f"comma-separated: {','.join(TASKS + LONGGEN_TASKS)}")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--n", type=int, help="the first N documents of each task")
    g.add_argument("--full", action="store_true", help="every document")
    p.add_argument("--preset", default=None, help="default: this machine's ($DLMEVAL_PRESET)")
    p.add_argument("--args", default="", help="extra runner args, comma-separated (sweeps)")
    p.add_argument("--allow-dirty", action="store_true", help="run from uncommitted code (recorded)")
    p.add_argument("--repeat", type=int, default=0, help="K > 0: the K-th repeat, a new run beside a finished one")
    p.add_argument("--max-slices", type=int, default=200)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    preset = a.preset or presets.current()
    if preset != presets.current() and not a.dry_run:
        raise SystemExit(f"runs execute on the preset's machine (this is {presets.current()})")
    cfg = configs.resolve(a.model, preset, a.config)
    tasks = a.tasks.split(",")
    if bad := [t for t in tasks if t not in TASKS + LONGGEN_TASKS]:
        raise SystemExit(f"unknown tasks {bad}; tasks: {', '.join(TASKS + LONGGEN_TASKS)}")
    n = None if a.full else a.n
    quirks = presets.get(preset)
    retries, slice_hours = int(quirks.get("retries", 0)), float(quirks.get("slice_hours", 0.0))

    failed = []
    for task in tasks:
        m = build_manifest(cfg, task, n, a.args, a.allow_dirty, a.repeat)
        if a.dry_run:
            prior = manifest.find(a.model, preset, cfg.name, task, n, m)
            state = "new run" if prior is None else ("done: " if (prior / "done.json").exists() else "resume: ") + prior.name
            print(f"[suite] {a.model} {preset} {cfg.name} {task} n={n or 'full'} args={m['runner_args']} -> {state}")
            continue
        out, done = manifest.start(a.model, preset, cfg.name, task, n, m)
        if done:
            print(f"[suite] done already: {out}", flush=True)
            continue
        (out / f"env_start_{int(time.time())}.json").write_text(json.dumps(envrecord.record(), indent=2) + "\n")
        env = {**os.environ, "MODEL": a.model, "BACKEND": cfg.backend, "TASK": task, "RESULTS_DIR": str(out),
               "MODEL_ARGS": m["runner_args"], "DEVICE": cfg.device, "EXTRA_ARGS": "--log_samples"}
        if cfg.build is not None:
            env["ARTIFACT_DIR"] = str(paths.artifact(cfg.build.artifact))
        if n is not None:
            env["LIMIT"] = str(n)
        if slice_hours > 0:
            env["DLM_SLICE_HOURS"] = str(slice_hours)
        if cfg.inductor:
            cache = manifest.config_dir(a.model, preset, cfg.name) / "inductor"
            env.update(TORCHINDUCTOR_CACHE_DIR=str(cache), TRITON_CACHE_DIR=str(cache / "triton"))
        log = out / "log.txt"
        print(f"[suite] {time.strftime('%F %T')} {a.model} {preset} {cfg.name} {task} n={n or 'full'} -> {out}", flush=True)
        t0 = time.time()
        busy = devtime.BusyTime().start()  # device busy time over the run (an estimate; dlmeval.devtime)
        if (out / PARTIAL).is_file() and not (out / SLICE_CACHE).is_file():  # a resumed run starts again at request 0
            (out / PARTIAL).rename(out / f"{PARTIAL}.{int(time.time())}")
        ooms = []
        for attempt in range(retries + 1):
            rc = run_slices(env, log, out, a.max_slices)
            if rc == 0 or not is_oom(log):
                break
            ooms.append(oom_failure(out, attempt + 1))
            if attempt == retries:
                break
            log.rename(log.with_name(f"{log.name}.oom{attempt + 1}"))
            if (out / PARTIAL).is_file():  # the retry starts again from the first request
                (out / PARTIAL).rename(out / f"{PARTIAL}.oom{attempt + 1}")
            print(f"[suite] {task}: transient OOM, retry {attempt + 1}/{retries}", flush=True)
        (out / f"env_end_{int(time.time())}.json").write_text(json.dumps(envrecord.record(), indent=2) + "\n")
        ok = rc == 0 and is_done(out)
        timings = {"wall_s": round(time.time() - t0, 1), "attempts": attempt + 1, **busy.stop()}
        # an out-of-memory error on every attempt of a long-generation task is the configuration's limit there
        # (protocol [long_generation] limits): recorded, and the step counts as finished (dlmeval.steps)
        limit = not ok and len(ooms) == attempt + 1 and task in LONGGEN_TASKS
        manifest.finish(out, ok=ok, timings=timings, failures=[] if ok else [f"rc={rc}", *ooms],
                        **({"limit": "oom"} if limit else {}))
        print(f"[suite] {time.strftime('%F %T')} {task} rc={rc} {timings['wall_s'] / 3600:.2f} h", flush=True)
        if ok:
            (out / SLICE_CACHE).unlink(missing_ok=True)  # the records live on in lm_eval_requests.jsonl
            (out / PARTIAL).unlink(missing_ok=True)
        else:
            failed.append(task)
    if failed:
        print(f"[suite] FAILED: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
