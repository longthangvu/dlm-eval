"""Profiling driver: N task prompts through a model port, untraced, traced or counted.

    python -m dlmeval.profile.run sdar --backend bare --artifact-dir <artifact> --arg guesses=0 --task gsm8k \
        --n 10 --max-new-tokens 256 --kind untraced|traced|count --out <DLMEVAL_OUT>/profile/<preset>/sdar/<config>/bare_gsm8k_256

Backends: hf (the HF-eager reference) and bare (the same loop with the model call on a bare-TVM artifact).

Kinds (each its own process, its own subdirectory of --out):
  untraced  ground truth: per-request wall time (dlmeval.run.runner), and a host timestamp at every
            forward entry and request end (DLM_PROFILE=log with only the "req" and "fwd" ranges; no
            device sync): the ledger's budget. DLM_PROFILE=off: no hooks at all.
            DLM_GPU_EVENTS=1 (CUDA): CUDA events around each forward too (gpu_total.py)
  traced    the same requests under the tracer: nsys (CUDA; DLM_PROFILE=nvtx) or xctrace Metal System
            Trace (Metal/MPS; DLM_PROFILE=signpost). Writes trace.sqlite (nsys) or the xctrace XML export
  count     per-forward kind / rows / past / start / block / masks / committed tokens / host syncs
            (hooks.Recorder + counter.SyncCounter), DLM_PROFILE=log (host-side range timestamps)

Prompts: the first N docs of the task, through the same text as lm-eval with --apply_chat_template
(the task yaml's doc_to_text, one user turn, the port's system prompt and template kwargs). One
warm-up request (doc 0) runs first and is not recorded. Every request record carries the sha1 of its
output ids, so the kinds can be checked to have decoded the same tokens.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import sys
import time

from dlmeval import paths

ROOT = paths.REPO
TASK_YAML = {"gsm8k": paths.TASKS / "gsm8k/gsm8k_local.yaml", "humaneval": paths.TASKS / "humaneval/humaneval_local.yaml"}


def _value(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text.lower(), text)


def task_texts(task: str, n: int) -> list[str]:
    """doc_to_text of the first n test docs of a local task yaml (jinja, as lm-eval renders it)."""
    import datasets  # noqa: PLC0415
    import jinja2  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_multi_constructor("!", lambda loader, suffix, node: None)  # !function tags
    cfg = yaml.load(TASK_YAML[task].read_text(), Loader=_Loader)
    ds = datasets.load_dataset(cfg["dataset_path"], cfg.get("dataset_name"), split=cfg["test_split"])
    tmpl = jinja2.Template(cfg["doc_to_text"], keep_trailing_newline=True)
    return [tmpl.render(**ds[i]) for i in range(min(n, len(ds)))]


def train_shots(task: str) -> list[str]:
    """Worked examples from the task's training split, as "Question: ...\nAnswer: ..." blocks (long-context runs)."""
    import datasets  # noqa: PLC0415

    if task != "gsm8k":
        raise SystemExit("--context-tokens is implemented for --task gsm8k only")
    ds = datasets.load_dataset("gsm8k", "main", split="train")
    return [f"Question: {d['question']}\nAnswer: {d['answer']}\n\n" for d in ds]


def long_prompts(runner, texts: list[str], task: str, target: int) -> list[str]:
    """Chat prompts of about `target` tokens: whole training examples (in split order, a different
    run of them per test doc) ahead of each test question, added until the templated prompt
    reaches `target` tokens. The result overshoots by at most one example (~100-200 tokens);
    the actual length is in profile_requests.jsonl (prompt_tokens)."""
    shots = train_shots(task)
    out = []
    for i, text in enumerate(texts):
        k, pre = i * 64, ""
        while len(runner.prompt_ids(chat_text(runner, pre + text))) < target:
            pre += shots[k % len(shots)]
            k += 1
        out.append(chat_text(runner, pre + text))
    return out


def chat_text(runner, text: str) -> str:
    """The prompt string lm-eval's --apply_chat_template path hands the runner (dlmeval.run.lm_eval)."""
    runner.load()
    msgs = runner.with_system([{"role": "user", "content": text}])
    return runner.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                **runner.CHAT_TEMPLATE_KWARGS)


def make_runner(args):
    from dlmeval.port import get  # noqa: PLC0415

    port = get(args.model)
    kw = {k: _value(v) for k, v in (a.split("=", 1) for a in args.arg)}
    kw.update(device=args.device, max_new_tokens=args.max_new_tokens, already_templated=True)
    kw.setdefault("mem_sample_ms", 0)  # profiles keep their historical setup: no memory sampler thread
    if args.backend == "bare":  # the HF runner with the model call on a bare-TVM artifact: HF hooks apply
        from dlmeval.run.bare_runner import make_runner  # noqa: PLC0415

        return port, make_runner(port, args.artifact_dir, **kw)
    return port, port.hf_runner(**kw)


def _sha(ids) -> str:
    return hashlib.sha1(json.dumps([int(t) for t in ids]).encode()).hexdigest()[:16]


def _skip_ranges(args) -> tuple[str, ...]:
    """Sub-ranges to leave out. auto: no per-layer attn ranges under os_signpost (Metal), where Instruments
    keeps only ~8k signpost intervals per recording; HF emits ~30 per forward with them, ~2 without. The traced and count runs drop the same ranges."""
    on = {"on": True, "off": False}.get(args.attn_ranges, not _is_metal(args.device))
    return () if on else ("attn", "attn_core")


def _compiled(args) -> bool:
    """An HF run with --arg compile=<mode> other than off. Its traced and count runs mark
    whole forwards only: a sub-range inside model.forward is inside the compiled frame."""
    kw = dict(a.split("=", 1) for a in args.arg if "=" in a)
    return args.backend == "hf" and kw.get("compile", "off") not in ("off", "")


def _is_metal(device: str) -> bool:
    return device.startswith(("mps", "metal"))


def inner(args) -> None:
    """Run the requests in this process (the tracer's child for traced)."""
    from dlmeval.profile import hooks  # noqa: PLC0415
    from dlmeval.profile import ranges  # noqa: PLC0415

    backend = {"untraced": "log", "traced": "nvtx" if args.device.startswith("cuda") else "signpost",
               "count": "log"}[args.kind]
    ranges.set_backend(os.environ.get("DLM_PROFILE") or backend)
    out = pathlib.Path(args.out) / (args.kind_dir or args.kind)
    out.mkdir(parents=True, exist_ok=True)
    port, runner = make_runner(args)
    runner.load()
    prof = importlib.import_module(f"dlmeval.models.{port.name}.profile")

    recorder = counter = None
    compiled = _compiled(args)
    if args.kind == "count":
        from dlmeval.profile.counter import SyncCounter  # noqa: PLC0415

        # dynamo does not compile under a TorchDispatchMode: a compiled config's count run would decode eager
        #. It counts forwards, masks and commits without the sync counter.
        counter = None if compiled else SyncCounter()
        extra = {}
        if args.backend == "bare" and _is_metal(args.device):
            from dlmeval.profile.metal_counters import MetalCounter  # noqa: PLC0415

            mc = MetalCounter(int(args.device.partition(":")[2] or 0))
            if mc.available:
                extra["metal"] = mc
        recorder = hooks.Recorder(None, counter, extra)
    events = None
    if args.kind == "untraced" and ranges.backend() == "off":  # no instrumentation at all
        uninstall = lambda: None  # noqa: E731
    elif args.kind == "untraced":  # forward-entry stamps only: no sub-ranges, no recorder
        uninstall = hooks.install(runner.model, prof.spec(runner), None, skip=("attn", "attn_core", "lm_head"))
    else:
        sp = prof.spec(runner)
        if recorder:
            recorder.spec = sp
        skip = ("attn", "attn_core", "lm_head") if compiled else _skip_ranges(args)
        uninstall = hooks.install(runner.model, sp, recorder, skip=skip)

    if args.kind == "untraced" and os.environ.get("DLM_GPU_EVENTS") == "1":
        from dlmeval.profile.gpu_total import Events  # noqa: PLC0415

        events = Events(runner.model)
        event_rows = []
    orig_generate = runner._generate

    def _generate(prompt_ids, max_new_tokens, **gen):
        if recorder:
            recorder.begin_request(_generate.rid, len(prompt_ids))
        ids, metrics = orig_generate(prompt_ids, max_new_tokens, **gen)
        if events is not None:
            rows = events.flush(_generate.rid)
            if _generate.rid != "warmup":
                event_rows.extend(rows)
        if recorder:
            recorder.end_request(len(ids))
        metrics = dict(metrics, out_sha=_sha(ids), forwards=hooks._current.ordinal)
        return ids, metrics

    runner._generate = _generate
    texts = task_texts(args.task, args.n)
    prompts = (long_prompts(runner, texts, args.task, args.context_tokens) if args.context_tokens
               else [chat_text(runner, t) for t in texts])

    def one(rid, prompt):
        hooks.new_request()
        _generate.rid = rid
        try:
            if counter is not None:
                with counter:
                    with ranges.range("req", id=rid):
                        return runner.generate(prompt, request_id=rid)
            with ranges.range("req", id=rid):
                return runner.generate(prompt, request_id=rid)
        finally:
            if args.backend == "bare":  # as dlmeval/run/lm_eval.py, between requests, outside "req"
                from dlmeval import artifact  # noqa: PLC0415

                artifact.release_memory_pool()

    t_w = time.perf_counter()
    warm = one("warmup", prompts[0])
    warmup = {"latency_s": warm.latency_s, "wall_s": time.perf_counter() - t_w,  # wall_s: generate() incl. tokenize
              "metrics": {k: v for k, v in warm.metrics.items() if k not in ("out_sha",)}}
    runner.recorder.records.clear()
    if recorder:
        recorder.forwards.clear()
        recorder.requests.clear()
    ranges.LOG.clear()
    t0 = time.perf_counter()
    sel = _request_range(args.requests, len(prompts))
    with _mps_op_intervals(args), ranges.range("PROFILE"):
        for i in sel:
            one(str(i), prompts[i])
    wall = time.perf_counter() - t0
    if events is not None:
        events.uninstall()
        with (out / "gpu_events.jsonl").open("w") as f:
            for r in event_rows:
                f.write(json.dumps(r) + "\n")
    uninstall()
    extra = {"profile": {"model": args.model, "kind": args.kind, "ranges_backend": ranges.backend(), "task": args.task, "n": len(sel),
                         "max_new_tokens": args.max_new_tokens, "context_tokens": args.context_tokens, "args": args.arg, "backend": args.backend,
                         "wall_s": wall, "tvm_commit": _tvm_commit(), "kind_dir": args.kind_dir or args.kind,
                         "warmup": warmup,
                         **({"compiled_sub_ranges": "off", "sync_counter": "off (compiled)" if args.kind == "count" else None}
                            if compiled and args.kind != "untraced" else {})}}
    runner.write_results(out, "profile")
    (out / "profile_summary_extra.json").write_text(json.dumps({**runner.summary_extra(), **extra}, indent=1, default=str))
    if args.backend == "bare" and args.artifact_dir:  # the parsers need the kernel map after the artifact is gone
        from dlmeval import artifact  # noqa: PLC0415
        from dlmeval.build import kernel_map  # noqa: PLC0415

        for name in (kernel_map.FILE, kernel_map.CALLS_FILE):
            src = pathlib.Path(artifact.resolve(args.artifact_dir)) / name
            if src.exists():
                shutil.copyfile(src, out / name)
    if recorder:
        with (out / "forwards.jsonl").open("w") as f:
            for r in recorder.forwards:
                f.write(json.dumps(r) + "\n")
        with (out / "count_requests.jsonl").open("w") as f:
            for r in recorder.requests:
                f.write(json.dumps(r) + "\n")
    if ranges.LOG:
        with (out / "ranges.jsonl").open("w") as f:
            for name, attrs, t0n, t1n, depth in ranges.LOG:
                f.write(json.dumps({"name": name, "attrs": attrs, "start": t0n, "end": t1n, "depth": depth}) + "\n")
    print(json.dumps({"kind": args.kind, "out": str(out), "requests": len(sel), "wall_s": round(wall, 2)}))


def _request_range(spec: str | None, n: int) -> range:
    """--requests "a:b": the measured requests a..b-1 of the n prompts (ids stay global); all by default.
    The warm-up request is always prompt 0."""
    if not spec:
        return range(n)
    a, _, b = spec.partition(":")
    return range(int(a or 0), min(int(b) if b else n, n))


def _tvm_commit() -> str | None:
    from dlmeval import presets  # noqa: PLC0415

    c = presets.provenance()["tvm_commit"]
    return None if c == "unknown" else c


def _absolute_paths(argv: list[str]) -> list[str]:
    """argv with the --out / --artifact-dir values made absolute (the traced child may start elsewhere)."""
    res, i = [], 0
    while i < len(argv):
        a = argv[i]
        for flag in ("--out", "--artifact-dir"):
            if a == flag and i + 1 < len(argv):
                res += [a, str(pathlib.Path(argv[i + 1]).resolve())]
                i += 2
                break
            if a.startswith(flag + "="):
                res.append(f"{flag}={pathlib.Path(a.split('=', 1)[1]).resolve()}")
                i += 1
                break
        else:
            res.append(a)
            i += 1
    return res


def _mps_op_intervals(args):
    """HF on MPS under Instruments: torch's MPS profiler emits an os_signpost interval per op, which
    xctrace_parse uses to name the GPU intervals (MPS encoders carry no op names). wait_until_completed
    is True: without it torch packs ~5.8 ops into one encoder, opened after their signposts, so the op
    containing the encode start is not the op doing the work.
    Committing and waiting per op stretches only the traced timeline; the ledger's walls come from the
    untraced run, as with TVM_METAL_PROFILE_DISPATCH."""
    from dlmeval.profile import ranges  # noqa: PLC0415

    if not (args.kind == "traced" and args.backend == "hf" and args.device.startswith("mps")
            and ranges.backend() == "signpost"):
        return contextlib.nullcontext()
    import torch  # noqa: PLC0415

    return torch.mps.profiler.profile(mode="interval", wait_until_completed=True)


def traced(args, argv) -> None:
    out = pathlib.Path(args.out) / "traced"
    out.mkdir(parents=True, exist_ok=True)
    child = [sys.executable, "-m", "dlmeval.profile.run", *_absolute_paths(argv), "--inner"]
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if args.device.startswith("cuda"):
        nsys = os.environ.get("NSYS") or shutil.which("nsys") or "/usr/local/bin/nsys"
        env.update(NSYS_NVTX_PROFILER_REGISTER_ONLY="0", DLM_PROFILE="nvtx")
        rep = out / "trace"
        cmd = [nsys, "profile", "-t", "cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-memory-usage=false",
               "--cuda-graph-trace=node",
               "--capture-range=nvtx", "--nvtx-capture=PROFILE", "--capture-range-end=stop", "-f", "true",
               "-o", str(rep), *child]
        subprocess.run(cmd, env=env, check=True, cwd=ROOT)
        subprocess.run([nsys, "export", "--type", "sqlite", "-f", "true", "-o", str(out / "trace.sqlite"),
                        str(rep) + ".nsys-rep"], check=True, cwd=ROOT)
        if not args.keep_report:
            os.remove(str(rep) + ".nsys-rep")
        (out / "export.done").write_text("ok\n")  # the traced run is complete (a resuming script skips it)
    elif not args.trace_split or args.trace_split >= args.n:
        _xctrace(child, env, out, args.keep_report)
        (out / "export.done").write_text("ok\n")  # the traced run is complete (a resuming script skips it)
    else:
        _xctrace_split(args, child, env, out)


def _xctrace(child: list[str], env: dict, out: pathlib.Path, keep_report: bool) -> None:
    """One Instruments recording of `child` into out/: record, export the tables, drop the bundle and the
    ktrace files Instruments left in $TMPDIR during the recording."""
    # TVM_METAL_PROFILE_DISPATCH: one labelled compute encoder per TVM dispatch (tvm-tirx
    # dlm/metal-dispatch-labels), so each GPU interval is one kernel; set in the traced run only
    env = dict(env, DLM_PROFILE="signpost", TVM_METAL_PROFILE_DISPATCH="1")
    from dlmeval.profile.ranges import _signpost_path  # noqa: PLC0415

    _signpost_path()  # fail here, with how to build it, rather than as an exit code from xctrace
    trace = out / "trace.trace"
    shutil.rmtree(trace, ignore_errors=True)
    # xctrace --launch need not hand the shell's environment or cwd to the target: pass what the child
    # needs explicitly (--env) and give it absolute paths (_absolute_paths)
    keep = ("DLM_PROFILE", "DLM_SIGNPOST_LIB", "PYTHONPATH", "HF_HOME", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
            "TVM_TIRX_LIBRARY_PATH", "DLM_HOST_PRESET", "DLMEVAL_PRESET", "DLMEVAL_BACKEND", "DLMEVAL_OUT",
            "DLMEVAL_ARTIFACTS", "DLMEVAL_TUNE", "DLMEVAL_TUNE_READONLY", "DLMEVAL_HISTORY", "DYLD_LIBRARY_PATH", "PYTORCH_ENABLE_MPS_FALLBACK", "HOME", "PATH",
            "TVM_METAL_PROFILE_DISPATCH")
    envs = [a for k in keep if env.get(k) for a in ("--env", f"{k}={env[k]}")]
    cmd = ["xcrun", "xctrace", "record", "--template", "Metal System Trace", "--output", str(trace), "--instrument", "os_signpost",
           *envs, "--launch", "--", *child]
    t0 = time.time()
    try:
        _record_with_grace(cmd, env, out / "profile_requests.jsonl", t0)
        from dlmeval.profile.xctrace_parse import export  # noqa: PLC0415

        export(trace, out)
    except subprocess.CalledProcessError as e:
        if not (out / "profile_requests.jsonl").exists():
            print(f"[profile] xctrace exited {e.returncode} and the traced child wrote no profile_requests.jsonl: it "
                  f"failed before finishing, and xctrace does not show its error. Run the child without xctrace to "
                  f"see it: the same command with DLM_PROFILE=signpost and --inner.", file=sys.stderr)
        # a failed recording leaves a multi-GB bundle and the child's profile_requests.jsonl; drop both,
        # so a resuming script does not take the run for done
        shutil.rmtree(trace, ignore_errors=True)
        (out / "profile_requests.jsonl").unlink(missing_ok=True)
        raise
    finally:
        _drop_ktrace(t0)
    if not keep_report:
        shutil.rmtree(trace, ignore_errors=True)


# 3600 s: with a command buffer per dispatch a full 256-token request makes ~160k GPU intervals, which
# xctrace post-processes for ~18 min at 100% of a core
XCTRACE_GRACE_S = float(os.environ.get("DLM_XCTRACE_GRACE_S", "3600"))


def _record_with_grace(cmd: list[str], env: dict, done: pathlib.Path, since: float) -> None:
    """Run `xctrace record`. The child writes `done` (its profile_requests.jsonl) when it finishes; an
    xctrace still running XCTRACE_GRACE_S after that is hung (it can outlive its target and sit idle), so it
    gets SIGTERM, then SIGKILL, and the recording
    counts as failed (CalledProcessError), which the caller cleans up and the matrix resumes."""
    proc = subprocess.Popen(cmd, env=env, cwd=ROOT)
    finished_at = None
    while proc.poll() is None:
        time.sleep(5)
        if finished_at is None and done.exists() and done.stat().st_mtime >= since:
            finished_at = time.time()
        if finished_at is not None and time.time() - finished_at > XCTRACE_GRACE_S:
            print(f"[profile] xctrace still running {XCTRACE_GRACE_S:.0f} s after its target finished: SIGTERM",
                  file=sys.stderr)
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _drop_ktrace(since: float) -> None:
    """Delete $TMPDIR/instruments*.ktrace written since `since` (Instruments leaves one per recording)."""
    for f in pathlib.Path(tempfile.gettempdir()).glob("instruments*.ktrace"):
        try:
            if f.stat().st_mtime >= since - 60:
                f.unlink()
                print(f"[profile] removed Instruments leftover {f}", file=sys.stderr)
        except OSError:
            pass
    # Metal GPU-counter scratch dirs ($TMPDIR/xrgpu_aps_*),
    # once no Instruments process can still hold them
    if subprocess.run(["pgrep", "-f", "xctrace"], capture_output=True).returncode != 0:
        for d in pathlib.Path(tempfile.gettempdir()).glob("xrgpu_aps_*"):
            try:
                if d.stat().st_mtime >= since - 60:
                    shutil.rmtree(d, ignore_errors=True) if d.is_dir() else d.unlink()
                    print(f"[profile] removed Instruments leftover {d}", file=sys.stderr)
            except OSError:
                pass


def _xctrace_split(args, child: list[str], env: dict, out: pathlib.Path) -> None:
    """--trace-split K: one recording per K requests (Instruments keeps only the tail of the os_signpost
    data, about 16 s of an HF recording), parsed per part into traced/part<k>/windows.json and merged
    into traced/windows.json + profile_requests.jsonl. A part with windows.json is reused (resumable)."""
    from dlmeval.profile.xctrace_parse import windows  # noqa: PLC0415

    merged = {"windows": [], "requests": [], "unclassified": []}
    reqs, parts = [], []
    for k, a in enumerate(range(0, args.n, args.trace_split)):
        part = out / f"part{k}"
        parts.append(part.name)
        part.mkdir(parents=True, exist_ok=True)
        if not (part / "windows.json").exists():
            _xctrace(child + ["--requests", f"{a}:{a + args.trace_split}", "--kind-dir", f"traced/part{k}"], env, part,
                     args.keep_report)
            (part / "windows.json").write_text(json.dumps(windows(part)))
            if not args.keep_report:  # the GPU interval XML alone is about 0.5 GB per recording
                for x in part.glob("*.xml"):
                    x.unlink()
        w = json.loads((part / "windows.json").read_text())
        for key in merged:
            merged[key] += w[key]
        reqs += (part / "profile_requests.jsonl").read_text().splitlines()
    (out / "windows.json").write_text(json.dumps(merged))
    (out / "profile_requests.jsonl").write_text("".join(r + "\n" for r in reqs if r.strip()))
    extra = json.loads((out / "part0" / "profile_summary_extra.json").read_text())
    extra["profile"].update(n=len(reqs), trace_parts=parts, trace_split=args.trace_split)
    (out / "profile_summary_extra.json").write_text(json.dumps(extra, indent=1, default=str))
    (out / "export.done").write_text("ok\n")


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--backend", choices=["hf", "bare"], default="hf")
    p.add_argument("--artifact-dir")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--arg", action="append", default=[], metavar="K=V", help="runner argument (repeatable)")
    p.add_argument("--task", choices=sorted(TASK_YAML), required=True)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--kind", choices=["untraced", "traced", "count"], required=True)
    p.add_argument("--context-tokens", type=int, default=0,
                   help="long-context run: pad each prompt with training examples to about this many tokens")
    p.add_argument("--out", required=True)
    p.add_argument("--keep-report", action="store_true", help="keep the .nsys-rep / .trace bundle")
    p.add_argument("--attn-ranges", choices=["auto", "on", "off"], default="auto",
                   help="per-layer attn ranges (auto: off on mps/metal, see _skip_ranges)")
    p.add_argument("--trace-split", type=int, default=0, metavar="K",
                   help="traced on Metal: one Instruments recording per K requests, merged into traced/ from traced/part<k>/ "
                        "(0, or K >= n: one recording written straight to traced/, no part dirs)")
    p.add_argument("--requests", help="a:b, measure only requests a..b-1 (ids stay global)")
    p.add_argument("--limit-ok", action="store_true",
                   help="untraced: running out of device memory, or a call beyond the build's kv_cap, is the outcome "
                        "(limit.json in the kind dir, with the reason; exit 0), not a failure. The sweeps pass it, so a "
                        "host's measured maximum is recorded")
    p.add_argument("--kind-dir", help=argparse.SUPPRESS)
    p.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.kind == "traced" and not args.inner:
        traced(args, [a for a in argv if a != "--inner"])
    elif args.limit_ok and args.kind == "untraced":
        try:
            inner(args)
        except Exception as e:  # noqa: BLE001
            reason = limit_reason(e)
            if not reason:
                raise
            out = pathlib.Path(args.out) / (args.kind_dir or args.kind)
            out.mkdir(parents=True, exist_ok=True)
            (out / "limit.json").write_text(json.dumps({
                "reason": reason, "error": f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}",
                "context_tokens": args.context_tokens, "max_new_tokens": args.max_new_tokens, "n": args.n,
                "device": args.device, "tvm_commit": _tvm_commit()}, indent=1) + "\n")
            print(f"[profile] {reason}: recorded in {out / 'limit.json'}", file=sys.stderr)
    else:
        inner(args)


def limit_reason(e: BaseException) -> str | None:
    """The host limit an error is, for --limit-ok: "out of memory", "kv_cap" (a CUDA-graph build's fixed cache is
    smaller than the call; bare_runner), or None for any other error."""
    if is_oom(e):
        return "out of memory"
    return "kv_cap" if "the artifact's kv_cap is" in str(e) else None


def is_oom(e: BaseException) -> bool:
    """A device out-of-memory error, from torch (CUDA, MPS) or the TVM runtime."""
    names = {type(x).__name__ for x in type(e).__mro__}
    text = str(e).lower()
    return "OutOfMemoryError" in names or "out of memory" in text or "cudaerrormemoryallocation" in text


if __name__ == "__main__":
    main()
