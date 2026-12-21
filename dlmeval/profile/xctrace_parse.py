"""Instruments (Metal System Trace) export -> the per-forward-window records of nsys_parse, on m4.

    export(<trace bundle>, <out dir>)        xctrace export of the signpost and GPU tables to XML
    python -m dlmeval.profile.xctrace_parse <out>/traced [--json windows.json]

Ranges are the os_signpost intervals of subsystem "dlm.profile" (ranges.py signpost backend; the
message is "name|k=v,..."). GPU work is the Metal GPU interval table (one row per encoder on the
GPU timeline). Like nsys_parse, an encoder is attributed (window and part) by its *launch* time: the
CPU encode start from metal-application-encoders-list, joined on encoder-id; the GPU midpoint (the
legacy method, legacy/fast-dllm-relax/m4/research/002) is only the fallback, since MPS runs about a
forward behind the host. Its class comes from its label (kernel_classes). Everything else matches
nsys_parse: gpu_busy_ms is the union clipped to the window, exposed_host_ms = wall - busy. Syncs are
not visible in the trace on Metal; they come from the count run (counter.py).

Checked on m4: Metal System Trace records the
dlm.profile signposts only with `--instrument os_signpost` (run.py traced()); the tables are
os-signpost-interval and metal-gpu-intervals, whose columns are read by <mnemonic> (start, duration,
subsystem, process, start-message; event-label, event-depth). Both tables are filtered to the launched
pid; the GPU table also carries WindowServer / loginwindow work.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
import pathlib
import subprocess
import xml.etree.ElementTree as ET

from dlmeval.profile import kernel_classes
from dlmeval.profile import ranges

SIGNPOST_SCHEMAS = ("os-signpost-interval",)
GPU_SCHEMAS = ("metal-gpu-intervals", "metal-gpu-execution-points", "gpu-intervals")
ENCODER_SCHEMA = "metal-application-encoders-list"  # CPU-side encoding interval per encoder (launch time)
MS = 1e-6


def export(trace, out) -> None:
    out = pathlib.Path(out)
    toc = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--toc"], capture_output=True, text=True,
                         check=True).stdout
    (out / "toc.xml").write_text(toc)
    schemas = {t.get("schema") for t in ET.fromstring(toc).iter("table")}
    # one GPU table is enough (the first present); metal-gpu-execution-points is ~half the size again
    gpu = next((g for g in GPU_SCHEMAS if g in schemas), None)
    for schema in (*SIGNPOST_SCHEMAS, *([gpu] if gpu else []), ENCODER_SCHEMA):
        if schema not in schemas:
            continue
        xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
        res = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", xpath], capture_output=True,
                             text=True, check=True)
        (out / f"{schema}.xml").write_text(res.stdout)


def _target_pid(out: pathlib.Path) -> str | None:
    """pid of the --launch target (toc.xml run/info/target/process[@type=launched]); None if absent."""
    toc = out / "toc.xml"
    if not toc.exists():
        return None
    for proc in ET.parse(toc).getroot().iter("process"):
        if proc.get("type") == "launched":
            return proc.get("pid")
    return None


def _rows(path: pathlib.Path) -> list[dict]:
    """Rows of an xctrace table export as {column mnemonic: value}, streamed.

    Columns are matched to the <schema><col><mnemonic> list by position: element tags are engineering types
    and repeat within a row (metal-gpu-intervals has two `duration`s and two `formatted-label`s; the
    signpost table has three `os-log-metadata`s), so keying by tag lets a later column overwrite an earlier
    one. id/ref deduplication is resolved through a (text, fmt) table filled as elements stream past. The
    value is the element text when it has any (numbers for start-time/duration), else its fmt."""
    vals: dict[str, str | None] = {}
    cols: list[str] = []
    out = []
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "schema":
            cols = [c.findtext("mnemonic") for c in el.findall("col")]
            continue
        if el.get("id"):
            t = el.text
            vals[el.get("id")] = t if t is not None and t.strip() else el.get("fmt")
        if el.tag != "row":
            continue
        rec = {}
        for name, col in zip(cols, list(el)):
            if col.tag == "sentinel":
                rec[name] = None
            elif col.get("ref"):
                rec[name] = vals.get(col.get("ref"))
            else:
                t = col.text
                rec[name] = t if t is not None and t.strip() else col.get("fmt")
        out.append(rec)
        el.clear()
    return out


def _proc_ok(fmt: str | None, pid: str | None) -> bool:
    return pid is None or (fmt or "").endswith(f"({pid})")


def _signposts(out: pathlib.Path) -> list[tuple[int, int, str]]:
    pid = _target_pid(out)
    res = []
    for r in _rows(out / "os-signpost-interval.xml"):
        if r.get("subsystem") != "dlm.profile" or not _proc_ok(r.get("process"), pid):
            continue
        msg = r.get("start-message") or ""
        s, d = int(r["start"]), int(r.get("duration") or 0)
        res.append((s, s + d, msg))
    if not res:
        raise SystemExit(f"{out}: no dlm.profile signpost intervals (was xctrace recorded with --instrument os_signpost?)")
    return sorted(res)


def _torch_ops(out: pathlib.Path, pid: str | None) -> list[tuple[int, int, str]]:
    """(start, end, op) of the PyTorch MPS profiler's op intervals (run.py wraps HF-on-MPS traced requests
    in torch.mps.profiler.profile(mode="interval")): signpost intervals of the launched process whose
    subsystem names PyTorch. The op is the message's first token (e.g. "aten::mm:..." -> "aten::mm")."""
    res = []
    for r in _rows(out / "os-signpost-interval.xml"):
        if "pytorch" not in (r.get("subsystem") or "").lower() or not _proc_ok(r.get("process"), pid):
            continue
        op = op_name(r.get("start-message") or r.get("name") or "")
        if op:
            s = int(r["start"])
            res.append((s, s + int(r.get("duration") or 0), op))
    return sorted(res)


def op_name(msg: str) -> str:
    """"aten::mm:[1x32x1536]..." -> "aten::mm"; "mm:..." -> "mm"; "" -> ""."""
    tok = (msg.strip().split() or [""])[0]
    head, sep, rest = tok.partition("::")
    return f"{head}::{rest.split(':')[0]}" if sep else tok.split(":")[0]


def _op_at(ops: list[tuple[int, int, str]], starts: list[int], t: int, mid: int | None = None) -> str | None:
    """The innermost (latest-starting) op interval containing the launch t, else the one containing `mid`,
    the middle of the encoder's GPU execution; else None. Looks back 16 intervals (op intervals nest only
    shallowly: an op and the ops it calls).

    torch.compile runs need `mid`: an encoder launches 10-120 us before its op's signpost opens, right after
    the previous op's closed, so the launch lies in no interval, and the nearest earlier op is the wrong one.
    The op interval waits for completion, so it holds the execution: true of 99,429 of the 99,432 encoders of
    the m4 smoke, and the launch names the other 3. The
    launch comes first, so eager HF attribution is unchanged."""
    for at in (t, mid):
        if at is None:
            continue
        k = bisect.bisect_right(starts, at) - 1
        for j in range(k, max(k - 16, -1), -1):
            s, e, op = ops[j]
            if s <= at <= e:
                return op
    return None


def signpost_subsystems(out) -> dict:
    """{subsystem: intervals} of the launched process (diagnostic: which signposts a recording has)."""
    out = pathlib.Path(out)
    pid = _target_pid(out)
    return dict(collections.Counter(r.get("subsystem") or "" for r in _rows(out / "os-signpost-interval.xml")
                                    if _proc_ok(r.get("process"), pid)))


def kernel_label(label: str) -> str:
    """The kernel name of a GPU interval label. With TVM_METAL_PROFILE_DISPATCH=1 each encoder carries
    the kernel name; Instruments may show it after the command buffer's label ("TVMBatched:<name>")."""
    return label.rsplit(":", 1)[-1].strip() if ":" in label and "::" not in label else label


def kernel_names(label: str) -> list[str]:
    """The kernel names of an interval Instruments merged from several encoders ("TVMBatched:a & b & c")."""
    return [n.strip() for n in kernel_label(label).split(" & ") if n.strip()]


def _encode_starts(out: pathlib.Path, pid: str | None) -> dict[str, int]:
    """encoder-id -> CPU encode start (ns) of the launched process's encoders; {} without the table."""
    p = out / f"{ENCODER_SCHEMA}.xml"
    if not p.exists():
        return {}
    return {r["encoder-id"]: int(r["start"]) for r in _rows(p)
            if r.get("encoder-id") and _proc_ok(r.get("process"), pid)}


def _gpu(out: pathlib.Path) -> list[tuple[int, int, int, str]]:
    """Depth-0 GPU intervals of the launched process as (launch, start, end, label), sorted by launch.

    launch is the CPU encode start of the interval's encoder (joined on encoder-id through
    metal-application-encoders-list): the Metal analog of nsys's launch time. MPS executes about one
    forward behind the host (median 12 ms from encode to GPU start for Fast-dLLM v2 HF on m4), so the
    GPU midpoint would attribute most forward work to the policy part. Intervals without a matching
    encoder fall back to their midpoint. The label is the event label without the
    "  ( python (pid) )  0x<encoder>" suffix, e.g. "Command Buffer 0:Compute Command 3", or the kernel
    name when TVM ran with TVM_METAL_PROFILE_DISPATCH=1 (one labelled encoder per dispatch)."""
    pid = _target_pid(out)
    enc = _encode_starts(out, pid)
    for schema in GPU_SCHEMAS:
        p = out / f"{schema}.xml"
        if p.exists():
            res = []
            for r in _rows(p):
                if not _proc_ok(r.get("process"), pid) or (r.get("event-depth") or "0") != "0":
                    continue
                s, d = int(r["start"]), int(r.get("duration") or 0)
                label = (r.get("event-label") or "").split("  (")[0].strip()
                res.append((enc.get(r.get("encoder-id"), s + d // 2), s, s + d, label))
            return sorted(res)
    raise SystemExit(f"{out}: no GPU interval table among {GPU_SCHEMAS} (see toc.xml)")


def windows(out) -> dict:
    out = pathlib.Path(out)
    sp = [(s, e, *ranges.parse(m)) for s, e, m in _signposts(out)]
    from dlmeval.build.kernel_map import kernel_key  # noqa: PLC0415

    from dlmeval.profile.nsys_parse import bare_map  # noqa: PLC0415

    gpu = _gpu(out)
    bare = bare_map(out)
    ops = _torch_ops(out, _target_pid(out)) if bare is None else []
    op_starts = [o[0] for o in ops]  # a bare build: classes from its fused module's kernel map, as on CUDA
    # Instruments records the whole process; keep the requests inside PROFILE (what nsys's
    # --capture-range=PROFILE does on CUDA), which drops run.py's warmup request
    prof = [(s, e) for s, e, n, _ in sp if n == "PROFILE"]
    reqs = [(s, e, a.get("id")) for s, e, n, a in sp
            if n == "req" and (not prof or any(ps <= s and e <= pe for ps, pe in prof))]
    fwds = sorted((s, e, a) for s, e, n, a in sp if n == "fwd")
    subs = {n: sorted((s, e) for s, e, nn, _ in sp if nn == n) for n in ("lm_head", "attn", "attn_core")}
    sub_starts = {n: [s for s, _ in v] for n, v in subs.items()}
    launches = [lt for lt, _, _, _ in gpu]
    by_start = sorted((s, e) for _, s, e, _ in gpu)
    fwd_starts = [f[0] for f in fwds]

    def inside(name, t):
        k = bisect.bisect_right(sub_starts[name], t) - 1
        return k >= 0 and subs[name][k][1] >= t

    from dlmeval.profile.nsys_parse import _union_clipped  # noqa: PLC0415

    out_w, out_r, other, op_named, in_windows = [], [], collections.Counter(), 0, 0
    for rs, re_, rid in reqs:
        lo, hi = bisect.bisect_left(fwd_starts, rs), bisect.bisect_right(fwd_starts, re_)
        fw = fwds[lo:hi]
        out_r.append({"request_id": rid, "wall_ms": (re_ - rs) * MS, "setup_ms": ((fw[0][0] if fw else re_) - rs) * MS,
                      "forwards": len(fw), "gpu_busy_ms": _union_clipped(by_start, rs, re_) * MS, "syncs": None})
        for j, (fs, fe, attrs) in enumerate(fw):
            ws_, we = fs, (fw[j + 1][0] if j + 1 < len(fw) else re_)
            acc = collections.defaultdict(float)
            for k in range(bisect.bisect_left(launches, ws_), bisect.bisect_left(launches, we)):
                t, s, e, label = gpu[k]
                in_windows += 1
                # lm_head first and anywhere in the window: TVM calls get_logits after the forward range
                part = "lm_head" if inside("lm_head", t) else \
                    ("attn" if inside("attn", t) else "forward") if fs <= t <= fe else "policy"
                if ops:  # HF on MPS: name the encoder by the torch op that encoded it
                    op = _op_at(ops, op_starts, t, (s + e) // 2)
                    op_named += op is not None
                    label = op or label
                cls, mapped = kernel_classes.classify_in(label, part), None
                if bare is not None:
                    # one kernel per interval under TVM_METAL_PROFILE_DISPATCH (a command buffer per
                    # dispatch); a merged interval gets a class only when all its kernels share one
                    names = {bare.get(kernel_key(n)) for n in kernel_names(label)}
                    mapped = names.pop() if len(names) == 1 else None
                    cls = mapped or ("other" if len(kernel_names(label)) > 1 else cls)  # mixed: unclassified
                    if cls == "lm_head":
                        part, cls = "lm_head", "gemm"
                    elif mapped and cls == "other":  # the kernel map's norms, RoPE, casts, embedding
                        cls = "elementwise"
                if part in ("forward", "attn") and inside("attn_core", t):  # HF attention core (hooks.install)
                    part, cls = "attn", "attention"
                if cls == "other" and part != "policy" and not mapped:
                    other[label[:120]] += (e - s) * MS
                acc[f"{part}.{cls}"] += (e - s) * MS
            wall, busy = (we - ws_) * MS, _union_clipped(by_start, ws_, we) * MS
            fwd_busy = _union_clipped(by_start, fs, fe) * MS
            pol_busy = _union_clipped(by_start, fe, we) * MS if we > fe else 0.0
            acc["fwd_idle_ms"] = max((fe - fs) * MS - fwd_busy, 0.0)
            acc["policy_idle_ms"] = max((we - fe) * MS - pol_busy, 0.0) if we > fe else 0.0
            out_w.append({"request_id": rid, "i": int(attrs.get("i", j)), "kind": attrs.get("k"),
                          "rows": int(attrs.get("rows", 0)), "past": int(attrs.get("past", 0)), "wall_ms": wall,
                          "fwd_host_ms": (fe - fs) * MS, "policy_host_ms": (we - fe) * MS, "gpu_busy_ms": busy,
                          "exposed_host_ms": max(wall - busy, 0.0), "syncs": None, "d2h": None, **acc})
    if bare is not None and gpu and not any(kernel_key(n) in bare for g in gpu for n in kernel_names(g[3])):
        import sys  # noqa: PLC0415

        print(f"{out}: WARNING: no GPU label matches the bare kernel map (labels like {gpu[0][3]!r})", file=sys.stderr)
    sp_xml = out / "os-signpost-interval.xml"
    return {"windows": out_w, "requests": out_r,
            "unclassified": [{"name": n, "ms": round(v, 3)} for n, v in other.most_common(40)],
            #: the recording's signpost subsystems, GPU intervals whose label
            # is in the bare kernel map, and GPU intervals named by a torch op. gpu_intervals counts the
            # whole process (load, warmup); window_intervals only those inside requests' windows, the
            # denominator of op_named
            "diag": {"signpost_subsystems": signpost_subsystems(out) if sp_xml.exists() else {},
                     "gpu_intervals": len(gpu), "window_intervals": in_windows, "torch_op_intervals": len(ops),
                     "kernel_mapped": sum(1 for g in gpu if bare and len(kernel_names(g[3])) == 1
                                          and kernel_key(kernel_names(g[3])[0]) in bare),
                     "merged_intervals": sum(1 for g in gpu if len(kernel_names(g[3])) > 1),
                     "names_mapped": sum(1 for g in gpu for n in kernel_names(g[3]) if bare and kernel_key(n) in bare),
                     "names": sum(len(kernel_names(g[3])) for g in gpu) if bare else 0,
                     "op_named": op_named}}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--json")
    a = p.parse_args(argv)
    w = windows(a.out)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(w))
    print(json.dumps({"windows": len(w["windows"]), "requests": len(w["requests"])}))


if __name__ == "__main__":
    main()
