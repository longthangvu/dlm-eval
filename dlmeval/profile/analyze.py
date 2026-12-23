"""Per-step / per-block / per-request CSVs and stacked-bar shares from dlmeval.profile.run outputs.

    python -m dlmeval.profile.analyze <config dir or matrix row dir> [...] --out <DLMEVAL_OUT>/profile/<preset>/summary

A config dir is one `run --out` (holding untraced/, traced/, count/). For each it:
  1. parses the trace (nsys_parse or xctrace_parse) into forward windows;
  2. joins them with the count run's forwards on (request_id, forward ordinal) and the untraced
     request times on request_id; checks that the three runs decoded the same tokens (out_sha) and
     issued the same number of forwards (flags mismatches instead of failing);
  3. writes steps.csv (denoising-step windows), blocks.csv, requests.csv, checks.json,
     shares.csv + shares.svg (mean step-time shares per config), and host_split.csv (per config, forward
     kind and rows: medians of the host-side split of a forward, including prefill and commit forwards).

Step parts (ms): attention, gemm, kv_copy, weight_copy, other (the forward's GPU kernels by class; the
LM head is its own part; weight_copy is a bare build's per-call weight transposes, from its kernel map), lm_head, policy_gpu (kernels launched after the forward, before the next one),
exposed_host (wall - GPU busy). For the stacked shares the GPU parts, which are summed by launch,
are scaled to the window's measured GPU-busy time, so every bar sums to the step wall time.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib

# per-forward host split (nsys_parse.host_split; absent on Metal, where the metal_* runtime counters of the
# count run stand in)
HOST_SPLIT_COLS = ("fwd_launches", "fwd_launch_ms", "fwd_tail_wait_ms", "fwd_gpu_gaps_ms", "fwd_gpu_gaps_small_ms",
                   "fwd_gpu_gaps_large_ms")
PARTS = ("attention", "gemm", "kv_copy", "weight_copy", "other", "lm_head", "policy_gpu", "exposed_host")
COLORS = {"attention": "#4C78A8", "gemm": "#72B7B2", "kv_copy": "#B279A2", "weight_copy": "#D6616B", "other": "#9D9D9D",
          "lm_head": "#F58518", "policy_gpu": "#E45756", "exposed_host": "#EECA3B"}


def _jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def _parts(w: dict, metal: bool = False) -> dict:
    def g(*keys):
        return sum(float(w.get(k, 0.0) or 0.0) for k in keys)

    if metal:
        # Metal encoder labels carry no kernel names, so the attn range's GPU time is the attention part. The
        # range wraps the whole self_attn module: on Metal "attention" is the attention *block* (QKV / output
        # projections + SDPA), not comparable with the CUDA attention-kernel class. Only with attn ranges on
        # (run.py --attn-ranges on; off by default on Metal), else it is 0.
        attn = {"attention": g("forward.attention", "attn.attention", "attn.gemm", "attn.copy", "attn.other",
                               "attn.elementwise"),
                "gemm": g("forward.gemm"), "kv_copy": g("forward.copy"), "weight_copy": g("forward.weight_copy"),
                "other": g("forward.other", "forward.elementwise")}
    else:
        attn = {"attention": g("forward.attention", "attn.attention"), "gemm": g("forward.gemm", "attn.gemm"),
                "kv_copy": g("forward.copy", "attn.copy"), "weight_copy": g("forward.weight_copy"),
                "other": g("forward.other", "attn.other", "forward.elementwise", "attn.elementwise")}
    return {
        **attn,
        "lm_head": g("lm_head.attention", "lm_head.gemm", "lm_head.copy", "lm_head.other", "lm_head.elementwise"),
        "policy_gpu": g("policy.attention", "policy.gemm", "policy.copy", "policy.weight_copy", "policy.other",
                        "policy.elementwise"),
    }


# traced window keys ("<part>.<class>") -> ledger GPU cells (dlmeval/profile/ledger.py)
_CELL_OF_CLASS = {"attention": "attn_cache", "gemm": "gemm", "copy": "kv_copy", "weight_copy": "weight_copy",
                  "elementwise": "elementwise", "other": "other_gpu"}


def ledger_gpu(w: dict) -> dict:
    """{ledger GPU cell: ms} of a traced window: the LM head range is "lm_head", work launched after the
    forward is "policy_gpu", the forward's (and its attn ranges') kernels go by class."""
    out = collections.defaultdict(float)
    for k, v in w.items():
        part, dot, cls = k.partition(".")
        if not dot or part not in ("forward", "attn", "lm_head", "policy"):
            continue
        v = float(v or 0.0)
        if part == "lm_head":
            out["lm_head"] += v
        elif part == "policy":
            out["policy_gpu"] += v
        else:
            out[_CELL_OF_CLASS.get(cls, "other_gpu")] += v
    return dict(out)


def untraced_windows(cfg: pathlib.Path) -> dict:
    """{request_id: {"start", "end", "fwd": {i: (start_ns, kind)}}} from the untraced run's host stamps
    (untraced/ranges.jsonl: "req" and "fwd" ranges, DLM_PROFILE=log); {} for runs without stamps."""
    out = {}
    reqs = [r for r in _jsonl(cfg / "untraced" / "ranges.jsonl")]
    for r in reqs:
        if r["name"] == "req":
            out[str(r["attrs"].get("id"))] = {"start": r["start"], "end": r["end"], "fwd": {}}
    spans = sorted((v["start"], v["end"], k) for k, v in out.items())
    import bisect  # noqa: PLC0415

    starts = [s for s, _, _ in spans]
    for r in reqs:
        if r["name"] != "fwd":
            continue
        j = bisect.bisect_right(starts, r["start"]) - 1
        if j < 0 or r["start"] > spans[j][1]:
            continue
        a = r["attrs"]
        out[spans[j][2]]["fwd"][int(a.get("i", len(out[spans[j][2]]["fwd"])))] = (r["start"], a.get("k"))
    return out


ROLE = {"prefill": "prefill", "commit": "commit", "refresh": "refresh"}


def read_rows(masked: int, kind: str | None, rows: int, last_row_read: set) -> int:
    """Rows whose logits the loop reads: the masked rows, plus the last row for a kind the port lists
    in ModelPort.last_row_read."""
    return min(rows, masked + 1) if kind in last_row_read and rows > 0 else masked


def ledger_config(meta: dict, tw: dict, fwd_count: dict, un: dict, ctx: dict,
                  skip: set | None = None) -> tuple[list, list, dict]:
    """(ledger.csv rows, ledger_requests.csv rows, checks) of one config: the untraced windows' walls
    (budget) with the traced windows' GPU cells (attribution), per (request, forward ordinal)."""
    from dlmeval.profile import ledger  # noqa: PLC0415
    from dlmeval.profile import roofline  # noqa: PLC0415
    from dlmeval.profile.bounds import replace_kind  # noqa: PLC0415

    peaks, dims, lm_table = ctx.get("peaks"), ctx.get("dims"), ctx.get("lm_table")
    last_row_read = set(ctx.get("last_row_read") or ())
    dtype = "fp16" if str(meta.get("device") or "").startswith(("mps", "metal")) else "bf16"
    traced = {(w["request_id"], int(w["i"])): w for w in tw["windows"]}
    rows, reqs = [], []
    chk = {"ledger_requests": 0, "ledger_closure_ok_share": None, "ledger_window_mismatch": [],
           "ledger_overflow_ms": 0.0, "ledger_below_floor": {}, "ledger_other_gpu_share": None}
    moved = {}
    gpu_total = other_total = 0.0
    traced_ids = {r["request_id"] for r in tw.get("requests", [])} or {k[0] for k in traced}
    for rid, u in sorted(un.items()):
        if rid not in traced_ids:  # not traced (--traced-n); analyze_config counts it as untraced_only
            continue
        if skip and rid in skip:  # compiled in an untraced/traced/count request: its wall holds compile time
            continue
        idx = sorted(u["fwd"])
        missing = [i for i in idx if (rid, i) not in traced]
        if missing or len(idx) != sum(1 for k in traced if k[0] == rid):
            chk["ledger_window_mismatch"].append({"request_id": rid, "untraced": len(idx),
                                                  "traced": sum(1 for k in traced if k[0] == rid)})
            continue
        wins = []
        for n, i in enumerate(idx):
            t0, kind = u["fwd"][i]
            t1 = u["fwd"][idx[n + 1]][0] if n + 1 < len(idx) else u["end"]
            w = traced[(rid, i)]
            c = fwd_count.get((rid, i), {})
            kind = kind or w.get("kind")
            role = ROLE.get(kind, "step")
            rws, past = int(w.get("rows") or c.get("rows") or 0), int(w.get("past") or c.get("past") or 0)
            read = read_rows(int(c.get("masked_in") or 0), kind, rws, last_row_read)
            lm_rows = int(c.get("logits_rows") or rws)  # the LM head's width (1 in a last_logits call)
            idle_f, idle_p = float(w.get("fwd_idle_ms") or 0.0), float(w.get("policy_idle_ms") or 0.0)
            gpu = ledger_gpu(w)
            gpu_total += sum(gpu.values())
            other_total += gpu.get("other_gpu", 0.0)
            win = ledger.Window(role=role, wall_ms=(t1 - t0) * 1e-6, gpu_busy_ms=float(w["gpu_busy_ms"]), gpu=gpu,
                                rows=rws, past=past, read_rows=read,
                                committed=int(c.get("committed", 1)) if c else 1,
                                replace=replace_kind({"model": meta.get("model"), "kind": kind, "mode": meta.get("mode")}),
                                fwd_host_share=(idle_f / (idle_f + idle_p)) if idle_f + idle_p > 0 else 0.0,
                                lm_read_ratio=ledger.lm_read_ratio((lm_table or {}).get(meta.get("model")), read, lm_rows))
            fl = (roofline.floors(dims, peaks, rws, past, read, dtype, causal_prefill=role == "prefill")
                  if peaks and dims else None)
            if fl and meta.get("compile"):
                fl = move_compiled_floors(fl, gpu, moved)
            wins.append((win, fl, i, kind, int(c.get("segments") or 1)))
        rl = ledger.request((u["end"] - u["start"]) * 1e-6, [(w, f) for w, f, *_ in wins])
        for (win, _fl, i, kind, segs), wl in zip(wins, rl.windows):
            for e in wl.entries:
                rows.append({**meta, "request_id": rid, "i": i, "kind": kind, "role": win.role, "rows": win.rows,
                             "past": win.past, "segments": segs, "cell": e.cell, "group": e.group, "ms": e.ms})
            for cell in wl.below_floor:
                chk["ledger_below_floor"][cell] = chk["ledger_below_floor"].get(cell, 0) + 1
        groups, cells = rl.by_group(), rl.by_cell()
        chk["ledger_overflow_ms"] += rl.overflow_ms
        reqs.append({**meta, "request_id": rid, "wall_ms": rl.wall_ms, "closure": rl.closure, "setup_ms": rl.setup_ms,
                     "overflow_ms": rl.overflow_ms, "windows": len(wins), "floors": bool(peaks and dims),
                     **{f"{g}_ms": v for g, v in groups.items()},
                     **{f"{g}_pct": 100 * v / rl.wall_ms for g, v in groups.items()},
                     **{f"cell_{k}_ms": v for k, v in cells.items()}})
    chk["ledger_requests"] = len(reqs)
    if meta.get("compile"):
        chk["ledger_floor_moved_ms"] = {k: round(v, 3) for k, v in moved.items()}
    if reqs:
        chk["ledger_closure_ok_share"] = sum(1 for r in reqs if abs(r["closure"] - 1.0) < 1e-6) / len(reqs)
    if gpu_total > 0:
        chk["ledger_other_gpu_share"] = other_total / gpu_total
    return rows, reqs, chk


def _prefill(prof: dict, extra: dict) -> str:
    """TVM's prefill path: "whole" (build_prefix_cache) or "chunk<rows>" (forward_cached chunks); "" for HF."""
    if prof.get("backend") != "tvm":
        return ""
    kv = dict(a.split("=", 1) for a in prof.get("args", []) if "=" in a)
    chunk = int(kv.get("prefill_chunk") or extra.get("prefill_chunk") or 0)
    chunked = str(kv.get("chunked_prefill", extra.get("chunked_prefill", False))).lower() in ("true", "1")
    if not chunk and chunked:
        chunk = int((extra.get("generation_config") or {}).get("block_size") or 32)
    return f"chunk{chunk}" if chunk else "whole"


def _compile_mode(prof: dict) -> str:
    """The run's torch.compile mode, "" when not compiled."""
    kv = dict(a.split("=", 1) for a in prof.get("args", []) if "=" in a)
    return "" if kv.get("compile", "off") in ("off", "") else kv["compile"]


# torch.compile runs mark whole forwards only: the LM head has no range and lands in gemm,
# attention written as bmm + softmax (SDAR) compiles to gemm + Triton, the cache concat fuses into Triton
# kernels. A floor whose cell then measures below it is moved, the excess only, to the cell that holds the
# work, so the request's floor total stays what HF's and the stack's is.
COMPILED_FLOOR_MOVES = (("lm_head_read", "gemm"), ("attn_cache", "gemm"), ("kv_copy", "elementwise"))


def move_compiled_floors(fl: dict, gpu: dict, moved: dict) -> dict:
    """fl with each COMPILED_FLOOR_MOVES source floor's excess over its measured cell (gpu: ledger_gpu)
    added to the target's floor; `moved` accumulates {source: ms}."""
    fl = dict(fl)
    for src, dst in COMPILED_FLOOR_MOVES:
        have = float(gpu.get("lm_head" if src == "lm_head_read" else src, 0.0) or 0.0)
        excess = max(0.0, float(fl.get(src, 0.0) or 0.0) - have)
        if excess > 0.0:
            fl[src] = float(fl[src]) - excess
            fl[dst] = float(fl.get(dst, 0.0) or 0.0) + excess
            moved[src] = moved.get(src, 0.0) + excess
    return fl


def _meta(cfg: pathlib.Path) -> dict:
    for kind in ("traced", "count", "untraced"):
        p = cfg / kind / "profile_summary_extra.json"
        if p.exists():
            m = json.loads(p.read_text())
            prof = m.get("profile", {})
            mode = ",".join(a for a in prof.get("args", []) if not a.startswith(("chunked", "prefill", "design")))
            # name: the matrix config (cfg.parent), which tells designs apart when only --artifact-dir differs
            return {"model": prof.get("model"), "name": cfg.parent.name, "config": cfg.name, "mode": mode, "prefill": _prefill(prof, m),
                    "backend": prof.get("backend"), "task": prof.get("task"), "gen_len": prof.get("max_new_tokens"),
                    "context": prof.get("context_tokens") or 0,
                    "compile": _compile_mode(prof),
                    "device": m.get("device_name") or m.get("device"), "tvm_commit": prof.get("tvm_commit")}
    raise SystemExit(f"{cfg}: no profile_summary_extra.json")


def _trace_windows(cfg: pathlib.Path, reparse: bool = False) -> dict:
    t = cfg / "traced"
    if reparse and (t / "trace.sqlite").exists():  # windows.json from an older parser lacks newer columns
        from dlmeval.profile.nsys_parse import windows  # noqa: PLC0415

        return windows(str(t / "trace.sqlite"))
    if (t / "windows.json").exists():  # parsed once by nsys_parse / xctrace_parse --json
        return json.loads((t / "windows.json").read_text())
    if (t / "trace.sqlite").exists():
        from dlmeval.profile.nsys_parse import windows  # noqa: PLC0415

        return windows(str(t / "trace.sqlite"))
    from dlmeval.profile.xctrace_parse import windows  # noqa: PLC0415

    return windows(t)


def walls(cfg: pathlib.Path, meta: dict) -> list[dict]:
    """Per untraced request: its wall, the count run's wall and the tokens. Every config has these, also
    one without a traced run (HF on m4: Instruments loses the request markers)."""
    recs = {k: {r["request_id"]: r for r in _jsonl(cfg / k / "profile_requests.jsonl")} for k in ("untraced", "count")}
    out = []
    for rid, r in recs["untraced"].items():
        c = recs["count"].get(rid, {})
        sha = (r.get("backend_metrics") or {}).get("out_sha"), (c.get("backend_metrics") or {}).get("out_sha")
        out.append({**meta, "request_id": rid, "prompt_tokens": r.get("prompt_tokens"), "generated": r.get("generated_tokens"),
                    "untraced_wall_ms": r["latency_s"] * 1e3,
                    "count_wall_ms": c["latency_s"] * 1e3 if c.get("latency_s") else None,
                    "tokens_match": None if not c else sha[0] == sha[1]})
    return out


def walls_only_config(cfg: pathlib.Path, host: str) -> dict:
    """A config run untraced + count only: walls and the untraced-vs-count token check, no ledger."""
    meta = {"host": host, **_meta(cfg)}
    w = walls(cfg, meta)
    checks = {"config": f"{cfg.parent.name}/{cfg.name}", "prefill": meta.get("prefill", ""), "walls_only": True,
              "token_mismatch": [{"request_id": r["request_id"]} for r in w if r["tokens_match"] is False],
              "forward_mismatch": [], "unclassified": [],
              "request_mismatch": [{"kind": "count", "missing": sorted(r["request_id"] for r in w if r["tokens_match"] is None)}]
              if any(r["tokens_match"] is None for r in w) else [],
              "untraced_only": len(w), "inflation_median": None, "closure_ok_share": None, "ledger_requests": 0}
    return {"meta": meta, "steps": [], "blocks": [], "requests": [], "host_rows": [], "checks": checks, "ledger": [],
            "ledger_requests": [], "walls": w}


def analyze_config(cfg: pathlib.Path, host: str, reparse: bool = False, ctx: dict | None = None) -> dict:
    if not (cfg / "traced").is_dir():
        return walls_only_config(cfg, host)
    meta = {"host": host, **_meta(cfg)}
    tw = _trace_windows(cfg, reparse)
    fwd_count = {(f["request_id"], f["i"]): f for f in _jsonl(cfg / "count" / "forwards.jsonl")}
    recs = {k: {r["request_id"]: r for r in _jsonl(cfg / k / "profile_requests.jsonl")} for k in ("untraced", "traced", "count")}
    checks = {"config": f"{cfg.parent.name}/{cfg.name}", "prefill": meta.get("prefill", ""), "token_mismatch": [], "forward_mismatch": [], "unclassified": tw["unclassified"][:15]}
    metal = str(meta.get("device") or "").startswith(("mps", "metal"))
    # every request the traced run made must be in the trace, and so must every untraced / count request
    # the traced run made too (Instruments silently truncates its signpost table past ~8k intervals, so a
    # short trace would otherwise pass every check). A traced run over fewer requests (--traced-n: m4,
    # where xctrace saves ~18 min per request) leaves the rest untraced: counted, not flagged, and
    # outside the ledger
    in_trace = {r["request_id"] for r in tw["requests"]}
    want = set(recs["traced"]) or set(recs["untraced"]) | set(recs["count"])
    checks["request_mismatch"] = [{"kind": k, "missing": sorted((set(recs[k]) & want) - in_trace)}
                                  for k in ("untraced", "count", "traced") if (set(recs[k]) & want) - in_trace]
    checks["untraced_only"] = len(set(recs["untraced"]) - want)
    for rid, r in recs["traced"].items():
        shas = {k: recs[k].get(rid, {}).get("backend_metrics", {}).get("out_sha") for k in recs}
        if len(set(shas.values())) != 1:
            checks["token_mismatch"].append({"request_id": rid, **shas})
    by_req = collections.defaultdict(list)
    for w in tw["windows"]:
        by_req[w["request_id"]].append(w)
    steps, blocks, requests, host_rows = [], [], [], []
    for rq in tw["requests"]:
        rid = rq["request_id"]
        ws = sorted(by_req.get(rid, []), key=lambda w: w["i"])
        n_count = sum(1 for k in fwd_count if k[0] == rid)
        if n_count != len(ws):
            checks["forward_mismatch"].append({"request_id": rid, "traced": len(ws), "count": n_count})
        un = recs["untraced"].get(rid, {}).get("latency_s")
        tr = recs["traced"].get(rid, {}).get("latency_s")
        infl = (tr / un) if un and tr else None
        blk = collections.OrderedDict()
        win_sum = 0.0
        per_kind = collections.defaultdict(float)
        for w in ws:
            c = fwd_count.get((rid, w["i"]), {})
            parts = _parts(w, metal)
            gpu_sum = sum(parts.values())
            scale = (w["gpu_busy_ms"] / gpu_sum) if gpu_sum > 0 else 0.0
            win_sum += w["wall_ms"]
            per_kind[w["kind"]] += w["wall_ms"]
            bs = c.get("block_start")
            host_rows.append({**meta, "request_id": rid, "kind": w["kind"], "rows": w["rows"], "wall_ms": w["wall_ms"],
                              "gpu_busy_ms": w["gpu_busy_ms"], "exposed_host_ms": w["exposed_host_ms"],
                              "fwd_host_ms": w["fwd_host_ms"], "policy_host_ms": w["policy_host_ms"],
                              **{k: w.get(k) for k in HOST_SPLIT_COLS},
                              **{f"metal_{k}": v for k, v in (c.get("metal") or {}).items()}})
            b = blk.setdefault(bs, {"steps": 0, "step_ms": 0.0, "commit_ms": 0.0, "refresh_ms": 0.0, "kv_copy_ms": 0.0,
                                    "committed": 0})
            b["kv_copy_ms"] += parts["kv_copy"] + float(w.get("policy.copy", 0.0) or 0.0)
            b["committed"] += int(c.get("committed", 0))
            if w["kind"] == "commit":
                b["commit_ms"] += w["wall_ms"]
            if w["kind"] == "refresh":
                b["refresh_ms"] += w["wall_ms"]
            if w["kind"] in ("prefill", "commit"):
                continue
            b["steps"] += 1
            b["step_ms"] += w["wall_ms"]
            syncs_c = c.get("syncs", {})
            steps.append({**meta, "request_id": rid, "i": w["i"], "kind": w["kind"],
                          "block_idx": list(blk).index(bs), "step_in_block": b["steps"] - 1, "rows": w["rows"],
                          "past": w["past"], "prefix_len": bs if bs is not None else c.get("start"),
                          "committed": c.get("committed"), "masked_in": c.get("masked_in"),
                          "wall_ms": w["wall_ms"], "gpu_busy_ms": w["gpu_busy_ms"], "exposed_host_ms": w["exposed_host_ms"],
                          **{f"{k}_ms": v for k, v in parts.items()},
                          **{f"{k}_scaled_ms": v * scale for k, v in parts.items()},
                          "fwd_host_ms": w["fwd_host_ms"], "policy_host_ms": w["policy_host_ms"],
                          **{k: w.get(k) for k in HOST_SPLIT_COLS},
                          **{f"metal_{k}": v for k, v in (c.get("metal") or {}).items()},
                          "syncs_trace": w.get("syncs"), "syncs_count": syncs_c.get("total") if isinstance(syncs_c, dict) else syncs_c,
                          "d2h": w.get("d2h"), "inflation": infl})
        for k, (bs, b) in enumerate(blk.items()):
            blocks.append({**meta, "request_id": rid, "block_idx": k, "block_start": bs, **b})
        requests.append({**meta, "request_id": rid, "prompt_tokens": recs["traced"].get(rid, {}).get("prompt_tokens"),
                         "generated": recs["traced"].get(rid, {}).get("generated_tokens"), "forwards": len(ws),
                         "steps": sum(1 for w in ws if w["kind"] not in ("prefill", "commit")),
                         "traced_wall_ms": rq["wall_ms"], "untraced_wall_ms": un * 1e3 if un else None, "inflation": infl,
                         "setup_ms": rq["setup_ms"], "prefill_ms": per_kind.get("prefill", 0.0),
                         "commit_ms": per_kind.get("commit", 0.0), "refresh_ms": per_kind.get("refresh", 0.0),
                         "unattributed_ms": rq["wall_ms"] - rq["setup_ms"] - win_sum, "gpu_busy_ms": rq["gpu_busy_ms"],
                         "syncs_trace": rq.get("syncs"), "graph_captures": rq.get("graph_captures"),
                         "graph_launches": rq.get("graph_launches")})
    infl = [r["inflation"] for r in requests if r["inflation"]]
    checks["inflation_median"] = sorted(infl)[len(infl) // 2] if infl else None
    checks["closure_ok_share"] = (sum(1 for r in requests if abs(r["unattributed_ms"]) < 0.05 * r["traced_wall_ms"])
                                  / len(requests)) if requests else None
    lrows, lreqs = [], []
    un_w = untraced_windows(cfg)
    if un_w:
        # torch.compile: a request that compiled a graph in any of the three runs is left out of
        # the ledger (its wall holds compile time and the recompiled graph may decode other tokens); listed
        compiling = sorted({rid for k in recs for rid, r in recs[k].items()
                            if (r.get("backend_metrics") or {}).get("dynamo_graphs_compiled")}) if meta.get("compile") else []
        lrows, lreqs, lchk = ledger_config(meta, tw, fwd_count, un_w, (ctx or {}).get(meta.get("model")) or {},
                                           set(compiling))
        if meta.get("compile"):
            lchk["ledger_skipped_compiling"] = compiling
            for lr in lreqs:
                lr.update(compiled_counts(recs, lr["request_id"]))
        checks.update(lchk)
    else:
        checks["ledger_requests"] = 0  # no untraced stamps (a run from before)
    return {"meta": meta, "steps": steps, "blocks": blocks, "requests": requests, "host_rows": host_rows,
            "checks": checks, "ledger": lrows, "ledger_requests": lreqs, "walls": walls(cfg, meta)}


def ledger_context(models: set, peaks_path: str | None) -> dict:
    """{model: {"peaks", "dims", "lm_table", "last_row_read"}}: the host's measured peaks (peaks.py),
    each model's decoder dimensions (its bare spec, the same for HF and the stack) and the call kinds
    whose last row the loop reads (ModelPort.last_row_read). Without --peaks: no floors."""
    if not peaks_path:
        return {}
    peaks = json.loads(pathlib.Path(peaks_path).read_text())
    from dlmeval import hf  # noqa: PLC0415
    from dlmeval.port import get  # noqa: PLC0415

    out = {}
    for m in models:
        port = get(m)
        port.hf_runner()._before_load()
        out[m] = {"peaks": peaks, "dims": port.bare(hf.config(port.hf_id, port.hf_revision)).config,
                  "lm_table": peaks.get("lm_head"), "last_row_read": tuple(port.last_row_read)}
    return out


IDLE_CELLS = ("host_launch", "host_policy", "setup")


def compiled_counts(recs: dict, rid) -> dict:
    """A torch.compile request's forwards, those that ran >= 1 compiled graph and its compiled-graph calls
    (HFRunner counters), from the first of untraced / count / traced that has them (runs from before the
    counters have none: {}). Past the recompile limit forwards fall back to eager; graph breaks show as > 1 call per forward."""
    for k in ("untraced", "count", "traced"):
        m = (recs.get(k, {}).get(rid) or {}).get("backend_metrics") or {}
        if "forwards_compiled" in m:
            return {"forwards_n": m["forwards"], "forwards_compiled": m["forwards_compiled"],
                    "compiled_graph_calls": m.get("compiled_graph_calls", 0)}
    return {}


def breakdown(ledger_requests: list[dict]) -> list[dict]:
    """The three-way split of the untraced request per (name, task, context), from the ledger:
    floor (the ledger's floor group), GPU idle (the exposed-host cells and the setup before the first forward)
    and GPU above floor (the rest: every GPU cell minus its floor). Means over the ledger's requests; the three
    shares sum to 100. The same definition for HF eager, torch.compile and the stack."""
    groups = collections.OrderedDict()
    for r in ledger_requests:
        groups.setdefault((r["name"], r.get("task"), int(r.get("context") or 0)), []).append(r)
    out = []
    for (name, task, ctx), rs in groups.items():
        acc = collections.defaultdict(float)
        for r in rs:
            wall = float(r["wall_ms"])
            floor = float(r.get("floor_ms") or 0.0)
            idle = sum(float(r.get(f"cell_{c}_ms") or 0.0) for c in IDLE_CELLS)
            above = wall - floor - idle
            for k, v in (("wall_ms", wall), ("floor_ms", floor), ("gpu_above_floor_ms", above), ("gpu_idle_ms", idle)):
                acc[k] += v
            for k, v in (("floor_pct", floor), ("gpu_above_floor_pct", above), ("gpu_idle_pct", idle)):
                acc[k] += 100.0 * v / wall if wall > 0 else 0.0
        n = len(rs)
        r0 = rs[0]
        # torch.compile: the share of forwards that ran compiled and the compiled-graph calls per forward (the rest
        # fell back to eager; > 1 call = graph breaks), over the requests that carry the counters; "" otherwise
        cr = [r for r in rs if str(r.get("forwards_n") or "") not in ("", "0")]
        fw = sum(int(float(r["forwards_n"])) for r in cr)
        comp = {"compiled_forward_share": sum(int(float(r["forwards_compiled"])) for r in cr) / fw if fw else "",
                "graph_calls_per_forward": sum(int(float(r["compiled_graph_calls"])) for r in cr) / fw if fw else ""}
        out.append({"host": r0.get("host"), "name": name, "model": r0.get("model"), "backend": r0.get("backend"),
                    "compile": r0.get("compile", ""), "task": task, "context": ctx, "n": n,
                    "floors": str(r0.get("floors")) == "True", **{k: v / n for k, v in acc.items()}, **comp})
    return out


def breakdown_md(rows: list[dict]) -> str:
    def _f(v, fmt):
        return format(v, fmt) if v not in ("", None) else "—"

    lines = ["| Config | Task | Ctx | n | Request (ms) | floor % | GPU above floor % | GPU idle % | Floors "
             "| Compiled fwd | Graphs / fwd |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['task']} | {r['context'] or '256 new'} | {r['n']} | {r['wall_ms']:.0f} | "
                     f"{r['floor_pct']:.1f} | {r['gpu_above_floor_pct']:.1f} | {r['gpu_idle_pct']:.1f} | "
                     f"{'yes' if r['floors'] else 'no'} | {_f(r.get('compiled_forward_share', ''), '.2f')} | "
                     f"{_f(r.get('graph_calls_per_forward', ''), '.1f')} |")
    return "\n".join(lines) + "\n"


def shares(steps: list[dict]) -> list[dict]:
    groups = collections.OrderedDict()
    for s in steps:
        key = (s["host"], s["model"], s.get("name", ""), s["mode"], s.get("prefill", ""), s["backend"], s["task"], s["gen_len"],
               s.get("context", 0))
        groups.setdefault(key, []).append(s)
    out = []
    for (host, model, name, mode, prefill, backend, task, gen, ctx), rows in groups.items():
        n = len(rows)
        mean = {p: sum((r[f"{p}_scaled_ms"] if p != "exposed_host" else r["exposed_host_ms"]) for r in rows) / n for p in PARTS}
        wall = sum(r["wall_ms"] for r in rows) / n
        infl = [r["inflation"] for r in rows if r["inflation"]]
        out.append({"host": host, "model": model, "name": name, "mode": mode, "prefill": prefill, "backend": backend, "task": task, "gen_len": gen,
                    "context": ctx, "steps": n, "step_ms": wall, **{f"{p}_ms": v for p, v in mean.items()},
                    **{f"{p}_share": (v / wall if wall else 0.0) for p, v in mean.items()},
                    "syncs_per_step": (sum(r["syncs_count"] or 0 for r in rows) / n),
                    "inflation_median": sorted(infl)[len(infl) // 2] if infl else None})
    return out


def host_split(rows: list[dict]) -> list[dict]:
    """Medians per (config, kind, rows) of the per-forward host split columns (every forward kind)."""
    groups = collections.OrderedDict()
    for r in rows:
        key = (r["host"], r["model"], r.get("name", ""), r["config"], r.get("prefill", ""), r["backend"], r["task"], r["gen_len"],
               r.get("context", 0), r["kind"], r["rows"])
        groups.setdefault(key, []).append(r)
    cols = ("wall_ms", "gpu_busy_ms", "exposed_host_ms", "fwd_host_ms", "policy_host_ms", *HOST_SPLIT_COLS)
    out = []
    for (host, model, name, config, prefill, backend, task, gen, ctx, kind, nrows), rs in groups.items():
        med = {}
        metal = sorted({k for r in rs for k in r if k.startswith("metal_")})
        for k in (*cols, *metal):
            vals = sorted(float(r[k]) for r in rs if r.get(k) is not None)
            med[k] = vals[len(vals) // 2] if vals else None
        out.append({"host": host, "model": model, "name": name, "config": config, "prefill": prefill, "backend": backend, "task": task,
                    "gen_len": gen, "context": ctx, "kind": kind, "rows": nrows, "n": len(rs), **med})
    return out


def svg(rows: list[dict], title: str) -> str:
    bar_h, gap, left, width = 18, 8, 330, 520
    h = 60 + len(rows) * (bar_h + gap) + 40
    el = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{left + width + 40}" height="{h}" font-family="sans-serif" font-size="11">',
          '<rect width="100%" height="100%" fill="white"/>', f'<text x="10" y="20" font-size="14">{title}</text>']
    x = left
    for p in PARTS:
        el.append(f'<rect x="{x}" y="30" width="10" height="10" fill="{COLORS[p]}"/><text x="{x + 13}" y="39">{p}</text>')
        x += 75
    for k, r in enumerate(rows):
        y = 55 + k * (bar_h + gap)
        label = f"{r['host']} {r.get('name') or r['model']} {r['mode'] or ''} {r['backend']}{' ' + r['prefill'] if r.get('prefill') else ''} {r['task']} {r['gen_len']}" + (f" ctx{r['context']}" if r.get("context") else "")
        el.append(f'<text x="{left - 6}" y="{y + 13}" text-anchor="end">{label}</text>')
        x = left
        for p in PARTS:
            w = width * r[f"{p}_share"]
            el.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" fill="{COLORS[p]}"/>')
            x += w
        infl = r["inflation_median"]
        el.append(f'<text x="{left + width + 4}" y="{y + 13}">{r["step_ms"]:.1f} ms'
                  f'{"" if infl is None else f" x{infl:.2f}"}</text>')
    el.append("</svg>")
    return "\n".join(el)


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _has_meta(d: pathlib.Path) -> bool:
    return any((d / k / "profile_summary_extra.json").exists() for k in ("traced", "count", "untraced"))


def expand_configs(paths) -> list[pathlib.Path]:
    """Config dirs (<row>/<backend>_<task>_<len>) as given; a matrix row dir (<out-root>/<row>) stands for its
    config dirs, in name order. A path that is neither keeps the old error (_meta)."""
    out = []
    for c in map(pathlib.Path, paths):
        kids = sorted(k for k in c.iterdir() if k.is_dir() and _has_meta(k)) if c.is_dir() and not _has_meta(c) else []
        out += kids or [c]
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("configs", nargs="+", help="config dirs, or matrix row dirs (expanded to their config dirs)")
    p.add_argument("--out", required=True)
    p.add_argument("--host")
    p.add_argument("--reparse", action="store_true", help="parse traced/trace.sqlite even where windows.json exists")
    p.add_argument("--peaks", help="the host's peaks.json (dlmeval/profile/peaks.py): adds roofline floors to the ledger")
    a = p.parse_args(argv)
    if a.host is None:
        from dlmeval.presets import current as this_host  # noqa: PLC0415

        a.host = this_host()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allsteps, allblocks, allreq, allchecks, allhost, allledger, allledreq, allwalls = [], [], [], [], [], [], [], []
    a.configs = expand_configs(a.configs)
    ctx = ledger_context({_meta(pathlib.Path(c))["model"] for c in a.configs}, a.peaks)
    for c in a.configs:
        r = analyze_config(pathlib.Path(c), a.host, a.reparse, ctx)
        allledger += r["ledger"]
        allledreq += r["ledger_requests"]
        allwalls += r["walls"]
        allsteps += r["steps"]
        allblocks += r["blocks"]
        allreq += r["requests"]
        allhost += r["host_rows"]
        allchecks.append(r["checks"])
    _write_csv(out / "steps.csv", allsteps)
    _write_csv(out / "blocks.csv", allblocks)
    _write_csv(out / "requests.csv", allreq)
    _write_csv(out / "host_split.csv", host_split(allhost))
    _write_csv(out / "ledger.csv", allledger)
    _write_csv(out / "ledger_requests.csv", allledreq)
    bd = breakdown(allledreq)
    _write_csv(out / "breakdown.csv", bd)
    (out / "breakdown.md").write_text(breakdown_md(bd))
    _write_csv(out / "walls.csv", allwalls)
    sh = shares(allsteps)
    _write_csv(out / "shares.csv", sh)
    (out / "shares.svg").write_text(svg(sh, f"Mean per-step time shares ({a.host})"))
    (out / "checks.json").write_text(json.dumps(allchecks, indent=1))
    print(json.dumps({"steps": len(allsteps), "requests": len(allreq),
                      "checks": [{k: c[k] for k in ("config", "inflation_median", "closure_ok_share")} |
                                 {"token_mismatch": len(c["token_mismatch"]), "forward_mismatch": len(c["forward_mismatch"]),
                                  "request_mismatch": len(c.get("request_mismatch", [])),
                                  "ledger_requests": c.get("ledger_requests"),
                                  "ledger_closure_ok_share": c.get("ledger_closure_ok_share"),
                                  "ledger_other_gpu_share": c.get("ledger_other_gpu_share")}
                                 for c in allchecks]}, indent=1))


if __name__ == "__main__":
    main()
