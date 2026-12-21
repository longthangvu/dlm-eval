"""The compiled workload a decoding configuration induces.

Built by `dlmeval.select.replay --exact --workload` per (log, d, fold) from the replayed units and
the log's other records. Every forward is mapped to the compiled call it runs as through the port's
`compiled(hf_kind, c, j=, past=, key=, first_unit=, fold=, meta=, req=)` (key: the unit's, None
outside units) hook, which returns
`(kind, dims, rows)` or None (a forward that does not run, e.g. a commit merged into the next block's
first forward). `dims` are the call's symbolic ints as the bare runner passes them to the VM, so
(kind, rows, *dims) is the CUDA-graph key (TVM `RunOrCapture` keys on (function, symbolic shape)) and
the key `dlmeval.run.bare_runner.BareForward` counts per request (`bare_keys`).

Schema (one per log run and depth):

    requests:  int
    forwards:  {"<kind>|<c>|<rows>": {"n": int, "past": {"<past>": int}}}   every compiled call but the prefill
    keys:      {"<kind>": {"N": int, "K": int, "per_request": [[N, K], ...], "n_g": {"<calls>": keys}}}
    prefill:   {"n": int, "rows": [int, ...]}                                 the log's prefill calls
    commits:   {"<kind>": int}                                                commit calls, by compiled kind
    other:     {"<hf kind>": int}                                             records the port did not map
    progress:  {"step_forwards": int, "forwards": int, "G": float, "mean_accepted": float,
                "first_guess_hit": float, "carried": {"<c>": int}}
    prompt_tokens, generated: [int, ...] per request;  max_new_tokens: int

N is a kind's calls, K its distinct executed keys; per request, since graphs live for one request
(`dlmeval.artifact.release_memory_pool` replaces the VM). `past` is dims[0] (the cache rows the call
attends over before its own rows).
"""

from __future__ import annotations

import collections

from dlmeval.select.replay import STEP_KINDS


def build(port, units: list, sims: list, recs: list[dict], reqs: list[dict], meta: dict, *, fold: bool = False) -> dict:
    """The workload of one replayed depth: `units` and `sims` (replay.simulate per unit, same order)."""
    if not hasattr(port, "compiled"):
        raise ValueError(f"{port.__name__}: no compiled(...) hook")
    req_of = {str(r["request_id"]): r for r in reqs}
    calls: dict = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))  # rid -> kind -> key
    forwards: dict = {}
    commits: collections.Counter = collections.Counter()
    other: collections.Counter = collections.Counter()
    prefill_rows: list[int] = []

    def add(rid, mapped, c):
        if mapped is None:
            return
        kind, dims, rows = mapped
        calls[rid][kind][(rows, *dims)] += 1
        f = forwards.setdefault(f"{kind}|{c}|{rows}", {"n": 0, "past": collections.Counter()})
        f["n"] += 1
        f["past"][str(dims[0]) if dims else "0"] += 1

    seen: set = set()
    for u, s in zip(units, sims):
        if not u.pasts:
            raise ValueError("workload: the log has no per-forward `past` (log with dlmeval.select.log)")
        first = u.request_id not in seen
        seen.add(u.request_id)
        for hf_kind, c, j in s["trace"]:
            add(u.request_id, port.compiled(hf_kind, c, j=j, past=u.pasts[j], key=u.key, first_unit=first, fold=fold,
                                            meta=meta, req=req_of.get(u.request_id)), c)
    for r in recs:
        if r["kind"] in STEP_KINDS and "tokens" in r:
            continue  # unit steps: simulated above (a step outside every unit is not in the loop's units either)
        if r["kind"] == "prefill":
            prefill_rows.append(len(r["ids"]))
            continue
        mapped = port.compiled(r["kind"], 0, j=0, past=r["past"], key=None, first_unit=False, fold=fold, meta=meta,
                               req=req_of.get(str(r["request_id"])))
        if r["kind"] == "commit":
            if mapped is not None:
                commits[mapped[0]] += 1
        elif mapped is None:
            other[r["kind"]] += 1
            continue
        add(str(r["request_id"]), mapped, 0)

    keys: dict = {}
    rids = [str(r["request_id"]) for r in reqs]
    for kind in sorted({k for v in calls.values() for k in v}):
        per = [[sum(calls[rid][kind].values()), len(calls[rid][kind])] for rid in rids]
        n_g = collections.Counter(n for rid in rids for n in calls[rid][kind].values())
        keys[kind] = {"N": sum(p[0] for p in per), "K": sum(p[1] for p in per), "per_request": per,
                      "n_g": {str(k): v for k, v in sorted(n_g.items())}}
    steps = sum(u.n for u in units)
    fw = sum(s["forwards"] for s in sims)
    acc = [a for s in sims for a in s["accepted"]]
    carried = collections.Counter(c for s in sims for _, c, _ in s["trace"])
    return {
        "requests": len(reqs),
        "fold": fold,
        "forwards": {k: {"n": v["n"], "past": dict(sorted(v["past"].items(), key=lambda kv: int(kv[0])))}
                     for k, v in sorted(forwards.items())},
        "keys": keys,
        "prefill": {"n": len(prefill_rows), "rows": prefill_rows},
        "commits": dict(commits),
        "other": dict(other),
        "progress": {"step_forwards": steps, "forwards": fw, "G": steps / fw if fw else 0.0,
                     "mean_accepted": sum(acc) / len(acc) if acc else 0.0,
                     "first_guess_hit": sum(a >= 1 for a in acc) / len(acc) if acc else 0.0,
                     "carried": {str(k): v for k, v in sorted(carried.items())}},
        "prompt_tokens": [int(r.get("prompt_tokens", 0)) for r in reqs],
        "generated": [int(r.get("generated", 0)) for r in reqs],
        "max_new_tokens": meta.get("max_new_tokens"),
    }


def calls_per_key(wl: dict) -> dict:
    """{kind: N/K} over the workload (executed keys; the graph break-even compares this with
    1 + capture_overhead / replay_saving)."""
    return {k: (v["N"] / v["K"] if v["K"] else 0.0) for k, v in wl["keys"].items()}
