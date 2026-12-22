"""What the instrumentation costs and shows: a reference run against the same requests run with the memory sampler on
and with prefill timing (dlmeval.run.prefill), and each run's prefill / decode split and peak memory.

    python -m dlmeval.report.instrumentation --ref off=<run dir> --cmp mem=<run dir> --cmp instr=<run dir> --out <new dir>

Every run is one task's run directory (its lm_eval_requests.jsonl). Requests are paired by id; request 0 is excluded
(the protocol's warm-up rule). Per compared run, against the reference:
  - output identity: the requests whose response and generated-token count equal the reference's;
  - latency overhead: Σ latency ÷ Σ reference latency − 1 over the paired requests, with its 95% paired-bootstrap
    interval (dlmeval.report.stats.paired; 2000 resamples, seed 0).
Per run (reference included): the mean prefill share of request latency, prefill forwards per request, decode tokens/s
(where the run is instrumented), and the peak memory above the pre-load baseline (median and max over requests) with
the counter and its scope (where the sampler ran).

Writes instrumentation.json, instrumentation.md and provenance.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from dlmeval.report import prov, stats
from dlmeval.report.runs import requests

WARMUP = (0,)


def _labelled(items) -> list[tuple[str, Path]]:
    out = []
    for it in items:
        label, _, d = it.partition("=")
        if not d:
            raise SystemExit(f"expected <label>=<run dir>, got {it!r}")
        out.append((label, Path(d)))
    return out


def run_summary(recs: dict[int, dict]) -> dict:
    ids = [i for i in sorted(recs) if i not in WARMUP]
    m = [recs[i].get("backend_metrics") or {} for i in ids]
    out: dict = {"requests": len(ids)}
    pre = [(x["prefill_latency_s"], recs[i]["latency_s"], x.get("prefill_forwards"), x.get("decode_tokens_per_s"))
           for i, x in zip(ids, m) if "prefill_latency_s" in x]
    if pre:
        out["prefill"] = {"requests": len(pre),
                          "mean_share": stats.mean(p / t for p, t, _, _ in pre if t > 0),
                          "mean_prefill_s": stats.mean(p for p, _, _, _ in pre),
                          "mean_forwards": stats.mean(f or 0 for _, _, f, _ in pre),
                          "no_prefill_requests": sum(1 for _, _, f, _ in pre if not f),
                          "decode_tokens_per_s": (sum(recs[i]["generated_tokens"] for i, x in zip(ids, m)
                                                      if "prefill_latency_s" in x)
                                                  / sum(t - p for p, t, _, _ in pre))}
    mem = [x["peak_mem_above_baseline_bytes"] for x in m if "peak_mem_above_baseline_bytes" in x]
    if mem:
        first = next(x for x in m if "peak_mem_counter" in x)
        out["memory"] = {"counter": first["peak_mem_counter"], "scope": first["peak_mem_scope"],
                         "requests": len(mem), "median_gib": statistics.median(mem) / 2**30, "max_gib": max(mem) / 2**30}
    return out


def compare(ref: dict[int, dict], other: dict[int, dict]) -> dict:
    ids = sorted((set(ref) & set(other)) - set(WARMUP))
    same = [i for i in ids if ref[i]["response"] == other[i]["response"]
            and ref[i]["generated_tokens"] == other[i]["generated_tokens"]]
    lat = stats.paired({i: other[i]["latency_s"] for i in ids}, {i: ref[i]["latency_s"] for i in ids})
    return {"paired": len(ids), "identical": len(same), "differing_ids": [i for i in ids if i not in same],
            "latency_overhead": lat}


def render(rep: dict) -> str:
    out = ["# Instrumentation", "", f"Reference: `{rep['ref']['label']}` ({rep['ref']['dir']}). Request 0 excluded.", "",
           "| run | identical outputs | latency vs reference (95% CI) | prefill share | prefill fwd/req | decode tok/s | "
           "peak mem above baseline (median / max) |", "|---|---|---|---|---|---|---|"]
    for r in [rep["ref"], *rep["cmp"]]:
        s, c = r["summary"], r.get("vs_ref")
        ident = f"{c['identical']}/{c['paired']}" if c else "–"
        if c and c["latency_overhead"]["delta"] is not None:
            lo = c["latency_overhead"]
            ov = f"{lo['delta']:+.2%} [{lo['ci'][0]:+.2%}, {lo['ci'][1]:+.2%}]"
        else:
            ov = "–"
        p = s.get("prefill")
        pre = (f"{p['mean_share']:.1%}", f"{p['mean_forwards']:.2f}", f"{p['decode_tokens_per_s']:.1f}") if p else ("–",) * 3
        m = s.get("memory")
        mem = f"{m['median_gib']:.2f} / {m['max_gib']:.2f} GiB ({m['counter']}, {m['scope']})" if m else "–"
        out.append(f"| {r['label']} | {ident} | {ov} | {' | '.join(pre)} | {mem} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="<label>=<run dir>: the uninstrumented reference")
    p.add_argument("--cmp", action="append", default=[], help="<label>=<run dir>, repeatable")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    (rl, rd), cmps = _labelled([a.ref])[0], _labelled(a.cmp)
    ref = requests(rd)
    rep = {"ref": {"label": rl, "dir": str(rd), "summary": run_summary(ref)}, "cmp": []}
    for label, d in cmps:
        other = requests(d)
        rep["cmp"].append({"label": label, "dir": str(d), "summary": run_summary(other), "vs_ref": compare(ref, other)})
    out = prov.new_dir(Path(a.out))
    (out / "instrumentation.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "instrumentation.md").write_text(render(rep), encoding="utf-8")
    prov.write(out, "dlmeval.report.instrumentation", [Path(x[1]) / "lm_eval_requests.jsonl" for x in [(rl, rd), *cmps]])
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
