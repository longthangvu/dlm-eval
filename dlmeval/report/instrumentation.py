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

    python -m dlmeval.report.instrumentation --presets ws orin m4 --out <new dir>

Grid mode (item 1, protocol [prefill and decode], [peak memory per request]): every `<config>@instr` run of B0-B4 per
preset, model and task (`<DLMEVAL_OUT for the preset>/<model>/<preset>/<config>@instr/`), each against that config's
headline run of the task (dlmeval.report.runs.task_runs) on the instrumented run's requests: the identical outputs and the
latency overhead as above, and the run's prefill / decode split and peak memory. Per preset, model and config, pooled over
tasks: the request-weighted prefill share, Σ decode tokens ÷ Σ decode time, and the median and max peak memory.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from dlmeval import configs, paths
from dlmeval.report import prov, stats
from dlmeval.report.accuracy import _is_task
from dlmeval.report.runs import TASKS, requests, task_runs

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


CONFIGS = ("B0", "B1", "B2", "B3", "B4")


def instr_run(preset: str, model: str, config: str, task: str) -> Path | None:
    """The completed `<config>@instr` run of a task: the one covering the most documents, the newest among those."""
    d = paths.out_for(preset) / model / preset / f"{config}@instr"
    hits = sorted((r for r in (d.iterdir() if d.is_dir() else []) if r.name.count(".") >= 5
                   and _is_task(r.name.split(".")[3], task) and (r / "done.json").is_file()
                   and json.loads((r / "done.json").read_text()).get("ok")),
                  key=lambda r: (int(r.name.split(".")[3].rsplit("_", 1)[-1]) if r.name.split(".")[3].rsplit("_", 1)[-1].isdigit() else 0,
                                 r.name.split(".")[4]))
    return hits[-1] if hits else None


def _pool(recs: list[dict]) -> dict:
    """Prefill share, decode tokens/s and peak memory over the requests of several runs (request 0 already out)."""
    m = [(r, r.get("backend_metrics") or {}) for r in recs]
    pre = [(x["prefill_latency_s"], r["latency_s"], r["generated_tokens"]) for r, x in m if "prefill_latency_s" in x]
    mem = [x["peak_mem_above_baseline_bytes"] for _, x in m if "peak_mem_above_baseline_bytes" in x]
    out: dict = {"requests": len(recs)}
    if pre:
        out["prefill"] = {"requests": len(pre), "share": sum(p for p, _, _ in pre) / sum(t for _, t, _ in pre),
                          "mean_share": stats.mean(p / t for p, t, _ in pre if t > 0),
                          "decode_tokens_per_s": sum(g for _, _, g in pre) / sum(t - p for p, t, _ in pre)}
    if mem:
        x = next(x for _, x in m if "peak_mem_counter" in x)
        out["memory"] = {"counter": x["peak_mem_counter"], "scope": x["peak_mem_scope"], "requests": len(mem),
                         "median_gib": statistics.median(mem) / 2**30, "max_gib": max(mem) / 2**30}
    return out


def grid(presets) -> tuple[dict, list[Path]]:
    rows, pooled, inputs = [], [], []
    for preset in presets:
        for model in configs.MODELS:
            for c in CONFIGS:
                acc = []
                head = task_runs(model, preset, c)
                for task in TASKS:
                    run = instr_run(preset, model, c, task)
                    if run is None:
                        continue
                    recs = requests(run)
                    inputs.append(run / "lm_eval_requests.jsonl")
                    row = {"preset": preset, "model": model, "config": c, "task": task, "dir": str(run),
                           "summary": run_summary(recs)}
                    if task in head:
                        ref = requests(head[task])
                        inputs.append(head[task] / "lm_eval_requests.jsonl")
                        row["headline"] = str(head[task])
                        row["vs_headline"] = compare({i: ref[i] for i in recs if i in ref}, recs)
                    rows.append(row)
                    acc += [recs[i] for i in sorted(recs) if i not in WARMUP]
                if acc:
                    pooled.append({"preset": preset, "model": model, "config": c, "tasks": sum(
                        1 for r in rows if (r["preset"], r["model"], r["config"]) == (preset, model, c)), **_pool(acc)})
    return {"rows": rows, "pooled": pooled}, inputs


def render_grid(rep: dict) -> str:
    out = ["# Prefill / decode split and peak memory (item 1, instrumented runs)", "",
           "Request 0 excluded. Prefill share = Σ prefill ÷ Σ request latency; decode tok/s = Σ generated tokens ÷ "
           "Σ (latency − prefill). Peak memory is above the pre-load baseline, with the host's counter and scope.", "",
           "## A. Per preset, model and config (pooled over tasks)", "",
           "| preset | model | config | tasks | requests | prefill share | decode tok/s | peak mem median / max GiB | counter (scope) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for p in rep["pooled"]:
        pre, m = p.get("prefill"), p.get("memory")
        out.append(f"| {p['preset']} | {p['model']} | {p['config']} | {p['tasks']} | {p['requests']} | "
                   + (f"{pre['share']:.2%} | {pre['decode_tokens_per_s']:.1f}" if pre else "– | –") + " | "
                   + (f"{m['median_gib']:.2f} / {m['max_gib']:.2f} | {m['counter']} ({m['scope']})" if m else "– | –")
                   + " |")
    out += ["", "## B. Per task, against the headline run", "",
            "| preset | model | config | task | identical / paired | latency vs headline (95% CI) | prefill share | decode tok/s | peak mem median / max GiB |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        s, c = r["summary"], r.get("vs_headline")
        ident = f"{c['identical']}/{c['paired']}" if c else "–"
        lo = c["latency_overhead"] if c else None
        ov = f"{lo['delta']:+.2%} [{lo['ci'][0]:+.2%}, {lo['ci'][1]:+.2%}]" if lo and lo["delta"] is not None else "–"
        pre, m = s.get("prefill"), s.get("memory")
        out.append(f"| {r['preset']} | {r['model']} | {r['config']} | {r['task']} | {ident} | {ov} | "
                   + (f"{pre['mean_share']:.2%} | {pre['decode_tokens_per_s']:.1f}" if pre else "– | –") + " | "
                   + (f"{m['median_gib']:.2f} / {m['max_gib']:.2f}" if m else "–") + " |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", help="<label>=<run dir>: the uninstrumented reference")
    p.add_argument("--cmp", action="append", default=[], help="<label>=<run dir>, repeatable")
    p.add_argument("--presets", nargs="+", help="grid mode: every <config>@instr run of these presets")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.presets:
        rep, inputs = grid(a.presets)
        if not rep["rows"]:
            raise SystemExit(f"no <config>@instr runs for {' '.join(a.presets)}")
        out = prov.new_dir(Path(a.out))
        (out / "instrumentation.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        (out / "instrumentation.md").write_text(render_grid(rep), encoding="utf-8")
        prov.write(out, "dlmeval.report.instrumentation", inputs)
        print(render_grid(rep))
        return 0
    if not a.ref:
        p.error("--ref or --presets is required")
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
