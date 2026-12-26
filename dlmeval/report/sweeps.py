"""Context and generation-budget sweeps (items 10c, 10g): latency, throughput and peak memory as the prompt or the budget
grows, for B2 and B4 on every preset.

    python -m dlmeval.report.sweeps [--presets ws orin m4] --out <new dir>

Reads `<DLMEVAL_OUT for the preset>/sweep/<preset>/<model>/<config>/{ctx<N>,gen<N>}/untraced/` (dlmeval.steps.sweep):
`profile_requests.jsonl` (padded GSM8K, n = 5), or `limit.json` where the point is beyond the host's measured maximum
(`kv_cap`, `out of memory`), which is reported as that limit. Request 0 is excluded (the protocol's warm-up rule). Per
point: requests, mean prompt and generated tokens, mean request latency, generated tokens per second (Σ tokens ÷ Σ
latency), mean forwards, and the peak memory above the pre-load baseline (max over requests) with the counter and
scope. Per model and point, B4 ÷ B2 over the requests both ran (same ids; the outputs can differ).

Writes sweeps.json, sweeps.md and provenance.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from dlmeval import configs, paths
from dlmeval.report import prov

PRESETS = ("ws", "orin", "m4")
CONFIGS = ("B2", "B4")
AXES = {"ctx": "context", "gen": "budget"}
LEAF = re.compile(r"^(ctx|gen)(\d+)$")
WARMUP = ("0",)


def points(preset: str, model: str, config: str):
    root = paths.out_for(preset) / "sweep" / preset / model / config
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if (m := LEAF.match(d.name)):
            yield AXES[m[1]], int(m[2]), d / "untraced"


def summarize(un: Path) -> tuple[dict | None, list[Path]]:
    if (un / "limit.json").is_file():
        lim = json.loads((un / "limit.json").read_text(encoding="utf-8"))
        return {"limit": lim.get("reason"), "error": lim.get("error")}, [un / "limit.json"]
    f = un / "profile_requests.jsonl"
    if not f.is_file():
        return None, []
    recs = {r["request_id"]: r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r}
    ids = [i for i in recs if i not in WARMUP]
    if not ids:
        return None, []
    rs = [recs[i] for i in ids]
    bm = [r.get("backend_metrics") or {} for r in rs]
    lat = sum(r["latency_s"] for r in rs)
    gen = sum(r["generated_tokens"] for r in rs)
    nfe = [x["nfe"] for x in bm if x.get("nfe") is not None]
    mem = [x["peak_mem_above_baseline_bytes"] for x in bm if "peak_mem_above_baseline_bytes" in x]
    out = {"requests": len(rs), "mean_prompt_tokens": sum(r["prompt_tokens"] for r in rs) / len(rs),
           "mean_generated_tokens": gen / len(rs), "mean_latency_s": lat / len(rs),
           "gen_tok_s": gen / lat if lat else None, "mean_nfe": sum(nfe) / len(nfe) if nfe else None,
           "latency_by_id": {i: recs[i]["latency_s"] for i in ids}}
    if mem:
        x = next(x for x in bm if "peak_mem_counter" in x)
        out["memory"] = {"max_gib": max(mem) / 2**30, "counter": x["peak_mem_counter"], "scope": x["peak_mem_scope"]}
    return out, [f]


def build(presets) -> tuple[dict, list[Path]]:
    rows, inputs = [], []
    for preset in presets:
        for model in configs.MODELS:
            by = {}
            for c in CONFIGS:
                for axis, value, un in points(preset, model, c):
                    s, files = summarize(un)
                    if s is None:
                        continue
                    inputs += files
                    by[(c, axis, value)] = s
                    rows.append({"preset": preset, "model": model, "config": c, "axis": axis, "value": value,
                                 "dir": paths.rel(un), **{k: v for k, v in s.items() if k != "latency_by_id"}})
            for r in rows:
                if (r["preset"], r["model"], r["config"]) != (preset, model, "B4"):
                    continue
                a, b = by.get(("B4", r["axis"], r["value"])), by.get(("B2", r["axis"], r["value"]))
                if a and b and "latency_by_id" in a and "latency_by_id" in b:
                    ids = sorted(set(a["latency_by_id"]) & set(b["latency_by_id"]), key=int)
                    if ids:
                        r["vs_B2"] = (sum(a["latency_by_id"][i] for i in ids) / sum(b["latency_by_id"][i] for i in ids))
    order = {p: i for i, p in enumerate(presets)}
    rows.sort(key=lambda r: (order[r["preset"]], configs.MODELS.index(r["model"]), r["axis"], r["value"], r["config"]))
    return {"rows": rows}, inputs


def _f(x, fmt):
    return "–" if x is None else format(x, fmt)


def render(rep: dict) -> str:
    out = ["# Context and generation-budget sweeps (items 10c, 10g)", "",
           "Padded GSM8K, n = 5, request 0 excluded. Context: prompt padded to N tokens, 256 new tokens. Budget: GSM8K "
           "prompts, N new tokens at most. Peak memory is the max over requests above the pre-load baseline. A limit "
           "row is beyond the host's measured maximum.", ""]
    for axis in ("context", "budget"):
        out += [f"## {axis.capitalize()}", "",
                "| preset | model | N | config | requests | prompt tok | generated tok | mean latency s | gen tok/s | "
                "mean nfe | B4 ÷ B2 | peak mem GiB (counter) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rep["rows"] if r["axis"] == axis):
            head = f"| {r['preset']} | {r['model']} | {r['value']} | {r['config']} |"
            if "limit" in r:
                out.append(f"{head} limit: {r['limit']} | | | | | | | |")
                continue
            m = r.get("memory")
            out.append(f"{head} {r['requests']} | {r['mean_prompt_tokens']:.0f} | {r['mean_generated_tokens']:.0f} | "
                       f"{r['mean_latency_s']:.2f} | {_f(r['gen_tok_s'], '.1f')} | {_f(r['mean_nfe'], '.1f')} | "
                       f"{_f(r.get('vs_B2'), '.3f')} | "
                       + (f"{m['max_gib']:.2f} ({m['counter']})" if m else "–") + " |")
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--presets", nargs="+", default=list(PRESETS))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rep, inputs = build(a.presets)
    if not rep["rows"]:
        raise SystemExit(f"no sweeps for {' '.join(a.presets)}")
    out = prov.new_dir(Path(a.out))
    (out / "sweeps.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "sweeps.md").write_text(render(rep), encoding="utf-8")
    prov.write(out, "dlmeval.report.sweeps", inputs)
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
