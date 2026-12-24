"""Ablations (Table 6): what each mechanism is worth, by paired request latency and by matched forward cost.

    python -m dlmeval.report.ablation [--models ...] [--presets ws orin m4] --out <new dir>

Run-level rows compare a configuration with its reference on the same requests (ids >= 1; request 0 is the warm-up),
pooled over the tasks both ran: net = 1 - T / T(ref) with a 95% paired-bootstrap interval, per-task nets, the share
of requests whose output is identical, and the net over those requests alone (fold and d change outputs; graph sets,
builds and kernels do not). Runs are found by dlmeval.report.runs: new runs first, the historical
grid as the fallback for `grid_*` cells.

  E3.1 GEMM (Nemotron; ws, orin): DLight, untuned cuBLAS, MetaSchedule against tuned + cuBLAS, d = 0..2, no graphs.
  E3.2 fold x d (SDAR): fold on against fold off on the same build, per d, graphs off.
  E3.3 concat vs in-place, request level (Fast-dLLM v2): `chain_window` against `chain_fix2`.
  E3.4 host transitions: B4 with the current loop against B4 with the loop patched back by history/e34, run in
       one session (`<OUT>/<model>/<preset>/B4@current`, `B4@round1`, `B4@round0`).
  E3.5 attention: B2 (TIR attention) against B2_dense.
  Fixes: the chain B2 -> chain_fix1 -> chain_fix2 -> chain_window -> c0, each step against the one before it
       (steps that do not apply to a model are skipped).
  Graph sets: each graph set of the twin build, and the no-graph build, against graph set {} at the same d.

Forward-level rows (E3.3, full vs partial recomputation; Fast-dLLM v2): the matched forward microbenchmark
C(32-row block) / C(8-row window) per past length, from the selection profiles (data/selector, historical) and any
`kind_bench` outputs `<OUT>/bench/<preset>/kinds_<model>_<build>.json`; concat vs in-place at the forward level
compares the kinds of `chain_window` and `chain_fix2` when both benches exist. Forward ratios and request nets are
reported apart and never combined.

Writes ablation.json, ablation.md and provenance.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dlmeval import configs, paths
from dlmeval.report import prov
from dlmeval.report import runs as R
from dlmeval.report.stats import neg, paired

PRESETS = ("ws", "orin", "m4")
NICE = {"sdar": "SDAR", "nemotron_diffusion": "Nemotron", "fast_dllm_v2": "Fast-dLLM v2"}
CHAIN = ("B2", "chain_fix1", "chain_fix2", "chain_window", "c0")
ROUNDS = ("B4@current", "B4@round1", "B4@round0")  # E3.4: one session, history/e34


def _grid(model: str, preset: str) -> list[str]:
    return [configs._cell(model, preset, c)[0] for c in configs.load(model).get("grid", {}).get(preset, [])]


def specs(model: str, preset: str) -> list[dict]:
    """The run-level ablations that apply to (model, preset): {id, title, rows: [{label, config, ref}]}."""
    have = set(configs.names(model, preset))
    grid = _grid(model, preset)
    out = []

    def add(id_, title, rows):
        rows = [r for r in rows if (r["config"] in have or r["config"] in ROUNDS) and r["ref"] in have | set(ROUNDS)]
        if rows:
            out.append({"id": id_, "title": title, "rows": rows})

    add("E3.1", "GEMM implementation (against MetaSchedule + cuBLAS)",
        [{"label": f"{impl} d={d}", "config": f"gemm_{impl}_d{d}", "ref": f"gemm_tuned_cublas_d{d}"}
         for d in (0, 1, 2) for impl in ("dlight", "cublas", "tuned")])
    off = (lambda d: f"grid_pl_d{d}") if preset == "m4" else (lambda d: f"grid_tw_d{d}_none")
    nofold = (lambda d: f"grid_nofold_pl_d{d}") if preset == "m4" else (lambda d: f"grid_nofold_tw_d{d}_none")
    if model == "sdar":  # fold off: the grid cell, else the named row (nofold_d2 on orin and m4)
        ref = {d: nofold(d) if nofold(d) in grid else f"nofold_d{d}" for d in range(4)}
        add("E3.2", "fold on against fold off (graphs off)",
            [{"label": f"fold d={d}", "config": off(d), "ref": ref[d]} for d in range(4)
             if off(d) in grid and ref[d] in have])
    add("E3.3", "in-place window against concat (request level)",
        [{"label": "in-place window", "config": "chain_window", "ref": "chain_fix2"}])
    add("E3.4", "current loop against the earlier loop rounds",
        [{"label": f"current vs {r.split('@')[1]}", "config": ROUNDS[0], "ref": r} for r in ROUNDS[1:]])
    add("E3.5", "TIR attention against dense attention (generic build)",
        [{"label": "TIR attention", "config": "B2", "ref": "B2_dense"}])
    steps = [c for c in CHAIN if c in have]
    add("fixes", "the B2 -> c0 chain, each step against the previous",
        [{"label": f"{a} -> {b}", "config": b, "ref": a} for a, b in zip(steps, steps[1:])])
    rows = []
    for name in grid:
        if name.startswith("grid_nofold_"):
            continue
        d = name.split("_d")[1][0]
        ref = f"grid_tw_d{d}_none"
        if name == ref or ref not in grid:
            continue
        what = "no-graph build" if name.startswith("grid_ng_") else "graph set " + name.split(f"_d{d}_", 1)[1]
        rows.append({"label": f"{what} d={d}", "config": name, "ref": ref})
    add("graphs", "graph sets against {} at the same d", rows)
    return out


def _ms(reqs: dict[int, dict], task: str) -> tuple[dict, dict]:
    ms = {(task, i): 1e3 * r["latency_s"] for i, r in reqs.items() if i}
    out = {(task, i): r["response"] for i, r in reqs.items() if i}
    return ms, out


def compare(model: str, preset: str, row: dict, files: list) -> dict:
    a_runs, b_runs = R.task_runs(model, preset, row["config"]), R.task_runs(model, preset, row["ref"])
    tasks = sorted(set(a_runs) & set(b_runs))
    res = {**row, "tasks": tasks, "runs": {t: [paths.rel(a_runs[t]), paths.rel(b_runs[t])] for t in tasks}}
    if not tasks:
        res["missing"] = {"config": sorted(set(R.TASKS) - set(a_runs)), "ref": sorted(set(R.TASKS) - set(b_runs))}
        return res
    A, B, OA, OB, per = {}, {}, {}, {}, {}
    for t in tasks:
        files += [a_runs[t] / "lm_eval_requests.jsonl", b_runs[t] / "lm_eval_requests.jsonl"]
        a, oa = _ms(R.requests(a_runs[t]), t)
        b, ob = _ms(R.requests(b_runs[t]), t)
        A.update(a), B.update(b), OA.update(oa), OB.update(ob)
        per[t] = neg(paired(a, b))["net"]
    common = sorted(set(A) & set(B))
    same = [k for k in common if OA[k] == OB[k]]
    ns = neg(paired({k: A[k] for k in same}, {k: B[k] for k in same}))
    res.update({**neg(paired(A, B)), "T_ms": sum(A[k] for k in common) / len(common),
                "T_ref_ms": sum(B[k] for k in common) / len(common), "task_net": per,
                "same_output": len(same) / len(common), "net_same": ns["net"], "ci_same": ns["ci"]})
    return res


# --- forward level (E3.3) --------------------------------------------------------------------------------------------
def _kind_ms(k: dict) -> dict:
    """{past: ms} of one kind, ungraphed where both are recorded (profile `forward` or kind_bench `kinds`)."""
    v = k.get("ms_nograph") or k.get("ms") or {}
    return v.get("value", v) if isinstance(v, dict) else {}


def forward_sources(model: str, preset: str) -> dict[str, Path]:
    out = {}
    p = paths.REPO / "data" / "selector" / preset / f"{model}.json"
    if p.is_file():
        out["sel (selection profile, historical)"] = p
    for f in sorted((paths.out_for(preset) / "bench" / preset).glob(f"kinds_{model}_*.json")):
        out[f.stem.removeprefix(f"kinds_{model}_")] = f
    for f in sorted((paths.out_for(preset) / "kinds" / preset).glob(f"{model}_*.json")):  # dlmeval.steps.kind_bench
        out[f.stem.removeprefix(f"{model}_")] = f
    return out


def _kinds(p: Path) -> dict:
    j = json.loads(p.read_text(encoding="utf-8"))
    return j.get("forward") or j.get("kinds") or {}


def forward(model: str, preset: str, files: list) -> list[dict]:
    if model != "fast_dllm_v2":
        return []
    out, src = [], forward_sources(model, preset)
    for name, p in src.items():
        k = _kinds(p)
        if "block" in k and "partial" in k:
            a, b = _kind_ms(k["block"]), _kind_ms(k["partial"])
            pasts = sorted(set(a) & set(b), key=int)
            if pasts:
                files.append(p)
                out.append({"id": "E3.3", "label": f"full / partial recomputation ({name})", "source": paths.rel(p),
                            "rows": [k["block"].get("rows"), k["partial"].get("rows")],
                            "ratio": {q: a[q] / b[q] for q in pasts}})
    if "chain_window" in src and "chain_fix2" in src:
        w, c = _kinds(src["chain_window"]), _kinds(src["chain_fix2"])
        for kind in sorted(set(w) & set(c)):
            a, b = _kind_ms(w[kind]), _kind_ms(c[kind])
            pasts = sorted(set(a) & set(b), key=int)
            if pasts:
                files += [src["chain_window"], src["chain_fix2"]]
                paths_ = (w[kind].get("path"), c[kind].get("path"))
                out.append({"id": "E3.3", "label": f"in-place / concat, kind {kind} ({paths_[0] or '?'} / {paths_[1] or '?'})",
                            "source": [paths.rel(src["chain_window"]), paths.rel(src["chain_fix2"])],
                            "ratio": {q: a[q] / b[q] for q in pasts}})
                asm = c[kind].get("ms_assembled") or {}
                if asm and c[kind].get("path") == "concat":
                    qs = [q for q in pasts if q in asm]
                    out.append({"id": "E3.3", "label": f"in-place / concat with the past assembled per call, kind {kind}",
                                "source": [paths.rel(src["chain_window"]), paths.rel(src["chain_fix2"])],
                                "ratio": {q: a[q] / asm[q] for q in qs}})
    return out


# --- output ----------------------------------------------------------------------------------------------------------
def build(models, presets) -> tuple[dict, list]:
    files: list = []
    rep = {"pairs": []}
    for m in models:
        for p in presets:
            if p not in configs.load(m).get("builds", {}):
                continue
            abl = [{**s, "rows": [compare(m, p, r, files) for r in s["rows"]]} for s in specs(m, p)]
            rep["pairs"].append({"model": m, "preset": p, "ablations": abl, "forward": forward(m, p, files)})
    return rep, files


def _pc(x) -> str:
    return "–" if x is None else f"{x:+.1%}"


def render(rep: dict) -> str:
    out = ["# Ablations (Table 6)", "",
           "net = 1 - T / T(ref) on the same requests (ids >= 1), pooled over the tasks both ran, with a 95% paired "
           "bootstrap; same = share of identical outputs; the net on those requests only is given apart (where outputs "
           "differ, the pooled net includes the change in output length). Forward ratios are matched microbenchmarks, reported apart.", ""]
    for pr in rep["pairs"]:
        rows = [(a, r) for a in pr["ablations"] for r in a["rows"]]
        if not any("net" in r for _, r in rows) and not pr["forward"]:
            continue
        out += [f"## {NICE.get(pr['model'], pr['model'])}, {pr['preset']}", "",
                "| ablation | row | config | ref | tasks | n | net | 95% CI | same | net, same output | T / T(ref) ms |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for a, r in rows:
            if "net" not in r:
                out.append(f"| {a['id']} | {r['label']} | {r['config']} | {r['ref']} | not run | | | | | | |")
                continue
            out.append(f"| {a['id']} | {r['label']} | {r['config']} | {r['ref']} | {len(r['tasks'])} | {r['n']} | "
                       f"{_pc(r['net'])} | [{_pc(r['ci'][0])}, {_pc(r['ci'][1])}] | {r['same_output']:.0%} | "
                       f"{_pc(r['net_same'])} [{_pc(r['ci_same'][0])}, {_pc(r['ci_same'][1])}] | "
                       f"{r['T_ms']:.0f} / {r['T_ref_ms']:.0f} |")
        if pr["forward"]:
            out += ["", "| ablation | forward comparison | ratio by past length |", "|---|---|---|"]
            out += [f"| {f['id']} | {f['label']} | " + ", ".join(f"{q}: {v:.2f}" for q, v in f["ratio"].items()) + " |"
                    for f in pr["forward"]]
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(configs.MODELS))
    p.add_argument("--presets", nargs="+", default=list(PRESETS))
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    rep, files = build(a.models, a.presets)
    out = prov.new_dir(a.out)
    (out / "ablation.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "ablation.md").write_text(render(rep), encoding="utf-8")
    prov.write(out, "dlmeval.report.ablation", files, outputs=["ablation.json", "ablation.md"])
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
