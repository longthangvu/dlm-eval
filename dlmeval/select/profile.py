"""A host's target execution profile for one model.

    python -m dlmeval.select.profile --host ws --model sdar \
        --kinds results/costmodel/ws/kinds_sdar.json --hostops results/costmodel/ws/hostops.json \
        --compile results/costmodel/ws/compile.json --peaks results/report/peaks_ws.json \
        [--policy results/costmodel/ws/policy_sdar.json] [--nograph-kinds results/costmodel/ws/kinds_sdar_ng.json] \
        [--graph results/costmodel/ws/graph_sdar_*.json] \
        --out results/costmodel/ws/sdar.json

Every cost term carries a `tier`:
  - `bound`: the vendor datasheet (hosts.toml `datasheet_*` keys; only where entered);
  - `floor`: the calibrated achievable roofline (peaks.json through dlmeval.profile.roofline);
  - `measured`: a bench on this host (kind_bench, hostops, the calibration profile).
Inputs (all JSON written by their own tools): `--kinds` is kind_bench on the twin artifact with
--graph-keys and --prefill (its `ms` are the plain functions); `--nograph-kinds` the same on the no-graph
artifact (graphs disabled: the baseline's per-forward ms); `--hostops` dlmeval.bench.hostops; `--compile`
dlmeval.select.compile_cost; `--policy` the 2e calibration profile summary (policy_gpu_ms and exposed
host per forward against carried c), optional until 2e exists; `--rest-bytes` the memory a run holds beyond
params + KV + graph pools (context, workspace, allocator), measured from a run's peak.
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib

try:
    import tomllib
except ImportError:  # Python < 3.11 (orin)
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(path: str | None) -> dict | None:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8")) if path else None


def _bare_config(artifact: str) -> dict:
    meta = json.loads((ROOT / artifact / "artifact.json").read_text(encoding="utf-8")
                      if not pathlib.Path(artifact).is_absolute()
                      else (pathlib.Path(artifact) / "artifact.json").read_text(encoding="utf-8"))
    cfg = meta["bare_config"]
    return ast.literal_eval(cfg) if isinstance(cfg, str) else cfg


def _floor_ms(cfg: dict, peaks: dict, rows: int, past: int) -> float:
    from dlmeval.profile import roofline  # noqa: PLC0415

    return round(sum(roofline.floors(cfg, peaks, rows, past, dtype=peaks.get("dtype", "bf16")).values()), 4)


def calibration_rest(prof: dict, run_dir: str, peak_key: str) -> tuple[int, str]:
    """Device bytes beyond params + KV + graph pools (context, workspace, allocator; the OS on unified memory), from
    the calibration profile's untraced run (`dlmeval.profile.run --kind untraced`), which is a selector input under
    the calibration protocol; evaluation runs are not. peak - params - KV - the largest request's graphs, where the
    run graphed every kind listed in its summary. `peak_key` names the summary's memory field."""
    run = pathlib.Path(run_dir)
    summ = json.loads((run / "profile_summary.json").read_text(encoding="utf-8"))
    reqs = [json.loads(x) for x in (run / "profile_requests.jsonl").read_text(encoding="utf-8").splitlines() if x]
    mem = prof["memory"]
    rows = mem.get("kv_cap") or max(r["prompt_tokens"] + r["generated_tokens"] for r in reqs)
    kinds = ((summ.get("bare") or {}).get("cuda_graph") or {}).get("kinds", [])
    graphs = 0
    for r in reqs:
        keys = r["backend_metrics"]["bare_keys"]
        graphs = max(graphs, sum(max(prof["graph"][k]["static_bytes"] or 0, 0) + keys[k]["K"] * prof["graph"][k]["per_key_bytes"]
                                 for k in kinds if k in keys))
    rest = summ["memory"][peak_key] * 2**30 - mem["params_bytes"] - mem["kv_bytes_per_row"] * rows - graphs
    return int(rest), f"{run}/profile_summary.json {peak_key} - params - KV({rows}) - graphs (calibration run)"


def assemble(host: str, model: str, kinds: dict, hostops: dict | None = None, compile_: dict | None = None,
             peaks: dict | None = None, policy: dict | None = None, nograph: dict | None = None,
             rest: tuple[int, str] | None = None) -> dict:
    hcfg = tomllib.loads((ROOT / "hosts.toml").read_text(encoding="utf-8"))["hosts"][host]
    sheet = {k[len("datasheet_"):]: v for k, v in hcfg.items() if k.startswith("datasheet_")}
    prof: dict = {
        "host": host, "model": model, "artifact": kinds["artifact"],
        "mem_budget_gib": {"value": hcfg.get("mem_budget_gib"), "tier": "bound"},
        "datasheet": {k: {"value": v, "tier": "bound"} for k, v in sheet.items()},
        "tvm_commit": kinds.get("tvm_commit"), "workspace_commit": kinds.get("workspace_commit"),
    }
    cfg = _bare_config(kinds["artifact"]) if peaks else None
    if peaks:
        prof["peaks"] = {"bw_GBps": {"value": round(peaks["bw_GBps"], 1), "tier": "floor"},
                         "gemm_TFLOPs": {"value": round(peaks["gemm_TFLOPs"], 1), "tier": "floor"}}
    fwd: dict = {}
    for name, k in kinds["kinds"].items():
        e = fwd[name] = {"rows": k["rows"], "ms": {"value": k["ms"], "tier": "measured",
                                                   "graphs": "static regions" if kinds.get("twins") else
                                                   ("whole call" if k.get("graph") else "none")}}
        if "spread" in k:
            e["ms"]["spread"] = k["spread"]
        if nograph and name in nograph["kinds"]:
            e["ms_nograph"] = {"value": nograph["kinds"][name]["ms"], "tier": "measured"}
            if "spread" in nograph["kinds"][name]:
                e["ms_nograph"]["spread"] = nograph["kinds"][name]["spread"]
        if peaks:
            e["floor_ms"] = {"value": {p: _floor_ms(cfg, peaks, k["rows"], int(p)) for p in k["ms"]},
                             "tier": "floor"}
    prof["forward"] = fwd
    if "prefill" in kinds:
        prof["prefill"] = {n: {"ms": {"value": v["ms"], "tier": "measured"}} for n, v in kinds["prefill"].items()}
        for n, v in ((nograph or {}).get("prefill") or {}).items():
            if n in prof["prefill"]:
                prof["prefill"][n]["ms_nograph"] = {"value": v["ms"], "tier": "measured"}
    if "graph" in kinds:
        prof["graph"] = {n: {"tier": "measured", "capture_overhead_ms": g["capture_overhead_ms"],
                             "replay_saving_ms": g["replay_saving_ms"], "static_bytes": g["static_bytes"],
                             "per_key_bytes": g["per_key_bytes"], "keys": len(g["keys"])}
                         for n, g in kinds["graph"].items()}
    mem: dict = {"kv_bytes_per_row": kinds.get("kv_bytes_per_row"), "kv_cap": kinds.get("kv_cap")}
    if kinds.get("kv_bytes_per_row") and kinds.get("kv_cap"):
        mem["kv_fixed_bytes"] = kinds["kv_bytes_per_row"] * kinds["kv_cap"]
    if compile_:
        mine = [e for e in compile_["artifacts"] if e.get("model") == model]
        art = pathlib.Path(kinds["artifact"]).name
        own = next((e for e in mine if e["artifact"] == art), None)
        if own:
            mem["params_bytes"] = own.get("params_bytes")
        prof["compile"] = {"tier": "measured", "artifacts": mine}
    if rest:
        mem["rest_bytes"], mem["rest_source"], mem["rest_tier"] = rest[0], rest[1], "measured"
    prof["memory"] = mem
    if hostops:
        prof["host_ops"] = {"tier": "measured", **{k: v for k, v in hostops.items() if k.startswith("t_")}}
        if "vm" in hostops:
            prof["host_ops"]["vm"] = hostops["vm"]
    if policy:
        prof["policy"] = {"tier": "measured", **policy}
    return prof


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--kinds", required=True)
    p.add_argument("--nograph-kinds", default=None)
    p.add_argument("--hostops", default=None)
    p.add_argument("--compile", nargs="*", default=[], help="compile_cost outputs (their artifact lists are merged)")
    p.add_argument("--peaks", default=None)
    p.add_argument("--policy", default=None)
    p.add_argument("--graph", nargs="*", default=[],
                   help="kind_bench --graph-keys outputs, one process per kind (their `graph` sections are merged; "
                        "graph-exec memory the driver keeps after a kind's graphs are freed would hide the next "
                        "kind's in one process)")
    p.add_argument("--rest-bytes", type=int, default=None,
                   help="device memory beyond params + KV + graphs (context, workspace, pool), measured as a run's "
                        "peak minus those terms (Phase 4: results/report/20261218_costmodel_p4/check.json)")
    p.add_argument("--rest-source", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    kinds = _load(a.kinds)
    for g in a.graph:
        kinds.setdefault("graph", {}).update(_load(g).get("graph", {}))
    comp = {"artifacts": [e for f in a.compile for e in _load(f)["artifacts"]]} if a.compile else None
    prof = assemble(a.host, a.model, kinds, _load(a.hostops), comp, _load(a.peaks),
                    _load(a.policy), _load(a.nograph_kinds),
                    (a.rest_bytes, a.rest_source) if a.rest_bytes is not None else None)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: {sorted(prof)}")


if __name__ == "__main__":
    main()
