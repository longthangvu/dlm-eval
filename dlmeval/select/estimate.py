"""Request latency and peak memory of a decoding configuration.

    python -m dlmeval.select.estimate sdar --profile results/costmodel/ws/sdar.json \
        --workload results/costmodel/workload/sdar_256_fold.json --d 2 [--graphs default|none|a+b] [--nograph] \
        [--base-d 0 --base-graphs default] [--transfer-sigma 0.0] [--host-rel 0.25] [--out est.json]

Inputs: a workload (`dlmeval.select.replay --exact --workload`, one per (logs, fold); its runs hold one
workload per d) and a profile (`dlmeval.select.profile`, one per (host, model, artifact family)).
A configuration is (fold: the workload file's, d, G: the graphed kinds, build: twin or no-graph).

Per request r (graphs live for one request, so every term is per request):

    T_r = P(prompt_r) + h_prefill
          + sum_k N_k,r * u_k                                   u_k = mean (C_dev + p_dev + h) per call of kind k
          + sum_{k in G} [ K_k,r * overhead_k - (N_k,r - K_k,r) * saving_k ]

  - C_dev: the kind bench's ms of the *plain* function (twin build: static regions captured), linear in
    the call's past; `--nograph` takes the no-graph build's ms (graphs disabled) and no G;
  - p_dev, h: policy GPU ms and exposed host ms per denoising-step call, from the d = 3 calibration
    profile (2e) grouped by (analyze kind, rows): rows identify the carried guesses, `fold` is analyze's
    `merged`; a group the profile lacks falls back to the profile's line in rows. Commit calls take the
    profile's commit host (no policy), prefill its prefill host;
  - P: the prefill bench, linear in prompt rows (`prefill_last` where exported);
  - overhead, saving: the graph bench (2b) per kind; N, K: the workload's calls and executed keys.

T-hat is the mean over requests. net(c) = 1 - T(c) / T(c0) with c0 the base configuration (default: the
same workload at d = 0 with the port's export-default graphs), paired over the same requests.

Peak memory: params + KV (kv_cap on a twin/graph build; the largest request's rows otherwise)
+ sum_{k in G} (max(F_k, 0) + K_max,k * m_k) + `memory.rest_bytes` (context, workspace, pool) where the
profile has it. K_max is structural, ceil(budget / key_period) + 1 (one key per block; one OOM ends a
run); the workload's observed per-request max is reported beside it.

sigma(net), root sum of squares of:
  - boot: a paired request bootstrap of net (the progress uncertainty: which requests, so which G);
  - bench: the kind benches' repeat spread, propagated with a kind's error shared by c and c0;
  - transfer: the HF-to-compiled trajectory residual (Phase 3), given in net points (`--transfer-sigma`);
  - host: `--host-rel` times the host-term difference between c and c0, over T(c0).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import pathlib
import random

STEP_TO_ANALYZE = {"fold": "merged"}  # compiled kind -> analyze's step kind where rows alone are ambiguous


def interp(points: dict, x: float) -> float:
    """Linear in x through {x: y} (string keys): held at the first point below it (the benches start at
    past 256 and prompt 64, where the cost is flat), extrapolated linearly past the last."""
    pts = sorted((float(k), float(v)) for k, v in points.items())
    if len(pts) == 1 or x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    return y1 + (y1 - y0) * (x - x1) / (x1 - x0)


def _val(term):
    return term["value"] if isinstance(term, dict) and "value" in term else term


def _step_lookup(policy: dict, col: str, kind: str, rows: int) -> float:
    """Median of analyze's (kind, rows) group; rows alone (n-weighted over its groups) unless the compiled
    kind maps to a specific analyze kind; else the profile's line in rows."""
    by = policy[col]["by_kind_rows"]
    want = STEP_TO_ANALYZE.get(kind)
    groups = [(k, v) for k, v in by.items() if int(k.split("|")[1]) == rows
              and ((k.split("|")[0] == want) if want else k.split("|")[0] not in STEP_TO_ANALYZE.values())]
    if groups:
        n = sum(v["n"] for _, v in groups)
        return sum(v["median"] * v["n"] for _, v in groups) / n
    f = policy[col]["fit_rows"]
    return f["a"] + f["b"] * rows


def kind_units(wl: dict, prof: dict, *, nograph: bool = False) -> dict:
    """Per compiled kind: N, and the summed device / policy / host ms of its calls (and the device ms'
    spread), over the workload's forwards."""
    pol = prof.get("policy")
    if pol is None:
        raise ValueError("estimate: the profile has no policy (2e) term")
    other = pol.get("exposed_host_other_ms", {})
    out: dict = {}
    for key, f in wl["forwards"].items():
        kind, _c, rows = key.split("|")
        rows = int(rows)
        fwd = prof["forward"].get(kind)
        if fwd is None:
            raise ValueError(f"estimate: the profile has no kind {kind} (workload forward {key})")
        term = fwd["ms_nograph"] if nograph else fwd["ms"]
        if nograph and "ms_nograph" not in fwd:
            raise ValueError(f"estimate: --nograph but the profile has no no-graph ms for {kind}")
        ms = term["value"]
        spread = term.get("spread") or {}
        e = out.setdefault(kind, {"N": 0, "dev": 0.0, "pol": 0.0, "host": 0.0, "steps": 0, "commits": 0})
        dev = sum(n * interp(ms, int(p)) for p, n in f["past"].items())
        e["N"] += f["n"]
        e["dev"] += dev
        # the bench's spread is the range (ms) of its `repeats` means; sd ~ range / 2.33 (5 repeats), relative
        # to the ms at that past; the median over pasts (the first past carries the warm-up)
        rel = sorted(float(spread[p]) / float(ms[p]) / 2.33 for p in spread if float(ms.get(p, 0)) > 0)
        e["rel_sd"] = rel[len(rel) // 2] if rel else 0.0
        # commits of this kind run at its c = 0 key (the workload counts them under `commits`)
        commits = min(wl["commits"].get(kind, 0), f["n"]) if _c == "0" and kind not in ("fold",) else 0
        if kind == "commit":
            commits = f["n"]
        steps = f["n"] - commits
        e["steps"] += steps
        e["commits"] += commits
        e["pol"] += steps * _step_lookup(pol, "policy_gpu_ms", kind, rows)
        h_commit = other.get("commit", {}).get("ms")
        e["host"] += steps * _step_lookup(pol, "exposed_host_ms", kind, rows) + commits * (
            h_commit if h_commit is not None else _step_lookup(pol, "exposed_host_ms", kind, rows))
    for e in out.values():
        for x in ("dev", "pol", "host"):
            e[f"{x}_call"] = e[x] / e["N"] if e["N"] else 0.0
        e["u"] = e["dev_call"] + e["pol_call"] + e["host_call"]
    return out


def _prefill(prof: dict, nograph: bool) -> tuple[str, dict]:
    pre = prof.get("prefill") or {}
    name = "prefill_last" if "prefill_last" in pre else "prefill"
    if name not in pre:
        raise ValueError("estimate: the profile has no prefill bench")
    term = pre[name].get("ms_nograph") if nograph else None
    return name, (term or pre[name]["ms"])["value"]


def estimate(wl: dict, prof: dict, *, graphs=(), nograph: bool = False, key_period: int | None = None) -> dict:
    """T-hat (mean request ms), its per-request values and parts, and peak memory, for one workload depth."""
    graphs = () if nograph else tuple(graphs)
    units = kind_units(wl, prof, nograph=nograph)
    R = wl["requests"]
    pname, pms = _prefill(prof, nograph)
    h_pre = prof["policy"].get("exposed_host_other_ms", {}).get("prefill", {}).get("ms", 0.0)
    rows = wl["prefill"]["rows"]
    if len(rows) != R:
        raise ValueError(f"estimate: {len(rows)} prefill calls for {R} requests")
    for k in graphs:
        if k not in (prof.get("graph") or {}):
            raise ValueError(f"estimate: no graph bench for {k} (profile graph kinds: {sorted(prof.get('graph') or {})})")
    per, parts = [], {"prefill": 0.0, "device": 0.0, "policy": 0.0, "host": 0.0, "graph": 0.0}
    dev_k = dict.fromkeys(units, 0.0)
    for r in range(R):
        t = {"prefill": interp(pms, rows[r]) + h_pre, "device": 0.0, "policy": 0.0, "host": 0.0, "graph": 0.0}
        for kind, kv in wl["keys"].items():
            n, kk = kv["per_request"][r]
            u = units.get(kind)
            if u is None:
                raise ValueError(f"estimate: keys of {kind} but no forwards")
            t["device"] += n * u["dev_call"]
            t["policy"] += n * u["pol_call"]
            t["host"] += n * u["host_call"]
            dev_k[kind] += n * u["dev_call"]
            if kind in graphs:
                g = prof["graph"][kind]
                t["graph"] += kk * g["capture_overhead_ms"] - (n - kk) * g["replay_saving_ms"]
        per.append(sum(t.values()))
        for k, v in t.items():
            parts[k] += v
    parts = {k: v / R for k, v in parts.items()}
    T = sum(per) / R
    return {"T_ms": T, "per_request_ms": per, "parts_ms": parts, "prefill_kind": pname,
            "device_by_kind": {("ng:" if nograph else "") + k: {"ms": v / R, "rel_sd": units[k]["rel_sd"]}
                               for k, v in dev_k.items()},
            "units": {k: {x: round(v[x], 4) for x in ("N", "steps", "commits", "u")} for k, v in units.items()},
            "graphs": list(graphs), "nograph": nograph,
            "memory": memory(wl, prof, graphs=graphs, nograph=nograph, key_period=key_period)}


def memory(wl: dict, prof: dict, *, graphs=(), nograph: bool = False, key_period: int | None = None) -> dict:
    mem = prof.get("memory") or {}
    bpr = mem.get("kv_bytes_per_row")
    reqs = [p + g for p, g in zip(wl.get("prompt_tokens", []), wl.get("generated", []))]
    budget = wl.get("max_new_tokens")
    out: dict = {"params": mem.get("params_bytes")}
    if nograph or not mem.get("kv_cap"):
        rows = max(reqs) if reqs else None
        out["kv"] = bpr * rows if bpr and rows else None
        out["kv_rows"] = rows
    else:
        out["kv"] = bpr * mem["kv_cap"] if bpr else None
        out["kv_rows"] = mem["kv_cap"]
    g_total, g_obs = 0, 0
    kmax: dict = {}
    for k in graphs:
        g = prof["graph"][k]
        obs = max((kk for _, kk in wl["keys"].get(k, {}).get("per_request", [])), default=0)
        struct = math.ceil(budget / key_period) + 1 if budget and key_period else obs
        kmax[k] = {"structural": struct, "observed": obs}
        g_total += max(g["static_bytes"] or 0, 0) + struct * (g["per_key_bytes"] or 0)
        g_obs += max(g["static_bytes"] or 0, 0) + obs * (g["per_key_bytes"] or 0)
    out["graphs"] = g_total
    out["graphs_observed"] = g_obs
    out["k_max"] = kmax
    out["rest"] = mem.get("rest_bytes")
    known = [out["params"], out["kv"], g_total]
    out["total"] = sum(known) + (out["rest"] or 0) if all(v is not None for v in known) else None
    out["rest_modelled"] = out["rest"] is not None
    budget_gib = _val(prof.get("mem_budget_gib"))
    out["budget_bytes"] = int(budget_gib * 2**30) if budget_gib else None
    out["feasible"] = (out["total"] <= out["budget_bytes"]) if out["total"] and out["budget_bytes"] else None
    return out


def bootstrap_net(per: list[float], per0: list[float], *, n: int = 2000, seed: int = 0) -> float:
    """sd of net = 1 - mean(T) / mean(T0) over requests resampled in pairs."""
    rng = random.Random(seed)
    R = len(per)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(R) for _ in range(R)]
        vals.append(1 - sum(per[i] for i in idx) / sum(per0[i] for i in idx))
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))


def compare(est: dict, base: dict, *, transfer_sigma: float | None = None, host_rel: float = 0.25,
            boot: int = 2000) -> dict:
    T, T0 = est["T_ms"], base["T_ms"]
    net = 1 - T / T0
    # a kind's bench error is shared by c and c0 (same bench): d net = -sum_k e_k (D_k - (T/T0) D0_k) / T0
    kinds = set(est["device_by_kind"]) | set(base["device_by_kind"])
    zero = {"ms": 0.0, "rel_sd": 0.0}
    bench = math.sqrt(sum((max(est["device_by_kind"].get(k, zero)["rel_sd"], base["device_by_kind"].get(k, zero)["rel_sd"])
                           * (est["device_by_kind"].get(k, zero)["ms"] - T / T0 * base["device_by_kind"].get(k, zero)["ms"])) ** 2
                          for k in kinds)) / T0
    s = {"boot": bootstrap_net(est["per_request_ms"], base["per_request_ms"], n=boot),
         "bench": bench,
         "transfer": transfer_sigma or 0.0,
         "host": host_rel * abs(est["parts_ms"]["host"] - base["parts_ms"]["host"]) / T0}
    return {"net": net, "sigma": math.sqrt(sum(v * v for v in s.values())), "sigma_parts": s,
            "transfer_given": transfer_sigma is not None}


def load_workloads(path: str) -> dict:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def merge(wls: list[dict]) -> dict:
    """One workload over several runs' requests (the same d and fold): forwards and keys summed, per-request
    lists concatenated."""
    if len(wls) == 1:
        return wls[0]
    out = {"requests": sum(w["requests"] for w in wls), "fold": wls[0]["fold"], "forwards": {}, "keys": {},
           "commits": {}, "prefill": {"n": 0, "rows": []}, "prompt_tokens": [], "generated": [],
           "max_new_tokens": wls[0].get("max_new_tokens")}
    for w in wls:
        for k, f in w["forwards"].items():
            e = out["forwards"].setdefault(k, {"n": 0, "past": {}})
            e["n"] += f["n"]
            for p, n in f["past"].items():
                e["past"][p] = e["past"].get(p, 0) + n
        for k, n in w["commits"].items():
            out["commits"][k] = out["commits"].get(k, 0) + n
        out["prefill"]["n"] += w["prefill"]["n"]
        out["prefill"]["rows"] += w["prefill"]["rows"]
        out["prompt_tokens"] += w.get("prompt_tokens", [])
        out["generated"] += w.get("generated", [])
    for k in sorted({k for w in wls for k in w["keys"]}):
        per = [p for w in wls for p in w["keys"].get(k, {"per_request": [[0, 0]] * w["requests"]})["per_request"]]
        out["keys"][k] = {"N": sum(a for a, _ in per), "K": sum(b for _, b in per), "per_request": per}
    return out


def pick(replay: dict, d: int, runs: list[str] | None = None) -> dict:
    """The workload at depth d over the replay's runs (all, or those whose log path contains one of `runs`)."""
    sel = [r for r in replay["runs"] if not runs or any(s in r["log"] for s in runs)]
    if not sel:
        raise ValueError(f"estimate: no run matches {runs}")
    wls = []
    for r in sel:
        dd = r["depths"].get(str(d))
        if dd is None or "workload" not in dd:
            raise ValueError(f"estimate: run {r['log']} has no workload at d = {d} (replay --workload --guesses ... {d})")
        wls.append(dd["workload"])
    return merge(wls)


def subset(wl: dict, idx: list[int]) -> dict:
    """The workload restricted to requests `idx`. Forwards and commits are not per request and are kept
    whole: estimate() uses them only through per-call means of each kind."""
    out = dict(wl)
    out["requests"] = len(idx)
    out["keys"] = {k: {**v, "per_request": [v["per_request"][i] for i in idx]} for k, v in wl["keys"].items()}
    out["prefill"] = {"n": len(idx), "rows": [wl["prefill"]["rows"][i] for i in idx]}
    out["prompt_tokens"] = [wl["prompt_tokens"][i] for i in idx] if wl.get("prompt_tokens") else []
    out["generated"] = [wl["generated"][i] for i in idx] if wl.get("generated") else []
    return out


def resolve_graphs(spec: str, port) -> tuple[str, ...]:
    if spec in ("none", ""):
        return ()
    if spec == "default":
        return tuple(port.CONFIG_SPACE["graph_default"])
    return tuple(spec.split("+"))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--profile", required=True)
    p.add_argument("--workload", required=True, help="replay --workload output (its fold is the configuration's)")
    p.add_argument("--runs", nargs="*", default=None, help="log-path substrings to pool (default: every run)")
    p.add_argument("--d", type=int, required=True)
    p.add_argument("--graphs", default="default", help="default | none | a+b")
    p.add_argument("--nograph", action="store_true", help="the no-graph build (graphs disabled)")
    p.add_argument("--base-d", type=int, default=0)
    p.add_argument("--base-graphs", default="default")
    p.add_argument("--base-nograph", action="store_true")
    p.add_argument("--base-workload", default=None, help="default: --workload (e.g. a no-fold c0 for a fold c)")
    p.add_argument("--transfer-sigma", type=float, default=None)
    p.add_argument("--host-rel", type=float, default=0.25)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    port = importlib.import_module(f"dlmeval.models.{a.model}.replay")
    prof = json.loads(pathlib.Path(a.profile).read_text(encoding="utf-8"))
    kp = port.CONFIG_SPACE.get("key_period")
    wl = pick(load_workloads(a.workload), a.d, a.runs)
    wl0 = pick(load_workloads(a.base_workload or a.workload), a.base_d, a.runs)
    est = estimate(wl, prof, graphs=resolve_graphs(a.graphs, port), nograph=a.nograph, key_period=kp)
    base = estimate(wl0, prof, graphs=resolve_graphs(a.base_graphs, port), nograph=a.base_nograph, key_period=kp)
    cmp_ = compare(est, base, transfer_sigma=a.transfer_sigma, host_rel=a.host_rel)
    res = {"model": a.model, "profile": a.profile, "workload": a.workload, "runs": a.runs,
           "config": {"fold": wl["fold"], "d": a.d, "graphs": est["graphs"], "nograph": a.nograph},
           "base": {"fold": wl0["fold"], "d": a.base_d, "graphs": base["graphs"], "nograph": a.base_nograph},
           "T_ms": est["T_ms"], "T0_ms": base["T_ms"], "parts_ms": est["parts_ms"], "base_parts_ms": base["parts_ms"],
           **cmp_, "memory": est["memory"]}
    print(f"{a.model}: T {est['T_ms']:.1f} ms vs c0 {base['T_ms']:.1f} ms; net {cmp_['net']:+.1%} "
          f"(sigma {cmp_['sigma']:.1%}); M {((est['memory']['total'] or 0) / 2**30):.2f} GiB")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
