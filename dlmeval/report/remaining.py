"""Remaining cost: where a request's time goes, for B2, c0 and B4 on every (model, preset), and what is left above the
reference kernels.

    python -m dlmeval.report.remaining <ledger summary json>... [--reference <model>/<preset>/<config>=<kinds json>]... \\
        --out <new dir>

Input, one ledger summary per (model, preset, config), written by dlmeval.profile.summary (docs/06_analysis.md):

    {"model", "preset", "config", "run": <analyze dir>, "requests": n, "wall_ms": <summed untraced request wall>,
     "bare_config": {hidden_size, num_layers, num_heads, num_kv_heads, head_dim, intermediate_size, vocab_size},
     "dtype_bytes": 2, "peak_gib": <peak device memory>, "peak_source": <memory key>,
     "cells_ms": {role: {ledger cell: ms}}            # summed over requests (dlmeval.profile.ledger CELLS; role
                                                       # step | commit | refresh | prefill; "setup" under "request")
     "forwards": [{"kind", "role", "rows", "past", "count"}]}   # one entry per distinct (kind, role, rows, past)

Categories (a ledger cell lands in exactly one; prefill windows go to "prefill" whole):

    gemm          gemm, lm_head_read, lm_head_ignored
    attention     attn_cache
    kv_cache      kv_copy (copy and replace)
    other_gpu     elementwise, weight_copy, other_gpu, unattributed_gpu
    policy        policy_gpu, host_policy (decoding policy, GPU and host)
    exposed_host  host_launch, setup
    prefill       every cell of a prefill window

Four quantities, per request, in separate columns and never merged or subtracted from one another except where said:

  1. documented architectural bound: weight-access time b*P / B over the decode forwards, B the documented bandwidth
     (configs/hardware.toml). There is no documented dense matmul rate, so no documented arithmetic time.
  2. calibrated execution estimate: per forward max(b*P / B, 2*r*P / F) with the measured achievable B and F. An
     estimate, not a lower bound.
  3. measured reference-kernel latency: the matched forward microbenchmark (kind_bench, or a selection profile's
     `forward`) of each forward's kind at its past length, times its count. Only with --reference for that row.
  4. actual inference latency: the ledger's request wall (untraced), and its categories.

"above reference, not attributed" = actual decode time - reference-kernel time: what the forwards' surroundings add
(host, policy, cache operations outside the matched forward). It is not called recoverable compiler overhead.

Writes remaining.json, remaining.md, remaining.png (the remaining-cost figure and the latency breakdown, from this
output only) and provenance.json.
"""

from __future__ import annotations

import argparse
import json
import re
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (JetPack 6)
    import tomli as tomllib
from pathlib import Path

from dlmeval import paths
from dlmeval.profile import roofline as rl
from dlmeval.report import prov

CATEGORY = {"gemm": "gemm", "lm_head_read": "gemm", "lm_head_ignored": "gemm", "attn_cache": "attention",
            "kv_copy": "kv_cache", "elementwise": "other_gpu", "weight_copy": "other_gpu", "other_gpu": "other_gpu",
            "unattributed_gpu": "other_gpu", "policy_gpu": "policy", "host_policy": "policy",
            "host_launch": "exposed_host", "setup": "exposed_host"}
CATEGORIES = ("gemm", "attention", "kv_cache", "other_gpu", "policy", "exposed_host", "prefill")
NICE = {"sdar": "SDAR", "nemotron_diffusion": "Nemotron", "fast_dllm_v2": "Fast-dLLM v2"}


def hardware(path: Path | None = None) -> dict:
    return tomllib.loads((path or paths.REPO / "configs" / "hardware.toml").read_text(encoding="utf-8"))


def categories(cells_ms: dict) -> dict:
    """{role: {cell: ms}} -> {category: ms}. Unknown cells raise: the mapping must cover the ledger."""
    out = dict.fromkeys(CATEGORIES, 0.0)
    for role, cells in cells_ms.items():
        for cell, ms in cells.items():
            if role == "prefill":
                out["prefill"] += ms
            elif cell in CATEGORY:
                out[CATEGORY[cell]] += ms
            else:
                raise ValueError(f"remaining: ledger cell {cell!r} has no category")
    return out


def weights(cfg: dict) -> int:
    """Weights read per forward: the projections of every layer and the LM head."""
    d = rl.Dims.of(cfg)
    return d.layers * sum(i * o for i, o in d.matmuls()) + d.hidden * d.vocab


def bounds(s: dict, hw: dict) -> dict:
    """Quantities 1 and 2 over the decode forwards (prefill excluded), summed, ms."""
    P, b = weights(s["bare_config"]), s.get("dtype_bytes", 2)
    doc, cal = hw[s["preset"]]["documented"], hw[s["preset"]]["calibrated"]
    dec = [f for f in s["forwards"] if f["role"] != "prefill"]
    n = sum(f["count"] for f in dec)
    doc_w = n * b * P / (doc["bw_GBps"] * 1e9) * 1e3
    cal_w = n * b * P / (cal["bw_GBps"] * 1e9) * 1e3
    cal_a = sum(f["count"] * 2 * f["rows"] * P / (cal["gemm_TFLOPs"] * 1e12) * 1e3 for f in dec)
    cal_est = sum(f["count"] * max(b * P / (cal["bw_GBps"] * 1e9), 2 * f["rows"] * P / (cal["gemm_TFLOPs"] * 1e12))
                  * 1e3 for f in dec)
    return {"decode_forwards": n, "weights": P, "documented_weight_ms": doc_w, "documented_arith_ms": None,
            "calibrated_weight_ms": cal_w, "calibrated_arith_ms": cal_a, "calibrated_estimate_ms": cal_est}


def _interp(t: dict, x: float) -> float | None:
    pts = sorted((int(k), v) for k, v in t.items())
    if not pts:
        return None
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def _carried(name: str) -> int:
    """Guesses a kind_bench kind carries: `block_m2` 2, `block` 0."""
    m = re.search(r"_m(\d+)$", name)
    return int(m.group(1)) if m else 0


def bench_kind(f: dict, kinds: dict) -> str | None:
    """The kind_bench kind a ledger forward ran. The ledger names forwards by the loop's role (SDAR step / commit /
    merged, Nemotron step / commit, Fast-dLLM v2 full / partial / commit) and kind_bench by the compiled function
    (block, block_m{c}, fold, commit, partial, partial_m{c}), so: the same name where kind_bench has it (at the same
    row count), else the one kind with the forward's rows and carried guesses (segments - 1), a tie going to `block`
    (the plain forward: a commit or a step without guesses). None: no such kind."""
    rows, c = f.get("rows"), int(f.get("segments") or 1) - 1
    k = kinds.get(f["kind"])
    if k is not None and (k.get("rows") is None or k.get("rows") == rows):
        return f["kind"]
    cand = [n for n, v in kinds.items() if v.get("rows") == rows and _carried(n) == c]
    if len(cand) > 1:
        cand = [n for n in cand if n == "block"]
    return cand[0] if len(cand) == 1 else None


def reference(s: dict, kinds_json: Path) -> dict:
    """Quantity 3: sum over decode forwards of count x C(kind, past), interpolated in past (clamped at the ends);
    each forward costed as the kind_bench kind it ran (bench_kind)."""
    j = json.loads(kinds_json.read_text(encoding="utf-8"))
    kinds = j.get("forward") or j.get("kinds") or {}
    tot, missing, used = 0.0, [], {}
    for f in s["forwards"]:
        if f["role"] == "prefill":
            continue
        name = bench_kind(f, kinds)
        k = kinds.get(name) if name else None
        if name:
            key = f"{f['kind']}/{f['rows']}/{int(f.get('segments') or 1)}"
            used[key] = name
        v = k.get("ms_nograph") or k.get("ms") if k else None
        c = _interp(v.get("value", v), f["past"]) if isinstance(v, dict) else None
        if c is None:
            missing.append(f"{f['kind']}/{f['rows']}/{int(f.get('segments') or 1)}")
            continue
        tot += f["count"] * c
    # whether each used kind's reference time was taken with CUDA-graph replay: kind_bench's per-kind `graph` flag,
    # unless the kind also has a no-graph time (`ms_nograph`), which the reference prefers
    graphed = {n: bool(kinds[n].get("graph")) and not kinds[n].get("ms_nograph") for n in sorted(set(used.values()))}
    return {"reference_ms": tot if not missing else None, "missing_kinds": sorted(set(missing)),
            "kinds_used": dict(sorted(used.items())), "graphed": graphed,
            "source": paths.rel(kinds_json)}


def row(s: dict, hw: dict, ref: Path | None) -> dict:
    n = s["requests"]
    cat = categories(s["cells_ms"])
    out = {k: s[k] for k in ("model", "preset", "config", "run") if k in s}
    out.update({"requests": n, "peak_gib": s.get("peak_gib"),
                "actual_ms": s["wall_ms"] / n, "categories_ms": {k: v / n for k, v in cat.items()},
                "ledger_sum_ms": sum(cat.values()) / n})
    b = bounds(s, hw)
    out["bounds"] = {k: (v / n if isinstance(v, float) else v) for k, v in b.items()}
    out["forwards_per_request"] = b["decode_forwards"] / n
    out["forwards"] = s["forwards"]
    if ref is not None:
        r = reference(s, ref)
        out["reference"] = {**r, "reference_ms": r["reference_ms"] / n if r["reference_ms"] is not None else None}
        if r["reference_ms"] is not None:
            out["above_reference_not_attributed_ms"] = (s["wall_ms"] - sum(
                v for role, c in s["cells_ms"].items() if role == "prefill" for v in c.values()) - r["reference_ms"]) / n
    return out


def render(rep: dict) -> str:
    out = ["# Remaining cost", "",
           "Per request, ms. The four quantities are separate columns: documented bound (weight access at the documented "
           "bandwidth; no documented matmul rate), calibrated estimate (measured B and F; not a bound), reference "
           "kernels (matched forward microbenchmark), actual (untraced request wall). \"Above reference\" = actual "
           "decode time − reference kernels: not attributed, and not called recoverable compiler overhead.", "",
           "| model | preset | config | fwd/req | documented bound | calibrated estimate | reference kernels | actual "
           "| above reference, not attributed | peak GiB |", "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "–" if x is None else f"{x:.1f}"  # noqa: E731
    for r in rep["rows"]:
        out.append(f"| {NICE.get(r['model'], r['model'])} | {r['preset']} | {r['config']} | "
                   f"{r['forwards_per_request']:.1f} | {f(r['bounds']['documented_weight_ms'])} | "
                   f"{f(r['bounds']['calibrated_estimate_ms'])} | {f((r.get('reference') or {}).get('reference_ms'))}"
                   f"{'†' if any(((r.get('reference') or {}).get('graphed') or {}).values()) else ''} | "
                   f"{f(r['actual_ms'])} | {f(r.get('above_reference_not_attributed_ms'))} | "
                   f"{'–' if r['peak_gib'] is None else format(r['peak_gib'], '.2f')} |")
    if any(any(((r.get("reference") or {}).get("graphed") or {}).values()) for r in rep["rows"]):
        out += ["", "† Some kinds' reference times were taken with CUDA-graph replay (`reference.graphed` in "
                "remaining.json): kind_bench had no no-graph time for them."]
    out += ["", "## Actual time by category (ms per request)", "",
            "| model | preset | config | " + " | ".join(CATEGORIES) + " | sum | request wall |",
            "|---|---|---|" + "---|" * (len(CATEGORIES) + 2)]
    for r in rep["rows"]:
        c = r["categories_ms"]
        out.append(f"| {NICE.get(r['model'], r['model'])} | {r['preset']} | {r['config']} | "
                   + " | ".join(f"{c[k]:.1f}" for k in CATEGORIES) + f" | {r['ledger_sum_ms']:.1f} | {r['actual_ms']:.1f} |")
    return "\n".join(out) + "\n"


def figure(rep: dict, path: Path) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    # categorical slots in fixed order (validated default palette), one per category
    COL = dict(zip(CATEGORIES, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")))
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    rows = rep["rows"]
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(rows) + 2), 4.2))
    x = range(len(rows))
    for i, r in enumerate(rows):
        base = 0.0
        for k in CATEGORIES:
            v = r["categories_ms"][k] / r["actual_ms"]
            ax.bar(i, v, bottom=base, width=.6, color=COL[k], edgecolor="white", linewidth=1,
                   label=k if i == 0 else None)
            base += v
        for key, mk in (("documented_weight_ms", "_"), ("calibrated_estimate_ms", "x")):
            ax.plot(i, r["bounds"][key] / r["actual_ms"], marker=mk, color=INK, ms=9, ls="",
                    label=({"_": "documented bound", "x": "calibrated estimate"}[mk]) if i == 0 else None)
        ref = (r.get("reference") or {}).get("reference_ms")
        if ref is not None:
            ax.plot(i, ref / r["actual_ms"], marker="o", mfc="none", mec=INK, ms=8, ls="",
                    label="reference kernels" if not any(t.get_label() == "reference kernels" for t in ax.lines) else None)
    ax.set_xticks(list(x), [f"{NICE.get(r['model'], r['model'])}\n{r['preset']} {r['config']}" for r in rows],
                  fontsize=7, color=INK2)
    ax.set_ylabel("share of the actual request time", color=INK2)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.18))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ledgers", nargs="+", type=Path)
    p.add_argument("--reference", action="append", default=[], help="<model>/<preset>/<config>=<kinds json>")
    p.add_argument("--hardware", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    hw = hardware(a.hardware)
    refs = {k: Path(v) for k, v in (x.split("=", 1) for x in a.reference)}
    rows, inputs = [], [a.hardware or paths.REPO / "configs" / "hardware.toml", *a.ledgers, *refs.values()]
    for lp in a.ledgers:
        s = json.loads(lp.read_text(encoding="utf-8"))
        rows.append(row(s, hw, refs.get(f"{s['model']}/{s['preset']}/{s['config']}")))
    rep = {"rows": rows, "hardware": hw}
    out = prov.new_dir(a.out)
    (out / "remaining.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "remaining.md").write_text(render(rep), encoding="utf-8")
    figure(rep, out / "remaining.png")
    prov.write(out, "dlmeval.report.remaining", inputs, outputs=["remaining.json", "remaining.md", "remaining.png"])
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
