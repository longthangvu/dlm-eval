"""DLM-specific headroom left by a build, as measured upper bounds; with a
ledger, its exclusive partition of the request first.

    python -m dlmeval.profile.bounds <summary dir> [--lm-scale lm_scale.json] [--out bounds.md] [--json bounds.json]

Reads dlmeval.profile.analyze's steps.csv and requests.csv. Per request it sums each bound over the
request's forwards, divides by the traced request wall, and reports the median over requests per
(config, task). No bound is implemented; each is what removing that cost entirely would save.

  B1 LM head over every row      lm_head_ms of the denoising steps x (1 - masked_in/rows): the rows whose
                                 logits the policy never reads. "linear" assumes the LM head scales with
                                 rows; with --lm-scale (measured t(rows) of the vocab GEMM) the saving is
                                 lm_head_ms x (1 - t(best)/t(rows)), t(best) the fastest measured
                                 width in [masked_in, rows] (never negative).
  B2 policy host round trip      exposed_host_ms + policy_gpu_ms of every step: the step time that is not
                                 forward GPU work (logits readback, confidence/argmax in torch, syncs, the
                                 launch gap). Also syncs and D2H copies per step.
  B3 attention over the cache    attention_ms + kv_copy_ms of every step (the dense attention under the
                                 block/bidirectional mask, and the slice/permute copies it needs).
  B4 forwards with no new token  commit_ms (SDAR, Nemotron, Fast-dLLM v2 commit forwards) + the wall of
                                 steps that commit nothing (LLaDA refresh that unmasks nothing, ...).
  B5 cache writes not appends    on the kinds that replace cache rows (Fast-dLLM v2 partial, LLaDA dual
                                 step): kv_copy_ms + exposed_host_ms (the concat-path copies and the
                                 ungraphed launch gap). Also the step wall of those kinds vs the in-place
                                 kind of the same model.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics as st
from pathlib import Path

REPLACE_KINDS = {("fast_dllm_v2", "partial"), ("llada", "step")}  # writes="replace" kinds (LLaDA: dual mode only)


def f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def replace_kind(r) -> bool:
    if r["model"] == "llada":
        return r["kind"] == "step" and "dual" in (r.get("mode") or "")
    return (r["model"], r["kind"]) in REPLACE_KINDS


def lm_ratio(scale: dict | None, model: str, masked: int, rows: int) -> float:
    """t(best)/t(rows) of the vocab GEMM, t(best) the fastest measured width in [masked, rows] (at most
    1, so B1 is never negative; on orin one row is slower than 32). Linear without a measurement."""
    from dlmeval.profile.ledger import lm_read_ratio  # noqa: PLC0415

    return lm_read_ratio((scale or {}).get(model), masked, rows)


def bounds(summary: Path, scale: dict | None):
    steps = list(csv.DictReader(open(summary / "steps.csv")))
    reqs = list(csv.DictReader(open(summary / "requests.csv")))
    per = collections.defaultdict(lambda: collections.defaultdict(float))  # (name, task, rid) -> sums
    step_n = collections.Counter()
    meta = {}
    for r in steps:
        key = (r["name"], r["task"], r.get("context", ""), r["request_id"])
        meta[(r["name"], r["task"], r.get("context", ""))] = (r["model"], r.get("mode", ""), r["backend"], r.get("context", ""))
        a = per[key]
        rows, masked = int(f(r["rows"])), int(f(r["masked_in"]))
        lm = f(r["lm_head_ms"])
        a["b1_lin"] += lm * (1 - (masked / rows if rows else 1))
        a["b1_meas"] += lm * (1 - lm_ratio(scale, r["model"], masked, rows))
        a["b2"] += f(r["exposed_host_ms"]) + f(r["policy_gpu_ms"])
        a["syncs"] += f(r["syncs_trace"])
        a["d2h"] += f(r["d2h"])
        a["b3"] += f(r["attention_ms"]) + f(r["kv_copy_ms"])
        if int(f(r["committed"])) == 0:
            a["b4_steps"] += f(r["wall_ms"])
        if replace_kind(r):
            a["b5"] += f(r["kv_copy_ms"]) + f(r["exposed_host_ms"])
        a["step_wall"] += f(r["wall_ms"])
        a["lm"] += lm
        step_n[key] += 1
    out = collections.defaultdict(list)
    for q in reqs:
        key = (q["name"], q["task"], q.get("context", ""), q["request_id"])
        if key not in per:
            continue
        a, wall = per[key], f(q["traced_wall_ms"])
        if wall <= 0:
            continue
        out[(q["name"], q["task"], q.get("context", ""))].append({
            "wall": wall, "untraced": f(q["untraced_wall_ms"]), "steps": step_n[key],
            "b1_lin": a["b1_lin"] / wall, "b1_meas": a["b1_meas"] / wall, "b2": a["b2"] / wall,
            "b3": a["b3"] / wall, "b4": (f(q["commit_ms"]) + a["b4_steps"]) / wall, "b5": a["b5"] / wall,
            "lm": a["lm"] / wall, "syncs_step": a["syncs"] / max(step_n[key], 1),
            "d2h_step": a["d2h"] / max(step_n[key], 1), "prefill": f(q["prefill_ms"]) / wall})
    # per-kind step medians (B5's reference: replace kind vs the model's other denoising kind)
    kinds = collections.defaultdict(list)
    for r in steps:
        kinds[(r["name"], r["task"], r.get("context", ""), r["kind"])].append(f(r["wall_ms"]))
    return out, meta, kinds


def table(out, meta, kinds) -> str:
    pct = lambda v: f"{100 * v:.1f}"
    lines = ["| Config | Task | Ctx | Req p50 untraced (ms) | Steps | B1 LM head (lin / meas) % | B2 policy round trip % "
             "| B3 attention % | B4 no-token fwds % | B5 non-append writes % | Syncs/step | D2H/step |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (name, task, ctx), v in sorted(out.items(), key=lambda kv: (kv[0][0], kv[0][1], int(f(kv[0][2])))):
        m = lambda k: st.median(x[k] for x in v)
        ctx = ctx or "0"
        lines.append(f"| {name} | {task} | {ctx} | {m('untraced'):.0f} | {m('steps'):.0f} | {pct(m('b1_lin'))} / "
                     f"{pct(m('b1_meas'))} | {pct(m('b2'))} | {pct(m('b3'))} | {pct(m('b4'))} | {pct(m('b5'))} "
                     f"| {m('syncs_step'):.1f} | {m('d2h_step'):.1f} |")
    lines += ["", "Step wall medians by kind (ms):", "", "| Config | Task | Ctx | Kind | n | p50 |", "|---|---|---|---|---|---|"]
    for (name, task, ctx, kind), w in sorted(kinds.items(), key=lambda kv: (kv[0][0], kv[0][1], int(f(kv[0][2])), kv[0][3])):
        lines.append(f"| {name} | {task} | {ctx or 0} | {kind} | {len(w)} | {st.median(w):.2f} |")
    return "\n".join(lines) + "\n"


LEDGER_GROUPS = ("floor", "G", "B1", "B2", "B3", "B4", "B5")
GPU_CELLS = ("gemm", "attn_cache", "kv_copy", "elementwise", "weight_copy", "lm_head_read", "lm_head_ignored",
             "policy_gpu", "other_gpu", "unattributed_gpu")


def ledger_table(summary: Path) -> str:
    """The ledger partition per (config, task, context), from analyze's ledger_requests.csv: each group's
    share of the summed untraced request time over the config's requests, so the shares add to 100%
   . Unclassified = other_gpu / GPU cells; closure = the worst request's."""
    p = Path(summary) / "ledger_requests.csv"
    if not p.exists():
        return ""
    groups = collections.OrderedDict()
    for r in csv.DictReader(p.open()):
        groups.setdefault((r["name"], r["task"], r.get("context") or "0"), []).append(r)
    head = ("| Config | Task | Ctx | n | Req p50 (ms) | " + " | ".join(f"{g} %" for g in LEDGER_GROUPS)
            + " | Unclassified GPU % | Overflow ms | Closure | Floors |")
    lines = [head, "|" + "---|" * (len(LEDGER_GROUPS) + 9)]
    key = lambda k: (k[0].split("_bare")[0].split("_tvm_")[0], "_bare" in k[0] or "_tvm_" in k[0], k)  # noqa: E731
    for k in sorted(groups, key=key):
        rs = groups[k]
        wall = sum(f(r["wall_ms"]) for r in rs)
        gpu = sum(f(r.get(f"cell_{c}_ms")) for r in rs for c in GPU_CELLS)
        other = sum(f(r.get("cell_other_gpu_ms")) for r in rs)
        worst = max(abs(f(r["closure"]) - 1.0) for r in rs)
        cells = " | ".join(f"{100 * sum(f(r[f'{g}_ms']) for r in rs) / wall:.1f}" for g in LEDGER_GROUPS)
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(rs)} | {st.median(f(r['wall_ms']) for r in rs):.0f} | {cells} | "
                     f"{100 * other / gpu if gpu else 0:.1f} | {sum(f(r['overflow_ms']) for r in rs):.1f} | "
                     f"{1 + worst:.6f} | {'yes' if all(r.get('floors') == 'True' for r in rs) else 'no'} |")
    return "\n".join(lines) + "\n"


def walls_table(summary: Path) -> str:
    """Untraced speed per (config, task, context), from analyze's walls.csv: every untraced request,
    traced configs and walls-only ones alike (HF on m4), so HF and the stack compare on every host."""
    p = Path(summary) / "walls.csv"
    if not p.exists():
        return ""
    groups = collections.OrderedDict()
    for r in csv.DictReader(p.open()):
        groups.setdefault((r["name"], r["task"], r.get("context") or "0"), []).append(r)
    lines = ["| Config | Task | Ctx | n | Req p50 (ms) | tok/s | Tokens match count |", "|---|---|---|---|---|---|---|"]
    key = lambda k: (k[0].split("_bare")[0].split("_tvm_")[0], "_bare" in k[0] or "_tvm_" in k[0], k)  # noqa: E731
    for k in sorted(groups, key=key):
        rs = groups[k]
        ms = sum(f(r["untraced_wall_ms"]) for r in rs)
        match = sum(r["tokens_match"] == "True" for r in rs)
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(rs)} | {st.median(f(r['untraced_wall_ms']) for r in rs):.0f} | "
                     f"{1e3 * sum(f(r['generated']) for r in rs) / ms if ms else 0:.1f} | {match}/{len(rs)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summary", type=Path)
    p.add_argument("--lm-scale", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    scale = json.loads(a.lm_scale.read_text()) if a.lm_scale else None
    out, meta, kinds = bounds(a.summary, scale)
    text = table(out, meta, kinds)
    led = ledger_table(a.summary)
    if led:  #: the partition first, the overlapping upper bounds after it
        text = ("## Ledger: partition of the untraced request (floor + G + B1..B5 = 100%)\n\n" + led
                + "\n## Overlapping upper bounds (pre-ledger, % of the traced request)\n\n" + text)
    wt = walls_table(a.summary)
    if wt:
        text += "\n## Untraced speed, every config (walls.csv)\n\n" + wt
    if a.out:
        a.out.write_text(text)
    if a.json:
        a.json.write_text(json.dumps({"|".join(k): v for k, v in out.items()}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
