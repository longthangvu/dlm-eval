"""Policy and host cost per forward against carried c,
and the Phase 2d host check.

    python -m dlmeval.select.policy --model sdar --steps results/costmodel/ws/policy/summary/steps.csv \
        --hostops results/costmodel/ws/hostops.json --hostcount results/costmodel/ws/hostcount_sdar_d3.json \
        --out results/costmodel/ws/policy_sdar.json

From dlmeval.profile.analyze's steps.csv (the d = 3 calibration profile), per denoising-step forward
grouped by (kind, rows): the median `policy_gpu_ms` (kernels after the forward, before the next one) and
`exposed_host_ms` (wall - GPU busy), and a least-squares line over all steps (value = a + b·rows). Rows,
not carried c: Fast-dLLM v2's rows don't determine c (`partial_m3` and `block` both have 32); the
estimator maps its kinds (and so c) to rows.

Commit and prefill forwards are not denoising steps: their exposed host (n-weighted over analyze's
host_split.csv rows of that kind, beside steps.csv) is recorded as `exposed_host_other_ms` {kind: ms}.

Host check (2d): e_host = ops·t_op + launches·t_launch + syncs·t_sync + d2h·t_d2h per forward, from
hostcount's per-call counts of the `bias`, `chain` and `loop` regions (the `fwd` region's host work is in
the kind bench's wall) and hostops' unit costs, against the profile's median exposed host per step.
Reported, not gated.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import statistics as st

UNITS = {"ops": "t_op_us", "launches": "t_launch_us", "syncs": "t_sync_us", "d2h": "t_d2h_us"}


STEP_KINDS = ("step", "merged", "full", "partial")  # analyze's denoising-step kinds (SDAR fold: merged; Fast-dLLM v2)


def _fit(xs: list[float], ys: list[float], ws: list[float]) -> dict:
    """Weighted least squares y = a + b·x (through the per-group medians, weighted by group size: the
    per-step values have long host tails that a fit over raw steps follows)."""
    n = sum(ws)
    if len(set(xs)) < 2:
        return {"a": round(sum(w * y for w, y in zip(ws, ys)) / n, 4), "b": 0.0}
    mx, my = sum(w * x for w, x in zip(ws, xs)) / n, sum(w * y for w, y in zip(ws, ys)) / n
    b = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys)) / sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
    return {"a": round(my - b * mx, 4), "b": round(b, 4)}


def steps_by_c(path: str, model: str) -> dict:
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["model"] == model and r["kind"] in STEP_KINDS]
    if not rows:
        raise SystemExit(f"policy: no step rows of {model} in {path}")
    out: dict = {"steps": len(rows)}
    for col in ("policy_gpu_ms", "exposed_host_ms"):
        groups: dict = {}
        for r in rows:
            if r[col] != "":
                groups.setdefault((r["kind"], int(r["rows"])), []).append(float(r[col]))
        by = {f"{k}|{n}": {"median": round(st.median(v), 4), "n": len(v)} for (k, n), v in sorted(groups.items())}
        keys = sorted(groups)
        out[col] = {"by_kind_rows": by,
                    "fit_rows": _fit([n for _, n in keys], [st.median(groups[k]) for k in keys],
                                     [len(groups[k]) for k in keys]),
                    "median": round(st.median(v for g in groups.values() for v in g), 4)}
    return out


def other_host(path: str, model: str, kinds=("commit", "prefill")) -> dict:
    """{kind: n-weighted mean exposed host ms} of the non-step forwards, from analyze's host_split.csv."""
    out: dict = {}
    for k in kinds:
        rs = [r for r in csv.DictReader(open(path, encoding="utf-8"))
              if r["model"] == model and r["kind"] == k and r["exposed_host_ms"] != ""]
        n = sum(int(r["n"]) for r in rs)
        if n:
            out[k] = {"ms": round(sum(int(r["n"]) * float(r["exposed_host_ms"]) for r in rs) / n, 4), "n": n}
    return out


def e_host(hostcount: dict, hostops: dict) -> dict:
    """Predicted host ms per forward outside the forward itself, from per-call counts and unit costs."""
    pc = hostcount["per_call"]
    parts = {}
    for count, unit in UNITS.items():
        n = sum((pc[r].get(count) or 0) for r in ("bias", "chain", "loop"))
        parts[count] = round(n * hostops[unit] / 1e3, 4)
    return {"parts_ms": parts, "e_host_ms": round(sum(parts.values()), 4),
            "cpu_ms_profiled": round(sum(pc[r]["cpu_ms"] for r in ("bias", "chain", "loop")), 4)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--steps", required=True, help="dlmeval.profile.analyze steps.csv")
    p.add_argument("--hostops", default=None)
    p.add_argument("--hostcount", nargs="*", default=[], help="hostcount JSONs (one per d)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    res = {"model": a.model, "steps_csv": a.steps, **steps_by_c(a.steps, a.model)}
    split = pathlib.Path(a.steps).with_name("host_split.csv")
    if split.exists():
        res["exposed_host_other_ms"] = other_host(str(split), a.model)
    if a.hostops and a.hostcount:
        ops = json.loads(pathlib.Path(a.hostops).read_text(encoding="utf-8"))
        res["host_check"] = {}
        for f in a.hostcount:
            hc = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
            res["host_check"][pathlib.Path(f).stem] = {"args": hc["args"], **e_host(hc, ops)}
        res["host_check_measured_exposed_ms"] = res["exposed_host_ms"]["median"]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "host_check"}, indent=1))
    for k, v in res.get("host_check", {}).items():
        print(f"{k}: predicted e_host {v['e_host_ms']} ms/forward (profiled CPU {v['cpu_ms_profiled']} ms)")


if __name__ == "__main__":
    main()
