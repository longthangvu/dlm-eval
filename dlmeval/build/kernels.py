"""Tuned vs DLight, per kernel: every static task of a model's bare module, built once with its
MetaSchedule database record and once with the target's default DLight rules, timed with the same
evaluator on this machine (dlmeval.build.export calls it after tuning).

`compare` writes the per-task weights (calls per module), both latencies, the ratio and which one the
selected build runs. The build keeps a record only where it beats DLight: `select` writes those
records to <db>/selected/, which the export applies. MetaScheduleApplyDatabase itself never compares
against DLight, so the full database would run a slower record wherever one exists. The weighted
totals are per module (all call kinds once), not per forward. Gathers (`take`) get in-bounds zero
indices; other inputs are uninitialized (timing only).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def _args(func, dev):
    import numpy as np  # noqa: PLC0415
    import tvm_tirx  # noqa: PLC0415

    out = []
    for p in func.params:
        shape = [int(d) for d in p.ty.shape]
        dtype = str(p.ty.dtype)
        t = tvm_tirx.runtime.empty(shape, dtype, dev)
        if dtype.startswith(("int", "uint")):
            t.copyfrom(np.zeros(shape, dtype=dtype))
        out.append(t)
    return out


def _time_us(mod, target, dev, args, number: int, repeat: int, min_repeat_ms: int) -> float:
    import tvm  # noqa: PLC0415
    from tvm.runtime import time_evaluator  # noqa: PLC0415

    ex = tvm.compile(mod, target)
    rt = ex.mod
    ev = time_evaluator(rt, func_name="main", device=dev, number=number, repeat=repeat, min_repeat_ms=min_repeat_ms)
    dev.sync()
    res = ev(*args).results
    return round(sorted(res)[len(res) // 2] * 1e6, 2)


def compare(mod, target, db_dir, *, repeat: int = 5, only=None, log=print) -> tuple[dict, list]:
    """Time every static task of `mod` with its record in db_dir and with dlight. Returns (report,
    static tasks); report["rows"][i]["runs"] is "tuned" where the record is strictly faster."""
    import tvm_tirx  # noqa: PLC0415
    from tvm.s_tir import meta_schedule as ms  # noqa: PLC0415

    from dlmeval.build import pipeline  # noqa: PLC0415

    dev = getattr(tvm_tirx, target.kind.name)(0)  # tvm_tirx.cuda(0) / tvm_tirx.metal(0)
    static, dynamic = pipeline.extract(mod, target)
    _, after = pipeline._split_legalize(target)
    dlight = tvm_tirx.ir.transform.Sequential(after)
    db = ms.database.JSONDatabase(work_dir=str(db_dir))

    rows = []
    for t in static:
        if only and t.task_name not in only:
            continue
        fm = t.dispatched[0]
        row = {"name": t.task_name, "weight": int(t.weight), "tuned_us": None, "dlight_us": None}
        targs = _args(fm["main"], dev)
        sch = db.query_schedule(fm, target, "main")
        try:
            if sch is not None:
                row["tuned_us"] = _time_us(sch.mod, target, dev, targs, 1, repeat, 50)
        except Exception as e:  # noqa: BLE001  (a record that no longer builds is a result)
            row["tuned_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
        try:
            # a copy: dlight's ApplyDefaultSchedule schedules the module it is given in place (marks it
            # tirx.is_scheduled), after which the database no longer matches it
            with target:
                dmod = dlight(tvm_tirx.ir.load_json(tvm_tirx.ir.save_json(fm)))
            row["dlight_us"] = _time_us(dmod, target, dev, targs, 1, repeat, 50)
        except Exception as e:  # noqa: BLE001
            row["dlight_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
        if row["tuned_us"] and row["dlight_us"]:
            row["tuned_over_dlight"] = round(row["tuned_us"] / row["dlight_us"], 3)
            row["runs"] = "tuned" if row["tuned_us"] < row["dlight_us"] else "dlight"
        else:  # no record, or one side failed to build: the side that built
            row["runs"] = "tuned" if row["tuned_us"] and not row["dlight_us"] else "dlight"
        rows.append(row)
        log(f"  {t.task_name:60s} w={row['weight']:4d} tuned={row['tuned_us']} dlight={row['dlight_us']} -> {row['runs']}")

    def total(key, rows_):
        return round(sum((r[key] or 0) * r["weight"] for r in rows_), 1)

    both = [r for r in rows if r["tuned_us"] and r["dlight_us"]]
    best = round(sum(min(r["tuned_us"], r["dlight_us"]) * r["weight"] for r in both), 1)
    report = {
        "target": str(target), "db": str(db_dir),
        "tasks_static": len(static), "tasks_dynamic": len(dynamic), "measured": len(rows),
        "weighted_us": {"tuned": total("tuned_us", both), "dlight": total("dlight_us", both), "min_of_both": best},
        "tuned_slower": sorted([r["name"] for r in both if r["tuned_us"] >= r["dlight_us"]]),
        "selected_tuned": sorted([r["name"] for r in rows if r["runs"] == "tuned"]),
        "rows": rows,
    }
    return report, static


def select(db_dir, static, report) -> Path:
    """Write <db_dir>/selected/: the top record of every task whose row runs "tuned", nothing else.
    Returns its path. ApplyDatabase over it leaves the other static tasks to dlight."""
    from tvm.s_tir import meta_schedule as ms  # noqa: PLC0415

    db_dir = Path(db_dir)
    out = db_dir / "selected"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    src = ms.database.JSONDatabase(work_dir=str(db_dir))
    dst = ms.database.JSONDatabase(work_dir=str(out))
    keep = {r["name"] for r in report["rows"] if r["runs"] == "tuned"}
    n = 0
    for t in static:
        fm = t.dispatched[0]
        if t.task_name not in keep or not src.has_workload(fm):
            continue
        top = src.get_top_k(src.commit_workload(fm), 1)
        if not top:
            continue
        r = top[0]
        dst.commit_tuning_record(ms.database.TuningRecord(r.trace, dst.commit_workload(fm), r.run_secs, r.target, r.args_info))
        n += 1
    (out / "selected.json").write_text(json.dumps({"from": str(db_dir), "records": n, "tasks": sorted(keep)}, indent=2) + "\n",
                                       encoding="utf-8")
    return out


def merge(sources, out) -> Path:
    """A database at `out` with every record of the `sources` databases (the baseline's selection and
    a variant row's own). Returns its path."""
    from tvm.s_tir import meta_schedule as ms  # noqa: PLC0415

    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    dst = ms.database.JSONDatabase(work_dir=str(out))
    n = 0
    for src_dir in sources:
        src = ms.database.JSONDatabase(work_dir=str(src_dir))
        for r in src.get_all_tuning_records():
            dst.commit_tuning_record(ms.database.TuningRecord(r.trace, dst.commit_workload(r.workload.mod), r.run_secs,
                                                              r.target, r.args_info))
            n += 1
    (out / "selected.json").write_text(json.dumps({"from": [str(s_) for s_ in sources], "records": n}, indent=2) + "\n",
                                       encoding="utf-8")
    return out
