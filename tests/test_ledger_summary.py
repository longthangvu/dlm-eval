"""The profiling ledger: the trace parsers' window interface on historical traces, and the ledger summary
that the remaining-cost report reads."""

from __future__ import annotations

import csv
import json

import pytest

from dlmeval import paths
from dlmeval.profile import ledger, summary
from dlmeval.report import remaining

DIMS = dict(hidden_size=64, num_layers=2, num_heads=4, num_kv_heads=2, head_dim=16, intermediate_size=128,
            vocab_size=1000)
META = dict(host="ws", model="sdar", mode="", prefill="", backend="bare", gen_len="256", compile="", device="cuda:0",
            tvm_commit="x")


def _write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _analyze_dir(tmp_path, memory=None, dtype="float16"):
    """<root>/summary next to <root>/<row>/<config>, as profile runs lay it out."""
    root = tmp_path / "prof"
    s = root / "summary"
    s.mkdir(parents=True)
    cells, reqs = [], []
    for row, ctx, cfg in (("B4", 0, "bare_gsm8k_256"), ("B4", 0, "bare_humaneval_256"), ("B4", 1024, "bare_gsm8k_ctx1024")):
        task = cfg.split("_")[1]
        for rid in ("0", "1"):
            reqs.append({**META, "name": row, "config": cfg, "task": task, "context": ctx, "request_id": rid,
                         "wall_ms": 50.0, "closure": 1.0, "setup_ms": 1.0, "overflow_ms": 0.0})
            for i, kind, role, rows, past in ((0, "prefill", "prefill", 90, 0), (1, "block", "step", 4, 90),
                                              (2, "block", "step", 4, 90), (3, "block", "commit", 4, 94)):
                for cell, group, ms in (("gemm", "floor", 3.0), ("gemm", "G", 2.0), ("host_launch", "G", 0.5)):
                    cells.append({**META, "name": row, "config": cfg, "task": task, "context": ctx, "request_id": rid,
                                  "i": i, "kind": kind, "role": role, "rows": rows, "past": past, "cell": cell,
                                  "group": group, "ms": ms})
        u = root / row / cfg / "untraced"
        u.mkdir(parents=True)
        u.joinpath("profile_summary_extra.json").write_text(json.dumps(
            {"memory": memory if memory is not None else {"peak_reserved_gib": 1.0, "device_used_delta_peak_gib":
                                                           2.0 + (cfg == "bare_humaneval_256")},
             "artifact": {"dtype": dtype}}))
    _write(s / "ledger.csv", cells)
    _write(s / "ledger_requests.csv", reqs)
    return s


def test_summary_pools_tasks_of_one_context(tmp_path):
    (s,) = summary.summarize(_analyze_dir(tmp_path), "ws", dims=lambda m: DIMS, rename={"B4": "B4_final"})
    assert s["config"] == "B4_final" and s["tasks"] == ["gsm8k", "humaneval"] and s["requests"] == 4
    assert s["wall_ms"] == 200.0 and s["closure_min"] == 1.0 and s["dtype_bytes"] == 2
    # each window counted once (it has three cell rows); four requests
    assert s["forwards"] == [{"kind": "block", "role": "commit", "rows": 4, "past": 94, "segments": 1, "count": 4},
                             {"kind": "prefill", "role": "prefill", "rows": 90, "past": 0, "segments": 1, "count": 4},
                             {"kind": "block", "role": "step", "rows": 4, "past": 90, "segments": 1, "count": 8}]
    assert s["cells_ms"]["step"] == {"gemm": 8 * 5.0, "host_launch": 8 * 0.5}
    assert s["cells_ms"]["request"] == {"setup": 4.0}
    assert s["peak_gib"] == 3.0 and s["peak_source"] == "device_used_delta_peak_gib"
    r = remaining.row(s, remaining.hardware(), None)
    assert r["ledger_sum_ms"] == pytest.approx(4 * 4 * 5.5 / 4 + 1.0)


def test_summary_context_filter_and_peak_fallback(tmp_path):
    (s,) = summary.summarize(_analyze_dir(tmp_path, memory={"device_used_delta_peak_gib": None,
                                                            "mps_driver_allocated_peak_gib": 5.5}),
                             "m4", context=1024, dims=lambda m: DIMS)
    assert s["tasks"] == ["gsm8k"] and s["requests"] == 2 and s["context"] == 1024
    assert (s["peak_gib"], s["peak_source"]) == (5.5, "mps_driver_allocated_peak_gib")


def test_summary_skips_an_unsampled_metal_peak(tmp_path):
    (s,) = summary.summarize(_analyze_dir(tmp_path, memory={"mps_driver_allocated_peak_gib": 0.0}), "m4",
                             dims=lambda m: DIMS)
    assert (s["peak_gib"], s["peak_source"]) == (None, None)


def test_summary_refuses_an_unknown_dtype(tmp_path):
    with pytest.raises(SystemExit):
        summary.summarize(_analyze_dir(tmp_path, dtype="int8"), "ws", dims=lambda m: DIMS)


def test_summary_main_writes_once(tmp_path, monkeypatch):
    s = _analyze_dir(tmp_path)
    out = tmp_path / "sum"
    monkeypatch.setattr(summary, "bare_config", lambda m: DIMS)
    summary.main([str(s), "--preset", "ws", "--out", str(out)])
    assert {p.name for p in out.iterdir()} == {"sdar.ws.B4.json", "provenance.json"}
    prov = json.loads((out / "provenance.json").read_text())
    assert len(prov["inputs"]) == 2 + 2  # ledger.csv, ledger_requests.csv, two context-0 untraced runs
    with pytest.raises(SystemExit):
        summary.main([str(s), "--preset", "ws", "--out", str(out)])


# --- on the workspace's own profiles (DLMEVAL_HISTORY) ---------------------------------------------------------------
def _hist(rel):
    h = paths.history()
    p = h / rel if h else None
    if p is None or not p.exists():
        pytest.skip(f"DLMEVAL_HISTORY with {rel} not set")
    return p


def test_nsys_windows_reproduce_a_stored_parse():
    from dlmeval.profile import nsys_parse

    t = _hist("orin/orin_multistep_long/fast_dllm_v2_bare_k0_k1_k2_a1_c1_k7_tir_rep_base/bare_gsm8k_ctx1024/traced")
    assert nsys_parse.windows(str(t / "trace.sqlite")) == json.loads((t / "windows.json").read_text())


def test_xctrace_windows_reproduce_a_stored_parse():
    from dlmeval.profile import xctrace_parse

    t = _hist("m4/m4_ledger_p2/keep_stack_cb/traced/part1")
    new, old = xctrace_parse.windows(t), json.loads((t / "windows.json").read_text())
    # diag.window_intervals was added to the parser after this export (2026-12-06); everything else is unchanged
    assert new["diag"].pop("window_intervals") > 0
    assert new == old


def test_m4_fold_ledger_summary_closes():
    s_dir = _hist("m4/m4_fold/summary")
    rows = {s["config"]: s for s in summary.summarize(s_dir, "m4")}
    s = rows["sdar_bare_k0_k2_a1_c1_k7_tir_fold"]
    assert s["requests"] == 6 and "commit" not in s["cells_ms"]  # the fold has no commit forwards
    assert sum(v for c in s["cells_ms"].values() for v in c.values()) == pytest.approx(s["wall_ms"], rel=1e-9)
    assert {c for cells in s["cells_ms"].values() for c in cells} <= set(ledger.CELLS)
    r = remaining.row(s, remaining.hardware(), None)
    assert r["ledger_sum_ms"] == pytest.approx(r["actual_ms"], rel=1e-9)
    assert r["bounds"]["calibrated_estimate_ms"] < r["actual_ms"]
