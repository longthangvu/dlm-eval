"""The reports: saturation, configuration cost, ablations, remaining cost, and their shared helpers."""

from __future__ import annotations

import json

import pytest

from dlmeval import paths
from dlmeval.profile import ledger
from dlmeval.report import ablation, config_cost, deploy, prov, remaining, saturation, stats, sweeps
from dlmeval.report.accuracy import task_dir


# --- helpers ---------------------------------------------------------------------------------------------------------
def test_new_dir_refuses_a_non_empty_directory(tmp_path):
    d = prov.new_dir(tmp_path / "r")
    (d / "x").write_text("1")
    with pytest.raises(SystemExit):
        prov.new_dir(d)


def test_provenance_records_sha_and_history(tmp_path, monkeypatch):
    monkeypatch.setenv("DLMEVAL_HISTORY", str(tmp_path / "h"))
    (tmp_path / "h").mkdir()
    f = tmp_path / "h" / "a.json"
    f.write_text("{}")
    rec = prov.write(prov.new_dir(tmp_path / "o"), "t", [f])
    assert rec["inputs"] == [{"path": "history/a.json", "historical": True,
                              "sha256": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"}]


def test_paired_is_shared_with_evaluate():
    from dlmeval.select import evaluate

    assert evaluate.paired is stats.paired and evaluate.neg is stats.neg


def test_task_dir_finds_new_run_ids(tmp_path):
    root = tmp_path / "B4"
    for ts, ok in (("20261221T000000", True), ("20261222T000000", True), ("20261223T000000", False)):
        d = root / f"sdar.ws.B4.gsm8k_10.{ts}.abcdef"
        d.mkdir(parents=True)
        (d / "done.json").write_text(json.dumps({"ok": ok}))
    (root / "sdar.ws.B4.gsm8k_plus_10.20261224T000000.abcdef").mkdir()
    assert task_dir(root, "gsm8k").name == "sdar.ws.B4.gsm8k_10.20261222T000000.abcdef"
    assert task_dir(root, "math500") is None


def test_stage_record(tmp_path, monkeypatch):
    from dlmeval import stages

    monkeypatch.setenv("DLMEVAL_OUT", str(tmp_path))
    assert stages.main(["replay", "--host", "ws", "--model", "sdar", "--", "true"]) == 0
    rec = json.loads((tmp_path / "stages" / "ws.jsonl").read_text())
    assert rec["stage"] == "replay" and rec["rc"] == 0 and rec["model"] == "sdar" and rec["wall_s"] >= 0
    with pytest.raises(ValueError):
        stages.record("lunch", "ws", 1.0)


# --- saturation ------------------------------------------------------------------------------------------------------
def _run(task, steps, total, fw, acc):
    return {"task": task, "requests": 2, "units": 4, "step_forwards": steps, "all_forwards": total,
            "max_useful": {"max_confirmed": max(max(a, default=0) for a in acc.values()), "longest_unit_states": 5},
            "depths": {str(d): {"forwards": fw[d], "accepted": acc[d], "saved_of_request": (steps - fw[d]) / total}
                       for d in fw}}


def test_saturation_pools_distinct_runs():
    a = _run("a", 10, 14, {0: 10, 1: 8, 2: 8}, {0: [], 1: [1, 0, 1, 0], 2: [2, 0, 1, 0]})
    b = _run("b", 20, 30, {0: 20, 1: 15, 2: 12}, {0: [], 1: [1, 1, 0], 2: [2, 2, 0]})
    dup = {**json.loads(json.dumps(a)), "task": "a_plus"}
    m = saturation.pool({"model": "x", "fold": False, "runs": [a, b, dup]})
    assert m["duplicates"] == {"a_plus": "a"} and m["tasks"] == ["a", "b"]
    assert m["depths"][0]["G"] == 1 and m["depths"][0]["R"] == 1
    assert m["depths"][2]["G"] == pytest.approx(30 / 20)
    assert m["depths"][2]["R"] == pytest.approx((44 - 30 + 20) / 44)
    assert m["depths"][2]["accepted_by_position"] == pytest.approx([4 / 7, 3 / 7])
    assert m["useful_cap"] == 2


def test_saturation_cell_names_are_grid_configs():
    from dlmeval import configs

    assert saturation.cell_name("ws", "sdar_nofold", 3) in configs.names("sdar", "ws")
    assert saturation.cell_name("ws", "sdar", 1) in configs.names("sdar", "ws")
    assert saturation.cell_name("m4", "fast_dllm_v2", 2) in configs.names("fast_dllm_v2", "m4")
    assert saturation.cell_name("m4", "sdar_nofold", 0) in configs.names("sdar", "m4")


def test_saturation_measured_on_history():
    if paths.history() is None or not (paths.history() / "nemotron_diffusion" / "ws").is_dir():
        pytest.skip("DLMEVAL_HISTORY (with the grids) not set")
    x = saturation.measured("ws", "nemotron_diffusion", False)
    assert x["key"] == "nemotron_diffusion" and x["d"][0]["ratio"] == 1.0
    assert x["d"][1]["equal_output"] == 156 and x["d"][1]["ratio"] == pytest.approx(0.795, abs=5e-4)


# --- configuration cost ----------------------------------------------------------------------------------------------
def test_regret_picks_the_calibration_best():
    cfg = {"a": {"gate_pass": True, "splits": {"calibration": {"T_ms": 10}, "heldout": {"T_ms": 12}}},
           "b": {"gate_pass": True, "splits": {"calibration": {"T_ms": 11}, "heldout": {"T_ms": 10}}},
           "c": {"gate_pass": False, "splits": {"calibration": {"T_ms": 5}, "heldout": {"T_ms": 5}}}}
    p = {"host": "ws", "model": "m", "configs": cfg, "choices": {"cost": "b"},
         "splits": {"heldout": {"best": "b", "best_ms": 10}}}
    r = config_cost.regret([p])[0]
    assert r["exhaustive_choice"] == "a" and r["exhaustive_regret"] == pytest.approx(0.2)
    assert r["cost_choice"] == "b" and r["cost_regret"] == 0


def test_config_cost_on_history(tmp_path):
    ev = paths.history() and paths.history() / "report" / "20261220_costmodel_eval" / "eval.json"
    if not ev or not ev.is_file():
        pytest.skip("DLMEVAL_HISTORY (with the selector evaluation) not set")
    out = tmp_path / "cc"
    assert config_cost.main(["--eval", str(ev), "--no-runs", "--out", str(out)]) == 0
    rep = json.loads((out / "config_cost.json").read_text())
    ws = rep["historical"]["ws"]
    assert ws["grid_exhaustive"] and not rep["historical"]["orin"]["grid_exhaustive"]
    assert ws["shared"]["kernel tuning (database; B2 and selection builds)"]["s"] == pytest.approx(3452.7)
    ex = rep["historical"]["m4"]["proposed"]["selection-build exports"]
    if config_cost.retimed_exports("m4")[0] is None:  # the selector logs never timed m4's exports
        assert ex["status"] == "not timed"
    else:  # item 12's retimes in m4's stage log: its 3 selection builds
        assert ex["status"] == "measured" and "3 selection builds" in ex["note"] and 0 < ex["s"] < 600
    assert {r["host"] for r in rep["regret"]} == {"ws", "orin", "m4"}


def test_stage_builds_take_the_newest_successful_record(tmp_path, monkeypatch):
    monkeypatch.setenv("DLMEVAL_OUT", str(tmp_path))
    monkeypatch.delenv("DLMEVAL_HISTORY", raising=False)
    log = tmp_path / "stages" / "m4.jsonl"
    log.parent.mkdir()
    recs = [{"stage": "build", "rc": 0, "wall_s": 600.0, "end": "2026-12-20T00:00:00Z", "cmd": ["x", "--name", "a"]},
            {"stage": "build", "rc": 0, "wall_s": 60.0, "end": "2026-12-24T00:00:00Z", "cmd": ["x", "--name", "a.retime"]},
            {"stage": "build", "rc": 1, "wall_s": 5.0, "end": "2026-12-25T00:00:00Z", "cmd": ["x", "--name", "a"]},
            {"stage": "bench", "rc": 0, "wall_s": 9.0, "end": "2026-12-25T00:00:00Z", "cmd": ["x", "--name", "b"]}]
    log.write_text("".join(json.dumps(r) + "\n" for r in recs))
    builds, _ = config_cost.stage_builds("m4")
    assert set(builds) == {"a"} and builds["a"]["wall_s"] == 60.0
    monkeypatch.setattr(config_cost, "selection_artifacts", lambda h: {"a"})
    assert config_cost.retimed_exports("m4")[0] == 60.0
    monkeypatch.setattr(config_cost, "selection_artifacts", lambda h: {"a", "b"})  # b never timed: no partial sum
    assert config_cost.retimed_exports("m4")[0] is None


def _sweep_point(root, config, leaf, walls, mem_gib=1.0):
    un = root / "sweep" / "ws" / "sdar" / config / leaf / "untraced"
    un.mkdir(parents=True)
    with (un / "profile_requests.jsonl").open("w") as f:
        for i, w in enumerate(walls):
            f.write(json.dumps({"request_id": str(i), "prompt_tokens": 1000, "generated_tokens": 100, "latency_s": w,
                                "backend_metrics": {"nfe": 10, "peak_mem_above_baseline_bytes": int(mem_gib * 2**30) + i,
                                                    "peak_mem_counter": "nvml_used", "peak_mem_scope": "device"}}) + "\n")
    return un


def test_sweeps_report_pairs_b4_with_b2_and_keeps_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("DLMEVAL_OUT", str(tmp_path))
    monkeypatch.delenv("DLMEVAL_HISTORY", raising=False)
    monkeypatch.setattr(sweeps.configs, "MODELS", ("sdar",))
    _sweep_point(tmp_path, "B2", "ctx1024", [9.0, 2.0, 2.0])
    _sweep_point(tmp_path, "B4", "ctx1024", [9.0, 1.0, 1.0], mem_gib=0.5)
    lim = tmp_path / "sweep" / "ws" / "sdar" / "B2" / "ctx4096" / "untraced"
    lim.mkdir(parents=True)
    (lim / "limit.json").write_text(json.dumps({"reason": "kv_cap"}))
    assert sweeps.main(["--presets", "ws", "--out", str(tmp_path / "rep")]) == 0
    rows = {(r["config"], r["value"]): r for r in json.loads((tmp_path / "rep" / "sweeps.json").read_text())["rows"]}
    b4 = rows[("B4", 1024)]
    assert b4["requests"] == 2 and b4["mean_latency_s"] == 1.0 and b4["vs_B2"] == pytest.approx(0.5)  # request 0 out
    assert b4["gen_tok_s"] == pytest.approx(100.0) and b4["memory"]["max_gib"] == pytest.approx(0.5, abs=1e-6)
    assert rows[("B2", 4096)]["limit"] == "kv_cap" and "limit: kv_cap" in (tmp_path / "rep" / "sweeps.md").read_text()


def test_deploy_cold_start_reads_the_warmup(tmp_path, monkeypatch):
    monkeypatch.setenv("DLMEVAL_OUT", str(tmp_path))
    un = tmp_path / "cold" / "ws" / "sdar" / "20261223T000000Z" / "untraced"
    un.mkdir(parents=True)
    (un / "profile_summary.json").write_text(json.dumps({"load_latency_s": 2.5}))
    (un / "profile_summary_extra.json").write_text(json.dumps({"profile": {"warmup": {
        "latency_s": 14.4, "metrics": {"dynamo_graphs_compiled": 16, "graph_breaks": 15, "recompile_limit_hits": 1}}}}))
    (un / "profile_requests.jsonl").write_text("".join(json.dumps({"latency_s": x}) + "\n" for x in (1.0, 2.0)))
    cold, files = deploy._cold("sdar", "ws")
    assert cold["first_request_s"] == 14.4 and cold["after_mean_s"] == 1.5 and cold["dynamo_graphs_compiled"] == 16
    assert cold["load_s"] == 2.5 and len(files) == 3
    assert deploy._export("x", {}, {}) == {"wall_s": None, "source": "not timed"}
    rec = {"wall_s": 60.0, "peak_rss_mib": 2048.0, "cmd": ["e", "--name", "x.retime"]}
    assert deploy._export("x", {"x": rec}, {"x": 2}) == {"wall_s": 60.0, "peak_rss_gib": 2.0, "records": 2,
                                                         "source": "stage log", "retime": True}


# --- ablation --------------------------------------------------------------------------------------------------------
def test_ablation_specs_apply_per_model():
    ids = {(m, h): {a["id"] for a in ablation.specs(m, h)}
           for m in ("sdar", "nemotron_diffusion", "fast_dllm_v2") for h in ("ws", "orin", "m4")}
    assert "E3.1" in ids["nemotron_diffusion", "ws"] and "E3.1" not in ids["nemotron_diffusion", "m4"]
    assert "E3.2" in ids["sdar", "ws"] and "E3.2" not in ids["fast_dllm_v2", "ws"]
    assert "E3.3" in ids["fast_dllm_v2", "ws"] and "E3.3" not in ids["sdar", "ws"]
    assert all("E3.4" in v and "E3.5" in v for v in ids.values())
    rows = {r["config"]: r["ref"] for a in ablation.specs("sdar", "ws") if a["id"] == "graphs" for r in a["rows"]}
    assert rows["grid_tw_d2_block"] == "grid_tw_d2_none" and rows["grid_ng_d2"] == "grid_tw_d2_none"


def test_ablation_on_history():
    if paths.history() is None or not (paths.history() / "sdar" / "ws").is_dir():
        pytest.skip("DLMEVAL_HISTORY (with the grids) not set")
    r = ablation.compare("sdar", "ws", {"label": "x", "config": "grid_ng_d2", "ref": "grid_tw_d2_none"}, [])
    assert r["n"] == 294 and r["same_output"] == 1.0
    assert r["T_ms"] == pytest.approx(1175.27, abs=0.01) and r["T_ref_ms"] == pytest.approx(1135.62, abs=0.01)


# --- remaining cost --------------------------------------------------------------------------------------------------
def test_every_ledger_cell_has_a_category():
    assert set(remaining.CATEGORY) == set(ledger.CELLS)


def _ledger():
    cfg = dict(hidden_size=64, num_layers=2, num_heads=4, num_kv_heads=2, head_dim=16, intermediate_size=128,
               vocab_size=1000)
    return {"model": "sdar", "preset": "ws", "config": "B4", "run": "r", "requests": 2, "wall_ms": 100.0,
            "bare_config": cfg, "dtype_bytes": 2, "peak_gib": 1.5,
            "cells_ms": {"step": {"gemm": 40.0, "attn_cache": 10.0, "kv_copy": 4.0, "policy_gpu": 2.0,
                                  "host_policy": 6.0, "host_launch": 8.0, "lm_head_ignored": 3.0, "elementwise": 5.0},
                         "request": {"setup": 2.0}, "prefill": {"gemm": 15.0, "attn_cache": 5.0}},
            "forwards": [{"kind": "block", "role": "step", "rows": 4, "past": 300, "count": 10},
                         {"kind": "block_m1", "role": "step", "rows": 8, "past": 600, "count": 6},
                         {"kind": "prefill", "role": "prefill", "rows": 100, "past": 0, "count": 2}]}


def test_remaining_row(tmp_path):
    s = _ledger()
    kinds = tmp_path / "kinds.json"
    kinds.write_text(json.dumps({"kinds": {"block": {"graph": True, "ms": {"256": 1.0, "512": 2.0}},
                                           "block_m1": {"graph": True, "ms": {"256": 9.0, "512": 9.0},
                                                        "ms_nograph": {"256": 3.0, "512": 4.0}}}}))
    r = remaining.row(s, remaining.hardware(), kinds)
    assert r["reference"]["graphed"] == {"block": True, "block_m1": False}  # block_m1's no-graph time is the one used
    assert r["categories_ms"] == {"gemm": 21.5, "attention": 5.0, "kv_cache": 2.0, "other_gpu": 2.5, "policy": 4.0,
                                  "exposed_host": 5.0, "prefill": 10.0}
    assert r["ledger_sum_ms"] == 50.0 and r["actual_ms"] == 50.0
    P = remaining.weights(s["bare_config"])
    assert P == 2 * (64 * 64 + 2 * 64 * 32 + 64 * 64 + 3 * 64 * 128) + 64 * 1000
    b = r["bounds"]
    assert b["documented_weight_ms"] == pytest.approx(16 * 2 * P / 432e9 * 1e3 / 2)
    assert b["documented_arith_ms"] is None
    assert b["calibrated_estimate_ms"] >= b["calibrated_weight_ms"]
    ref = (10 * (1.0 + 44 / 256) + 6 * 4.0) / 2  # past 300 interpolated; past 600 clamped
    assert r["reference"]["reference_ms"] == pytest.approx(ref)
    assert r["above_reference_not_attributed_ms"] == pytest.approx((100 - 20) / 2 - ref)


def test_remaining_maps_ledger_forwards_to_bench_kinds():
    """Ledger names (step, commit, merged, full, partial) map to the compiled kind by rows and carried guesses
    (the kind_bench kinds of the ws selection builds)."""
    sdar = {"block": {"rows": 4}, "fold": {"rows": 8}, "block_m1": {"rows": 8}, "block_m2": {"rows": 12}}
    nemo = {"block": {"rows": 32}, "commit": {"rows": 32}, "block_m1": {"rows": 64}, "block_m2": {"rows": 96}}
    fast = {"block": {"rows": 32}, "partial": {"rows": 8}, "partial_m1": {"rows": 16}, "partial_m3": {"rows": 32},
            "block_m1": {"rows": 40}}

    def bk(kinds, kind, rows, segments=1):
        return remaining.bench_kind({"kind": kind, "rows": rows, "segments": segments}, kinds)

    assert bk(sdar, "step", 4) == bk(sdar, "commit", 4) == "block"
    assert bk(sdar, "merged", 8) == "fold" and bk(sdar, "step", 8, 2) == "block_m1"  # same rows, guesses differ
    assert bk(nemo, "step", 32) == "block" and bk(nemo, "commit", 32) == "commit"  # Nemotron: commit is its own kind
    assert bk(nemo, "step", 96, 3) == "block_m2" and bk(nemo, "step", 24, 3) is None
    assert bk(fast, "full", 32) == bk(fast, "commit", 32) == "block" and bk(fast, "full", 32, 4) == "partial_m3"
    assert bk(fast, "full", 16, 2) == "partial_m1" and bk(fast, "full", 40, 2) == "block_m1"
    assert bk(fast, "partial", 8) == "partial"


def test_remaining_refuses_an_unknown_cell():
    s = _ledger()
    s["cells_ms"]["step"]["mystery"] = 1.0
    with pytest.raises(ValueError):
        remaining.row(s, remaining.hardware(), None)


def test_remaining_main_writes_once(tmp_path):
    pytest.importorskip("matplotlib")
    lp = tmp_path / "l.json"
    lp.write_text(json.dumps(_ledger()))
    out = tmp_path / "rem"
    assert remaining.main([str(lp), "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {"remaining.json", "remaining.md", "remaining.png", "provenance.json"}
    with pytest.raises(SystemExit):
        remaining.main([str(lp), "--out", str(out)])


def test_ablation_forward_reads_kind_bench_outputs(tmp_path, monkeypatch):
    """E3.3 at the forward level: kind_bench files where dlmeval.steps.kind_bench writes them; concat kinds give
    the VM-only ratio and the ratio with the past assembled per call."""
    from dlmeval import paths as _paths

    d = tmp_path / "kinds" / "ws"
    d.mkdir(parents=True)
    ms = lambda v: {"256": v, "1024": v}  # noqa: E731
    (d / "fast_dllm_v2_chain_window.json").write_text(json.dumps({"kinds": {
        "block": {"rows": 32, "path": "inplace", "ms": ms(9.0)},
        "partial": {"rows": 8, "path": "inplace", "ms": ms(8.0)}}}))
    (d / "fast_dllm_v2_chain_fix2.json").write_text(json.dumps({"kinds": {
        "block": {"rows": 32, "path": "inplace", "ms": ms(9.0)},
        "partial": {"rows": 8, "path": "concat", "ms": ms(8.5), "ms_assembled": ms(10.0)}}}))
    monkeypatch.setattr(_paths, "out_for", lambda preset: tmp_path)
    files: list = []
    rows = {r["label"]: r["ratio"] for r in ablation.forward("fast_dllm_v2", "ws", files)}
    assert rows["full / partial recomputation (chain_window)"]["256"] == pytest.approx(9.0 / 8.0)
    assert rows["in-place / concat, kind partial (inplace / concat)"]["1024"] == pytest.approx(8.0 / 8.5)
    assert rows["in-place / concat with the past assembled per call, kind partial"]["256"] == pytest.approx(0.8)
    assert "in-place / concat with the past assembled per call, kind block" not in rows


def test_ledgers_take_only_finished_traces(tmp_path):
    """A traced kind counts when marked, or when its nsys export or merged Metal windows exist; a recording that is
    still running (Metal parts only) or was killed (summaries only) does not."""
    from dlmeval.report.all import traced_complete

    def t(name, *files):
        d = tmp_path / name
        d.mkdir()
        for f in files:
            (d / f).write_text("x")
        return d

    assert traced_complete(t("marked", "export.done"))
    assert traced_complete(t("nsys", "trace.sqlite", "kernel_classes.json"))
    assert traced_complete(t("metal", "windows.json"))
    assert not traced_complete(t("killed", "profile_summary.json", "kernel_classes.json"))
    assert not traced_complete(t("running"))
