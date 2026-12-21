"""dlmeval.select.configure on a synthetic port, profile and workloads (plan 20261218-ws-hw-aware-configuration,
Phase 5)."""

import copy
import json
import types

import pytest

from dlmeval.select import configure as C

PORT = types.SimpleNamespace(CONFIG_SPACE={
    "fold": (False,), "d": (0, 1, 2, 3),
    "graph_candidates": ("block", "commit", "block_m1"), "graph_default": ("block", "commit"), "key_period": 4,
    "deploy": {"export": ["--kv-replace", "inplace"], "tag": "_rep", "row_tag": "_rep"}})


def _profile(budget=1.0, graph=True):
    prof = {
        "mem_budget_gib": {"value": budget, "tier": "bound"},
        "forward": {
            "block": {"rows": 4, "ms": {"value": {"256": 10.0}}, "ms_nograph": {"value": {"256": 10.4}},
                      "floor_ms": {"value": {"256": 2.0}}},
            "block_m1": {"rows": 8, "ms": {"value": {"256": 10.5}}, "ms_nograph": {"value": {"256": 10.9}},
                         "floor_ms": {"value": {"256": 2.5}}},
            "commit": {"rows": 4, "ms": {"value": {"256": 9.0}}, "ms_nograph": {"value": {"256": 9.0}},
                       "floor_ms": {"value": {"256": 2.0}}},
        },
        "prefill": {"prefill": {"ms": {"value": {"64": 20.0}}, "ms_nograph": {"value": {"64": 20.0}}}},
        "memory": {"kv_bytes_per_row": 1000, "kv_cap": 4096, "params_bytes": 100_000_000},
        "policy": {"policy_gpu_ms": {"by_kind_rows": {}, "fit_rows": {"a": 0.1, "b": 0.0}},
                   "exposed_host_ms": {"by_kind_rows": {}, "fit_rows": {"a": 2.0, "b": 0.0}},
                   "exposed_host_other_ms": {"commit": {"ms": 0.5}, "prefill": {"ms": 0.0}}},
    }
    if graph:
        prof["graph"] = {"block": {"capture_overhead_ms": 1.0, "replay_saving_ms": 0.4, "static_bytes": 0,
                                   "per_key_bytes": 2**20},
                         "block_m1": {"capture_overhead_ms": 1.0, "replay_saving_ms": 0.4, "static_bytes": 0,
                                      "per_key_bytes": 2**20},
                         "commit": {"capture_overhead_ms": 1.0, "replay_saving_ms": 0.4, "static_bytes": 0,
                                    "per_key_bytes": 2**20}}
    else:
        for f in prof["forward"].values():
            f.pop("ms_nograph")
        prof["memory"]["kv_cap"] = None
    return prof


def _wl(kinds: dict, commits=2):
    """Two requests with the same calls; kinds: {kind: (calls, keys) per request}."""
    fw, keys = {}, {}
    for k, (n, kk) in kinds.items():
        rows = 8 if k == "block_m1" else 4
        fw[f"{k}|{1 if k.endswith('m1') else 0}|{rows}"] = {"n": 2 * n, "past": {"256": 2 * n}}
        keys[k] = {"N": 2 * n, "K": 2 * kk, "per_request": [[n, kk], [n, kk]]}
    fw["commit|0|4"] = {"n": 2 * commits, "past": {"256": 2 * commits}}
    keys["commit"] = {"N": 2 * commits, "K": 2 * commits, "per_request": [[commits, commits]] * 2}
    return {"requests": 2, "fold": False, "max_new_tokens": 8, "forwards": fw, "keys": keys,
            "commits": {"commit": 2 * commits}, "prefill": {"n": 2, "rows": [64, 64]},
            "prompt_tokens": [64, 64], "generated": [8, 8]}


def _replay():
    d0 = _wl({"block": (20, 2)})
    d1 = _wl({"block": (6, 2), "block_m1": (8, 2)})   # fewer forwards than d = 0
    d2 = copy.deepcopy(d1)                             # the same forwards as d = 1: structural cap
    d3 = _wl({"block": (6, 2), "block_m1": (4, 2)})
    d3["forwards"]["block_m3|3|16"] = {"n": 4, "past": {"256": 4}}  # a kind the artifact lacks
    d3["keys"]["block_m3"] = {"N": 4, "K": 4, "per_request": [[2, 2], [2, 2]]}
    return {"runs": [{"log": "x/gsm8k_2048", "depths": {str(d): {"workload": w}
                                                       for d, w in enumerate((d0, d1, d2, d3))}}]}


def _space(budget=1.0, graph=True, host="ws", transfer=None):
    return C.Space("syn", host, {"main": _profile(budget, graph)}, {False: _replay()}, transfer, boot=200, port=PORT)


def test_screens_structural_and_unprofiled():
    sp = _space()
    kinds = {(s["screen"], s.get("d"), s.get("kind")) for s in sp.screens}
    assert ("structural_d", 2, None) in kinds            # d = 2 runs d = 1's forwards
    assert ("unprofiled", 3, None) in kinds              # block_m3 is not in the profile
    assert ("structural_kind", None, "commit") in kinds  # every commit is a new key
    ds = {c["d"] for c in sp.candidates()}
    assert ds == {0, 1}
    assert all("commit" not in c["graphs"] for c in sp.candidates())


def test_best_twin_takes_positive_value_kinds_under_the_budget():
    sp = _space()
    # block at d = 1: (6 - 2) x 0.4 - 2 x 1.0 = -0.4 per request; block_m1: (8 - 2) x 0.4 - 2 = +0.4
    vals = {v["kind"]: v["value_ms"] for v in sp.best_twin(False, 1)[1]}
    assert vals["block"] == pytest.approx(-0.4) and vals["block_m1"] == pytest.approx(0.4)
    best, _ = sp.best_twin(False, 1)
    assert best["graphs"] == ("block_m1",) and best["build"] == "twin"
    # d = 0: block (20 - 2) x 0.4 - 2 = +5.2; a budget below its pool leaves no feasible twin
    assert sp.best_twin(False, 0)[0]["graphs"] == ("block",)
    tight = _space(budget=0.0975)  # params + KV 0.0969 GiB fit; + 3 keys x 1 MiB (K_max = 8 / 4 + 1) do not
    assert tight.best_twin(False, 0)[0]["graphs"] == ()  # graph mode, nothing graphed whole
    tighter = _space(budget=0.09)                           # not even params + the fixed KV buffer
    assert tighter.best_twin(False, 0)[0] is None
    args, _ = sp.export_args(sp.config(False, 0, (), "twin"))
    assert args[args.index("--cuda-graph-twins") + 1] == "none"
    assert sp.runner_args(sp.config(False, 0, (), "twin")) == "reuse_inputs=True,graph_kinds=none"


def test_g_is_fixed_empty_in_every_mode_but_default_graphs():
    sp = _space()
    assert all(c["graphs"] == () for c in sp.candidates()) and {c["build"] for c in sp.candidates()} == {"twin", "ng"}
    for mode in C.MODES:
        c, why = _space().select(mode)
        if mode == "default_graphs":
            assert c["graphs"] == ("block", "commit")
        elif why.get("fallback") != "c0":
            assert c["graphs"] == (), mode
            assert c["build"] == "twin" or mode == "cost"


def test_calibration_rest(tmp_path):
    from dlmeval.select.profile import calibration_rest

    prof = _profile()
    keys = [{"block": {"N": 9, "K": 3}, "other": {"N": 5, "K": 5}}, {"block": {"N": 9, "K": 2}}]
    (tmp_path / "profile_requests.jsonl").write_text("".join(json.dumps(
        {"prompt_tokens": 64, "generated_tokens": 8, "backend_metrics": {"bare_keys": k}}) + "\n" for k in keys))
    used = 100_000_000 + 1000 * 4096 + 3 * 2**20 + 7_000_000
    (tmp_path / "profile_summary.json").write_text(json.dumps(
        {"memory": {"peak": used / 2**30}, "bare": {"cuda_graph": {"kinds": ["block"]}}}))
    rest, src = calibration_rest(prof, str(tmp_path), "peak")
    assert rest == pytest.approx(7_000_000, abs=2) and "calibration run" in src


def test_cost_rule_and_fallback_to_c0():
    sp = _space()
    c, why = sp.select("cost", k=1.0, theta=0.02)
    assert c["d"] == 1 and why["passing"] >= 1
    p = sp.predict(c)
    assert p["net"] - p["sigma"] > 0.02
    c, why = _space().select("cost", k=1e6, theta=0.02)
    assert c == sp.tir() and why["fallback"] == "c0"
    c, _ = _space().select("rule10")
    assert c["d"] in (0, 1)


def test_modes_differ_in_objective_only():
    sp = _space()
    assert sp.select("argmax_g")[0]["d"] == 1                       # fewest forwards
    assert sp.select("host_width")[0]["graphs"] == ()
    g = sp.select("gpu_only")[0]
    assert g["graphs"] == () and g["build"] == "twin"
    assert sp.tir() == {"fold": False, "d": 0, "graphs": ("block", "commit"), "build": "twin"}
    assert sp.fixed("d=1,graphs=none") == {"fold": False, "d": 1, "graphs": (), "build": "ng"}
    assert sp.fixed("d=1,graphs=block_m1")["build"] == "twin"


def test_orin_sys_row_has_no_graphs_and_rule10_respects_the_budget(monkeypatch):
    for host, g in (("orin", ()), ("ws", ("block", "commit"))):
        monkeypatch.setitem(C.SYS[host], "syn", (False, 1))
        c = _space(host=host).fixed("sys")
        assert c["graphs"] == g and c["d"] == 1 and c["build"] == ("twin" if g else "ng")
    monkeypatch.setitem(C.SYS["orin"], "syn", (False, 0))
    tight = _space(budget=0.09, host="orin")  # no graph-mode configuration fits, its d = 0 fallback included
    c, why = tight.select("rule10")
    assert c == tight.tir() and why["fallback"] == "c0"


def test_no_graph_host_is_plain():
    sp = _space(graph=False, host="m4")
    assert {c["build"] for c in sp.candidates()} == {"plain"}
    assert sp.tir() == {"fold": False, "d": 0, "graphs": (), "build": "plain"}
    args, art = sp.export_args(sp.config(False, 1))
    assert "--cuda-graph-twins" not in args and "--selection-row" not in args and "--cublas" not in args
    assert art == "artifacts/syn_bare_fp16_m4_k0_k2_c1_k7_tir_rep_g1"


def test_deployment_schema(tmp_path):
    sp = _space(transfer={"syn": {"nofold": 0.01}})
    paths = {"port": "dlmeval/models/sdar/replay.py"}
    dep = C.deployment(sp, "cost", paths, 1.0, 0.02)
    for k in ("model", "host", "mode", "rule", "config", "label", "c0", "export_args", "artifact", "runner_args",
              "prediction", "screens", "candidates", "inputs"):
        assert k in dep
    a = dep["export_args"]
    assert a[a.index("--guesses") + 1] == "1"
    assert a[a.index("--cuda-graph-twins") + 1] == "none"
    assert a[a.index("--selection-row") + 1] == "k0_k1_k2_c1_r1_k7_tir_rep_g3_cap8k"
    assert "--kv-replace" in a
    assert dep["runner_args"] == "reuse_inputs=True,guesses=1,graph_kinds=none"
    assert dep["artifact"] == "artifacts/syn_bare_bf16_ws_k0_k1_k2_c1_r1_k7_tir_rep_g1_tw-none_cap8k"
    assert dep["prediction"]["sigma_parts"]["transfer"] == 0.01
    assert len(dep["inputs"]["port"]["sha256"]) == 64
    json.dumps(dep)  # serializable


def test_dry_run_touches_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "load_space", lambda *a, **k: (_space(), {"port": "dlmeval/models/sdar/replay.py"}))
    out = tmp_path / "dep.json"
    C.main(["syn", "--host", "ws", "--dry-run", "--out", str(out)])
    txt = capsys.readouterr().out
    assert "dlmeval.build.export syn --host ws" in txt and "dlmeval.report.gate gsm8k" in txt
    assert not out.exists()
    C.main(["syn", "--host", "ws", "--mode", "fixed:tir", "--out", str(out)])
    assert json.loads(out.read_text())["label"] == "fold=0 d=0 G=block+commit build=twin"


def test_ports_declare_deploy_hooks():
    import importlib

    for m in ("sdar", "nemotron_diffusion", "fast_dllm_v2"):
        cs = importlib.import_module(f"dlmeval.models.{m}.replay").CONFIG_SPACE
        assert {"export", "tag", "row_tag"} <= set(cs["deploy"])
        if True in cs["fold"]:
            assert cs["deploy"]["fold_export"] == ["--fold"] and cs["deploy"]["fold_runner"]


def test_one_sided_gate_fails_only_on_a_loss():
    gain = {"only_run_right": 17, "only_ref_right": 3, "compared": 200}   # the ws SDAR deployment against tir
    assert C.one_sided(gain)["pass"] and C.one_sided(gain)["p_loss"] > 0.99
    loss = {"only_run_right": 3, "only_ref_right": 17, "compared": 200}
    assert not C.one_sided(loss)["pass"] and C.one_sided(loss)["p_loss"] < 0.01
    assert C.one_sided({"only_run_right": 0, "only_ref_right": 0, "compared": 200})["pass"]
    assert not C.one_sided({"only_run_right": 0, "only_ref_right": 0, "compared": 0})["pass"]
