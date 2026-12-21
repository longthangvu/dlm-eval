"""dlmeval.select.estimate on a synthetic workload and profile (plan 20261218-ws-hw-aware-configuration, Phase 4)."""

import json
import math

import pytest

from dlmeval.select import estimate as E


def _profile(**over):
    prof = {
        "mem_budget_gib": {"value": 1.0, "tier": "bound"},
        "forward": {
            "block": {"rows": 4, "ms": {"value": {"256": 10.0, "1024": 12.0}, "spread": {"256": 0.5, "1024": 0.0233}},
                      "ms_nograph": {"value": {"256": 10.5, "1024": 12.5}}},
            "block_m1": {"rows": 8, "ms": {"value": {"256": 11.0, "1024": 13.0}},
                         "ms_nograph": {"value": {"256": 11.5, "1024": 13.5}}},
            "commit": {"rows": 4, "ms": {"value": {"256": 9.0, "1024": 9.0}},
                       "ms_nograph": {"value": {"256": 9.0, "1024": 9.0}}},
        },
        "prefill": {"prefill": {"ms": {"value": {"64": 20.0, "128": 30.0}},
                                "ms_nograph": {"value": {"64": 21.0, "128": 31.0}}}},
        "graph": {"block": {"capture_overhead_ms": 0.5, "replay_saving_ms": 0.1, "static_bytes": 1000,
                            "per_key_bytes": 2**20},
                  "commit": {"capture_overhead_ms": 0.4, "replay_saving_ms": 0.1, "static_bytes": -5,
                             "per_key_bytes": 2**20}},
        "memory": {"kv_bytes_per_row": 1000, "kv_cap": 4096, "params_bytes": 100_000_000},
        "policy": {
            "policy_gpu_ms": {"by_kind_rows": {"step|4": {"median": 0.1, "n": 10}},
                              "fit_rows": {"a": 0.05, "b": 0.02}},
            "exposed_host_ms": {"by_kind_rows": {"step|4": {"median": 1.0, "n": 10}, "step|8": {"median": 1.5, "n": 4}},
                                "fit_rows": {"a": 0.0, "b": 0.0}},
            "exposed_host_other_ms": {"commit": {"ms": 0.5, "n": 3}, "prefill": {"ms": 0.2, "n": 2}},
        },
    }
    prof.update(over)
    return prof


def _workload():
    """Two requests: request 0 has 4 block calls over 2 keys, 2 block_m1 calls over 2 keys and 2 commits;
    request 1 has 2 block calls over 1 key and 1 commit."""
    return {
        "requests": 2, "fold": False, "max_new_tokens": 8,
        "forwards": {"block|0|4": {"n": 6, "past": {"256": 6}},
                     "block_m1|1|8": {"n": 2, "past": {"1024": 2}},
                     "commit|0|4": {"n": 3, "past": {"256": 3}}},
        "keys": {"block": {"N": 6, "K": 3, "per_request": [[4, 2], [2, 1]]},
                 "block_m1": {"N": 2, "K": 2, "per_request": [[2, 2], [0, 0]]},
                 "commit": {"N": 3, "K": 3, "per_request": [[2, 2], [1, 1]]}},
        "commits": {"commit": 3},
        "prefill": {"n": 2, "rows": [64, 128]},
        "prompt_tokens": [64, 128], "generated": [16, 8],
    }


def test_interp_holds_below_and_extrapolates_above():
    pts = {"256": 10.0, "1024": 12.0}
    assert E.interp(pts, 100) == 10.0
    assert E.interp(pts, 640) == pytest.approx(11.0)
    assert E.interp(pts, 1792) == pytest.approx(14.0)
    assert E.interp({"5": 3.0}, 99) == 3.0


def test_estimate_terms_by_hand():
    wl, prof = _workload(), _profile()
    e = E.estimate(wl, prof, graphs=(), key_period=4)
    # request 0: prefill 20 + 0.2; block 4 x (10 + 0.1 + 1.0); block_m1 2 x (13 + fit 0.05 + 0.02*8 + 1.5);
    # commit 2 x (9 + 0 policy + 0.5 commit host)
    r0 = 20.2 + 4 * 11.1 + 2 * (13 + 0.21 + 1.5) + 2 * 9.5
    r1 = 30.2 + 2 * 11.1 + 1 * 9.5
    assert e["per_request_ms"] == pytest.approx([r0, r1])
    assert e["T_ms"] == pytest.approx((r0 + r1) / 2)
    assert sum(e["parts_ms"].values()) == pytest.approx(e["T_ms"])
    assert e["units"]["commit"]["commits"] == 3 and e["units"]["block"]["steps"] == 6


def test_graph_term_is_per_request_keys():
    wl, prof = _workload(), _profile()
    e0 = E.estimate(wl, prof, graphs=(), key_period=4)
    e = E.estimate(wl, prof, graphs=("block",), key_period=4)
    # request 0: 2 keys x 0.5 overhead - (4 - 2) x 0.1 saving; request 1: 1 x 0.5 - 1 x 0.1
    assert [a - b for a, b in zip(e["per_request_ms"], e0["per_request_ms"])] == pytest.approx([0.8, 0.4])
    assert e["parts_ms"]["graph"] == pytest.approx(0.6)


def test_nograph_takes_the_nograph_bench_and_no_graphs():
    wl, prof = _workload(), _profile()
    e = E.estimate(wl, prof, graphs=("block",), nograph=True, key_period=4)
    assert e["graphs"] == [] and e["parts_ms"]["graph"] == 0.0
    assert e["parts_ms"]["prefill"] == pytest.approx((21.2 + 31.2) / 2)
    assert e["memory"]["kv_rows"] == 136  # the largest request (prompt + generated), not kv_cap


def test_missing_terms_raise():
    wl = _workload()
    with pytest.raises(ValueError, match="no graph bench"):
        E.estimate(wl, _profile(), graphs=("block_m1",))
    prof = _profile()
    del prof["forward"]["block_m1"]
    with pytest.raises(ValueError, match="no kind block_m1"):
        E.estimate(wl, prof)
    with pytest.raises(ValueError, match="no policy"):
        E.estimate(wl, _profile(policy=None))


def test_memory_structural_k_max_and_feasibility():
    wl, prof = _workload(), _profile()
    m = E.estimate(wl, prof, graphs=("block", "commit"), key_period=4)["memory"]
    assert m["k_max"]["block"] == {"structural": 3, "observed": 2}  # ceil(8 / 4) + 1
    assert m["graphs"] == 1000 + 3 * 2**20 + 0 + 3 * 2**20  # a negative static term counts as 0
    assert m["kv"] == 1000 * 4096
    assert m["total"] == 100_000_000 + 4_096_000 + m["graphs"]
    assert m["feasible"] is True and m["rest_modelled"] is False
    prof["memory"]["rest_bytes"] = 2**30
    assert E.estimate(wl, prof, graphs=(), key_period=4)["memory"]["feasible"] is False


def test_compare_net_sigma_and_bench_correlation():
    wl, prof = _workload(), _profile()
    e = E.estimate(wl, prof, key_period=4)
    c = E.compare(e, e)
    assert c["net"] == 0.0 and c["sigma_parts"]["boot"] == 0.0
    assert c["sigma_parts"]["bench"] == pytest.approx(0.0)  # a shared bench error cancels in the ratio
    g = E.estimate(wl, prof, graphs=("block",), key_period=4)
    c = E.compare(g, e, transfer_sigma=0.01)
    assert c["net"] == pytest.approx(1 - g["T_ms"] / e["T_ms"])
    assert c["sigma"] >= 0.01 and c["transfer_given"]
    # the block bench's rel sd: median over pasts of range / ms / 2.33 -> {0.5/10, 0.0233/12} / 2.33
    assert e["device_by_kind"]["block"]["rel_sd"] == pytest.approx(max(0.05, 0.0233 / 12) / 2.33)


def test_pick_merge_subset(tmp_path):
    wl = _workload()
    rep = {"runs": [{"log": "results/loop/x/gsm8k_256", "depths": {"0": {"workload": wl}}},
                    {"log": "results/loop/x/humaneval_256", "depths": {"0": {"workload": wl}}}]}
    p = tmp_path / "rep.json"
    p.write_text(json.dumps(rep))
    both = E.pick(E.load_workloads(str(p)), 0)
    assert both["requests"] == 4 and both["keys"]["block"]["N"] == 12
    assert both["forwards"]["block|0|4"]["n"] == 12 and both["commits"]["commit"] == 6
    one = E.pick(rep, 0, ["/humaneval_256"])
    assert one["requests"] == 2
    sub = E.subset(both, [1, 3])
    assert sub["keys"]["block"]["per_request"] == [[2, 1], [2, 1]] and sub["prefill"]["rows"] == [128, 128]
    e_all, e_sub = E.estimate(both, _profile()), E.estimate(sub, _profile())
    assert e_sub["per_request_ms"] == pytest.approx([e_all["per_request_ms"][1], e_all["per_request_ms"][3]])
    with pytest.raises(ValueError, match="no workload at d = 2"):
        E.pick(rep, 2)


def test_ports_declare_default_graphs_and_key_period():
    import importlib

    for m in ("sdar", "nemotron_diffusion", "fast_dllm_v2"):
        cs = importlib.import_module(f"dlmeval.models.{m}.replay").CONFIG_SPACE
        assert set(cs["graph_default"]) <= set(cs["graph_candidates"])
        assert isinstance(cs["key_period"], int) and cs["key_period"] > 0
    assert E.resolve_graphs("default", importlib.import_module("dlmeval.models.nemotron_diffusion.replay")) == (
        "block", "commit")
    assert E.resolve_graphs("none", None) == () and E.resolve_graphs("a+b", None) == ("a", "b")


def test_bootstrap_scales_with_spread():
    a = [100.0, 90.0, 110.0, 95.0]
    s1 = E.bootstrap_net(a, [120.0, 100.0, 130.0, 110.0], n=500)
    s2 = E.bootstrap_net(a, [x * 1.2 for x in a], n=500)
    assert s2 == pytest.approx(0.0, abs=1e-12) and s1 > 0 and math.isfinite(s1)
