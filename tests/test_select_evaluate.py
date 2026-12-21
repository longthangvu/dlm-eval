"""dlmeval/select/evaluate.py on a synthetic grid."""

import pytest

from dlmeval.select import evaluate as V

TASKS = ("a", "b")


def grid(**ms):
    """{label: {(task, id): ms}}: per-task latencies, constant over 10 requests with a shared per-request scale."""
    return {c: {(t, i): v * (1 + i / 10) for t, v in zip(TASKS, vs) for i in range(1, 11)} for c, vs in ms.items()}


def test_regret_net_and_harm():
    g = grid(c0=(100, 100), x=(60, 110), y=(80, 80))
    ok = dict.fromkeys(g, True)
    s = V.score_modes(g, {"fixed:tir": "c0", "cost": "x", "gpu_only": "y", "rule10": "z"}, TASKS, ok)
    assert s["best"] == "y"
    m = s["modes"]
    assert m["cost"]["net"] == pytest.approx(0.15) and m["cost"]["regret"] == pytest.approx(85 / 80 - 1)
    assert m["cost"]["harmful"] == ["b"] and m["cost"]["harmful_ci"] == ["b"]
    assert m["cost"]["task_net"] == pytest.approx({"a": 0.4, "b": -0.1})
    assert m["gpu_only"]["regret"] == 0 and m["gpu_only"]["harmful"] == []
    assert m["fixed:tir"]["net"] == 0 and m["fixed:tir"]["harmful"] == []
    assert m["rule10"] == {"config": "z", "measured": False}


def test_a_gate_failure_cannot_be_the_best():
    g = grid(c0=(100, 100), x=(50, 50), y=(80, 80))
    s = V.score_modes(g, {"fixed:tir": "c0", "cost": "y"}, TASKS, {"c0": True, "x": False, "y": True})
    assert s["best"] == "y" and s["modes"]["cost"]["regret"] == 0


def test_a_task_outside_the_split_is_ignored():
    g = grid(c0=(100, 100), x=(60, 500))
    ok = dict.fromkeys(g, True)
    assert V.score_modes(g, {"fixed:tir": "c0", "cost": "x"}, ("a",), ok)["modes"]["cost"]["net"] == pytest.approx(0.4)
    assert V.score_modes(g, {"fixed:tir": "c0", "cost": "x"}, TASKS, ok)["modes"]["cost"]["harmful"] == ["b"]


def test_noise_is_harmful_but_within_the_interval():
    c0 = {("a", i): 100.0 for i in range(1, 11)}
    x = {("a", i): 100.0 + (30 if i % 2 else -28) for i in range(1, 11)}
    m = V.score_modes({"c0": c0, "x": x}, {"fixed:tir": "c0", "cost": "x"}, ("a",), {"c0": True, "x": True})["modes"]["cost"]
    assert m["harmful"] == ["a"] and m["harmful_ci"] == []


def test_summary_counts_tasks_and_skips_unmeasured():
    g = grid(c0=(100, 100), x=(60, 110))
    ok = dict.fromkeys(g, True)
    a = V.score_modes(g, {"fixed:tir": "c0", "cost": "x", "rule10": "x"}, TASKS, ok)
    b = V.score_modes(g, {"fixed:tir": "c0", "cost": "c0", "rule10": "z"}, TASKS, ok)
    s = V.summarize([a, b])
    assert s["cost"]["pairs"] == 2 and s["cost"]["harmful"] == 1 and s["cost"]["cells"] == 4
    assert s["cost"]["mean_net"] == pytest.approx(0.075) and s["cost"]["max_regret"] == pytest.approx(200 / 170 - 1)
    assert s["rule10"]["pairs"] == 1


def test_paired_uses_common_requests_only():
    p = V.paired({1: 50.0, 2: 50.0, 3: 999.0}, {1: 100.0, 2: 100.0})
    assert p["delta"] == pytest.approx(-0.5) and p["n"] == 2
    assert V.neg(p)["net"] == pytest.approx(0.5)
    assert V.neg(V.paired({}, {}))["net"] is None


@pytest.mark.parametrize("name,model,want", [
    ("p7_sdar_tw_d2_none", "sdar", "fold=1 d=2 G=- build=twin"),
    ("p7_sdar_nofold_ng_d0", "sdar", "fold=0 d=0 G=- build=ng"),
    ("p6_nemotron_diffusion_tw_d1_block-commit", "nemotron_diffusion", "fold=0 d=1 G=block+commit build=twin"),
    ("p7_fast_dllm_v2_pl_d3", "fast_dllm_v2", "fold=0 d=3 G=- build=plain"),
    ("p7_sdar_ng_d0_rep7", "sdar", None), ("p6_sdar_nofold_tw_d0_none_rep", "sdar", None),
    ("p7_sdar_tw_d2_none", "fast_dllm_v2", None), ("p7chk_sdar_tw_d0_none", "sdar", None)])
def test_run_names(name, model, want):
    c = V.parse_run(name, model)
    assert (c and V.C.label(c)) == want


FREEZE = """---
status: {status}
---
**Accepted by the user at:** 2026-12-19T20:23:24-05:00
## Choices

| host | model | cost | fixed:tir |
|---|---|---|---|
| ws | sdar | `fold=1 d=2 G=- build=twin` | `fold=0 d=0 G=block build=twin` |
"""


def test_freeze_table():
    at, ch = V.parse_freeze(FREEZE.format(status="accepted"))
    assert at.isoformat() == "2026-12-19T20:23:24-05:00"
    assert ch == {("ws", "sdar"): {"cost": "fold=1 d=2 G=- build=twin", "fixed:tir": "fold=0 d=0 G=block build=twin"}}
    with pytest.raises(ValueError, match="not accepted"):
        V.parse_freeze(FREEZE.format(status="proposed"))


def test_step_log_walls():
    log = ("=== x 2026-12-18T11:00:00-05:00\n    === x exit 0 2026-12-18T11:01:30-05:00\n"
           "=== y start 2026-12-18T11:02:00-05:00\n=== y exit 0 2026-12-18T11:02:10-05:00\n=== all done 2026-12-18T11:03:00-05:00\n")
    assert V.step_seconds(log) == {"x": 90.0, "y": 10.0}
    with pytest.raises(ValueError, match="exited 1"):
        V.step_seconds(log.replace("y exit 0", "y exit 1"))


def test_quality_is_a_one_sided_loss():
    ref = {str(i): 1 for i in range(20)}
    assert not V.mcnemar({**ref, **{str(i): 0 for i in range(6)}}, ref)["pass"]
    better = V.mcnemar(ref, {**ref, **{str(i): 0 for i in range(6)}})
    assert better["pass"] and better["gained"] == 6 and better["lost"] == 0


def test_why_names_the_real_difference():
    a = {"fold": False, "d": 1, "graphs": [], "build": "ng"}
    assert V.why("argmax_g", a, {**a, "d": 3, "build": "twin"}).startswith("fewest forwards")
    assert "default graphs" in V.why("fixed:sys", a, {**a, "graphs": ["block"], "build": "twin"})
    assert "twin build" in V.why("rule10", a, {**a, "build": "twin"})


def test_memory_flags():
    m = {"budget_gib": 13.5, "total_gib": 13.15}
    assert V.over(13.54, m) == "OVER BUDGET" and V.over(13.3, m) == "over by 0.15" and V.over(12.0, m) == "within"
    assert V.over(None, m) == "-"


def test_zero_has_no_sign():
    assert V.pc(-0.0) == "0.0%" and V.pc(-0.0004) == "0.0%" and V.pc(-0.012) == "-1.2%" and V.pc(0.0, ".2%") == "0.00%"
