"""The completion matrix (dlmeval.report.completion) on synthetic records: the historical reuse rule's checks, the
runner gate, selector labels to grid names, and the repeat margin."""

import json

import pytest

from dlmeval.report import completion as C

ART = "sdar_bare_bf16_ws_k0_k1_k2_c1_r1_k7_tir_fold_g3_tw_cap8k"  # ws SDAR B4's build


def _run(d, *, n=50, prompts=None, summary=None, nshot=0, dataset="gsm8k"):
    d.mkdir(parents=True)
    with (d / "lm_eval_requests.jsonl").open("w") as f:
        for i in range(n):
            f.write(json.dumps({"request_id": str(i), "prompt": (prompts or {}).get(i, f"p{i}"), "response": f"r{i}",
                                "generated_tokens": 5, "latency_s": 1.0}) + "\n")
    (d / "lm_eval_summary.json").write_text(json.dumps(summary or {}))
    res = d / "lm_eval_results.json" / "m"
    res.mkdir(parents=True)
    (res / "results_x.json").write_text(json.dumps({"n-shot": {"gsm8k_local": nshot},
                                                    "configs": {"gsm8k_local": {"dataset_path": dataset}}}))
    return d


def _bare_summary(**over):
    s = {"artifact_dir": f"artifacts/{ART}", "artifact": {"tvm_commit": "ea01542b9ca3"},
         "generation_config": {"guesses": 2, "merge_commit": True, "max_new_tokens": 2048},
         "bare": {"reuse_inputs": True, "cuda_graph": {"kinds": []}}}
    for k, v in over.items():
        s[k] = v
    return s


@pytest.fixture
def reuse(tmp_path, monkeypatch):
    runs = {}
    monkeypatch.setattr(C, "historical", lambda m, p, c, t: runs.get((m, p, c, t)))

    class Eq:
        ok = True

        def check(self, m, p, k):
            return {"pass": True, "config": "B2", "run": "x", "reference": "y", "compared": 10} if self.ok else \
                {"pass": False, "reason": f"no new {k} run on {p} matches its published run"}

    eq = Eq()
    r = C.Reuse(eq)
    ref = _run(tmp_path / "ref")
    runs[("sdar", "ws", "B0", "gsm8k")] = ref
    return r, runs, eq, tmp_path


def test_reuse_accepts_an_equivalent_bare_run(reuse):
    r, runs, _, tmp = reuse
    runs[("sdar", "ws", "B4", "gsm8k")] = _run(tmp / "b4" / "gsm8k_50", summary=_bare_summary())
    chk = r.check("sdar", "ws", "B4", "gsm8k", 50)
    assert chk["ok"], chk["reasons"]
    assert len(chk["sha256"]) == 64


@pytest.mark.parametrize("over,needle", [
    ({"artifact_dir": "artifacts/other"}, "artifact other"),
    ({"artifact": {"tvm_commit": "deadbeef0000"}}, "TVM deadbeef0000"),
    ({"generation_config": {"guesses": 3, "merge_commit": True}}, "guesses 3"),
    ({"generation_config": {"guesses": 2, "merge_commit": False}}, "fold False"),
    ({"bare": {"reuse_inputs": False, "cuda_graph": {"kinds": []}}}, "reuse_inputs"),
    ({"bare": {"reuse_inputs": True, "cuda_graph": {"kinds": ["block"]}}}, "graph set"),
    ({"generation_config": {"guesses": 2, "merge_commit": True, "max_new_tokens": 256}}, "budget 256"),
])
def test_reuse_rejects_a_different_executable_or_configuration(reuse, over, needle):
    r, runs, _, tmp = reuse
    runs[("sdar", "ws", "B4", "gsm8k")] = _run(tmp / "b4" / "gsm8k_50", summary=_bare_summary(**over))
    chk = r.check("sdar", "ws", "B4", "gsm8k", 50)
    assert not chk["ok"] and any(needle in x for x in chk["reasons"]), chk["reasons"]


def test_reuse_checks_the_request_set(reuse):
    r, runs, _, tmp = reuse
    runs[("sdar", "ws", "B4", "gsm8k")] = _run(tmp / "b4" / "gsm8k_50", n=30, prompts={3: "other"}, nshot=5,
                                              dataset="unpinned/x", summary=_bare_summary())
    reasons = " | ".join(r.check("sdar", "ws", "B4", "gsm8k", 50)["reasons"])
    assert "covers 30 of ids 0-49" in reasons and "prompts differ" in reasons and "5-shot" in reasons
    assert "not pinned" in reasons
    reasons = " | ".join(r.check("sdar", "ws", "B4", "gsm8k", None)["reasons"])
    assert "not the full set" in reasons


def test_runner_gate_alone_is_flagged(reuse):
    r, runs, eq, tmp = reuse
    runs[("sdar", "ws", "B4", "gsm8k")] = _run(tmp / "b4" / "gsm8k_50", summary=_bare_summary())
    eq.ok = False
    chk = r.check("sdar", "ws", "B4", "gsm8k", 50)
    assert not chk["ok"] and chk["equivalence_only"]


def test_hf_run_checks_revision_and_versions(reuse):
    r, runs, _, tmp = reuse
    from dlmeval.port import get

    good = {"hf_revision": get("sdar").hf_revision, "torch": "2.10.0+cu128", "transformers": "4.57.6",
            "generation_config": {"max_new_tokens": 2048}}
    runs[("sdar", "ws", "B1", "gsm8k")] = _run(tmp / "b1" / "gsm8k_50", summary=good)
    reasons = r.check("sdar", "ws", "B1", "gsm8k", 50)["reasons"]
    assert reasons == ["torch.compile off, the configuration has dyn"]
    runs[("sdar", "ws", "B0", "gsm8k")] = _run(tmp / "b0" / "gsm8k_50", summary={**good, "torch": "2.9.1"})
    assert any("torch 2.9.1" in x for x in r.check("sdar", "ws", "B0", "gsm8k", 50)["reasons"])


@pytest.mark.parametrize("model,label,name", [
    ("sdar", "fold=1 d=3 G=- build=twin", "grid_tw_d3_none"),
    ("sdar", "fold=0 d=0 G=block build=twin", "grid_nofold_tw_d0_block"),
    ("sdar", "fold=0 d=0 G=- build=ng", "grid_nofold_ng_d0"),
    ("nemotron_diffusion", "fold=0 d=0 G=block+commit build=twin", "grid_tw_d0_block-commit"),
    ("nemotron_diffusion", "fold=0 d=1 G=- build=ng", "grid_ng_d1"),
    ("fast_dllm_v2", "fold=0 d=3 G=- build=plain", "grid_pl_d3"),
])
def test_grid_name(model, label, name):
    from dlmeval import configs

    assert C.grid_name(model, label) == name
    host = {"twin": "ws", "ng": "orin", "plain": "m4"}[label.split("build=")[1]]
    assert name in configs.names(model, host)


def test_repeats_margin():
    def cell(t, ok=True):
        return {"splits": {"calibration": {"T_ms": t}}, "gate_pass": ok}

    ev = {"pairs": [{"host": "ws", "model": "sdar", "c0": "fold=0 d=0 G=block build=twin",
                     "choices": {"cost": "fold=1 d=2 G=- build=twin"},
                     "configs": {"fold=1 d=2 G=- build=twin": cell(100), "fold=0 d=0 G=block build=twin": cell(150),
                                 "fold=1 d=3 G=- build=twin": cell(103), "fold=1 d=1 G=- build=twin": cell(101, ok=False)}}]}
    reps = {r["compared"]: r for r in C.repeats(ev, ("ws",))}
    assert not reps["c0"]["repeat"] and reps["c0"]["margin"] == pytest.approx(0.5)
    assert reps["next-best"]["repeat"] and reps["next-best"]["cell_config"] == "grid_tw_d3_none"  # gate-failing cell skipped


def test_exported_reads_successful_build_stages(tmp_path, monkeypatch):
    """A build removed after use counts as exported when its stage record says rc 0."""
    import json as _json

    from dlmeval import paths as _paths
    from dlmeval.report import completion as C

    (tmp_path / "stages").mkdir()
    recs = [{"stage": "build", "rc": 0, "cmd": ["python", "-m", "dlmeval.build.export", "m", "--name", "a_ok"]},
            {"stage": "build", "rc": 1, "cmd": ["python", "-m", "dlmeval.build.export", "m", "--name", "a_failed"]},
            {"stage": "suite", "rc": 0, "cmd": ["x", "--name", "not_a_build"]}]
    (tmp_path / "stages" / "ws.jsonl").write_text("\n".join(_json.dumps(r) for r in recs) + "\nnot json\n")
    monkeypatch.setattr(_paths, "out_for", lambda preset: tmp_path)
    assert C.exported("ws") == {"a_ok"}


def test_repeat_cells_follow_the_repeat_item(tmp_path, monkeypatch):
    """A repeat cell is complete once the repeat item's runs of it are done, scheduled before; a cell the item lists
    that the evaluation does not repeat is unassigned (item 13 and the matrix must agree)."""
    from dlmeval import steps as S

    def cell(t):
        return {"splits": {"calibration": {"T_ms": t}}, "gate_pass": True}

    ev = {"pairs": [{"host": "ws", "model": "sdar", "c0": "fold=0 d=0 G=block build=twin",
                     "choices": {"cost": "fold=1 d=2 G=- build=twin"},
                     "configs": {"fold=1 d=2 G=- build=twin": cell(100), "fold=0 d=0 G=block build=twin": cell(150),
                                 "fold=1 d=3 G=- build=twin": cell(103)}}]}
    seen = []

    def suite(m, p, c, tasks, n, args, repeat):
        seen.append((m, p, c, tuple(tasks), n, repeat))
        return [S.Step("suite", f"suite {m} {c} {t}", [], tmp_path / c, (m, c) == ("sdar", "B4")) for t in tasks]

    monkeypatch.setattr(C.steps, "suite", suite)
    rows = {(r["model"], r["config"]): r for r in C.repeat_cells(C.repeats(ev, ("ws",)), ("ws",))}
    assert rows["sdar", "B4"]["status"] == "complete" and rows["sdar", "B4"]["item"] == "13"
    assert rows["sdar", "grid_tw_d3_none"]["status"] == "scheduled"
    assert ("sdar", "ws", "B4", ("gsm8k", "humaneval"), 50, 1) in seen
    # item 13 lists ws Nemotron and Fast-dLLM v2, which this synthetic evaluation does not repeat
    assert rows["nemotron_diffusion", "B4"]["status"] == "unassigned"
    assert rows["fast_dllm_v2", "grid_tw_d1_none"]["status"] == "unassigned"
