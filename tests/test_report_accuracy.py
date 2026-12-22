"""MATH-500 task, generative per-doc gates, the accuracy
report, and the suite's bare / run-name / log-samples options. CPU-only; the MATH-500 check needs the
dataset (skipped offline).

    pytest tests/test_report_accuracy.py
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dlmeval.report import gate
from dlmeval.report import accuracy as report_accuracy

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp: Path, name: str, task: str, metric: str | None, values: list, responses: list[str]) -> Path:
    """A fake one-task run: lm_eval_requests.jsonl plus, unless gsm8k, a samples file with `metric`."""
    d = tmp / name / f"{task}_full"
    (d / "lm_eval_results.json" / "m").mkdir(parents=True)
    with (d / "lm_eval_requests.jsonl").open("w") as f:
        for i, r in enumerate(responses):
            f.write(json.dumps({"request_id": str(i), "prompt": f"p{i}", "response": r, "generated_tokens": len(r)}) + "\n")
    if metric:
        with (d / "lm_eval_results.json" / "m" / f"samples_{task}_2026-12-15T00-00-00.jsonl").open("w") as f:
            for i, v in enumerate(values):
                f.write(json.dumps({"doc_id": i, metric: v}) + "\n")
    (d / "lm_eval_summary.json").write_text(json.dumps({"num_requests": len(responses), "total_elapsed_s": 2.0 * len(responses),
                                                        "torch": "2.10.0", "transformers": "4.57.6"}))
    return d


@pytest.mark.parametrize("task,metric,values", [
    ("math500", "math_verify", [1, 0, 1, 1]),
    ("humaneval", "pass@1", [1.0, 0.0, 1.0, 1.0]),
    ("mbpp_plus", "pass_at_1", [1.0, 0.0, 1.0, 1.0]),
    ("ifeval", "prompt_level_strict_acc", [True, False, True, True]),
])
def test_per_doc_reads_each_metric(tmp_path, task, metric, values):
    d = _run(tmp_path, "a", task, metric, values, ["x"] * 4)
    assert gate.per_doc(task, d) == {"0": True, "1": False, "2": True, "3": True}
    assert gate.accuracy(task, d) == 0.75


def test_per_doc_missing_metric_raises(tmp_path):
    d = _run(tmp_path, "a", "math500", "exact_match", [1, 0], ["x", "y"])
    with pytest.raises(KeyError):
        gate.per_doc("math500", d)


def test_per_doc_needs_samples(tmp_path):
    d = _run(tmp_path, "a", "ifeval", None, [], ["x"])
    with pytest.raises(FileNotFoundError):
        gate.per_doc("ifeval", d)


def test_gen_rounding_and_identical(tmp_path):
    run = _run(tmp_path, "run", "humaneval", "pass@1", [1, 1, 0, 1, 0, 1], list("abcdef"))
    ref = _run(tmp_path, "ref", "humaneval", "pass@1", [1, 0, 0, 1, 1, 1], list("abxdyf"))
    r = gate.gen_rounding("humaneval", run, ref, 0.05)
    assert (r["only_run_right"], r["only_ref_right"], r["compared"]) == (1, 1, 6)
    assert r["mcnemar_p"] == 1.0 and r["pass"] and r["identical_responses"] == 4
    ident = gate.gsm8k_identical(run, ref)  # generic: compares responses by request id
    assert ident["identical"] == 4 and not ident["pass"]


def test_mcnemar_and_wilson_known_values():
    assert gate.mcnemar_p(0, 0) == 1.0
    assert gate.mcnemar_p(0, 6) == pytest.approx(2 / 64)  # exact two-sided, 6 discordant all one way
    assert gate.mcnemar_p(8, 2) == pytest.approx(0.109375)
    lo, hi = report_accuracy.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    lo, hi = report_accuracy.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)


def test_holm():
    assert report_accuracy.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert report_accuracy.holm([0.5]) == [0.5]


def test_task_dir_does_not_confuse_plus(tmp_path):
    (tmp_path / "humaneval_plus_full").mkdir()
    assert report_accuracy.task_dir(tmp_path, "humaneval") is None
    (tmp_path / "humaneval_full").mkdir()
    assert report_accuracy.task_dir(tmp_path, "humaneval").name == "humaneval_full"
    assert report_accuracy.task_dir(tmp_path, "humaneval_plus").name == "humaneval_plus_full"


def test_report_builds_and_flags(tmp_path):
    _run(tmp_path, "hf", "math500", "math_verify", [1] * 20, ["a"] * 20)
    _run(tmp_path, "tir", "math500", "math_verify", [1] * 20, ["a"] * 20)
    _run(tmp_path, "bad", "math500", "math_verify", [0] * 10 + [1] * 10, ["b"] * 20)
    rep = report_accuracy.build({"m": {"hf": tmp_path / "hf", "tir": tmp_path / "tir", "bad": tmp_path / "bad"}},
                                ["math500", "ifeval"], "hf", 0.05)
    by = {(r["task"], r["config"]): r for r in rep["rows"]}
    assert by[("math500", "tir")]["pass_holm"] and by[("math500", "tir")]["identical_share"] == 1.0
    assert not by[("math500", "bad")]["pass_raw"] and not by[("math500", "bad")]["pass_holm"]
    assert by[("ifeval", "hf")]["missing"]
    assert rep["comparisons"] == 2
    md = report_accuracy.tables(rep)
    assert "missing" in md and "50.0 (" in md and "**" in md


def test_eval_sh_knows_math500():
    out = subprocess.run(["bash", "dlmeval/run/eval.sh"], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={"PATH": "/usr/bin:/bin", "DRYRUN": "1", "MODEL": "sdar", "BACKEND": "hf", "TASK": "math500",
                              "RESULTS_DIR": "/nonexistent/r"}).stdout
    assert "--tasks minerva_math500_local" in out and "eval_task=math500" in out


def test_math500_answers_match_dataset():
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("math_verify")
    try:
        d = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")
    except Exception as e:  # offline host
        pytest.skip(f"MATH-500 unavailable: {e}")
    sys.path.insert(0, str(ROOT / "dlmeval/run/tasks/minerva_math"))
    try:
        import utils  # the task's own utils.py
    finally:
        sys.path.pop(0)
    p = utils.process_docs(d)  # the subtasks' rule: gold from the solution's last \boxed{}
    agree = sum(a["answer"] == utils.normalize_final_answer(b) for a, b in zip(p, d["answer"]))
    assert len(d) == 500 and agree / 500 >= 0.98
    q = utils.process_docs_500(d)  # what minerva_math500_local uses
    assert [x["answer_raw"] for x in q] == d["answer"]
    assert sum(x["answer"] == y["answer"] for x, y in zip(p, q)) / 500 >= 0.98


def test_math500_math_verify_uses_raw_boxed_gold():
    """Plain and \\left answers score 1 (the subtasks' process_results scored them 0)."""
    pytest.importorskip("math_verify")
    sys.path.insert(0, str(ROOT / "dlmeval/run/tasks/minerva_math"))
    try:
        import utils
    finally:
        sys.path.pop(0)
    for raw, resp, want in [("p - q", "is: $$ \\boxed{p - q} $$", 1),
                            ("\\left( 3, \\frac{\\pi}{2} \\right)", "are $$ \\boxed{(3, \\frac{\\pi}{2})} $$", 1),
                            ("\\frac{14}{3}", "$$ \\boxed{5} $$", 0)]:
        doc = {"answer": utils.normalize_final_answer(raw), "answer_raw": raw}
        assert utils.process_results_500(doc, [resp])["math_verify"] == want


def _lat_run(tmp: Path, name: str, walls: list[float], compiled: set[int] = frozenset(), answered: list[int] | None = None):
    d = tmp / name / "gsm8k_50"
    d.mkdir(parents=True)
    with (d / "lm_eval_requests.jsonl").open("w") as f:
        for i, w in enumerate(walls):
            f.write(json.dumps({"request_id": str(i), "prompt": f"p{i}", "response": "r", "generated_tokens": 10,
                                "latency_s": w, "backend_metrics": {"nfe": 5, "dynamo_graphs_compiled": int(i in compiled)}}) + "\n")
    if answered:
        (d / "slices.jsonl").write_text("".join(json.dumps({"answered": a}) + "\n" for a in answered))
    return d


def test_report_latency_pairs_and_drops(tmp_path):
    from dlmeval.report import latency as report_latency
    _lat_run(tmp_path, "hf", [9.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    _lat_run(tmp_path, "tir", [9.0, 1.0, 1.0, 1.0, 1.0, 1.0], answered=[3, 6])   # request 3 starts slice 2
    _lat_run(tmp_path, "tc", [9.0, 2.0, 50.0, 2.0, 2.0, 2.0], compiled={2})     # request 2 compiled a graph
    rep = report_latency.build({"m": {c: tmp_path / c for c in ("hf", "tir", "tc")}}, ["gsm8k"], None)
    by = {r["config"]: r for r in rep["rows"]}
    assert by["tir"]["n"] == 3 and by["tir"]["dropped"] == {"first": True, "slice": 1, "compile": 1}
    assert by["tir"]["vs_hf"] == pytest.approx(0.5) and by["tc"]["vs_hf"] == pytest.approx(1.0)
    assert by["hf"]["vs_tir"] == pytest.approx(2.0) and by["tir"]["gen_tok_s"] == pytest.approx(10.0)
    rep = report_latency.build({"m": {c: tmp_path / c for c in ("hf", "tir")}}, ["gsm8k"], 3)  # ids < 3: 1, 2
    assert {r["config"]: r["n"] for r in rep["rows"]} == {"hf": 2, "tir": 2}


def test_report_latency_refuses_missing_run_root(tmp_path):
    from dlmeval.report import latency as report_latency
    (tmp_path / "hf").mkdir()
    with pytest.raises(SystemExit, match="run root not found: m:tc="):
        report_latency.main(["--out", str(tmp_path / "out"), "--model", "m",
                             "--config", f"hf={tmp_path / 'hf'}", "--config", f"tc={tmp_path / 'tc_typo'}"])
    assert not (tmp_path / "out").exists()


def test_table_marks_partial_coverage_apart_from_significance():
    from dlmeval.report.accuracy import tables

    base = {"model": "m", "task": "gsm8k", "acc": 0.8, "ci95": [0.7, 0.9], "n": 100, "mean_request_s": 1.0,
            "secondary": None}
    rows = [base | {"config": "hf"},
            base | {"config": "sub", "n": 50, "paired": 50, "ref_n": 100, "mcnemar_p": 1.0, "mcnemar_p_holm": 1.0,
                    "only_run_right": 0, "only_ref_right": 0, "identical_share": 1.0},
            base | {"config": "sig", "paired": 100, "ref_n": 100, "mcnemar_p": 0.01, "mcnemar_p_holm": 0.02,
                    "only_run_right": 0, "only_ref_right": 9, "identical_share": 0.5}]
    row = next(ln for ln in tables({"ref": "hf", "alpha": 0.05, "comparisons": 2, "tasks": ["gsm8k"],
                                    "rows": rows}).splitlines() if ln.startswith("| m | gsm8k |"))
    hf, sub, sig = (c.strip() for c in row.split("|")[3:6])
    assert hf.endswith(")") and sub.endswith(")†") and sig.endswith(")**")
