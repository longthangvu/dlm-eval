"""Long generation (protocol 1.1 [long_generation]): the tasks' documents and scorer, the protocol against the run
items, and the out-of-memory limit a suite run records. CPU only; no model runs."""

from __future__ import annotations

import importlib.util
import json

import pytest

from dlmeval import configs, full, paths, presets, protocol, steps
from dlmeval.run import suite

LG = protocol.load()["long_generation"]


def _utils():
    spec = importlib.util.spec_from_file_location("longgen_utils", paths.TASKS / "longgen" / "utils.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


U = _utils()


# ---- the tasks ----------------------------------------------------------------------------------------------------

def test_score_reads_answers_in_order():
    resp = "Problem 1 ... Answer: 1,000.\nProblem 2 ... Answer: $5\nProblem 3 ... Answer: 7"
    assert U.score(resp, ["1000", "5", "8", "9"]) == (3, 2)
    assert U.score("no answers at all", ["1", "2"]) == (0, 0)
    assert U.score("Answer: 1\nAnswer: 2\nAnswer: 3", ["1", "2"]) == (2, 2)  # extra answers are not counted
    assert U.process_results({"answers": ["3", "4"]}, ["Answer: 3"]) == {"problem_acc": 0.5, "answered_frac": 0.5}


def test_gold_strips_commas():
    assert U.gold("work ... #### 1,234") == "1234"


@pytest.mark.parametrize("k", [18, 24])
def test_documents_cover_the_protocol_range(k):
    datasets = pytest.importorskip("datasets")
    rows = [{"question": f"q{i}", "answer": f"... #### {i}"} for i in range(6000)]
    docs = list(U._multi(datasets.Dataset.from_list(rows), k))
    task = f"gsm8k_multi{k}"
    lo, hi = LG["documents"][task]
    assert len(docs) == LG["n"] == U.DOCS
    assert docs[0]["first_item"] == lo and docs[-1]["first_item"] + k - 1 == hi
    assert [d["answers"] for d in docs][0] == [str(lo + j) for j in range(k)]
    text = U.doc_to_text(docs[0])
    assert text.startswith(f"Solve each of the following {U.WORDS[k]} problems.")
    assert text.count("\n\nProblem ") == k and f"Problem {k}. q{lo + k - 1}" in text


def test_document_ranges_are_disjoint_and_apart_from_the_pilot():
    a, b = (LG["documents"][t] for t in ("gsm8k_multi18", "gsm8k_multi24"))
    assert a[1] < b[0]
    assert a[0] >= 3240  # the pilot used items 0-59 and 1000-3239


def test_essay_documents():
    datasets = pytest.importorskip("datasets")
    docs = list(U.process_docs_essay(datasets.Dataset.from_list([{"question": "x", "answer": "y"}])))
    assert len(docs) == len(U.ESSAY_TOPICS) == LG["content_check"]["n"]
    assert U.process_results_essay({}, ["one two three"]) == {"words": 3.0}


# ---- the protocol, the suite and the run items ----------------------------------------------------------------------

def test_protocol_tasks_are_registered():
    named = set(LG["tasks"].values()) | {LG["content_check"]["task"]}
    assert named == set(suite.LONGGEN_TASKS)
    assert set(LG["tasks"]) == set(configs.MODELS)
    eval_sh = (paths.REPO / "dlmeval" / "run" / "eval.sh").read_text()
    for t in suite.LONGGEN_TASKS:
        yaml = paths.TASKS / suite.LM_EVAL_TASK[t]
        assert yaml.is_file() and f"task: {yaml.stem}" in yaml.read_text()
        assert f"  {t})" in eval_sh and f"tasks={yaml.stem};" in eval_sh
        assert suite.task_files_sha256(t)
        assert not set(suite.TASKS) & {t}


def test_run_items_cover_the_protocol():
    """Items 14a-14e run exactly the protocol's cells: (host, model, config, task, n)."""
    want = {(h, m, c, LG["tasks"][m], LG["n"]) for h, cs in LG["configs"].items() for m in configs.MODELS for c in cs}
    cc = LG["content_check"]
    want |= {(cc["host"], cc["model"], c, cc["task"], cc["n"]) for c in cc["configs"]}
    got = set()
    for it in full.items():
        if not it["id"].startswith("14"):
            continue
        for h in it["hosts"]:
            for m in it.get("models", configs.MODELS):
                for c in full.item_configs(it, h, m):
                    got |= {(h, m, c, t, it["n"]) for t in it["tasks"]}
    assert got == want


def test_b4_runs_before_b2():
    for it in full.items():
        if it["id"].startswith("14") and "B2" in it.get("configs", []):
            assert it["configs"].index("B4") < it["configs"].index("B2"), it["id"]


# ---- out of memory: a recorded limit --------------------------------------------------------------------------------

@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setenv("DLMEVAL_OUT", str(tmp_path / "out"))
    monkeypatch.delenv("DLMEVAL_HISTORY", raising=False)
    return tmp_path / "out"


def _fake_suite(monkeypatch, oom_at: int | None):
    """suite.main with eval.sh replaced: each attempt finishes `oom_at` requests, then dies out of memory (None: the
    run succeeds)."""
    from dlmeval import devtime, envrecord
    from dlmeval.run import lm_eval

    calls = []

    def run_slices(env, log, out, max_slices):
        calls.append(1)
        total = 25
        for i in range(total if oom_at is None else oom_at + 1):
            lm_eval.write_progress(out, i, i, total)
            if oom_at is not None and i == oom_at:
                log.write_text("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n")
                return 1
            with open(out / lm_eval.PARTIAL, "a") as f:
                f.write(json.dumps({"request_id": i}) + "\n")
        lm_eval.write_progress(out, None, total, total)
        res = out / "lm_eval_results.json" / "m"
        res.mkdir(parents=True)
        (res / "results_x.json").write_text("{}")
        log.write_text("ok\n")
        return 0

    class Busy:
        def start(self):
            return self

        def stop(self):
            return {}

    monkeypatch.setattr(suite, "run_slices", run_slices)
    monkeypatch.setattr(envrecord, "record", lambda: {})
    monkeypatch.setattr(devtime, "BusyTime", Busy)
    real = presets.get
    monkeypatch.setattr(presets, "get", lambda p: {**real(p), "retries": 1})
    return calls


def _run(task: str) -> int:
    return suite.main(["sdar", "B0", "--tasks", task, "--n", "25", "--allow-dirty"])


def test_oom_on_every_attempt_is_a_limit(out, monkeypatch):
    calls = _fake_suite(monkeypatch, oom_at=7)
    assert _run("gsm8k_multi18") == 1
    assert len(calls) == 2  # the preset's one retry
    (run,) = (out / "sdar" / presets.current() / "B0").glob("sdar.*.B0.gsm8k_multi18_25.*")
    rec = json.loads((run / "failed0.json").read_text())
    assert rec["limit"] == "oom"
    assert [f for f in rec["failures"] if isinstance(f, dict)] == [
        {"kind": "oom", "attempt": a, "request": 7, "completed": 7, "total": 25} for a in (1, 2)]
    assert len((run / ".requests_partial.jsonl").read_text().splitlines()) == 7  # the last attempt's
    assert (run / ".requests_partial.jsonl.oom1").is_file() and (run / "log.txt.oom1").is_file()
    state = steps.suite_state("sdar", presets.current(), "B0", "gsm8k_multi18", 25)
    assert state == f"limit {run.name}"
    (step,) = steps.suite("sdar", presets.current(), "B0", ["gsm8k_multi18"], 25)
    assert step.done and step.cmds == []
    assert steps.limit_record(run)["limit"] == "oom"


def test_oom_on_a_headline_task_is_not_a_limit(out, monkeypatch):
    _fake_suite(monkeypatch, oom_at=3)
    assert _run("gsm8k") == 1
    (run,) = (out / "sdar" / presets.current() / "B0").glob("sdar.*.B0.gsm8k_25.*")
    rec = json.loads((run / "failed0.json").read_text())
    assert "limit" not in rec and rec["failures"][1]["request"] == 3
    assert steps.suite_state("sdar", presets.current(), "B0", "gsm8k", 25).startswith("partial")


def test_a_finished_run_keeps_no_partial_records(out, monkeypatch):
    _fake_suite(monkeypatch, oom_at=None)
    assert _run("gsm8k_multi24") == 0
    (run,) = (out / "sdar" / presets.current() / "B0").glob("sdar.*.B0.gsm8k_multi24_25.*")
    assert (run / "done.json").is_file() and not (run / ".requests_partial.jsonl").exists()
    assert json.loads((run / "progress.json").read_text()) == {"request": None, "completed": 25, "total": 25}
