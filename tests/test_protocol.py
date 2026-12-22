"""The code agrees with the frozen protocol (configs/protocol.toml): a change to either side fails here."""

import inspect
import re

import pytest

from dlmeval import configs, manifest, memory, paths, presets, protocol

P = protocol.load()
TASKS_DIR = paths.REPO / "dlmeval" / "run" / "tasks"


def test_protocol_is_hashed_into_manifests():
    assert manifest.protocol_sha256() is not None
    assert P["meta"]["version"] and P["meta"]["frozen"]


def test_tasks():
    from dlmeval.report import accuracy, runs
    from dlmeval.run import suite

    rs = P["request_set"]
    assert tuple(rs["tasks"]) == suite.TASKS == runs.TASKS
    assert set(rs["calibration_tasks"]) | set(rs["heldout_tasks"]) | {"humaneval_plus"} == set(rs["tasks"])
    assert set(accuracy.TASKS) <= set(rs["tasks"])


def test_every_task_dataset_is_pinned():
    paths_in_yaml = {m for f in TASKS_DIR.rglob("*.yaml")
                     for m in re.findall(r"^dataset_path:\s*(\S+)", f.read_text(), re.M)}
    pins = protocol.dataset_revisions()
    assert paths_in_yaml | {"google/IFEval"} == set(pins)  # ifeval is lm-eval's own task
    assert all(re.fullmatch(r"[0-9a-f]{40}", v) for v in pins.values())


def test_pin_datasets_supplies_the_revision(monkeypatch):
    datasets = pytest.importorskip("datasets")
    seen = []
    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: seen.append((path, k.get("revision"))))
    protocol.pin_datasets()
    datasets.load_dataset("google/IFEval")
    datasets.load_dataset("gsm8k", "main", revision="abc")  # an explicit revision wins
    datasets.load_dataset("other/dataset")
    assert seen == [("google/IFEval", protocol.dataset_revisions()["google/IFEval"]), ("gsm8k", "abc"),
                    ("other/dataset", None)]


def test_fewshot_and_budget():
    fs = P["request_set"]["fewshot"]
    eval_sh = (paths.REPO / "dlmeval" / "run" / "eval.sh").read_text()
    for task in ("gsm8k", "ifeval", "humaneval", "humaneval_plus"):  # eval.sh overrides
        assert re.search(rf"^\s*{task}\)\s.*--num_fewshot {fs['default']}\b", eval_sh, re.M), task
    assert re.search(rf"^num_fewshot: {fs['mbpp']}$", (TASKS_DIR / "mbpp" / "mbpp_local.yaml").read_text(), re.M)
    assert "include: mbpp_local.yaml" in (TASKS_DIR / "mbpp" / "mbpp_plus_local.yaml").read_text()
    assert re.search(rf"^num_fewshot: {fs['default']}$",
                     (TASKS_DIR / "minerva_math" / "minerva_math500_local.yaml").read_text(), re.M)
    from dlmeval.models.nemotron_diffusion import config as nem
    from dlmeval.models.sdar import config as sdar

    assert nem.MAX_NEW_TOKENS == sdar.MAX_NEW_TOKENS == P["request_set"]["max_new_tokens"]


def test_paired_bootstrap_defaults():
    from dlmeval.report import stats

    sig = inspect.signature(stats.paired).parameters
    ps = P["paired_stats"]
    assert sig["n"].default == ps["bootstrap_resamples"] and sig["seed"].default == ps["bootstrap_seed"]


def test_exclusions():
    from dlmeval.report import instrumentation

    assert list(instrumentation.WARMUP) == P["exclusions"]["warmup_request_ids"]
    assert presets.get("orin").get("retries") == P["failures"]["orin_oom_retries"]


def test_memory():
    from dlmeval.run.runner import Runner

    m = P["memory"]
    assert inspect.signature(Runner.__init__).parameters["mem_sample_ms"].default == m["sample_interval_ms"]
    assert inspect.signature(memory.Sampler.__init__).parameters["interval_ms"].default == m["sample_interval_ms"]
    chk = inspect.signature(memory.check).parameters
    assert [chk["lo"].default, chk["hi"].default] == m["validation_accept_gib"]
    by_host = {"ws": memory.NvmlUsed, "orin": memory.MeminfoUsed, "m4": memory.PhysFootprint}
    for host, (name, scope) in m["counters"].items():
        assert (by_host[host].name, by_host[host].scope) == (name, scope)


def test_instrumented_variant_resolves():
    tag = P["prefill_decode"]["variant_tag"]
    for model in configs.MODELS:
        assert configs.resolve(model, "ws", f"B4@{tag}").name == f"B4@{tag}"


def test_secondary_metrics():
    from dlmeval.report.accuracy import SECONDARY

    sc = P["scoring"]
    assert SECONDARY["gsm8k"] == sc["gsm8k"][1]
    assert SECONDARY["math500"] == sc["math500"][1].split(" ")[0]
    assert SECONDARY["ifeval"].split(",")[0] == sc["ifeval"][1]
