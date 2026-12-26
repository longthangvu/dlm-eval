"""The run list and its machinery: configs/runs.toml expansion, configuration variants and history aliases, run
pairing, suite state, the E3.4 patches. CPU only; no model runs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from dlmeval import configs, full, paths, presets, steps
from dlmeval.report import accuracy, runs

PUBLISHED = ("ws", "orin", "m4")


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setenv("DLMEVAL_OUT", str(tmp_path / "out"))
    monkeypatch.delenv("DLMEVAL_HISTORY", raising=False)
    return tmp_path / "out"


# ---- configs/runs.toml ----------------------------------------------------------------------------------------

def test_runs_items_are_well_formed():
    ids = [it["id"] for it in full.items()]
    assert len(ids) == len(set(ids))
    for it in full.items():
        assert set(it["hosts"]) <= set(PUBLISHED), it["id"]
        assert not (it.get("needs") and it.get("when")), it["id"]
        for m in it.get("models", []):
            assert m in configs.MODELS, (it["id"], m)


@pytest.mark.parametrize("preset", PUBLISHED)
def test_every_item_expands_on_its_hosts(out, preset):
    """Every item that names a preset has steps there, and every configuration and build it names exists for one of
    its models and hosts (a name nobody can run is a typo)."""
    for it in full.items():
        got = full.expand(it, preset)
        if preset not in it["hosts"]:
            assert got == []
            continue
        assert got, f"item {it['id']} has no steps on {preset}"
        models = it.get("models", configs.MODELS)
        if isinstance(it.get("configs"), dict):  # a table per preset and model: every cell must run there
            for p, per in it["configs"].items():
                assert p in it["hosts"], (it["id"], p)
                for m, cs in per.items():
                    assert m in configs.MODELS and all(full._applies(m, p, c) for c in cs), (it["id"], p, m, cs)
            continue
        for c in it.get("configs", []):  # some configurations exist on CUDA only (chain_fix1: cuBLAS)
            assert any(full._applies(m, p, c) for m in models for p in it["hosts"]), (it["id"], c)
        for b in full._per_preset(it.get("builds", []), preset):
            assert any(b in configs.builds(m, p) for m in models for p in it["hosts"]), (it["id"], b)


def test_profile_dedupes_the_same_executable(out):
    """m4 Nemotron: c0 and B4 run the same build with the same arguments; the profile item profiles it once."""
    item = next(it for it in full.items() if it["id"] == "4")
    got = full.expand({**item, "models": ["nemotron_diffusion"]}, "m4")
    same = [s for s in got if s.note.startswith("the same executable as")]
    assert len(same) == 1 and same[0].done and not same[0].cmds


def test_dry_run_counts_a_step_two_items_list_once(out, capsys):
    """Items 4k and 6k both list Fast-dLLM v2's selection kind_bench (one output file): the dry run counts it once."""
    full.main(["orin", "--dry-run", "--model", "fast_dllm_v2", "--item", "4k", "--item", "6k"])
    text = capsys.readouterr().out
    assert "[steps] kind_bench fast_dllm_v2 sel_ng: listed under item 4k" in text
    assert sum(ln.startswith("[steps] kind_bench fast_dllm_v2 sel_ng:") for ln in text.splitlines()) == 2


def test_e34_items_use_the_variant_tags(out):
    item = next(it for it in full.items() if it["id"] == "8s")
    got = full.expand(item, "ws")
    labels = {s.label.split()[2] for s in got}
    assert labels == {"B4@current", "B4@round1", "B4@round0"}
    rounds = [s for s in got if "@round" in s.label]
    assert all(s.cwd == steps.source_for(s.label.split()[2]) for s in rounds)
    assert all(s.cmds[0][:2] == ["bash", str(paths.REPO / "history" / "e34" / "copy.sh")] for s in rounds)


# ---- configurations ---------------------------------------------------------------------------------------------

def test_variant_tag_resolves_to_the_base():
    base = configs.resolve("sdar", "ws", "B4")
    v = configs.resolve("sdar", "ws", "B4@round1")
    assert v.name == "B4@round1" and v.args == base.args and v.build == base.build and "variant round1" in v.note
    with pytest.raises(SystemExit):
        configs.resolve("sdar", "ws", "B4@bad-tag")


def test_generic_preset_has_only_the_hf_configurations():
    """No [builds.cuda]: the bare configurations do not apply on the generic preset (no KeyError)."""
    for m in configs.MODELS:
        assert set(configs.names(m, "cuda")) == {"B0", "B1"}


@pytest.mark.parametrize("model,preset,name,cell", [
    ("sdar", "ws", "B4", "grid_tw_d2_none"),
    ("sdar", "ws", "c0", "grid_nofold_tw_d0_block"),
    ("nemotron_diffusion", "m4", "B4", "grid_pl_d0"),
    ("nemotron_diffusion", "m4", "B3", None),
    ("sdar", "ws", "B2", None),
])
def test_grid_equivalent(model, preset, name, cell):
    assert configs.grid_equivalent(model, preset, name) == cell


def test_history_aliases(tmp_path, monkeypatch):
    monkeypatch.setenv("DLMEVAL_HISTORY", str(tmp_path))
    ws = tmp_path / "sdar" / "ws"
    assert runs.historical_roots("sdar", "ws", "B0") == [ws / "paper_hf"]
    assert runs.historical_roots("sdar", "orin", "B2") == [tmp_path / "orin/sdar/orin/paper_tir_cg"]
    assert runs.historical_roots("nemotron_diffusion", "m4", "B3") == [tmp_path / "m4/nemotron_diffusion/m4/nd_g3_d3"]
    assert runs.historical_roots("sdar", "ws", "B4") == [ws / "p6_sdar_tw_d2_none", ws / "p7_sdar_tw_d2_none"]
    assert runs.historical_roots("sdar", "ws", "c0") == [ws / "p6_sdar_nofold_tw_d0_block", ws / "p7_sdar_nofold_tw_d0_block"]


# ---- pairing ----------------------------------------------------------------------------------------------------

def _new_run(out: Path, model, preset, config, task, n, stamp):
    d = out / model / preset / config / f"{model}.{preset}.{config}.{task}_{n}.{stamp}.abcdef"
    d.mkdir(parents=True)
    (d / "done.json").write_text(json.dumps({"ok": True}))
    return d


def test_documents():
    assert runs.documents(Path("gsm8k_50")) == 50
    assert runs.documents(Path("gsm8k_full")) == float("inf")
    assert runs.documents(Path("sdar.ws.B4.gsm8k_10.20261222T000000.abcdef")) == 10


def test_task_runs_prefers_the_most_documents(out, tmp_path, monkeypatch):
    hist = tmp_path / "hist"
    monkeypatch.setenv("DLMEVAL_HISTORY", str(hist))
    (hist / "sdar/ws/paper_hf/gsm8k_full").mkdir(parents=True)
    (hist / "sdar/ws/paper_hf/humaneval_10").mkdir(parents=True)
    _new_run(out, "sdar", "ws", "B0", "gsm8k", 10, "20261222T000000")       # a short new check: never hides history
    h50 = _new_run(out, "sdar", "ws", "B0", "humaneval", 50, "20261221T000000")
    _new_run(out, "sdar", "ws", "B0", "humaneval", 10, "20261222T000000")   # newer, fewer documents
    got = runs.task_runs("sdar", "ws", "B0", ("gsm8k", "humaneval"))
    assert got["gsm8k"] == hist / "sdar/ws/paper_hf/gsm8k_full"
    assert got["humaneval"] == h50


def test_task_dir_historical_layout_prefers_the_most_documents(tmp_path):
    for n in ("10", "50", "5"):
        (tmp_path / f"gsm8k_{n}").mkdir()
    (tmp_path / "gsm8k_plus_full").mkdir()  # another task's
    assert accuracy.task_dir(tmp_path, "gsm8k") == tmp_path / "gsm8k_50"


# ---- suite state and provenance ---------------------------------------------------------------------------------

def test_suite_state(out):
    args = configs.resolve("sdar", "ws", "B4").args
    assert steps.suite_state("sdar", "ws", "B4", "gsm8k", 50) == "new"
    d = out / "sdar/ws/B4/sdar.ws.B4.gsm8k_50.20261222T000000.abcdef"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"runner_args": args}))
    assert steps.suite_state("sdar", "ws", "B4", "gsm8k", 50) == f"partial {d.name}"
    assert steps.suite_state("sdar", "ws", "B4", "gsm8k", 50, repeat=1) == "new"
    assert steps.suite_state("sdar", "ws", "B4", "gsm8k", 50, extra_args="max_new_tokens=256") == "new"
    (d / "done.json").write_text("{}")
    assert steps.suite_state("sdar", "ws", "B4", "gsm8k", 50) == f"done {d.name}"
    assert all(s.done and not s.cmds for s in steps.suite("sdar", "ws", "B4", ["gsm8k"], 50))


def test_code_commit_reads_source(tmp_path, monkeypatch):
    (tmp_path / "SOURCE").write_text("0123456789ab + history/e34/round1.patch (sha256 abc)\n")
    monkeypatch.setattr(paths, "REPO", tmp_path)
    assert presets.code_commit().startswith("0123456789ab + history/e34/round1.patch")


# ---- history/e34 --------------------------------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("patch") is None, reason="needs patch(1)")
def test_e34_patches_apply_in_order(tmp_path):
    """round1.patch applies to this tree and round0.patch on top of it, and both reverse cleanly."""
    e34 = paths.REPO / "history" / "e34"
    files = set()
    for p in ("round1.patch", "round0.patch"):
        files |= {ln[6:].split("\t")[0] for ln in (e34 / p).read_text().splitlines() if ln.startswith("+++ b/")}
    assert files
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(paths.REPO / f, tmp_path / f)
    run = lambda *a: subprocess.run(["patch", "-p1", "-s", "-N", *a], cwd=tmp_path, capture_output=True, text=True)
    for p in ("round1.patch", "round0.patch"):
        r = run("-i", str(e34 / p))
        assert r.returncode == 0, r.stdout + r.stderr
    for p in ("round0.patch", "round1.patch"):
        r = run("-R", "-i", str(e34 / p))
        assert r.returncode == 0, r.stdout + r.stderr
    for f in files:
        assert (tmp_path / f).read_bytes() == (paths.REPO / f).read_bytes(), f


def test_history_base_on_a_device(tmp_path, monkeypatch):
    """A device's own history is <model>/<host>; ws holds the pulled copy at <host>/<model>/<host>."""
    monkeypatch.setenv("DLMEVAL_HISTORY", str(tmp_path))
    assert runs.history_base("sdar", "orin") == tmp_path / "orin/sdar/orin"
    (tmp_path / "sdar/orin").mkdir(parents=True)
    assert runs.history_base("sdar", "orin") == tmp_path / "sdar/orin"
    (tmp_path / "orin/sdar/orin").mkdir(parents=True)
    assert runs.history_base("sdar", "orin") == tmp_path / "orin/sdar/orin"


def test_repeat_item_runs_b4_and_the_compared_cell(out):
    """Item 13 runs, per preset, only the models whose B4 was decided by under the margin: B4 and the compared cell.
    m4: SDAR only (Nemotron and Fast-dLLM v2 were decided by 19.5% and 6.9%)."""
    item = next(it for it in full.items() if it["id"] == "13")
    got = full.expand(item, "m4")
    assert {s.label.split()[2] for s in got} == {"B4", "grid_pl_d3"}
    assert {s.label.split()[1] for s in got} == {"sdar"} and len(got) == 4
    assert all("repeat=1" in s.label for s in got)
    assert len(full.expand(item, "orin")) == len(full.expand(item, "ws")) == 12
    assert full.item_configs(item, "m4", "nemotron_diffusion") == []
