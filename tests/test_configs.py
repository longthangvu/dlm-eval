"""Configurations: the inventory, round trips against the recorded deployments and runs, the ablation
deltas, and the run manifests.

The round-trip tests read the development workspace's records through DLMEVAL_HISTORY (results/) and
DLMEVAL_ARTIFACTS; they are skipped where those are absent.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
from pathlib import Path

import pytest

from dlmeval import configs, manifest, paths, presets

PRESETS = ("ws", "orin", "m4")
MODELS = configs.MODELS

# The evaluation's configurations (docs/04_configuration.md), per model and preset, besides the grid.
NAMED = {"B0", "B1", "B2", "c0", "B3", "B4", "B2_dense"}
CHAIN = {("sdar", "cuda"): ["fix1"], ("sdar", "metal"): [],
         ("nemotron_diffusion", "cuda"): ["fix1", "fix2"], ("nemotron_diffusion", "metal"): ["fix2"],
         ("fast_dllm_v2", "cuda"): ["fix1", "fix2", "window"], ("fast_dllm_v2", "metal"): ["fix2", "window"]}
GEMM = {f"gemm_{g}_d{d}" for g in ("dlight", "cublas", "tuned", "tuned_cublas") for d in range(3)}


def expected(model: str, preset: str) -> set[str]:
    backend = "metal" if preset == "m4" else "cuda"
    out = NAMED | {f"chain_{s}" for s in CHAIN[(model, backend)]}
    if model == "nemotron_diffusion" and preset in ("ws", "orin"):
        out |= GEMM
    if model == "sdar" and preset in ("orin", "m4"):  # E3.2 (ws has it in its grid)
        out |= {"nofold_d2"}
    if model == "nemotron_diffusion" and preset == "m4":  # ws and orin have it in their grid
        out |= {"fixed_d2"}
    return out


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("model", MODELS)
def test_inventory(model, preset):
    names = configs.names(model, preset)
    assert len(names) == len(set(names))
    assert {n for n in names if not n.startswith("grid_")} == expected(model, preset)
    for n in names:  # every configuration resolves, and every bare one names a build of that preset
        c = configs.resolve(model, preset, n)
        assert (c.build is None) == (c.backend == "hf")


def _history() -> Path:
    h = paths.history()
    if h is None or not (h / "costmodel").is_dir():
        pytest.skip("DLMEVAL_HISTORY (the workspace's results/) not set")
    return h


def _label(dep: dict) -> tuple[str, int, int, str | None]:
    m = re.match(r"fold=(\d) d=(\d) G=(\S+) build=(\w+)", dep["label"])
    fold, d, g, build = int(m[1]), int(m[2]), m[3], m[4]
    return {"twin": "sel_tw", "ng": "sel_ng", "plain": "sel"}[build], d, fold, None if build != "twin" else ("none" if g == "-" else g)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("name,mode", [("B4", "cost"), ("c0", "fixed_tir")])
def test_round_trip_frozen_choices(model, preset, name, mode):
    """B4 and c0 run the frozen selector's choice (deploy_<model>_<mode>.json) on the selection build."""
    dep = json.loads((_history() / "costmodel" / preset / f"deploy_{model}_{mode}.json").read_text())
    build, d, fold, g = _label(dep)
    c = configs.resolve(model, preset, name)
    a = c.args_dict()
    assert int(a["guesses"]) == d
    assert a.get("merge_commit") == ("True" if fold else None)
    assert a.get("graph_kinds") == g
    assert a["reuse_inputs"] == "True"
    want = build if not (preset == "m4" and model == "nemotron_diffusion") else "sel_g1"
    assert c.build.key == want


def _runs(model: str, preset: str, run: str) -> list[dict]:
    h = _history()
    base = h / model / "ws" / run if preset == "ws" else h / preset / model / preset / run
    out = []
    for f in glob.glob(str(base / "*" / "lm_eval_results.json" / "**" / "results_*.json"), recursive=True):
        ma = json.loads(Path(f).read_text())["config"]["model_args"]
        kv = dict(x.split("=", 1) for x in ma.split(",") if "=" in x)
        out.append(kv)
    return out


def _same_run(c: configs.Config, kv: dict) -> None:
    assert Path(kv["artifact_dir"]).name == c.build.artifact
    drop = {"model", "backend", "device", "artifact_dir", "eval_kind", "eval_task", "results_dir"}
    assert {k: v for k, v in kv.items() if k not in drop} == c.args_dict()


@pytest.mark.parametrize("preset,run", [("ws", "paper_tir"), ("orin", "paper_tir_cg"), ("m4", "paper_tir")])
@pytest.mark.parametrize("model", MODELS)
def test_round_trip_b2(model, preset, run):
    runs = _runs(model, preset, run)
    if not runs:
        pytest.skip(f"no {run} results for {model} on {preset}")
    for kv in runs:
        _same_run(configs.resolve(model, preset, "B2"), kv)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("model", MODELS)
def test_round_trip_b3_and_grid(model, preset):
    """B3 and every grid cell equal the recorded grid runs (p6_/p7_<key>_<cell>) where those exist."""
    seen = 0
    key = model
    for n in configs.names(model, preset):
        if not n.startswith("grid_") and n != "B3":
            continue
        c = configs.resolve(model, preset, n)
        if n == "B3":
            b = "pl" if preset == "m4" else "tw"
            cell = f"{b}_d3" + ("" if preset == "m4" else "_none")
        else:
            cell = n.removeprefix("grid_")
        k = key + ("_nofold" if cell.startswith("nofold_") else "")
        cell = cell.removeprefix("nofold_")
        for p in ("p6", "p7"):
            for kv in _runs(model, preset, f"{p}_{k}_{cell}"):
                if k == "sdar_nofold" and Path(kv["artifact_dir"]).name.endswith(("_tir_g3_tw_cap8k", "_tir_g3_tw_cap4k")):
                    continue  # calibration runs on the separate no-fold build (not shipped; configs/sdar.toml)
                _same_run(c, kv)
                seen += 1
    if not seen:
        pytest.skip("no recorded grid runs")


def _flags(c: configs.Config) -> list[str]:
    return list(c.build.export)


def _delta(base: list[str], step: list[str]) -> set[tuple[str, str]]:
    def pairs(f):
        out, i = set(), 0
        while i < len(f):
            if i + 1 < len(f) and not f[i + 1].startswith("--"):
                out.add((f[i], f[i + 1])); i += 2
            else:
                out.add((f[i], "")); i += 1
        return out
    return pairs(step) ^ pairs(base)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("model", MODELS)
def test_ablation_deltas(model, preset):
    """Each chain step, B2_dense and each GEMM row differs from its base by its own step only."""
    b2 = _flags(configs.resolve(model, preset, "B2"))
    no_row = [f for i, f in enumerate(b2) if f != "--selection-row" and (i == 0 or b2[i - 1] != "--selection-row")]
    assert _delta(no_row, _flags(configs.resolve(model, preset, "B2_dense"))) == {("--kv-attn", "dense")}
    prev = no_row
    step_flags = {"fix1": ("--matmul-out", "model"), "fix2": ("--last-logits", ""), "window": ("--kv-replace", "inplace")}
    replaced = {"fix1": ("--matmul-out", "fp32"), "fix2": ("--no-last-logits", ""), "window": ("--kv-replace", "concat")}
    for s in CHAIN[(model, "metal" if preset == "m4" else "cuda")]:
        cur = _flags(configs.resolve(model, preset, f"chain_{s}"))
        assert _delta(prev, cur) == {step_flags[s], replaced[s]}
        prev = cur
    if model == "nemotron_diffusion" and preset != "m4":
        dl = _flags(configs.resolve(model, preset, "gemm_dlight_d0"))
        assert _delta(dl, _flags(configs.resolve(model, preset, "gemm_cublas_d0"))) == {("--cublas", "")}


@pytest.mark.parametrize("model", MODELS)
def test_ws_export_flags_match_artifacts(model):
    """On ws, every historical build's export flags equal the ones recorded in its artifact.json."""
    seen = 0
    for c in (configs.resolve(model, "ws", n) for n in configs.names(model, "ws")):
        if c.build is None or not c.build.historical:
            continue
        meta_path = paths.artifacts() / c.build.artifact / "artifact.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        f = list(c.build.export)

        def val(flag, default=None):
            return f[f.index(flag) + 1] if flag in f else default
        assert meta["kv_cache"] == "inplace" and meta["gqa"] == "stack"
        assert bool(meta.get("cublas")) == ("--cublas" in f)
        assert meta["tune"]["enabled"] == ("--no-tune" not in f)
        assert meta.get("kv_replace", "concat") == val("--kv-replace", "inplace")
        assert meta.get("kv_bias", "concat") == val("--kv-bias", "concat")
        assert meta.get("matmul_out", "fp32") == val("--matmul-out", "model" if "--cublas" in f else "fp32")
        if "--no-last-logits" in f:
            assert not meta.get("last_logits")
        if "--last-logits" in f:
            assert meta.get("last_logits")
        ad = meta.get("adaptations", [])
        assert ("fold" in ad) == ("--fold" in f)
        assert (f"guesses:{val('--guesses')}" in ad) if "--guesses" in f else not any(a.startswith("guesses") for a in ad)
        g = meta.get("cuda_graph")
        if "--cuda-graph-twins" in f:
            assert g["twins"] and ",".join(g["kinds"]) == val("--cuda-graph-twins") and g["kv_cap"] == int(val("--kv-cap"))
        elif "--cuda-graph" in f:
            assert g and not g.get("twins") and g["kv_cap"] == int(val("--kv-cap"))
        else:
            assert not g
        row = val("--selection-row")
        if row:
            assert meta["tune"]["applied_db"].endswith(f"selected_{row}")
        seen += 1
    if not seen:
        pytest.skip("no workspace artifacts")


def test_manifest_match_or_new(tmp_path, monkeypatch):
    monkeypatch.setenv("DLMEVAL_OUT", str(tmp_path))
    m = {"model": "sdar", "config": "B2", "runner_args": "reuse_inputs=True"}
    run, done = manifest.start("sdar", "ws", "B2", "gsm8k", 50, m)
    assert not done and (run / "manifest.json").exists()
    again, done = manifest.start("sdar", "ws", "B2", "gsm8k", 50, m)
    assert again == run and not done  # an unfinished matching run is resumed
    manifest.finish(run, ok=True)
    assert manifest.start("sdar", "ws", "B2", "gsm8k", 50, m) == (run, True)
    other, done = manifest.start("sdar", "ws", "B2", "gsm8k", 50, {**m, "runner_args": "reuse_inputs=False"})
    assert other != run and not done
    assert json.loads((run / "manifest.json").read_text())["runner_args"] == "reuse_inputs=True"
    with pytest.raises(FileExistsError):  # manifests and done records are written once
        manifest.finish(run, ok=True)


def test_suite_dry_run_resolves(monkeypatch, tmp_path, capsys):
    from dlmeval.run import suite  # noqa: PLC0415

    monkeypatch.setenv("DLMEVAL_OUT", str(tmp_path))
    monkeypatch.setenv("DLMEVAL_PRESET", "ws")
    assert suite.main(["sdar", "B0", "--tasks", "gsm8k", "--n", "5", "--dry-run", "--allow-dirty"]) == 0
    assert "new run" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())  # a dry run writes nothing


def test_export_command_shape():
    c = configs.resolve("sdar", "ws", "B2")
    cmd = c.build.export_cmd("sdar")
    assert cmd[:5] == ["python", "-m", "dlmeval.build.export", "sdar", "--name"]
    assert shlex.join(cmd)
    assert os.path.basename(cmd[5]) == c.build.artifact


def _rocm_preset(monkeypatch):
    monkeypatch.setitem(presets.table(), "amd", {"backend": "rocm", "device": "cuda:0"})
    monkeypatch.setenv("DLMEVAL_PRESET", "amd")


@pytest.mark.parametrize("model", MODELS)
def test_rocm_preset_compiles_b1(model, monkeypatch):
    _rocm_preset(monkeypatch)
    assert configs.names(model, "amd") == ["B0", "B1"]  # no builds yet
    assert configs.resolve(model, "amd", "B1").args_dict() == {"compile": "dyn"}
    assert presets.tvm_device("cuda:0") == "rocm:0"


def test_b1_without_a_compile_mode_is_an_error(monkeypatch):
    """B1 on a backend its table does not name must not run as plain eager."""
    monkeypatch.setitem(presets.table(), "other", {"backend": "vulkan", "device": "cuda:0"})
    with pytest.raises(SystemExit, match="no compile mode"):
        configs.resolve("sdar", "other", "B1")


def test_rocm_runs_without_a_memory_counter(monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace  # noqa: PLC0415

    from dlmeval.run.runner import Runner  # noqa: PLC0415

    monkeypatch.setattr(torch.version, "hip", "6.4", raising=False)
    r = SimpleNamespace(memory=None, mem_sample_ms=5.0, device="cuda:0")
    Runner._memory_start(r)
    assert r.memory is None and "not recorded" in capsys.readouterr().out
