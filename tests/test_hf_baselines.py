"""CPU checks of the pieces plan 20261113 (HF-eager DLM baselines) adds to the harness:
budget allocation, the gate's --prefix / report modes, the MPS SDPA guard, the scoring rules,
the GGUF Q/K un-permutation and the port registry.

    pytest tests      # after sourcing env.local.sh
"""

import json

import numpy as np
import pytest

from dlmeval.report import gate
from dlmeval.run import scoring


def _lm_eval_run(d, task_counts: dict, seconds: float):
    out = d / "lm_eval_results.json" / "m"
    out.mkdir(parents=True)
    ns = {t: {"original": orig, "effective": eff} for t, (orig, eff) in task_counts.items()}
    (out / "results_2026-01-01T00-00-00.json").write_text(json.dumps({"n-samples": ns,
                                                                      "total_evaluation_time_seconds": seconds}))


def _gsm_run(d, n):
    from dlmeval.run.records import GenerationResult, Recorder

    rec = Recorder("m", "hf")
    for i in range(n):
        rec.add(i, GenerationResult(f"p{i}", f"r{i}", 3, 5, 16, 0.5))
    rec.write(d, "lm_eval")


def test_gate_prefix(tmp_path):
    _gsm_run(tmp_path / "small", 3)
    _gsm_run(tmp_path / "big", 10)
    gate.PREFIX = False
    assert not gate.gsm8k_identical(tmp_path / "small", tmp_path / "big")["pass"]  # 7 missing
    gate.PREFIX = True
    try:
        r = gate.gsm8k_identical(tmp_path / "small", tmp_path / "big")
        assert r["pass"] and r["compared"] == 3
    finally:
        gate.PREFIX = False


def test_mps_guard_pads_exactly_on_selected_device():
    torch = pytest.importorskip("torch")
    from dlmeval import mps

    sdpa = torch.nn.functional.scaled_dot_product_attention
    q, k, v = torch.randn(1, 4, 3, 16), torch.randn(1, 4, 20, 16), torch.randn(1, 4, 20, 16)
    padded = mps._patched(sdpa, devices=("cpu",))
    assert torch.allclose(padded(q, k, v), sdpa(q, k, v), atol=1e-6)
    assert torch.equal(mps._patched(sdpa)(q, k, v), sdpa(q, k, v))  # off-MPS: untouched
    with mps.sdpa_short_query_guard():
        assert torch.equal(torch.nn.functional.scaled_dot_product_attention(q, k, v), sdpa(q, k, v))
    assert torch.nn.functional.scaled_dot_product_attention is sdpa


def test_scoring_rules():
    torch = pytest.importorskip("torch")
    V = 10
    table = torch.randn(10, V)

    def logits_fn(ids):  # position-dependent toy logits
        return table[: len(ids)]

    ll, greedy = scoring.ar_loglik(logits_fn, [1, 2], [3, 4])
    lp = torch.log_softmax(table, -1)
    assert ll == pytest.approx(float(lp[1, 3] + lp[2, 4]), abs=1e-5)
    assert greedy == ([int(table[1].argmax()), int(table[2].argmax())] == [3, 4])
    seen = {}

    def capture(ids):
        seen["ids"] = list(ids)
        return table[: len(ids)]

    ll, _ = scoring.masked_loglik(capture, [1, 2], [3, 4], mask_id=9, shift=False, block_size=4, eos_id=8)
    assert seen["ids"] == [1, 2, 9, 9]  # already a whole block: no EOS pad
    assert ll == pytest.approx(float(lp[2, 3] + lp[3, 4]), abs=1e-5)
    scoring.masked_loglik(capture, [1, 2, 3], [4, 5], mask_id=9, shift=True, block_size=4, eos_id=8)
    assert seen["ids"] == [1, 2, 3, 9, 9, 8, 9, 9]


@pytest.mark.parametrize("name", ["fast_dllm_v2", "nemotron_diffusion", "sdar"])
def test_ports_register(name):
    from dlmeval.port import get

    port = get(name)
    assert port.hf_runner is not None and port.hf_revision and len(port.hf_revision) == 40
    if name != "fast_dllm_v2":
        assert port.eval_defaults.get("max_new_tokens")


def test_mps_empty_cache_every_n_requests(monkeypatch):
    import torch

    from dlmeval.run.runner import HFRunner

    calls, driver = [], iter(range(1, 100))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append(1))
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: next(driver) * 2**30)
    r = HFRunner.__new__(HFRunner)
    r.device = "mps"
    for _ in range(3 * HFRunner.MPS_EMPTY_CACHE_EVERY + 1):
        r._after_request()
    assert len(calls) == 3 and r._mps_driver_peak == 3 * 2**30
    r.device, calls[:] = "cuda:0", []
    r._after_request()
    assert calls == []


def test_slice_cache_resumes_across_processes(tmp_path, monkeypatch):
    """A sliced task answers finished requests from the cache and stops at its slice."""
    from types import SimpleNamespace

    from dlmeval.run import lm_eval as dl
    from dlmeval.run import records

    class FakeRunner:
        max_new_tokens = 8

        def __init__(self):
            self.recorder = records.Recorder("fake", "hf")
            self.calls = 0

        def generate(self, prompt, *, request_id=None, max_new_tokens=None, gen_kwargs=None):
            self.calls += 1
            r = records.GenerationResult(prompt, prompt.upper() + " STOP", 1, 2, 8, 0.5)
            self.recorder.add(request_id, r)
            return r

        def loglikelihood(self, context, continuation):
            self.calls += 1
            return (-float(len(continuation)), True)

        def write_results(self, results_dir, run_name="run"):
            return self.recorder.write(results_dir, run_name)

        def summary(self):
            return self.recorder.summary()

    class Stopped(Exception):
        pass

    def fake_exit(code):
        raise Stopped(code)

    monkeypatch.setattr(dl.os, "_exit", fake_exit)

    def evaluator(hours):
        ev = object.__new__(dl.DLMEval)
        ev.runner, ev.results_dir, ev.show_io, ev.is_tvm, ev.fixed_budget = FakeRunner(), str(tmp_path), False, False, True
        ev.slices = dl.SliceCache(str(tmp_path), hours)
        return ev

    reqs = [SimpleNamespace(args=(f"q{i}", {"until": [" STOP"]})) for i in range(5)]
    ev = evaluator(1.0)
    clock = iter([0.0])  # the third request finds the slice expired
    monkeypatch.setattr(dl.time, "monotonic", lambda: next(clock, 4000.0))
    ev.slices.start = 0.0
    with pytest.raises(Stopped):
        ev.generate_until(reqs)
    assert ev.runner.calls == 2 and (tmp_path / dl.SLICE_MARKER).exists()
    assert json.loads((tmp_path / "slices.jsonl").read_text())["remaining"] == 3

    monkeypatch.setattr(dl.time, "monotonic", lambda: 0.0)
    ev2 = evaluator(1.0)
    assert not (tmp_path / dl.SLICE_MARKER).exists()  # a new process clears the marker
    out = ev2.generate_until(reqs)
    assert out == [f"Q{i}" for i in range(5)] and ev2.runner.calls == 3
    rows = [json.loads(line) for line in (tmp_path / "lm_eval_requests.jsonl").open()]
    assert [r["request_id"] for r in rows] == [str(i) for i in range(5)]  # earlier slices' records kept
