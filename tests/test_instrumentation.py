"""CPU checks of the instrumentation: the memory counters and sampler (dlmeval.memory), the prefill timer
(dlmeval.run.prefill) inside Runner.generate, stage device time (dlmeval.devtime) and the reports' exclusion of
instrumented runs.

    pytest tests/test_instrumentation.py
"""

import importlib
import json
import sys
import time

import pytest

from dlmeval import memory


class FakeCounter(memory.Counter):
    name, scope = "fake", "test"

    def __init__(self, v=100):
        self.v = v

    def read(self):
        return self.v


def test_sampler_window_peak_sees_a_short_spike():
    c = FakeCounter(100)
    s = memory.Sampler(c, interval_ms=1).start()
    assert s.baseline == 100
    s.begin()
    c.v = 5000
    time.sleep(0.05)  # several samples
    c.v = 200
    assert s.end() == 5000  # the spike was gone by the end reading; the thread saw it
    s.begin()
    assert s.end() == 200  # a new window starts at the reading now
    s.stop()
    summ = s.summary()
    assert summ["peak_bytes"] == 5000 and summ["peak_above_baseline_bytes"] == 4900 and summ["samples"] > 2
    assert summ["counter"] == "fake" and summ["scope"] == "test"


def test_meminfo_counter(tmp_path, monkeypatch):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:       16000000 kB\nMemFree:         1000 kB\nMemAvailable:   12000000 kB\n")
    monkeypatch.setattr(memory.MeminfoUsed, "PATH", str(f))
    c = memory.MeminfoUsed()
    assert c.read() == 4_000_000 * 1024
    nv = tmp_path / "nvmap"
    nv.mkdir()
    (nv / "enable_page_pools").write_text("N\n")
    monkeypatch.setattr(memory.MeminfoUsed, "NVMAP", str(nv))
    assert c.info() == {"counter": "meminfo_used", "scope": "system, unified",
                        "nvmap": {"enable_page_pools": "N", "pool_size": None, "shrink_page_pools": None}}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")
def test_rss_counter_sees_an_allocation():
    c = memory.for_device("cpu")
    assert isinstance(c, memory.Rss)
    before = c.read()
    buf = bytearray(64 << 20)
    buf[::4096] = b"\1" * len(buf[::4096])  # touch every page
    assert c.read() - before > 48 << 20
    del buf


def test_counter_choice(monkeypatch):
    monkeypatch.setattr(memory, "is_jetson", lambda: True)
    assert isinstance(memory.for_device("cuda:0"), memory.MeminfoUsed)


def test_task_vm_info_layout():
    """phys_footprint sits where <mach/task_info.h> puts it (rev 1): after 3 + 16 fields of 8 bytes and 2 of 4."""
    assert memory._TaskVmInfo.phys_footprint.offset == 8 + 4 + 4 + 16 * 8
    assert memory._TaskVmInfo.__dict__["max_address"].offset + 8 == memory.ctypes.sizeof(memory._TaskVmInfo)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS")
def test_phys_footprint_reads():
    assert memory.PhysFootprint().read() > 0


# --- the prefill timer inside Runner.generate -------------------------------------------------------------------------
torch = pytest.importorskip("torch")


class _Toy(torch.nn.Module):
    """forward(input_ids, past_key_values=None, store=False): a prefill is store=True with no past."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.calls = []

    def forward(self, input_ids, past_key_values=None, store=False):
        self.calls.append(("prefill" if store and past_key_values is None else "step"))
        time.sleep(0.01 if self.calls[-1] == "prefill" else 0.002)
        return self.lin(torch.ones(1, 4))


def _classify(call):
    return "prefill" if call.kwargs.get("store") and call.past == 0 else "step"


class _Tok:
    def __call__(self, text):
        return {"input_ids": [1, 2, 3]}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


def _runner_class():
    from dlmeval.run.runner import Runner

    class ToyRunner(Runner):
        backend = "toy"

        def __init__(self, **kw):
            super().__init__("toy", None, device="cpu", already_templated=True, **kw)
            self.syncs = 0

        def load(self):
            if self.tokenizer is None:
                self._memory_start()
                self.tokenizer, self.model = _Tok(), _Toy()
                self._instrument()

        def _prefill_classify(self):
            return _classify

        def _sync(self):
            self.syncs += 1

        def _generate(self, prompt_ids, max_new_tokens, **gen):
            self.model(torch.tensor([prompt_ids]), store=True)  # the prefill (model(...) path)
            for _ in range(3):
                self.model.forward(torch.tensor([prompt_ids]), past_key_values=((torch.zeros(1, 1, 3, 1),),))
            return [7, 8, 9], {}

    return ToyRunner


def test_uninstrumented_run_records_memory_and_no_prefill():
    r = _runner_class()()
    res = r.generate("p")
    m = res.metrics
    assert "prefill_latency_s" not in m and "decode_latency_s" not in m
    assert m["peak_mem_counter"] == r.memory.counter.name and m["peak_mem_bytes"] >= r.memory.baseline
    assert m["peak_mem_above_baseline_bytes"] == m["peak_mem_bytes"] - r.memory.baseline
    assert r.syncs == 2  # around the timed region only
    assert r.prefill_timer is None and "forward" not in r.model.__dict__


def test_instrumented_run_times_only_the_prefill():
    r = _runner_class()(instrumented="1", mem_sample_ms=0)
    res = r.generate("p")
    m = res.metrics
    assert m["prefill_forwards"] == 1 and m["prefill_latency_s"] >= 0.01
    assert m["prefill_latency_s"] < res.latency_s
    assert m["decode_latency_s"] == pytest.approx(res.latency_s - m["prefill_latency_s"])
    assert "peak_mem_bytes" not in m and r.memory is None
    assert r.syncs == 2 + 2  # the request's two, and one before and after the prefill
    assert r.model.calls == ["prefill", "step", "step", "step"]
    r.generate("q")  # per request, not cumulative
    assert r.recorder.records[-1]["backend_metrics"]["prefill_forwards"] == 1
    r.prefill_timer.uninstall()
    assert "forward" not in r.model.__dict__


def test_prefill_timer_wraps_an_instance_forward():
    """On top of an instance forward (B1's compiled forward, the bare shim), and puts it back on uninstall."""
    from dlmeval.run.prefill import PrefillTimer

    m = _Toy()
    seen = []

    def shim(*a, **k):
        seen.append(k.get("store"))
        return type(m).forward(m, *a, **k)

    m.forward = shim
    t = PrefillTimer(m, _classify, lambda: None)
    m(torch.zeros(1, 3), store=True)
    m(torch.zeros(1, 3), past_key_values=((torch.zeros(1, 1, 3, 1),),))
    assert seen == [True, None] and t.take()["prefill_forwards"] == 1
    t.uninstall()
    assert m.forward is shim


@pytest.mark.parametrize("model", ["sdar", "fast_dllm_v2", "nemotron_diffusion"])
def test_every_port_has_a_prefill_classifier(model):
    from dlmeval.port import get

    runner_mod = importlib.import_module(f"dlmeval.models.{model}.runners")
    cls = next(v for v in vars(runner_mod).values() if isinstance(v, type) and v.__module__ == runner_mod.__name__
               and hasattr(v, "_generate"))
    pkg = cls.__module__.rsplit(".", 1)[0]
    assert pkg == f"dlmeval.models.{model}" and callable(importlib.import_module(f"{pkg}.profile").spec)
    assert get(model).name == model


def test_flag_values():
    from dlmeval.run.runner import flag

    assert flag(1) and flag("1") and flag(True) and flag("true")
    assert not (flag(0) or flag("0") or flag(False) or flag("false") or flag(None) or flag("off"))


# --- device time of a stage ------------------------------------------------------------------------------------------
def test_busy_time_integrates_utilization():
    from dlmeval import devtime

    class Src:
        name, interval = "fake", 0.01

        def read(self):
            return 0.5

    b = devtime.BusyTime(Src()).start()
    time.sleep(0.2)
    rec = b.stop()
    assert rec["device_busy_source"] == "fake" and 0.05 < rec["device_busy_s"] < 0.15 and rec["device_busy_samples"] > 5


def test_busy_time_without_a_source():
    from dlmeval import devtime

    assert devtime.BusyTime(None).start().stop() == {"device_busy_s": None, "device_busy_source": "none"}


# --- reports skip instrumented runs ----------------------------------------------------------------------------------
def _run(root, name, args, docs=10):
    d = root / f"sdar.ws.B4.gsm8k_{docs}.{name}"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"runner_args": args}))
    (d / "done.json").write_text(json.dumps({"ok": True}))
    return d


def test_task_dir_skips_instrumented_runs(tmp_path):
    from dlmeval.report.accuracy import instrumented, task_dir

    plain = _run(tmp_path, "20261222T000000.aaaaaa", "guesses=3")
    inst = _run(tmp_path, "20261222T010000.bbbbbb", "guesses=3,instrumented=1")
    assert instrumented(inst) and not instrumented(plain)
    assert task_dir(tmp_path, "gsm8k") == plain  # the newer run is instrumented: not chosen


def test_task_dir_skips_repeat_runs(tmp_path):
    """Item 13's repeats (manifest repeat = 1) measure drift; the first session's run stays the configuration's run."""
    from dlmeval.report.accuracy import repeated, task_dir

    first = _run(tmp_path, "20261219T000000.aaaaaa", "guesses=3", docs=50)
    again = _run(tmp_path, "20261225T000000.bbbbbb", "guesses=3", docs=50)
    (again / "manifest.json").write_text(json.dumps({"runner_args": "guesses=3", "repeat": 1}))
    assert repeated(again) and not repeated(first)
    assert task_dir(tmp_path, "gsm8k") == first


def test_instrumentation_report(tmp_path, monkeypatch):
    from dlmeval.report import instrumentation as I
    from dlmeval.run.records import GenerationResult, Recorder

    def run(name, scale, metrics, flip=()):
        rec = Recorder("m", "bare")
        for i in range(6):
            rec.add(i, GenerationResult(f"p{i}", f"r{i}" + ("x" if i in flip else ""), 3, 10, 16, 1.0 * scale,
                                        dict(metrics)))
        rec.write(tmp_path / name, "lm_eval")
        return tmp_path / name

    monkeypatch.setenv("DLMEVAL_OUT", str(tmp_path / "out"))
    off = run("off", 1.0, {})
    mem = run("mem", 1.01, {"peak_mem_above_baseline_bytes": 2 << 30, "peak_mem_counter": "nvml_used",
                            "peak_mem_scope": "device"})
    ins = run("ins", 1.03, {"prefill_latency_s": 0.2, "prefill_forwards": 1}, flip=(4,))
    assert I.main(["--ref", f"off={off}", "--cmp", f"mem={mem}", "--cmp", f"instr={ins}", "--out",
                   str(tmp_path / "rep")]) == 0
    rep = json.loads((tmp_path / "rep" / "instrumentation.json").read_text())
    m, i = rep["cmp"]
    assert m["vs_ref"]["identical"] == 5 and m["vs_ref"]["paired"] == 5  # request 0 excluded
    assert m["vs_ref"]["latency_overhead"]["delta"] == pytest.approx(0.01)
    assert m["summary"]["memory"]["median_gib"] == 2.0
    assert i["vs_ref"]["differing_ids"] == [4]
    assert i["summary"]["prefill"]["mean_share"] == pytest.approx(0.2 / 1.03)
    assert (tmp_path / "rep" / "provenance.json").is_file()


def test_instrumentation_grid(tmp_path, monkeypatch):
    """--presets: each <config>@instr run against the config's headline run, pooled per preset, model and config."""
    from dlmeval.report import instrumentation as I
    from dlmeval.run.records import GenerationResult, Recorder

    out = tmp_path / "out"
    monkeypatch.setenv("DLMEVAL_OUT", str(out))
    monkeypatch.delenv("DLMEVAL_HISTORY", raising=False)  # headline runs from this test only
    monkeypatch.setattr(I.configs, "MODELS", ("sdar",))
    monkeypatch.setattr(I, "CONFIGS", ("B4",))

    def run(config, stamp, scale, metrics):
        d = out / "sdar" / "ws" / config / f"sdar.ws.{config}.gsm8k_6.{stamp}"
        rec = Recorder("m", "bare")
        for i in range(6):
            rec.add(i, GenerationResult(f"p{i}", f"r{i}", 3, 10, 16, 1.0 * scale, dict(metrics)))
        rec.write(d, "lm_eval")
        (d / "manifest.json").write_text(json.dumps({"runner_args": "instrumented=1" if "@" in config else ""}))
        (d / "done.json").write_text(json.dumps({"ok": True}))

    run("B4", "20261222T000000.aaaaaa", 1.0, {})
    run("B4@instr", "20261223T000000.bbbbbb", 1.02, {"prefill_latency_s": 0.1, "prefill_forwards": 1,
                                                    "peak_mem_above_baseline_bytes": 3 << 30,
                                                    "peak_mem_counter": "nvml_used", "peak_mem_scope": "device"})
    assert I.main(["--presets", "ws", "--out", str(tmp_path / "rep")]) == 0
    rep = json.loads((tmp_path / "rep" / "instrumentation.json").read_text())
    (row,), (pool,) = rep["rows"], rep["pooled"]
    assert row["task"] == "gsm8k" and row["vs_headline"]["identical"] == 5
    assert row["vs_headline"]["latency_overhead"]["delta"] == pytest.approx(0.02)
    assert pool["requests"] == 5 and pool["prefill"]["share"] == pytest.approx(0.1 / 1.02)
    assert pool["prefill"]["decode_tokens_per_s"] == pytest.approx(10 / 0.92)
    assert pool["memory"]["max_gib"] == 3.0


def test_gpu_devfreq_found_on_both_l4t_layouts(tmp_path, monkeypatch):
    """L4T 36 moved the GPU's devfreq node under bus@0 (orin); envrecord finds either layout."""
    from dlmeval import envrecord

    new = tmp_path / "platform" / "bus@0" / "17000000.gpu" / "devfreq" / "17000000.gpu"
    new.mkdir(parents=True)
    (new / "cur_freq").write_text("918000000\n")
    pats = (str(tmp_path / "platform" / "*17000000*" / "devfreq" / "17000000*"),
            str(tmp_path / "platform" / "*" / "*17000000*" / "devfreq" / "17000000*"))
    monkeypatch.setattr(envrecord, "GPU_DEVFREQ", pats)
    assert envrecord._gpu_devfreq() == str(new)
    monkeypatch.setattr(envrecord, "GPU_DEVFREQ", (str(tmp_path / "none"),))
    assert envrecord._gpu_devfreq() is None
