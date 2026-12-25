"""dlmeval.profile (weight-free, CPU): range backends, model hooks, commit tracking, sync counting,
nsys SQLite parsing on a synthetic export, and the analysis arithmetic."""

import pathlib
import json
import sqlite3

import pytest

torch = pytest.importorskip("torch")

from dlmeval.profile import analyze  # noqa: E402
from dlmeval.profile import counter  # noqa: E402
from dlmeval.profile import hooks  # noqa: E402
from dlmeval.profile import kernel_classes  # noqa: E402
from dlmeval.profile import nsys_parse  # noqa: E402
from dlmeval.profile import ranges  # noqa: E402


@pytest.fixture(autouse=True)
def _reset():
    yield
    ranges.set_backend("off")
    ranges.LOG.clear()


def test_off_backend_is_a_noop_and_log_records_nesting():
    ranges.set_backend("off")
    with ranges.range("a", x=1):
        pass
    assert ranges.LOG == []
    ranges.set_backend("log")
    with ranges.range("outer"):
        with ranges.range("inner", k="v"):
            pass
    names = [(n, a, d) for n, a, _, _, d in ranges.LOG]
    assert names == [("inner", {"k": "v"}, 1), ("outer", {}, 0)]
    assert all(t1 >= t0 for _, _, t0, t1, _ in ranges.LOG)


def test_message_roundtrip():
    assert ranges.parse(ranges.message("fwd", {"i": 3, "k": "full"})) == ("fwd", {"i": "3", "k": "full"})
    assert ranges.parse("PROFILE") == ("PROFILE", {})


class Tiny(torch.nn.Module):
    """A model whose forward takes input_ids and an optional `past` length, with a head submodule."""

    def __init__(self):
        super().__init__()
        self.body = torch.nn.Linear(4, 4)
        self.lm_head = torch.nn.Linear(4, 8)

    def forward(self, input_ids, past_key_values=None, position_ids=None):
        h = self.body(torch.ones(input_ids.shape[-1], 4))
        return self.lm_head(h)


def _spec(**kw):
    return hooks.ProfileSpec(classify=lambda c: "prefill" if c.kwargs.get("prefill") else "step", mask_id=9,
                             modules={"lm_head": "lm_head"}, block_size=4, block_origin="prompt", **kw)


def test_hooks_ranges_kinds_and_uninstall():
    m = Tiny()
    ranges.set_backend("log")
    spec = hooks.ProfileSpec(classify=lambda c: "step", mask_id=9, modules={"lm_head": "lm_head"})
    un = hooks.install(m, spec)
    hooks.new_request()
    m(torch.tensor([[1, 2, 9]]))
    m.forward(torch.tensor([[1, 2, 3]]))  # remote generate style self.forward(...)
    log = [(n, a) for n, a, *_ in ranges.LOG]
    assert [n for n, _ in log] == ["lm_head", "fwd", "lm_head", "fwd"]
    assert [a["i"] for n, a in log if n == "fwd"] == [0, 1] and log[1][1]["k"] == "step"
    un()
    ranges.LOG.clear()
    m(torch.tensor([[1]]))
    assert ranges.LOG == [] and "forward" not in m.__dict__


def test_recorder_tracks_committed_tokens_and_blocks():
    """prompt [5 6] + block of 4 masks at 2..5: step 0 sees 4 masks and commits 2, step 1 commits the last 2
    (observed by nobody after it: credited at request end), and a block-append seed is credited to the commit."""
    spec = _spec()
    rec = hooks.Recorder(spec)
    rec.begin_request("r", prompt_len=2)
    rec.on_forward("step", 4, 2, [2, 3, 4, 5], [9, 9, 9, 9])
    rec.on_forward("step", 4, 2, [2, 3, 4, 5], [7, 7, 9, 9])
    rec.on_forward("commit", 4, 2, [2, 3, 4, 5], [7, 7, 8, 8])
    rec.on_forward("step", 4, 6, [6, 7, 8, 9], [3, 9, 9, 9])  # 6 = seed token from the commit
    rec.end_request(generated=8)  # positions 2..9 all decoded
    f = rec.forwards
    assert [x["committed"] for x in f] == [2, 2, 1, 3]
    assert [x["masked_in"] for x in f] == [4, 2, 0, 3]
    assert [x["block_start"] for x in f] == [2, 2, 2, 6]
    assert [x["is_step"] for x in f] == [True, True, False, True]


def test_sync_counter_counts_item_and_d2h_only_on_device_tensors(monkeypatch):
    c = counter.SyncCounter()
    with c:
        t = torch.ones(3)
        t.sum().item()  # CPU: not a sync
    assert c.take()["total"] == 0
    # classification of device ops, checked on meta tensors standing in for a device
    meta = torch.empty(3, device="meta")
    assert counter.classify(torch.ops.aten._local_scalar_dense.default, (meta,), {}) == "item"
    assert counter.classify(torch.ops.aten._to_copy.default, (meta,), {"device": torch.device("cpu")}) == "d2h"
    assert counter.classify(torch.ops.aten.nonzero.default, (meta,), {}) == "shape"
    assert counter.classify(torch.ops.aten.add.Tensor, (meta, meta), {}) is None
    with c.paused():
        pass


def test_kernel_classes():
    assert kernel_classes.classify("void pytorch_flash::flash_fwd_kernel<...>") == "attention"
    assert kernel_classes.classify("sm89_xmma_gemm_bf16bf16_bf16f32_f32_tn_n") == "gemm"
    assert kernel_classes.classify("ampere_sgemm_64x32_sliced1x4_nn") == "gemm"
    assert kernel_classes.classify("fused_NT_matmul1_add_kernel") == "gemm"
    assert kernel_classes.classify("void at::native::(anonymous namespace)::CatArrayBatchedCopy<...>") == "copy"
    assert kernel_classes.classify("softmax_warp_forward") == "other"


def _fake_nsys(path):
    """Two requests' worth of NVTX ranges, kernels and a sync in the nsys export schema (ns timestamps)."""
    c = sqlite3.connect(path)
    c.executescript("""
    create table StringIds(id integer primary key, value text);
    create table NVTX_EVENTS(start int, end int, eventType int, text text, textId int, globalTid int);
    create table CUPTI_ACTIVITY_KIND_RUNTIME(start int, end int, correlationId int, nameId int, globalTid int);
    create table CUPTI_ACTIVITY_KIND_KERNEL(start int, end int, correlationId int, demangledName int, shortName int);
    create table CUPTI_ACTIVITY_KIND_MEMCPY(start int, end int, correlationId int, copyKind int);
    create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(start int, end int, syncType int);
    """)
    c.executemany("insert into StringIds values (?, ?)", [(1, "sm89_xmma_gemm"), (2, "flash_fwd_kernel"),
                                                          (3, "softmax_warp_forward"), (4, "CatArrayBatchedCopy"),
                                                          (10, "cuLaunchKernel"), (11, "cudaFree_v3020")])
    ms = 1_000_000
    nv = [(0, 100 * ms, "PROFILE"), (0, 50 * ms, "req|id=0"),
          (1 * ms, 20 * ms, "fwd|i=0,k=step,rows=4,past=2"), (15 * ms, 19 * ms, "lm_head"),
          (25 * ms, 45 * ms, "fwd|i=1,k=commit,rows=4,past=2")]
    c.executemany("insert into NVTX_EVENTS values (?, ?, 59, ?, null, 7)", nv)
    kernels = [  # (launch, start, end, name id)
        (2 * ms, 3 * ms, 8 * ms, 1), (3 * ms, 8 * ms, 10 * ms, 2), (4 * ms, 10 * ms, 11 * ms, 4),
        (16 * ms, 16 * ms, 18 * ms, 1),   # lm_head gemm
        (21 * ms, 21 * ms, 22 * ms, 3),   # policy softmax (window 0, after fwd 0)
        (26 * ms, 26 * ms, 40 * ms, 1)]   # commit forward
    for k, (lt, s, e, nid) in enumerate(kernels):
        c.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, ?, 10, 7)", (lt, lt + 1000, k))
        c.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, ?, ?, ?)", (s, e, k, nid, nid))
    c.execute("insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values (?, ?, 1)", (22 * ms, 23 * ms))
    # a blocking free after forward 0's last launch (the per-call input tensor's cudaFree)
    c.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, 50, 11, 7)", (17 * ms, 18 * ms))
    c.commit()
    c.close()


def test_nsys_windows_attribute_by_launch_and_clip_busy(tmp_path):
    p = tmp_path / "t.sqlite"
    _fake_nsys(str(p))
    w = nsys_parse.windows(str(p))
    assert len(w["requests"]) == 1 and w["requests"][0]["setup_ms"] == pytest.approx(1.0)
    w0, w1 = w["windows"]
    assert (w0["kind"], w0["wall_ms"], w1["wall_ms"]) == ("step", pytest.approx(24.0), pytest.approx(25.0))
    assert w0["forward.gemm"] == pytest.approx(5.0) and w0["forward.attention"] == pytest.approx(2.0)
    assert w0["forward.copy"] == pytest.approx(1.0) and w0["lm_head.gemm"] == pytest.approx(2.0)
    assert w0["policy.other"] == pytest.approx(1.0) and w0["syncs"] == 1
    assert w0["gpu_busy_ms"] == pytest.approx(8 + 2 + 1)  # [3,11] + [16,18] + [21,22]
    assert w0["exposed_host_ms"] == pytest.approx(24 - 11)
    assert w1["gpu_busy_ms"] == pytest.approx(14.0)
    # forward 0 [1, 20]: GPU busy [3, 11] + [16, 18] -> 9 ms idle; policy segment [20, 25]: [21, 22] -> 4 ms idle
    assert w0["fwd_idle_ms"] == pytest.approx(9.0) and w0["policy_idle_ms"] == pytest.approx(4.0)
    assert w0["fwd_gpu_span_ms"] == pytest.approx(15.0) and w0["fwd_gpu_busy_ms"] == pytest.approx(10.0)


def test_nsys_lm_head_range_after_the_forward_is_lm_head_not_policy(tmp_path):
    """TVM's Engine.logits (get_logits) runs after the fwd range closes; it still counts as lm_head."""
    p = tmp_path / "t.sqlite"
    _fake_nsys(str(p))
    c, ms = sqlite3.connect(str(p)), 1_000_000
    c.execute("insert into NVTX_EVENTS values (?, ?, 59, 'lm_head', null, 7)", (46 * ms, 48 * ms))
    c.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, 99, 0, 7)", (47 * ms, 47 * ms + 1000))
    c.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, 99, 1, 1)", (47 * ms, 48 * ms))
    c.commit()
    c.close()
    w1 = nsys_parse.windows(str(p))["windows"][1]
    assert w1["lm_head.gemm"] == pytest.approx(1.0) and "policy.gemm" not in w1


def test_hooks_wrap_sdpa_as_attn_core_and_restore_it():
    import torch.nn.functional as F  # noqa: N812

    orig = F.scaled_dot_product_attention
    ranges.set_backend("log")
    un = hooks.install(Tiny(), hooks.ProfileSpec(classify=lambda c: "step", mask_id=9))
    q = torch.zeros(1, 1, 2, 4)
    F.scaled_dot_product_attention(q, q, q)
    assert [n for n, *_ in ranges.LOG] == ["attn_core"]
    un()
    assert F.scaled_dot_product_attention is orig
    un2 = hooks.install(Tiny(), hooks.ProfileSpec(classify=lambda c: "step", mask_id=9), skip=("attn_core",))
    assert F.scaled_dot_product_attention is orig
    un2()


def test_port_method_attn_core_suppresses_the_inner_sdpa_range():
    """LLaDA: the range comes from the block's method (outside its compiled SDPA), once per call."""
    import torch.nn.functional as F  # noqa: N812

    class Blk(torch.nn.Module):
        def core(self, q):
            return F.scaled_dot_product_attention(q, q, q)

        def forward(self, q):
            return self.core(q)

    class Top(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blk = Blk()

        def forward(self, q):
            return self.blk(q)

    m = Top()
    ranges.set_backend("log")
    spec = hooks.ProfileSpec(classify=lambda c: "step", mask_id=9,
                             methods={"blk": [("forward", "attn"), ("core", "attn_core")]})
    un = hooks.install(m, spec)
    assert "core" in m.blk.__dict__ and "forward" in m.blk.__dict__  # both methods of one glob wrapped
    m.blk.core(torch.zeros(1, 1, 2, 4))
    assert [(n, d) for n, _a, _s, _e, d in ranges.LOG] == [("attn_core", 0)]  # one range, not two
    un()
    assert "core" not in m.blk.__dict__


def test_nsys_kernels_inside_attn_core_are_attention(tmp_path):
    """HF eager / masked SDPA: the core's matmuls are attention, not gemm."""
    p = tmp_path / "t.sqlite"
    _fake_nsys(str(p))
    c, ms = sqlite3.connect(str(p)), 1_000_000
    c.execute("insert into NVTX_EVENTS values (?, ?, 59, 'attn_core', null, 7)", (int(1.5 * ms), int(2.5 * ms)))
    c.commit()
    c.close()
    w0 = nsys_parse.windows(str(p))["windows"][0]
    assert w0["attn.attention"] == pytest.approx(5.0)  # the gemm launched at 2 ms
    assert "forward.gemm" not in w0 and w0["lm_head.gemm"] == pytest.approx(2.0)
    assert w0["forward.attention"] == pytest.approx(2.0)  # the flash kernel outside the core keeps its class


def test_analyze_end_to_end_on_a_synthetic_config(tmp_path):
    cfg = tmp_path / "m_cfg"
    for kind in ("untraced", "traced", "count"):
        d = cfg / kind
        d.mkdir(parents=True)
        lat = {"untraced": 0.040, "traced": 0.050, "count": 0.2}[kind]
        (d / "profile_requests.jsonl").write_text(json.dumps(
            {"request_id": "0", "latency_s": lat, "prompt_tokens": 2, "generated_tokens": 4,
             "backend_metrics": {"out_sha": "abc"}}) + "\n")
        (d / "profile_summary_extra.json").write_text(json.dumps(
            {"device": "cuda:0", "profile": {"model": "m", "backend": "hf", "task": "gsm8k", "max_new_tokens": 256,
                                             "args": ["mode=x"]}}))
    _fake_nsys(str(cfg / "traced" / "trace.sqlite"))
    (cfg / "count" / "forwards.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"request_id": "0", "i": 0, "kind": "step", "block_start": 2, "committed": 4, "masked_in": 4, "syncs": {"total": 2}},
        {"request_id": "0", "i": 1, "kind": "commit", "block_start": 2, "committed": 1, "masked_in": 0, "syncs": {"total": 0}},
    ]) + "\n")
    r = analyze.analyze_config(cfg, "ws")
    assert r["checks"]["token_mismatch"] == [] and r["checks"]["forward_mismatch"] == []
    (s,) = r["steps"]
    assert s["committed"] == 4 and s["syncs_count"] == 2 and s["inflation"] == pytest.approx(1.25)
    scaled = sum(s[f"{p}_scaled_ms"] for p in analyze.PARTS if p != "exposed_host")
    assert scaled + s["exposed_host_ms"] == pytest.approx(s["wall_ms"])
    (b,) = r["blocks"]
    assert b["steps"] == 1 and b["commit_ms"] == pytest.approx(25.0)
    (q,) = r["requests"]
    assert q["unattributed_ms"] == pytest.approx(0.0) and q["prefill_ms"] == 0.0
    sh = analyze.shares(r["steps"])
    assert sum(sh[0][f"{p}_share"] for p in analyze.PARTS) == pytest.approx(1.0)
    assert "<svg" in analyze.svg(sh, "t")


def _call(past=0, **kw):
    return hooks.Call((torch.zeros(1, 4, dtype=torch.long),), kw, past)


def test_port_forward_classifiers():
    from dlmeval.models.fast_dllm_v2 import profile as fd
    from dlmeval.models.nemotron_diffusion import profile as nm
    from dlmeval.models.sdar import profile as sd

    assert fd._classify(_call(0, update_past_key_values=True)) == "prefill"
    assert fd._classify(_call(64, update_past_key_values=True)) == "commit"
    assert fd._classify(_call(64, use_block_cache=True, replace_position=8)) == "partial"
    assert fd._start(_call(64, replace_position=8)) == 72
    assert fd._classify(_call(64, use_block_cache=True)) == "full"
    assert nm._classify(_call(0, use_cache=True)) == "prefill"
    assert nm._classify(_call(40, use_cache=True)) == "commit" and nm._classify(_call(40, use_cache=False)) == "step"
    sdc = sd._classifier(4)  # block_length 4
    assert sdc(_call(0, store_kv=True)) == "prefill" and sdc(_call(8, store_kv=True)) == "commit"
    assert sdc(_call(8, store_kv=False)) == "step"
    # merge_commit: the commit of block k folded into block k+1's first step (8 rows)
    assert sdc(hooks.Call((torch.zeros(1, 8, dtype=torch.long),), {"store_kv": True}, 8)) == "merged"


def test_traced_child_gets_absolute_paths():
    from dlmeval.profile.run import _absolute_paths

    out = _absolute_paths(["m", "--out", "results/x", "--artifact-dir=artifacts/a", "--n", "2"])
    assert pathlib.Path(out[2]).is_absolute() and out[3].startswith("--artifact-dir=/") and out[4:] == ["--n", "2"]


def test_nsys_traced_marks_export_done(tmp_path, monkeypatch):
    """The CUDA traced kind writes export.done, which steps._kind_done reads (else it is retraced every run)."""
    from types import SimpleNamespace

    from dlmeval import steps
    from dlmeval.profile import run

    calls = []
    monkeypatch.setattr(run.subprocess, "run", lambda cmd, **kw: calls.append(cmd[1]))
    monkeypatch.setattr(run.os, "remove", lambda p: None)
    args = SimpleNamespace(out=str(tmp_path), device="cuda:0", keep_report=False, n=2, trace_split=0)
    run.traced(args, ["m", "--out", str(tmp_path)])
    assert calls == ["profile", "export"] and steps._kind_done(tmp_path, "traced")


def test_hooks_skip_leaves_out_named_subranges():
    m = Tiny()
    ranges.set_backend("log")
    spec = hooks.ProfileSpec(classify=lambda c: "step", mask_id=9, modules={"lm_head": "lm_head", "body": "attn"})
    un = hooks.install(m, spec, skip=("attn",))
    hooks.new_request()
    m(torch.tensor([[1, 2, 9]]))
    assert [n for n, *_ in ranges.LOG] == ["lm_head", "fwd"]
    un()
    ranges.LOG.clear()


def test_attn_ranges_off_by_default_on_metal_only():
    import argparse

    from dlmeval.profile import run

    a = lambda dev, mode="auto": argparse.Namespace(device=dev, attn_ranges=mode)  # noqa: E731
    assert run._skip_ranges(a("cuda:0")) == ()
    assert run._skip_ranges(a("mps")) == ("attn", "attn_core") and run._skip_ranges(a("metal:0")) == ("attn", "attn_core")
    assert run._skip_ranges(a("mps", "on")) == () and run._skip_ranges(a("cuda:0", "off")) == ("attn", "attn_core")


def test_metal_attn_range_is_the_attention_part():
    w = {"attn.other": 3.0, "forward.other": 5.0, "forward.copy": 1.0}
    assert analyze._parts(w)["attention"] == 0.0 and analyze._parts(w)["other"] == 8.0
    p = analyze._parts(w, metal=True)
    assert p["attention"] == 3.0 and p["other"] == 5.0 and p["kv_copy"] == 1.0


def test_analyze_flags_requests_missing_from_a_truncated_trace(tmp_path):
    cfg = tmp_path / "m_cfg"
    for kind in ("untraced", "traced", "count"):
        d = cfg / kind
        d.mkdir(parents=True)
        (d / "profile_requests.jsonl").write_text("".join(json.dumps(
            {"request_id": rid, "latency_s": 0.05, "prompt_tokens": 2, "generated_tokens": 4,
             "backend_metrics": {"out_sha": "abc"}}) + "\n" for rid in ("0", "1")))
        (d / "profile_summary_extra.json").write_text(json.dumps(
            {"device": "cuda:0", "profile": {"model": "m", "backend": "hf", "task": "gsm8k", "max_new_tokens": 256}}))
    _fake_nsys(str(cfg / "traced" / "trace.sqlite"))  # holds request "0" only
    (cfg / "count" / "forwards.jsonl").write_text(json.dumps(
        {"request_id": "0", "i": 0, "kind": "step", "block_start": 2, "committed": 4, "masked_in": 4, "syncs": {"total": 2}}) + "\n")
    r = analyze.analyze_config(cfg, "ws")
    assert {m["kind"] for m in r["checks"]["request_mismatch"]} == {"untraced", "count", "traced"}
    assert all(m["missing"] == ["1"] for m in r["checks"]["request_mismatch"])


def test_long_prompts_pad_with_whole_shots_to_the_target(monkeypatch):
    from dlmeval.profile import run

    class R:  # one token per character, chat template = identity
        CHAT_TEMPLATE_KWARGS = {}

        def load(self):
            pass

        def with_system(self, msgs):
            return msgs

        def prompt_ids(self, p):
            return list(p)

        class tokenizer:  # noqa: N801
            @staticmethod
            def apply_chat_template(msgs, **kw):
                return msgs[0]["content"]

    shots = [f"<shot{i:03d}>" for i in range(200)]  # 9 tokens each
    monkeypatch.setattr(run, "train_shots", lambda task: shots)
    p0, p1 = run.long_prompts(R(), ["Q0", "Q1"], "gsm8k", 100)
    assert 100 <= len(p0) < 100 + 9 and p0.endswith("Q0") and p0.startswith("<shot000>")
    assert p1.startswith("<shot064>")  # a different run of shots per test doc


def test_tvm_generated_attention_kernels_are_attention():
    # the unfused whole-prompt attention of the callback artifact
    for name in ("fused_matmul_multiply8_add3_kernel", "fused_matmul1_cast5_kernel", "softmax_kernel"):
        assert kernel_classes.classify(name) == "attention", name
    # cuBLAS / torch kernels keep their classes
    assert kernel_classes.classify("ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn") == "gemm"
    assert kernel_classes.classify("void at::native::(anonymous namespace)::cunn_SoftMaxForward<4>") == "other"
    assert kernel_classes.classify("fused_add_rms_norm_kernel") == "elementwise"  # named, not unclassified


def test_prefill_column_names_tvm_prefill_paths():
    p = analyze._prefill
    assert p({"backend": "hf", "args": []}, {}) == ""
    assert p({"backend": "tvm", "args": []}, {}) == "whole"
    assert p({"backend": "tvm", "args": ["chunked_prefill=True"]}, {"generation_config": {"block_size": 32}}) == "chunk32"
    assert p({"backend": "tvm", "args": ["chunked_prefill=True", "prefill_chunk=256"]}, {}) == "chunk256"
    assert p({"backend": "tvm", "args": []}, {"prefill_chunk": 1024}) == "chunk1024"


def test_request_range_keeps_global_ids():
    from dlmeval.profile import run

    assert list(run._request_range(None, 3)) == [0, 1, 2]
    assert list(run._request_range("1:2", 3)) == [1]
    assert list(run._request_range("2:9", 3)) == [2]
    assert list(run._request_range(":2", 3)) == [0, 1]


def test_trace_split_records_parts_and_merges_them(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dlmeval.profile import run
    from dlmeval.profile import xctrace_parse

    calls = []

    def fake_xctrace(child, env, out, keep):
        a, b = map(int, child[child.index("--requests") + 1].split(":"))
        calls.append((child[child.index("--kind-dir") + 1], a, b))
        ids = range(a, min(b, 5))
        (out / "profile_requests.jsonl").write_text("".join(json.dumps({"request_id": str(i)}) + "\n" for i in ids))
        (out / "profile_summary_extra.json").write_text(json.dumps({"profile": {"n": len(ids)}}))
        (out / "gpu.xml").write_text("big")
        out.joinpath("ids").write_text(",".join(map(str, ids)))

    def fake_windows(part):
        ids = part.joinpath("ids").read_text().split(",")
        return {"windows": [{"request_id": i, "i": 0} for i in ids], "requests": [{"request_id": i} for i in ids],
                "unclassified": []}

    monkeypatch.setattr(run, "_xctrace", fake_xctrace)
    monkeypatch.setattr(xctrace_parse, "windows", fake_windows)
    out = tmp_path / "traced"
    out.mkdir()
    args = SimpleNamespace(n=5, trace_split=2, keep_report=False)
    run._xctrace_split(args, ["py", "--inner"], {}, out)
    assert calls == [("traced/part0", 0, 2), ("traced/part1", 2, 4), ("traced/part2", 4, 6)]
    merged = json.loads((out / "windows.json").read_text())
    assert [r["request_id"] for r in merged["requests"]] == ["0", "1", "2", "3", "4"]
    assert len((out / "profile_requests.jsonl").read_text().splitlines()) == 5
    extra = json.loads((out / "profile_summary_extra.json").read_text())["profile"]
    assert extra["n"] == 5 and extra["trace_parts"] == ["part0", "part1", "part2"]
    assert (out / "export.done").exists() and not list(out.glob("part*/*.xml"))
    # resumable: parsed parts are not recorded again
    calls.clear()
    run._xctrace_split(args, ["py", "--inner"], {}, out)
    assert calls == []


def test_drop_ktrace_removes_only_recent_leftovers(tmp_path, monkeypatch):
    import os
    import time

    from dlmeval.profile import run

    monkeypatch.setattr(run.tempfile, "gettempdir", lambda: str(tmp_path))
    old, new, other = tmp_path / "instruments1.ktrace", tmp_path / "instruments2.ktrace", tmp_path / "keep.ktrace"
    for f in (old, new, other):
        f.write_text("x")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    run._drop_ktrace(time.time())
    assert old.exists() and not new.exists() and other.exists()


def test_nsys_counts_graph_captures_and_launches_per_request(tmp_path):
    p = tmp_path / "t.sqlite"
    _fake_nsys(str(p))
    c = sqlite3.connect(str(p))
    ms = 1_000_000
    c.executemany("insert into StringIds values (?, ?)", [(20, "cudaStreamBeginCapture_v10000"),
                                                          (21, "cudaGraphLaunch_v10000")])
    for t, nid in ((5 * ms, 20), (6 * ms, 21), (30 * ms, 21), (60 * ms, 21)):  # the last is after the request
        c.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, ?, ?, 7)", (t, t + 1000, 900 + t, nid))
    c.commit()
    c.close()
    (r,) = nsys_parse.windows(str(p))["requests"]
    assert r["graph_captures"] == 1 and r["graph_launches"] == 2


def test_nsys_host_split_per_forward(tmp_path):
    """fwd 0 [1, 20] ms launches at 2, 3, 4 and 16 (lm_head) ms, then a cudaFree blocks 17-18 ms; its kernels
    run 3-8, 8-10, 10-11, 16-18 ms, so the only GPU gap is 11 -> 16 ms (one large gap)."""
    p = tmp_path / "t.sqlite"
    _fake_nsys(str(p))
    w0, w1 = nsys_parse.windows(str(p))["windows"]
    assert w0["fwd_launches"] == 4 and w0["fwd_launch_ms"] == pytest.approx(15.001)
    assert w0["fwd_tail_wait_ms"] == pytest.approx(1.0)
    assert w0["fwd_gpu_gaps_ms"] == pytest.approx(5.0) and w0["fwd_gpu_gaps_large_ms"] == pytest.approx(5.0)
    assert w0["fwd_gpu_gaps_small_ms"] == 0.0
    assert w1["fwd_launches"] == 1 and w1["fwd_tail_wait_ms"] == 0.0 and w1["fwd_gpu_gaps_ms"] == 0.0


def test_host_split_small_gaps_and_api_classes():
    us = 1000
    gpu = [(0, 0, 10 * us, "k", "kernel"), (1, 15 * us, 20 * us, "k", "kernel"), (2, 60 * us, 70 * us, "k", "kernel"),
           (3, 70 * us, 71 * us, "m", "memcpy")]  # a memcpy is not a kernel: no gap accounting
    api = [(0, 1 * us, "launch"), (1, 2 * us, "launch"), (2, 3 * us, "launch"), (80 * us, 90 * us, "wait")]
    h = nsys_parse.host_split(api, gpu, 0, 100 * us)
    assert h["fwd_gpu_gaps_small_ms"] == pytest.approx(0.005) and h["fwd_gpu_gaps_large_ms"] == pytest.approx(0.040)
    assert h["fwd_tail_wait_ms"] == pytest.approx(0.010) and h["fwd_launch_ms"] == pytest.approx(0.003)
    c = nsys_parse.api_class
    assert c("cuLaunchKernelEx") == c("cudaLaunchKernel_v7000") == c("cudaGraphLaunch_v10000") == "launch"
    assert c("cudaFree_v3020") == c("cudaStreamSynchronize_v3020") == c("cudaMemcpy_v3020") == "wait"
    assert c("cudaMemcpyAsync_v3020") is None and c("cudaMalloc_v3020") is None


def _fake_config(cfg):
    """A minimal untraced/traced/count config dir for analyze_config (one request, two forwards)."""
    for kind in ("untraced", "traced", "count"):
        d = cfg / kind
        d.mkdir(parents=True)
        (d / "profile_requests.jsonl").write_text(json.dumps(
            {"request_id": "0", "latency_s": 0.05, "prompt_tokens": 2, "generated_tokens": 4,
             "backend_metrics": {"out_sha": "abc"}}) + "\n")
        (d / "profile_summary_extra.json").write_text(json.dumps(
            {"device": "cuda:0", "profile": {"model": "m", "backend": "tvm", "task": "gsm8k", "max_new_tokens": 256}}))
    _fake_nsys(str(cfg / "traced" / "trace.sqlite"))
    (cfg / "count" / "forwards.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"request_id": "0", "i": 0, "kind": "step", "block_start": 2, "committed": 4, "masked_in": 4, "syncs": {"total": 2}},
        {"request_id": "0", "i": 1, "kind": "commit", "block_start": 2, "committed": 1, "masked_in": 0, "syncs": {"total": 0}},
    ]) + "\n")


def test_analyze_writes_host_split_for_every_forward_kind(tmp_path):
    cfg = tmp_path / "m_cfg"
    _fake_config(cfg)
    r = analyze.analyze_config(cfg, "ws")
    (s,) = r["steps"]
    assert s["fwd_tail_wait_ms"] == pytest.approx(1.0)
    rows = analyze.host_split(r["host_rows"])
    assert {x["kind"] for x in rows} == {"step", "commit"}
    step = next(x for x in rows if x["kind"] == "step")
    assert step["n"] == 1 and step["fwd_launches"] == 4 and step["fwd_tail_wait_ms"] == pytest.approx(1.0)


def test_designs_sharing_a_run_dir_name_stay_apart(tmp_path):
    """Two matrix configs (e.g. callback and in-graph, which differ only in --artifact-dir) have the
    same run dir name (tvm_gsm8k_256); shares and host_split must not pool them."""
    rows, steps = [], []
    for name in ("fast_dllm_v2_tvm", "fast_dllm_v2_tvm_ingraph"):
        cfg = tmp_path / name / "tvm_gsm8k_256"
        _fake_config(cfg)
        r = analyze.analyze_config(cfg, "ws")
        rows += r["host_rows"]
        steps += r["steps"]
    split = analyze.host_split(rows)
    assert sorted({(x["name"], x["kind"]) for x in split}) == [
        ("fast_dllm_v2_tvm", "commit"), ("fast_dllm_v2_tvm", "step"),
        ("fast_dllm_v2_tvm_ingraph", "commit"), ("fast_dllm_v2_tvm_ingraph", "step")]
    assert all(x["n"] == 1 for x in split)
    assert sorted(x["name"] for x in analyze.shares(steps)) == ["fast_dllm_v2_tvm", "fast_dllm_v2_tvm_ingraph"]


def test_metal_counter_deltas_are_attributed_per_forward():
    from dlmeval.profile import metal_counters

    state = {"dispatches": 0, "free_syncs": 0, "flushes": 0}
    counter = metal_counters.MetalCounter(0, getter=lambda dev: dict(state))
    assert counter.available
    rec = hooks.Recorder(_spec(), None, {"metal": counter})
    rec.begin_request("r", prompt_len=2)
    state["dispatches"] += 5  # setup before the first forward: not attributed
    rec.on_forward("step", 4, 2, [2, 3, 4, 5], [9, 9, 9, 9])
    state["dispatches"] += 30
    state["free_syncs"] += 1
    rec.on_forward("step", 4, 2, [2, 3, 4, 5], [7, 9, 9, 9])
    state["dispatches"] += 20
    state["flushes"] += 2
    rec.end_request(generated=4)
    m0, m1 = (f["metal"] for f in rec.forwards)
    assert m0 == {"dispatches": 30, "free_syncs": 1, "flushes": 0}
    assert m1 == {"dispatches": 20, "free_syncs": 0, "flushes": 2}
    # a runtime without Metal counters (CUDA / CPU builds): no snapshot, empty deltas
    assert metal_counters.delta(None, {"dispatches": 1}) == {} and metal_counters.delta({}, None) == {}


def test_union_clipped_bisect_matches_full_scan():
    import random

    rnd = random.Random(0)
    iv = [(s, s + rnd.randint(1, 50)) for s in (rnd.randint(0, 1000) for _ in range(300))]
    fast = nsys_parse._Intervals(iv)
    for lo, hi in [(0, 1000), (100, 140), (990, 2000), (500, 501), (-10, 5)]:
        assert nsys_parse._union_clipped(fast, lo, hi) == nsys_parse._union_clipped(sorted(iv), lo, hi)


def test_library_classes_follow_the_module_call_order():
    """K1 runs projections and the LM head in cuBLAS: the bare map cannot name them, so the forward's
    library GEMM kernels, by GPU start (graph-node kernels share one launch time), are the module's
    library calls in order; a split-K reduce follows its GEMM."""
    import pytest

    from dlmeval.build.kernel_map import kernel_key

    bare = {kernel_key("fused_rms_norm_kernel"): "other", kernel_key("cast13_kernel"): "other"}
    g = "void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x64_64x3_nn_align8>(T1::Params)"
    head = "void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x64_64x3_nn_align8>(T1::Params)"
    red = "void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, float>"
    ks = [(0, 10, 20, g, "kernel"), (0, 50, 90, head, "kernel"), (0, 30, 40, "fused_rms_norm_kernel", "kernel"),
          (0, 95, 96, "cast13_kernel", "kernel"), (0, 21, 29, g, "kernel"), (0, 91, 94, red, "kernel"),
          (0, 97, 98, "at::native::CatArrayBatchedCopy", "kernel")]
    calls = {"block": ["gemm", "gemm", "lm_head"], "prefill": ["gemm", "gemm", "lm_head"], "x": ["gemm"]}
    assert nsys_parse.library_classes(ks, bare, calls, "t") == {0: "gemm", 4: "gemm", 1: "lm_head", 5: "lm_head"}
    with pytest.raises(SystemExit):  # 3 library GEMMs, but no 3-call sequence
        nsys_parse.library_classes(ks, bare, {"block": ["gemm", "lm_head"]}, "t")
    with pytest.raises(SystemExit):  # two different 3-call sequences
        nsys_parse.library_classes(ks, bare, {**calls, "y": ["lm_head", "gemm", "gemm"]}, "t")
    with pytest.raises(SystemExit):  # an artifact without library_calls.json
        nsys_parse.library_classes(ks, bare, None, "t")
    assert nsys_parse.library_classes(ks[2:4], bare, None, "t") == {}  # no library kernels


def test_lm_ratio_uses_best_width_and_never_exceeds_one():
    from dlmeval.profile.bounds import lm_ratio

    # orin-like: one row slower than the full width, 12 rows fastest
    t = {"m": {"1": 17.0, "4": 9.4, "12": 8.7, "16": 9.0, "32": 11.0}}
    assert lm_ratio(t, "m", 1, 32) == 8.7 / 11.0  # pad 1 masked row up to the best width
    assert lm_ratio(t, "m", 1, 4) == 1.0  # nothing in [1, 4] beats 4 rows: no saving, not negative
    assert lm_ratio(t, "m", 16, 32) == 9.0 / 11.0
    assert lm_ratio(t, "m", 0, 32) == 0.0
    assert lm_ratio(t, "m", 3, 32) == 8.7 / 11.0  # unmeasured width: padded to a measured one
    assert lm_ratio(t, "m", 7, 32) == 8.7 / 11.0  # masked 7 of 32: best of {12, 16, 32}
    assert lm_ratio(t, "m", 3, 8) == 1.0  # t(8) interpolated (9.05) beats 4 rows (9.4): no saving
    assert lm_ratio(t, "m", 17, 31) == 1.0  # no measured width in [17, 31]: run at 31 rows
    assert lm_ratio(t, "m", 3, 64) == 3 / 64  # rows beyond the table: linear
    assert lm_ratio(None, "m", 8, 32) == 0.25


# --- ledger and roofline ---

PEAKS = {"bw_GBps": 100.0, "gemm_TFLOPs": 10.0}
QWEN = {"hidden_size": 64, "num_layers": 2, "num_heads": 4, "num_kv_heads": 2, "head_dim": 16,
        "intermediate_size": 128, "vocab_size": 1000}


def _win(**kw):
    from dlmeval.profile.ledger import Window

    base = dict(role="step", wall_ms=10.0, gpu_busy_ms=8.0, committed=2,
                gpu={"gemm": 4.0, "attn_cache": 1.0, "kv_copy": 0.5, "elementwise": 0.5, "lm_head": 1.0,
                     "policy_gpu": 1.0}, fwd_host_share=0.25, lm_read_ratio=0.5)
    base.update(kw)
    return Window(**base)


def test_ledger_window_partitions_wall_into_groups():
    from dlmeval.profile import ledger

    wl = ledger.window(_win())
    g = wl.by_group()
    assert abs(wl.total - 10.0) < 1e-9 and abs(sum(g.values()) - 10.0) < 1e-9
    assert g["B1"] == 0.5  # half the LM head is over ignored rows
    assert g["B2"] == 1.0 + 1.5  # policy GPU + host in the policy segment (2 ms host x 0.75)
    assert g["B3"] == 1.5  # attention + KV copy
    assert abs(g["G"] - (4.0 + 0.5 + 0.5 + 0.5)) < 1e-9  # gemm, elementwise, lm_head_read, host_launch
    assert g["B4"] == g["B5"] == g["floor"] == 0.0


def test_ledger_scales_gpu_cells_to_busy_and_caps_at_wall():
    from dlmeval.profile import ledger

    cells, over = ledger.measured_cells(_win(gpu_busy_ms=4.0))  # overlapping kernels: classes sum to 8
    assert over == 0.0 and abs(sum(cells.values()) - 10.0) < 1e-9
    assert abs(cells["gemm"] - 2.0) < 1e-9 and abs(cells["host_launch"] + cells["host_policy"] - 6.0) < 1e-9
    cells, over = ledger.measured_cells(_win(gpu_busy_ms=12.0))  # the GPU ran past the window
    assert over == 2.0 and abs(sum(cells.values()) - 10.0) < 1e-9
    assert cells["host_launch"] == cells["host_policy"] == 0.0


def test_ledger_replace_window_kv_copy_and_launch_host_go_to_b5():
    from dlmeval.profile import ledger

    g = ledger.window(_win(replace=True)).by_group()
    assert g["B5"] == 0.5 + 0.5  # kv_copy + host_launch (2 ms host x 0.25)
    assert g["B3"] == 1.0  # attention only


def test_ledger_commit_and_no_token_steps_are_all_b4_floor_included():
    from dlmeval.profile import ledger
    from dlmeval.profile import roofline

    fl = roofline.floors(QWEN, PEAKS, rows=4, past=64)
    for w in (_win(role="commit"), _win(committed=0), _win(role="refresh", committed=0)):
        g = ledger.window(w, fl).by_group()
        assert g["B4"] == 10.0 and sum(g.values()) == 10.0


def test_ledger_prefill_is_generic_and_floors_split_off():
    from dlmeval.profile import ledger

    g = ledger.window(_win(role="prefill"), {"gemm": 1.0, "attn_cache": 0.25}).by_group()
    assert g["floor"] == 1.25 and abs(g["G"] - 8.75) < 1e-9
    assert g["B1"] == g["B2"] == g["B3"] == 0.0


def test_ledger_below_floor_is_flagged_and_still_closes():
    from dlmeval.profile import ledger

    wl = ledger.window(_win(), {"gemm": 6.0})
    assert wl.below_floor == ["gemm"] and abs(wl.total - 10.0) < 1e-9
    assert wl.by_group()["floor"] == 4.0
    near = ledger.window(_win(), {"gemm": 4.0 * 1.02})  # within FLOOR_TOL: all floor, not flagged
    assert near.below_floor == [] and near.by_group()["floor"] == 4.0


def test_ledger_lm_head_read_never_below_its_floor_b1_gives_back():
    """m4 stack: the torch-table ratio applied to a head already at the weight-read floor."""
    from dlmeval.profile import ledger

    wl = ledger.window(_win(), {"lm_head_read": 0.8})  # head 1.0 ms, ratio 0.5: read 0.5 < floor 0.8
    c, g = wl.by_cell(), wl.by_group()
    assert wl.below_floor == [] and abs(wl.total - 10.0) < 1e-9
    assert abs(c["lm_head_read"] - 0.8) < 1e-9 and abs(g["B1"] - 0.2) < 1e-9
    wl = ledger.window(_win(), {"lm_head_read": 1.5})  # floor above the whole head: B1 0, flagged
    assert wl.below_floor == ["lm_head_read"] and wl.by_group()["B1"] == 0.0


def test_ledger_attn_cache_below_floor_takes_back_from_kv_copy():
    """HF SDAR at 2k: torch.cat leaves each layer's K/V in L2, so attention beats its DRAM floor."""
    from dlmeval.profile import ledger

    wl = ledger.window(_win(), {"attn_cache": 1.2, "kv_copy": 0.1})  # attn 1.0, kv_copy 0.5
    c = wl.by_cell()
    assert wl.below_floor == [] and abs(wl.total - 10.0) < 1e-9
    assert abs(c["attn_cache"] - 1.2) < 1e-9 and abs(c["kv_copy"] - 0.3) < 1e-9
    wl = ledger.window(_win(), {"attn_cache": 2.0, "kv_copy": 0.1})  # copy can't cover it: flagged
    assert wl.below_floor == ["attn_cache"] and abs(wl.by_cell()["kv_copy"] - 0.1) < 1e-9


def test_ledger_budget_only_gpu_is_unattributed():
    from dlmeval.profile import ledger

    cells, _ = ledger.measured_cells(_win(gpu={}))
    assert cells["unattributed_gpu"] == 8.0 and ledger.window(_win(gpu={})).by_group()["G"] > 8.0


def test_ledger_request_closes_with_setup():
    from dlmeval.profile import ledger

    rl = ledger.request(25.0, [(_win(), None), (_win(role="commit"), None)])
    assert rl.setup_ms == 5.0 and ledger.ok(rl)
    assert abs(sum(rl.by_group().values()) - 25.0) < 1e-9 and rl.by_cell()["setup"] == 5.0
    assert not ledger.ok(ledger.request(15.0, [(_win(), None), (_win(), None)]))  # windows exceed the request


def test_ledger_rejects_unknown_role_and_class():
    import pytest

    from dlmeval.profile import ledger

    with pytest.raises(ValueError):
        ledger.window(_win(role="decode"))
    with pytest.raises(ValueError):
        ledger.window(_win(gpu={"softmax": 1.0}))


def test_roofline_floors_match_hand_computation():
    from dlmeval.profile import roofline

    fl = roofline.floors(QWEN, PEAKS, rows=4, past=60, read_rows=2)
    # one layer's matmuls (in, out): q 64x64, k 64x32, v 64x32, o 64x64, gate/up 64x128, down 128x64
    mm = [(64, 64), (64, 32), (64, 32), (64, 64), (64, 128), (64, 128), (128, 64)]
    nbytes = 2 * sum(2 * (i * o + 4 * (i + o)) for i, o in mm)
    flops = 2 * sum(2 * 4 * i * o for i, o in mm)
    assert abs(fl["gemm"] - max(nbytes / 100e9, flops / 10e12) * 1e3) < 1e-12
    kv = 2 * 64 * 2 * 16 * 2  # K and V of 64 key positions, 2 kv heads x 16, bf16
    qo = 2 * 4 * 4 * 16 * 2
    attn_flops = 4 * 4 * 64 * 4 * 16
    assert abs(fl["attn_cache"] - max(2 * (kv + qo) / 100e9, 2 * attn_flops / 10e12) * 1e3) < 1e-12
    assert abs(fl["kv_copy"] - 2 * (2 * 4 * 2 * 16 * 2) / 100e9 * 1e3) < 1e-12
    lm = max(2 * (1000 * 64 + 2 * (64 + 1000)) / 100e9, 2 * 2 * 64 * 1000 / 10e12) * 1e3
    assert abs(fl["lm_head_read"] - lm) < 1e-12
    assert fl["policy_gpu"] == fl["host_policy"] == fl["elementwise"] == 0.0


def test_roofline_attention_floor_grows_with_past_and_reads_hf_configs():
    from dlmeval.profile import roofline

    a = [roofline.floors(QWEN, PEAKS, rows=4, past=p)["attn_cache"] for p in (0, 64, 512, 4096)]
    assert a == sorted(a) and a[0] > 0
    hf = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
          "intermediate_size": 128, "vocab_size": 1000}
    assert roofline.floors(hf, PEAKS, rows=4, past=60) == roofline.floors(QWEN, PEAKS, rows=4, past=60)
    causal = roofline.floors(QWEN, PEAKS, rows=512, past=0, causal_prefill=True)["attn_cache"]
    assert causal <= roofline.floors(QWEN, PEAKS, rows=512, past=0)["attn_cache"]


def test_lm_read_ratio_matches_bounds():
    from dlmeval.profile.bounds import lm_ratio
    from dlmeval.profile.ledger import lm_read_ratio

    t = {"1": 17.0, "4": 9.4, "12": 8.7, "16": 9.0, "32": 11.0}
    for m, r in ((1, 32), (1, 4), (16, 32), (0, 32), (3, 32), (7, 32), (3, 8), (32, 32)):
        assert lm_read_ratio(t, m, r) == lm_ratio({"x": t}, "x", m, r)


def test_lm_read_ratio_interpolates_unmeasured_rows():
    """LLaDA's windows run 64-398 rows: t(rows) comes from the measured widths around it, not linear."""
    from dlmeval.profile.ledger import lm_read_ratio

    t = {"32": 2.6, "64": 2.8, "128": 3.2, "256": 4.0}
    assert lm_read_ratio(t, 30, 192) == pytest.approx(2.6 / 3.6)  # t(192) between 128 and 256
    assert lm_read_ratio(t, 100, 192) == pytest.approx(3.2 / 3.6)  # padded to 128
    assert lm_read_ratio(t, 140, 192) == pytest.approx(1.0)  # no measured width in [140, 192]
    assert lm_read_ratio(t, 30, 300) == pytest.approx(30 / 300)  # beyond the table: linear


def test_torch_softmax_kernels_are_attention():
    """Only inside the forward: there they are HF eager attention; the policy's softmax stays "other"."""
    from dlmeval.profile.kernel_classes import classify_in

    for name in ("void <unnamed>::softmax_warp_forward<float, float, float, (int)11, (bool)0, (bool)0>",
                 "void at::native::<unnamed>::cunn_SoftMaxForwardReg<float, float, float>"):
        assert classify_in(name, "attn") == classify_in(name, "forward") == "attention"
        assert classify_in(name, "policy") == "other"


def test_analyze_ledger_joins_untraced_budget_with_traced_cells():
    """The ledger takes each window's wall from the untraced stamps and its GPU cells from the trace."""
    from dlmeval.profile import analyze

    ms = 1_000_000
    un = {"0": {"start": 0, "end": 40 * ms, "fwd": {0: (2 * ms, "step"), 1: (20 * ms, "commit")}}}
    tw = {"windows": [
        {"request_id": "0", "i": 0, "kind": "step", "rows": 4, "past": 8, "gpu_busy_ms": 10.0,
         "forward.gemm": 6.0, "forward.attention": 2.0, "forward.elementwise": 1.0, "lm_head.gemm": 1.0,
         "policy.other": 1.0, "fwd_idle_ms": 3.0, "policy_idle_ms": 9.0},
        {"request_id": "0", "i": 1, "kind": "commit", "rows": 4, "past": 12, "gpu_busy_ms": 15.0,
         "forward.gemm": 15.0}]}
    count = {("0", 0): {"committed": 2, "masked_in": 2}, ("0", 1): {"committed": 2}}
    meta = {"model": "sdar", "mode": "", "device": "cuda:0"}
    rows, reqs, chk = analyze.ledger_config(meta, tw, count, un, {})
    (r,) = reqs
    assert r["wall_ms"] == pytest.approx(40.0) and r["closure"] == pytest.approx(1.0)
    assert r["setup_ms"] == pytest.approx(2.0)  # before the first forward
    assert r["B4_ms"] == pytest.approx(20.0)  # the commit window, untraced wall [20, 40]
    # step window: wall 18, GPU 10 scaled from classes summing 11; host 8 split 3:9 -> policy 6
    assert r["B2_ms"] == pytest.approx(10 / 11 + 6.0)
    assert r["B3_ms"] == pytest.approx(2 * 10 / 11)
    assert sum(r[f"{g}_ms"] for g in ("floor", "G", "B1", "B2", "B3", "B4", "B5")) == pytest.approx(40.0)
    assert chk["ledger_closure_ok_share"] == 1.0 and chk["ledger_window_mismatch"] == []
    assert chk["ledger_other_gpu_share"] == pytest.approx(0.0)
    tw["windows"].pop()
    assert analyze.ledger_config(meta, tw, count, un, {})[2]["ledger_window_mismatch"]


def test_untraced_windows_read_req_and_fwd_stamps(tmp_path):
    import json

    from dlmeval.profile import analyze

    d = tmp_path / "untraced"
    d.mkdir()
    recs = [{"name": "fwd", "attrs": {"i": "0", "k": "step"}, "start": 5, "end": 9, "depth": 2},
            {"name": "fwd", "attrs": {"i": "1", "k": "commit"}, "start": 12, "end": 15, "depth": 2},
            {"name": "req", "attrs": {"id": "3"}, "start": 1, "end": 20, "depth": 1},
            {"name": "fwd", "attrs": {"i": "0", "k": "step"}, "start": 25, "end": 26, "depth": 2},
            {"name": "req", "attrs": {"id": "4"}, "start": 22, "end": 30, "depth": 1}]
    (d / "ranges.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    u = analyze.untraced_windows(tmp_path)
    assert u["3"] == {"start": 1, "end": 20, "fwd": {0: (5, "step"), 1: (12, "commit")}}
    assert u["4"]["fwd"] == {0: (25, "step")}


def _fake_xctrace(monkeypatch, gpu, bare=None, ops=()):
    """xctrace_parse.windows over in-memory tables: one request [0, 100) ns-scaled by 1e6 (ms), one
    forward [10, 30) and a second [60, 70)."""
    from dlmeval.profile import nsys_parse
    from dlmeval.profile import xctrace_parse

    ms = 1_000_000
    sp = [(0, 100 * ms, "PROFILE"), (0, 100 * ms, "req|id=0"), (10 * ms, 30 * ms, "fwd|i=0,k=step,rows=4,past=8"),
          (60 * ms, 70 * ms, "fwd|i=1,k=step,rows=4,past=12")]
    monkeypatch.setattr(xctrace_parse, "_signposts", lambda out: sp)
    monkeypatch.setattr(xctrace_parse, "_gpu", lambda out: sorted((a * ms, b * ms, c * ms, l) for a, b, c, l in gpu))
    monkeypatch.setattr(xctrace_parse, "_target_pid", lambda out: None)
    monkeypatch.setattr(xctrace_parse, "_torch_ops", lambda out, pid: [(a * ms, b * ms, o) for a, b, o in ops])
    monkeypatch.setattr(nsys_parse, "bare_map", lambda out: bare)
    return xctrace_parse.windows("unused")


def test_xctrace_dispatch_labels_map_through_the_kernel_map(monkeypatch):
    """TVM_METAL_PROFILE_DISPATCH: each GPU interval is labelled with its kernel (possibly after the
    command buffer's label); the bare kernel map classes them, as on CUDA."""
    from dlmeval.profile.xctrace_parse import kernel_label

    assert kernel_label("TVMBatched:fused_rms_norm_kernel") == "fused_rms_norm_kernel"
    assert kernel_label("fused_rms_norm_kernel") == "fused_rms_norm_kernel"
    assert kernel_label("aten::mm") == "aten::mm"
    from dlmeval.profile.xctrace_parse import op_name

    assert [op_name(m) for m in ("aten::mm:[1x32x1536] id=3", "mm:f16", "  ", "aten::add_")] == \
        ["aten::mm", "mm", "", "aten::add_"]
    bare = {"fused_rms_norm": "other", "NT_matmul": "gemm", "lm_head_matmul": "lm_head"}
    r = _fake_xctrace(monkeypatch, [(11, 12, 14, "TVMBatched:fused_rms_norm_kernel"), (12, 14, 20, "NT_matmul_kernel"),
                                    (29, 20, 22, "TVMBatched:lm_head_matmul_kernel"), (40, 41, 43, "Compute Command 0")],
                      bare=bare)
    w0 = r["windows"][0]
    assert w0["forward.elementwise"] == pytest.approx(2.0) and w0["forward.gemm"] == pytest.approx(6.0)
    assert w0["lm_head.gemm"] == pytest.approx(2.0) and w0["policy.other"] == pytest.approx(2.0)
    # idle time per segment, for the ledger's host split: forward [10, 30) busy 12-22, policy [30, 60) busy 41-43
    assert w0["fwd_idle_ms"] == pytest.approx(10.0) and w0["policy_idle_ms"] == pytest.approx(28.0)
    assert r["diag"]["kernel_mapped"] == 3 and r["diag"]["gpu_intervals"] == 4


def test_xctrace_merged_intervals_class_only_when_uniform(monkeypatch):
    """Instruments merges back-to-back encoders of one command buffer ("TVMBatched:a & b"): such an
    interval is classed only when all its kernels share a class, and the diag counts names apart."""
    bare = {"fused_rms_norm": "other", "rope": "other", "NT_matmul": "gemm"}
    r = _fake_xctrace(monkeypatch, [(11, 12, 14, "TVMBatched:fused_rms_norm_kernel & rope_kernel"),
                                    (12, 14, 20, "TVMBatched:NT_matmul_kernel & fused_rms_norm_kernel")], bare=bare)
    w0 = r["windows"][0]
    assert w0["forward.elementwise"] == pytest.approx(2.0)  # both "other" in the map -> elementwise
    assert w0["forward.other"] == pytest.approx(6.0)  # mixed classes: unclassified, not the label regex
    d = r["diag"]
    assert d["kernel_mapped"] == 0 and d["merged_intervals"] == 2 and d["names_mapped"] == d["names"] == 4


def test_xctrace_hf_mps_intervals_take_the_op_that_encoded_them(monkeypatch):
    """HF on MPS: an encoder is named by the torch op interval containing its encode start; encoders
    outside every op keep their Metal label."""
    ops = [(10, 15, "aten::linear"), (11, 14, "aten::mm"), (15, 18, "aten::add"), (19, 25, "aten::scaled_dot_product_attention")]
    r = _fake_xctrace(monkeypatch, [(12, 20, 24, "Command Buffer 0:Compute Command 0"),
                                    (16, 24, 25, "Command Buffer 0:Compute Command 1"),
                                    (20, 25, 28, "Command Buffer 0:Compute Command 2"),
                                    (26, 28, 29, "Command Buffer 0:Compute Command 3")], ops=ops)
    w0 = r["windows"][0]
    assert w0["forward.gemm"] == pytest.approx(4.0)  # innermost op: aten::mm
    assert w0["forward.elementwise"] == pytest.approx(1.0) and w0["forward.attention"] == pytest.approx(3.0)
    assert w0["forward.other"] == pytest.approx(1.0)
    assert r["unclassified"][0]["name"].startswith("Command Buffer 0")
    assert r["diag"]["op_named"] == 3 and r["diag"]["torch_op_intervals"] == 4


def test_kernel_classes_name_torch_mps_ops():
    from dlmeval.profile.kernel_classes import classify

    assert [classify(n) for n in ("aten::mm", "aten::addmm", "aten::add_", "aten::cat", "aten::_softmax",
                                  "aten::scaled_dot_product_attention", "aten::nonexistent")] == \
        ["gemm", "gemm", "elementwise", "copy", "elementwise", "attention", "other"]


def test_bare_map_prefers_the_runs_copy(tmp_path):
    """run.py copies the kernel map into the traced dir, so a trace parses after its artifact is gone."""
    import json

    from dlmeval.profile import nsys_parse

    (tmp_path / "profile_summary_extra.json").write_text(json.dumps(
        {"profile": {"backend": "bare"}, "artifact_dir": str(tmp_path / "deleted_artifact")}))
    (tmp_path / "kernel_classes.json").write_text(json.dumps({"fused_rms_norm": {"cls": "other"}}))
    (tmp_path / "library_calls.json").write_text(json.dumps({"block": ["gemm", "lm_head"]}))
    assert nsys_parse.bare_map(tmp_path) == {"fused_rms_norm": "other"}
    assert nsys_parse.bare_calls(tmp_path) == {"block": ["gemm", "lm_head"]}


def test_mps_op_intervals_only_for_hf_mps_traced(monkeypatch):
    """The HF-on-MPS profiler wrapper: a no-op context everywhere else (the m4 found it raising NameError)."""
    import contextlib
    import types

    from dlmeval.profile import ranges
    from dlmeval.profile import run

    monkeypatch.setenv("DLM_PROFILE", "signpost")
    monkeypatch.setattr(ranges, "backend", lambda: "signpost")
    for kind, backend, device in (("untraced", "hf", "mps"), ("traced", "bare", "mps"), ("traced", "hf", "cuda:0")):
        ctx = run._mps_op_intervals(types.SimpleNamespace(kind=kind, backend=backend, device=device))
        assert isinstance(ctx, contextlib.nullcontext)
    calls = []
    fake_torch = types.SimpleNamespace(mps=types.SimpleNamespace(profiler=types.SimpleNamespace(
        profile=lambda **kw: calls.append(kw) or contextlib.nullcontext())))
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    run._mps_op_intervals(types.SimpleNamespace(kind="traced", backend="hf", device="mps"))
    assert calls == [{"mode": "interval", "wait_until_completed": True}]


def test_mps_op_names_are_classed_after_their_suffixes():
    """MPS kernels carry dtype / layout suffixes."""
    from dlmeval.profile.kernel_classes import aten_base, classify

    assert aten_base("aten::mul_strided_float_float") == "mul"
    assert aten_base("aten::mul_dense_broadcast_rhs_bfloat_bfloat") == "mul"
    assert aten_base("aten::mean_out_mps") == "mean"
    assert aten_base("aten::gather_kernel_4") == "gather"
    cases = {"aten::mps_linear": "gemm", "aten::sdpa_general_mps": "attention", "aten::cat": "copy",
             "aten::copy_cast_mps": "elementwise", "aten::power": "elementwise", "aten::rsqrt": "elementwise",
             "aten::mul_dense_bfloat_bfloat": "elementwise", "aten::add_strided_bfloat_bfloat": "elementwise",
             "aten::silu_out_mps": "elementwise", "aten::neg": "elementwise", "aten::mm": "gemm",
             "aten::mm_out_mps_impl": "gemm", "aten::addmm_out_mps_impl": "gemm", "aten::bmm_out_mps_impl": "gemm",
             "aten::gather_kernel_n": "elementwise", "aten::where_self_out_mps": "elementwise",
             "aten::fill_scalar_mps_impl": "elementwise", "aten::arange_mps_out": "elementwise",
             "aten::some_new_op": "other"}
    for name, cls in cases.items():
        assert classify(name) == cls, name


def test_fit_bw_takes_the_fastest_measured_weight_read():
    from dlmeval.profile.peaks import fit_bw

    res = {"dtype": "fp16", "bw_read_GBps": 97.6, "bw_copy_GBps": 97.7, "bw_GBps": 97.7,
           "lm_head": {"m": {"1": 4.4693, "32": 19.06}}}
    out = fit_bw(res, {"m": (1536, 151936)})
    assert out["bw_lm_head_GBps"] == pytest.approx(1536 * 151936 * 2 / 4.4693e-3 / 1e9)
    assert out["bw_GBps"] == out["bw_lm_head_GBps"] > 97.7
    assert fit_bw({**res, "lm_head": {}}, {})["bw_GBps"] == 97.7


def test_fit_bw_uses_the_fastest_streaming_width_not_one_row():
    from dlmeval.profile.peaks import fit_bw

    # orin, Nemotron: one row is cuBLAS's slowest width; 12 rows stream the weight at ~93 GB/s.
    res = {"dtype": "bf16", "bw_read_GBps": 58.9, "bw_copy_GBps": 74.4, "bw_GBps": 74.4,
           "lm_head": {"m": {"1": 9.97, "12": 5.04, "64": 3.0}}}
    out = fit_bw(res, {"m": (1536, 151936)})
    assert out["bw_GBps"] == pytest.approx(1536 * 151936 * 2 / 5.04e-3 / 1e9)  # 64 rows is past the cap


def test_xctrace_grace_default_covers_per_dispatch_saves():
    from dlmeval.profile import run

    assert run.XCTRACE_GRACE_S >= 3600 or "DLM_XCTRACE_GRACE_S" in __import__("os").environ


def test_analyze_ledger_skips_requests_outside_a_traced_subset():
    """--traced-n: untraced request 1 has no trace; the ledger covers request 0 and flags nothing."""
    from dlmeval.profile import analyze

    ms = 1_000_000
    un = {rid: {"start": 0, "end": 10 * ms, "fwd": {0: (1 * ms, "step")}} for rid in ("0", "1")}
    tw = {"requests": [{"request_id": "0"}], "windows": [
        {"request_id": "0", "i": 0, "kind": "step", "rows": 4, "past": 8, "gpu_busy_ms": 5.0,
         "forward.gemm": 5.0, "fwd_idle_ms": 1.0, "policy_idle_ms": 1.0}]}
    _rows, reqs, chk = analyze.ledger_config({"model": "sdar", "mode": "", "device": "cuda:0"}, tw,
                                              {("0", 0): {"committed": 1, "masked_in": 1}}, un, {})
    assert [r["request_id"] for r in reqs] == ["0"] and chk["ledger_window_mismatch"] == []


def test_analyze_walls_only_config_without_a_traced_run(tmp_path):
    # HF on m4: untraced + count only; walls and the token check, no ledger
    cfg = tmp_path / "m" / "hf_gsm8k_256"
    for kind, shas in (("untraced", ("a", "b")), ("count", ("a", "c"))):
        d = cfg / kind
        d.mkdir(parents=True)
        (d / "profile_requests.jsonl").write_text("".join(json.dumps(
            {"request_id": str(i), "latency_s": 2.0 + i, "prompt_tokens": 9, "generated_tokens": 100,
             "backend_metrics": {"out_sha": s}}) + "\n" for i, s in enumerate(shas)))
        (d / "profile_summary_extra.json").write_text(json.dumps(
            {"device": "mps", "profile": {"model": "m", "backend": "hf", "task": "gsm8k", "max_new_tokens": 256}}))
    r = analyze.analyze_config(cfg, "m4")
    c = r["checks"]
    assert c["walls_only"] and c["ledger_requests"] == 0 and c["untraced_only"] == 2
    assert c["token_mismatch"] == [{"request_id": "1"}] and c["request_mismatch"] == []
    assert [w["untraced_wall_ms"] for w in r["walls"]] == [2000.0, 3000.0]
    assert r["steps"] == [] and r["ledger"] == []


def test_ledger_read_rows_and_logits_rows():
    """A kind in ModelPort.last_row_read reads its last row besides the
    masked ones; the count run records the logits' rows (1 for a `<kind>_last` call), from the shape."""
    import types  # noqa: PLC0415

    from dlmeval.port import get  # noqa: PLC0415
    from dlmeval.profile.analyze import read_rows  # noqa: PLC0415
    from dlmeval.profile.hooks import logits_rows  # noqa: PLC0415

    assert read_rows(0, "prefill", 1024, {"prefill"}) == 1
    assert read_rows(3, "prefill", 3, {"prefill"}) == 3
    assert read_rows(0, "prefill", 1024, set()) == 0
    assert read_rows(28, "full", 32, {"prefill"}) == 28
    assert logits_rows(types.SimpleNamespace(logits=torch.zeros(1, 1, 7))) == 1
    assert logits_rows((torch.zeros(1, 5, 7), None)) == 5
    assert logits_rows(types.SimpleNamespace(logits=None)) is None
    assert get("fast_dllm_v2").last_row_read == ("prefill",)


def test_analyze_expands_row_dirs(tmp_path):
    """A matrix row dir stands for its config dirs; config dirs and unknown paths pass through."""
    row = tmp_path / "row"
    for c in ("bare_humaneval_256", "bare_gsm8k_256"):
        (row / c / "traced").mkdir(parents=True)
        (row / c / "traced" / "profile_summary_extra.json").write_text("{}")
    (row / "logs").mkdir()
    cfg = row / "bare_gsm8k_256"
    assert analyze.expand_configs([row]) == [row / "bare_gsm8k_256", row / "bare_humaneval_256"]
    assert analyze.expand_configs([cfg]) == [cfg]
    assert analyze.expand_configs([tmp_path / "missing"]) == [tmp_path / "missing"]


def test_signpost_library_lookup(tmp_path, monkeypatch):
    """DLM_SIGNPOST_LIB wins; else <repo>/.run (scripts/01_setup.sh metal builds it there); a missing library is an
    error that names the build, not a dlopen failure inside an xctrace-launched child."""
    import pathlib

    from dlmeval.profile import ranges

    repo = pathlib.Path(ranges.__file__).resolve().parents[2]
    built = repo / ".run" / ranges.SIGNPOST_LIB
    monkeypatch.setenv("DLM_SIGNPOST_LIB", str(tmp_path / "x.dylib"))
    assert ranges._signpost_path() == str(tmp_path / "x.dylib")
    monkeypatch.delenv("DLM_SIGNPOST_LIB")
    if built.is_file():
        assert ranges._signpost_path() == str(built)
    else:
        with pytest.raises(FileNotFoundError, match="01_setup.sh metal"):
            ranges._signpost_path()


def test_limit_ok_records_the_measured_maximum(tmp_path, monkeypatch):
    """--limit-ok (the sweeps): out of memory, or a call beyond a CUDA-graph build's kv_cap, writes limit.json with
    the reason and returns; any other error still raises, and the sweep step counts limit.json as done."""
    import json as _json

    from dlmeval import steps
    from dlmeval.profile import run

    class AcceleratorError(RuntimeError):
        pass

    kv = RuntimeError("cuda graph: the call needs 4152 cache rows, the artifact's kv_cap is 4096 (re-export with a "
                      "larger --kv-cap)")
    assert run.limit_reason(AcceleratorError("CUDA error: out of memory")) == "out of memory"
    assert run.limit_reason(kv) == "kv_cap" and run.limit_reason(ValueError("shape")) is None

    def boom(args):
        raise AcceleratorError("CUDA error: out of memory\nmore")

    monkeypatch.setattr(run, "inner", boom)
    monkeypatch.setattr(run, "_tvm_commit", lambda: None)
    out = tmp_path / "ctx2048"
    run.main(["m", "--task", "gsm8k", "--kind", "untraced", "--context-tokens", "2048", "--limit-ok", "--out", str(out)])
    rec = _json.loads((out / "untraced" / "limit.json").read_text())
    assert rec["error"] == "AcceleratorError: CUDA error: out of memory" and rec["context_tokens"] == 2048
    assert rec["reason"] == "out of memory"

    def cap(args):
        raise kv

    monkeypatch.setattr(run, "inner", cap)
    run.main(["m", "--task", "gsm8k", "--kind", "untraced", "--context-tokens", "4096", "--limit-ok",
              "--out", str(tmp_path / "ctx4096")])
    assert _json.loads((tmp_path / "ctx4096" / "untraced" / "limit.json").read_text())["reason"] == "kv_cap"

    def other(args):
        raise ValueError("shape")

    monkeypatch.setattr(run, "inner", other)
    with pytest.raises(ValueError):
        run.main(["m", "--task", "gsm8k", "--kind", "untraced", "--limit-ok", "--out", str(tmp_path / "x")])
    with pytest.raises(AcceleratorError):  # without --limit-ok an out of memory is a failure
        monkeypatch.setattr(run, "inner", boom)
        run.main(["m", "--task", "gsm8k", "--kind", "untraced", "--out", str(tmp_path / "y")])
    assert steps._kind_done(out, "untraced") is False and (out / "untraced" / "limit.json").is_file()


def test_sweep_step_counts_a_limit_as_done(tmp_path, monkeypatch):
    from dlmeval import paths as _paths
    from dlmeval import steps

    monkeypatch.setattr(_paths, "out_for", lambda preset: tmp_path)
    s = steps.sweep("nemotron_diffusion", "orin", "B2", "context", 4096)
    assert not s.done and "--limit-ok" in s.cmds[-1]
    (s.out / "untraced").mkdir(parents=True)
    (s.out / "untraced" / "limit.json").write_text('{"reason": "kv_cap"}')
    s = steps.sweep("nemotron_diffusion", "orin", "B2", "context", 4096)
    assert s.done and s.note == "limit: kv_cap"


def test_profile_step_splits_metal_traces(tmp_path, monkeypatch):
    """m4 traced profiles record trace_split requests per Instruments recording; CUDA records one."""
    from dlmeval import paths as _paths
    from dlmeval import steps

    monkeypatch.setattr(_paths, "out_for", lambda preset: tmp_path)
    m4 = steps.profile("sdar", "m4", "B2")
    traced = [c for c in m4.cmds if "traced" in c]
    assert traced and traced[0][traced[0].index("--trace-split") + 1] == "1"
    kinds = [c[c.index("--kind") + 1] for c in m4.cmds if "--kind" in c]
    assert kinds == ["untraced", "count", "traced"]  # a traced failure must not take the count kind with it
    assert all("--trace-split" not in c for c in m4.cmds if "traced" not in c)
    assert all("--trace-split" not in c for c in steps.profile("sdar", "ws", "B2").cmds)
