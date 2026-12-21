"""The bare-TVM path (plan 20261128, Phase 0): the generic naive decoder against tiny HF models,
the shim inside an HF-style decode with a DynamicCache, the static-task filter, and the profiling
hooks seeing the loop's kwargs through the shim."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tvm")

from dlmeval.build import pipeline  # noqa: E402
from dlmeval.build.nn_decoder import BareConfig, CallKind, NaiveDecoder  # noqa: E402
from dlmeval.build.spec import BareSpec, Route  # noqa: E402

HIDDEN, LAYERS, HEADS, VOCAB = 64, 2, 4, 96


def _hf(arch: str):
    """A tiny random fp32 HF model: qwen2 (q/k/v bias, GQA), qwen3 (QK-norm, GQA), llama (MHA),
    llama_yarn (GQA, YaRN RoPE)."""
    torch.manual_seed(0)
    common = dict(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=96, num_hidden_layers=LAYERS,
                  num_attention_heads=HEADS, rms_norm_eps=1e-6, rope_theta=10000.0, max_position_embeddings=128,
                  tie_word_embeddings=False, attn_implementation="eager")
    if arch == "qwen2":
        cfg = transformers.Qwen2Config(num_key_value_heads=2, **common)
        m = transformers.Qwen2ForCausalLM(cfg)
    elif arch == "qwen3":
        cfg = transformers.Qwen3Config(num_key_value_heads=2, head_dim=16, **common)
        m = transformers.Qwen3ForCausalLM(cfg)
    elif arch == "llama_yarn":  # static-table RoPE with a cos/sin scale != 1
        cfg = transformers.LlamaConfig(num_key_value_heads=2, rope_scaling={
            "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32}, **common)
        m = transformers.LlamaForCausalLM(cfg)
    else:
        cfg = transformers.LlamaConfig(num_key_value_heads=HEADS, **common)
        m = transformers.LlamaForCausalLM(cfg)
    for p in m.parameters():  # visible norm weights and biases
        p.data.normal_(0, 0.2) if p.dim() == 1 else None
    return m.eval()


def _bare_config(m) -> BareConfig:
    c = m.config
    rope = {}
    if getattr(c, "rope_scaling", None):
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS  # noqa: PLC0415

        inv, scale = ROPE_INIT_FUNCTIONS[c.rope_scaling["rope_type"]](c, "cpu")
        rope = dict(rope_inv_freq=tuple(float(x) for x in inv), rope_attention_scaling=float(scale))
        assert rope["rope_attention_scaling"] != 1.0
    return BareConfig(**rope,vocab_size=c.vocab_size, hidden_size=c.hidden_size, num_layers=c.num_hidden_layers,
                      num_heads=c.num_attention_heads, num_kv_heads=c.num_key_value_heads,
                      head_dim=getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads,
                      intermediate_size=c.intermediate_size, rms_norm_eps=c.rms_norm_eps, rope_theta=c.rope_theta,
                      qkv_bias=c.model_type == "qwen2", qk_norm=c.model_type == "qwen3",
                      tie_word_embeddings=c.tie_word_embeddings)


KINDS = [CallKind("prefill", "seq", "causal", has_past=False), CallKind("step", 3, "causal"),
         CallKind("step_masked", 3, "explicit")]


def _route(call):
    if call.past_len == 0:
        return Route("prefill", True)
    if call.attention_mask is not None:
        return Route("step_masked", False)
    return Route("step", True)


from dlmeval.build.testing import compile_loaded as _compile_loaded  # noqa: E402
from dlmeval.build.testing import devices as _devices  # noqa: E402


def _loaded(m, spec: BareSpec, device: str, db_dir=None, kv_attn: str = "dense"):
    return _compile_loaded(spec, m.state_dict(), device, db_dir=db_dir, kv_attn=kv_attn)



def _module_kinds(mod) -> dict[str, int]:
    """Runtime module kinds in a compiled module's import tree."""
    counts: dict[str, int] = {}

    def walk(m):
        counts[m.kind] = counts.get(m.kind, 0) + 1
        for imported in m.imports:
            walk(imported)

    walk(mod)
    return counts

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("arch", ["qwen2", "qwen3", "llama", "llama_yarn"])
@pytest.mark.parametrize("kv_attn", ["dense", "op", "tir"])
def test_naive_decoder_through_shim_matches_hf(arch, device, kv_attn):
    """A 3-call decode (prefill 5 rows, a stored causal step, an explicit-mask step not stored) through
    the shim into a DynamicCache gives HF's logits and cache, fp32. kv_attn="op" (plan 20261208): the
    same through relax.nn.attention(_bias) and its generic legalization (GQA, BottomRight causal with a
    past, an explicit bias). kv_attn="tir" (Phase 2): those calls through DispatchAttention's kernels
    on CUDA (fp32: the scalar split-KV / tiled kernels); on CPU the pass leaves them to legalization."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf(arch)
    spec = BareSpec(_bare_config(m), KINDS, _route)
    tdev = "cuda:0" if device == "cuda" else "cpu"
    m = m.to(tdev)
    shim = BareForward(_loaded(m.cpu(), spec, device, kv_attn=kv_attn), spec, tdev)
    m = m.to(tdev)
    torch.manual_seed(1)
    prompt = torch.randint(0, VOCAB, (1, 5), device=tdev)
    step = torch.randint(0, VOCAB, (1, 3), device=tdev)
    masked = torch.randint(0, VOCAB, (1, 3), device=tdev)
    bool_mask = torch.ones(1, 1, 3, 11, dtype=torch.bool, device=tdev)
    bool_mask[..., 0, 9:] = False  # row 0 does not see the last two columns

    hf_cache, bare_cache = DynamicCache(), DynamicCache()
    with torch.no_grad():
        ref = [m(prompt, past_key_values=hf_cache, use_cache=True).logits,
               m(step, past_key_values=hf_cache, use_cache=True,
                 position_ids=torch.arange(5, 8, device=tdev)[None]).logits]
        got = [shim(prompt, past_key_values=bare_cache, use_cache=True).logits,
               shim(step, past_key_values=bare_cache, use_cache=True).logits]
        for a, b in zip(ref, got):
            torch.testing.assert_close(b.float(), a.float(), atol=2e-4, rtol=2e-4)
        assert bare_cache.get_seq_length() == hf_cache.get_seq_length() == 8
        for i in range(LAYERS):
            torch.testing.assert_close(bare_cache.layers[i].keys, hf_cache.layers[i].keys, atol=2e-5, rtol=2e-5)
        # explicit mask, not stored: compare against HF with a crop of the cache afterwards
        ref_m = m(masked, attention_mask=torch.where(bool_mask, 0.0, float("-inf")), past_key_values=hf_cache,
                  use_cache=True, position_ids=torch.arange(8, 11, device=tdev)[None]).logits
        got_m = shim(masked, attention_mask=bool_mask, past_key_values=bare_cache, use_cache=True,
                     position_ids=torch.arange(8, 11, device=tdev)[None]).logits
        torch.testing.assert_close(got_m.float(), ref_m.float(), atol=2e-4, rtol=2e-4)
        assert bare_cache.get_seq_length() == 8  # store=False
    assert shim.calls == {"prefill": 1, "step": 1, "step_masked": 1}


def test_static_task_filter_keeps_only_static_kernels():
    """Step kinds have static rows: their projections are static tasks; the attention kernels over the
    symbolic past are dynamic. In a symbolic-rows prefill no matmul is static (only the per-call weight
    transposes nn.Linear emits are)."""
    import tvm_tirx  # noqa: PLC0415

    m = _hf("qwen2")
    cfg = _bare_config(m)
    target = tvm_tirx.target.Target({"kind": "llvm"})
    for kinds, static_matmul in (([CallKind("step", 3, "causal")], True),
                                 ([CallKind("prefill", "seq", "causal", has_past=False)], False)):
        dec = NaiveDecoder(cfg, "float32", kinds)
        mod, _ = dec.export_tvm(spec=dec.get_default_spec())
        static, dynamic = pipeline.extract(mod, target)
        assert dynamic, "attention / RoPE kernels over symbolic lengths must be dynamic"
        assert any("matmul" in t.task_name for t in static) == static_matmul
        assert any("matmul" in t.task_name for t in dynamic)
        for t in static:
            assert pipeline.is_static(t.dispatched[0]["main"])
        for t in dynamic:
            assert not pipeline.is_static(t.dispatched[0]["main"])


def test_profile_hooks_see_loop_kwargs_through_shim():
    """dlmeval.profile.hooks wraps model.forward; with the shim as model.forward the classifier sees the
    loop's own kwargs (past_key_values, store flags) and the shim still runs."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415
    from dlmeval.profile import hooks  # noqa: PLC0415

    m = _hf("qwen2")
    spec = BareSpec(_bare_config(m), KINDS, _route)
    shim = BareForward(_loaded(m, spec, "cpu"), spec, "cpu")

    class Holder(torch.nn.Module):
        pass

    holder = Holder()
    holder.forward = shim
    seen = []

    def classify(call):
        seen.append((call.past, sorted(call.kwargs)))
        return "prefill" if call.past == 0 else "step"

    uninstall = hooks.install(holder, hooks.ProfileSpec(classify=classify, mask_id=VOCAB - 1))
    cache = DynamicCache()
    with torch.no_grad():
        holder(torch.randint(0, VOCAB, (1, 4)), past_key_values=cache, use_cache=True, store_kv=True)
        holder(torch.randint(0, VOCAB, (1, 3)), past_key_values=cache, use_cache=True, store_kv=False)
    uninstall()
    assert seen == [(0, ["past_key_values", "store_kv", "use_cache"]), (4, ["past_key_values", "store_kv", "use_cache"])]
    assert shim.calls["prefill"] == 1 and shim.calls["step"] == 1


def _ms_logger_unnamed_handlers_dropped():
    """MetaSchedule's create_loggers formats `handler.get_name()` of every handler on its logger, and
    an unnamed one (None) raises AttributeError, so a second tune in one process fails (upstream).
    The export tunes once per process; the tests tune twice."""
    import logging  # noqa: PLC0415

    lg = logging.getLogger("tvm.s_tir.meta_schedule")
    for h in [h for h in lg.handlers if h.get_name() is None]:
        lg.removeHandler(h)


@pytest.mark.skipif("cuda" not in _devices(), reason="needs CUDA")
def test_meta_schedule_tunes_static_kernels_and_keeps_outputs(tmp_path):
    """A few MetaSchedule trials on the static kernels of a step kind: the database has a record per
    static task, the dynamic tasks are left to dlight, and the tuned build still matches HF."""
    import tvm_tirx  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf("qwen2")
    kinds = [CallKind("prefill", "seq", "causal", has_past=False), CallKind("step", 3, "causal")]
    spec = BareSpec(_bare_config(m), kinds, lambda c: Route("prefill" if c.past_len == 0 else "step", True))
    dec = NaiveDecoder(spec.config, "float32", kinds)
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    target = tvm_tirx.target.Target.from_device(tvm_tirx.cuda(0))
    _ms_logger_unnamed_handlers_dropped()
    report = pipeline.tune(mod, target, tmp_path / "db", trials_per_task=2, cost_model="random")
    assert report.tasks_static > 0 and report.tasks_dynamic > 0
    # gathers (the embedding `take`) get random indices from MetaSchedule's runner, which crash it: no
    # record, so dlight schedules them
    assert all(r["best_us"] is not None for r in report.static if "take" not in r["name"]), report.static
    assert (tmp_path / "db" / "tune_report.json").exists()
    shim = BareForward(_loaded(m, spec, "cuda", tmp_path / "db"), spec, "cuda:0")
    m = m.to("cuda:0")
    ids = torch.randint(0, VOCAB, (1, 5), device="cuda:0")
    step = torch.randint(0, VOCAB, (1, 3), device="cuda:0")
    hc, bc = DynamicCache(), DynamicCache()
    with torch.no_grad():
        for x in (ids, step):
            torch.testing.assert_close(shim(x, past_key_values=bc, use_cache=True).logits,
                                       m(x, past_key_values=hc, use_cache=True).logits, atol=2e-4, rtol=2e-4)



@pytest.mark.skipif("cuda" not in _devices(), reason="needs CUDA")
def test_selected_database_keeps_only_records_that_beat_dlight(tmp_path):
    """The baseline's best-of-both rule: `kernels.select` copies a task's record only where the
    comparison says it beats dlight, and the build over the selected database still matches HF."""
    import tvm_tirx  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415
    from tvm.s_tir import meta_schedule as ms  # noqa: PLC0415

    from dlmeval.build import kernels  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf("qwen2")
    kinds = [CallKind("prefill", "seq", "causal", has_past=False), CallKind("step", 3, "causal")]
    spec = BareSpec(_bare_config(m), kinds, lambda c: Route("prefill" if c.past_len == 0 else "step", True))
    dec = NaiveDecoder(spec.config, "float32", kinds)
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    target = tvm_tirx.target.Target.from_device(tvm_tirx.cuda(0))
    _ms_logger_unnamed_handlers_dropped()
    pipeline.tune(mod, target, tmp_path / "db", trials_per_task=2, cost_model="random")
    report, static = kernels.compare(mod, target, tmp_path / "db", repeat=2, log=lambda *_: None)
    assert report["measured"] == len(static) > 0
    # force a known split: the first task with a record wins, every other one loses
    with_rec = [r for r in report["rows"] if r["tuned_us"]]
    assert len(with_rec) >= 2
    for i, r in enumerate(report["rows"]):
        r["runs"] = "tuned" if r is with_rec[0] else "dlight"
    sel = kernels.select(tmp_path / "db", static, report)
    db = ms.database.JSONDatabase(work_dir=str(sel))
    have = [t.task_name for t in static if db.query_schedule(t.dispatched[0], target, "main") is not None]
    assert have == [with_rec[0]["name"]]
    shim = BareForward(_loaded(m, spec, "cuda", sel), spec, "cuda:0")
    m = m.to("cuda:0")
    ids = torch.randint(0, VOCAB, (1, 5), device="cuda:0")
    step = torch.randint(0, VOCAB, (1, 3), device="cuda:0")
    hc, bc = DynamicCache(), DynamicCache()
    with torch.no_grad():
        for x in (ids, step):
            torch.testing.assert_close(shim(x, past_key_values=bc, use_cache=True).logits,
                                       m(x, past_key_values=hc, use_cache=True).logits, atol=2e-4, rtol=2e-4)


def test_kernel_map_classifies_bare_matmuls_and_weight_transposes():
    """Bare projections and the LM head are TVM matmuls, so the profiler takes their class from the
    fused module: projections are gemm, the vocab-wide matmul is lm_head, per-head matmuls and softmax
    are attention, nn.Linear's per-call weight transposes are weight_copy."""
    import tvm_tirx  # noqa: PLC0415

    from dlmeval.build import kernel_map  # noqa: PLC0415

    m = _hf("qwen2")
    kinds = [CallKind("prefill", "seq", "causal", has_past=False), CallKind("step", 3, "causal")]
    cfg = _bare_config(m)
    dec = NaiveDecoder(cfg, "float32", kinds)
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    km = kernel_map.from_module(pipeline.fused(mod, tvm_tirx.target.Target({"kind": "llvm"})), int(cfg.vocab_size))
    groups = {v["group"] for v in km.values()}
    assert {"projection", "lm_head", "attn_matmul", "softmax", "weight_transpose", "kv_concat"} <= groups, groups
    assert all(v["cls"] == "attention" for k, v in km.items() if k.startswith("softmax"))
    assert kernel_map.kernel_key("fused_matmul4_cast9_kernel") == "fused_matmul4_cast9"
    assert kernel_map.kernel_key("transpose6_kernel_1") == "transpose6"


def test_kernel_map_classifies_attention_op():
    """kv_attn="op": the legalized relax.nn.attention(_bias) kernels are attention, and the dense
    path's per-head matmuls, softmax and causal-bias work are gone."""
    import tvm_tirx  # noqa: PLC0415

    from dlmeval.build import kernel_map  # noqa: PLC0415

    m = _hf("qwen2")
    kinds = [CallKind("prefill", "seq", "causal", has_past=False), CallKind("step", 3, "causal"),
             CallKind("step_masked", 3, "explicit")]
    cfg = _bare_config(m)
    dec = NaiveDecoder(cfg, "float32", kinds, kv_attn="op")
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    km = kernel_map.from_module(pipeline.fused(mod, tvm_tirx.target.Target({"kind": "llvm"})), int(cfg.vocab_size))
    groups = {v["group"] for v in km.values()}
    assert "attn_op" in groups and not {"attn_matmul", "softmax"} & groups, groups
    assert all(v["cls"] == "attention" for v in km.values() if v["group"] == "attn_op")

def test_kernel_map_classifies_attention_tir():
    """kv_attn="tir": DispatchAttention's kernels (split-KV + merge for the fixed-row steps, one
    tiled kernel for the symbolic-row prefill) are attention, group attn_tir, and no legalized
    attention is left."""
    import tvm_tirx  # noqa: PLC0415

    from dlmeval.build import kernel_map  # noqa: PLC0415

    m = _hf("qwen2")
    kinds = [CallKind("prefill", "seq", "causal", has_past=False), CallKind("step", 3, "causal"),
             CallKind("step_masked", 3, "explicit")]
    cfg = _bare_config(m)
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_80"})
    dec = NaiveDecoder(cfg, "float32", kinds, kv_attn="tir")
    assert dec.attn_dispatch and dec.kv_attn == "op"
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    mod = pipeline.dispatch_attention(mod, target)
    names = {gv.name_hint for gv in mod.get_global_vars()}
    assert {"attention_split_kv", "attention_merge_splits"} <= {n.rstrip("0123456789") for n in names}, names
    km = kernel_map.from_module(pipeline.fused(mod, target), int(cfg.vocab_size))
    groups = {v["group"] for v in km.values()}
    assert "attn_tir" in groups and not {"attn_op", "attn_matmul", "softmax"} & groups, groups
    assert all(v["cls"] == "attention" for v in km.values() if v["group"] == "attn_tir")


def test_bf16_matmuls_accumulate_in_fp32():
    """Every matmul of a bf16 build reduces into an fp32 buffer (HF's cuBLAS accumulation). With
    nn.Linear's default the reduction is bf16, which failed the Fast-dLLM v2 rounding gate."""
    import re  # noqa: PLC0415

    import tvm_tirx  # noqa: PLC0415

    cfg = _bare_config(_hf("qwen2"))
    dec = NaiveDecoder(cfg, "bfloat16", [CallKind("step", 3, "causal")])
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    fused = pipeline.fused(mod, tvm_tirx.target.Target({"kind": "llvm"}))
    checked = 0
    for gv in fused.get_global_vars():
        if "matmul" not in gv.name_hint or not hasattr(fused[gv], "params"):
            continue
        script = fused[gv].script()
        if 'sblock("matmul")' not in script:
            continue
        acc = re.search(r"matmul_intermediate = Ts\.sblock_alloc_tensor\(.*?, (T\.\w+)\)", script)
        assert acc and acc.group(1) == "T.float32", (gv.name_hint, acc and acc.group(1))
        checked += 1
    assert checked >= 5


@pytest.mark.skipif("cuda" not in _devices(), reason="needs CUDA")
def test_release_memory_pool_frees_idle_vm_buffers():
    """Since apache/tvm#20670 each VM owns its pool and no global clear exists; release_memory_pool
    must still hand idle pooled buffers back (by a fresh VM), and the shim must keep working after it."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval import artifact  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf("qwen2")
    spec = BareSpec(_bare_config(m), KINDS, _route)
    loaded = _loaded(m, spec, "cuda")
    shim = BareForward(loaded, spec, "cuda:0")
    m = m.to("cuda:0")

    def used():
        free, total = torch.cuda.mem_get_info()
        return total - free

    torch.manual_seed(0)
    with torch.no_grad():
        for n in range(3000, 3000 + 16 * 97, 97):  # 16 distinct row counts: 16 sets of idle buffers
            shim(torch.randint(0, VOCAB, (1, n), device="cuda:0"), past_key_values=DynamicCache(), use_cache=True)
        torch.cuda.synchronize()
        before, vm_id = used(), id(loaded.vm)
        artifact.release_memory_pool()
        after = used()
        assert id(loaded.vm) != vm_id
        assert before - after > 32 << 20, f"released {(before - after) >> 20} MiB"
        prompt = torch.randint(0, VOCAB, (1, 5), device="cuda:0")
        ref = m(prompt, past_key_values=DynamicCache(), use_cache=True).logits
        got = shim(prompt, past_key_values=DynamicCache(), use_cache=True).logits
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("arch,tied", [("qwen2", False), ("qwen3", True)])
def test_lifted_params_give_identical_outputs_without_weight_transposes(arch, tied, device):
    """K0 (plan 20261128, Phase 4): LiftTransformParams + BundleModelParams, with transform_params run
    once on the CPU, removes every per-call weight transpose and leaves logits and cache bit-identical
    in bf16. qwen2 has biases (their fp32 cast is lifted too: mixed param dtypes); qwen3 ties the
    LM head to the embedding (the lifted transpose is a second copy)."""
    import tvm_tirx  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.build import kernel_map  # noqa: PLC0415
    from dlmeval.build import lift  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf(arch)
    if tied:
        m.config.tie_word_embeddings = True
        m.lm_head.weight = m.model.embed_tokens.weight
    spec = BareSpec(_bare_config(m), KINDS, _route)
    tdev = "cuda:0" if device == "cuda" else "cpu"
    outs = []
    for lifted in (False, True):
        loaded = _compile_loaded(spec, m.state_dict(), device, dtype="bfloat16", lift=lifted)
        shim = BareForward(loaded, spec, tdev)
        torch.manual_seed(1)
        prompt = torch.randint(0, VOCAB, (1, 5), device=tdev)
        step = torch.randint(0, VOCAB, (1, 3), device=tdev)
        cache = DynamicCache()
        with torch.no_grad():
            logits = [shim(prompt, past_key_values=cache, use_cache=True).logits,
                      shim(step, past_key_values=cache, use_cache=True).logits]
        outs.append((logits, [cache.layers[i].keys.clone() for i in range(LAYERS)]))
    for a, b in zip(outs[0][0] + outs[0][1], outs[1][0] + outs[1][1]):
        assert torch.equal(a, b)

    dec = NaiveDecoder(spec.config, "bfloat16", KINDS)
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    main, _tf = lift.lift(mod)
    llvm = tvm_tirx.target.Target({"kind": "llvm"})
    groups = [v["group"] for v in kernel_map.from_module(pipeline.fused(main, llvm), VOCAB).values()]
    before = [v["group"] for v in kernel_map.from_module(pipeline.fused(mod, llvm), VOCAB).values()]
    assert "weight_transpose" in before and "weight_transpose" not in groups


@pytest.mark.skipif("cuda" not in _devices(), reason="cuBLAS: CUDA only")
@pytest.mark.parametrize("arch,tied", [("qwen2", False), ("qwen3", True)])
def test_cublas_projections_match_tvm_matmuls(arch, tied):
    """K1 (plan 20261128, Phase 4): over K0, pipeline.offload_cublas hands every projection and the LM
    head to cuBLAS (a cublas_json module; no TVM projection or LM-head kernel left) and keeps the
    attention matmuls in TVM. bf16 logits and cache match the K0 build up to accumulation order."""
    import tvm_tirx  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.build import kernel_map  # noqa: PLC0415
    from dlmeval.build import lift  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf(arch)
    if tied:
        m.config.tie_word_embeddings = True
        m.lm_head.weight = m.model.embed_tokens.weight
    spec = BareSpec(_bare_config(m), KINDS, _route)
    outs = []
    for cublas in (False, True):
        loaded = _compile_loaded(spec, m.state_dict(), "cuda", dtype="bfloat16", lift=True, cublas=cublas)
        if cublas:
            assert _module_kinds(loaded.lib.mod).get("cublas_json", 0) > 0
        shim = BareForward(loaded, spec, "cuda:0")
        torch.manual_seed(1)
        prompt = torch.randint(0, VOCAB, (1, 5), device="cuda:0")
        step = torch.randint(0, VOCAB, (1, 3), device="cuda:0")
        cache = DynamicCache()
        with torch.no_grad():
            logits = [shim(prompt, past_key_values=cache, use_cache=True).logits,
                      shim(step, past_key_values=cache, use_cache=True).logits]
        outs.append(logits + [cache.layers[i].keys.clone() for i in range(LAYERS)])
    for a, b in zip(*outs):
        a, b = a.float(), b.float()
        assert (a - b).abs().max() <= 0.02 * a.abs().max() + 1e-2, (a - b).abs().max()

    dec = NaiveDecoder(spec.config, "bfloat16", KINDS)
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    main, _tf = lift.lift(mod)
    main, n = pipeline.offload_cublas(main)
    assert n > 0
    cuda = tvm_tirx.target.Target.from_device(tvm_tirx.cuda(0))
    fused = pipeline.fused(main, cuda)
    groups = {v["group"] for v in kernel_map.from_module(fused, VOCAB).values()}
    assert not groups & {"projection", "lm_head"}, groups
    assert "attn_matmul" in groups or "softmax" in groups
    # plan 20261205: the library calls in program order, per call kind: 7 projections per layer (no K2),
    # then the LM head, named by its vocab-wide output
    calls = kernel_map.library_calls(fused, VOCAB)
    assert set(calls) == {k.name for k in KINDS}, calls
    for seq in calls.values():
        assert seq == ["gemm"] * (7 * LAYERS) + ["lm_head"], seq


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_combined_parallel_matmuls_match_and_lift_their_weight_concat(arch, device):
    """K2 (plan 20261128, Phase 4): CombineParallelMatmul before K0 merges q/k/v and gate/up into one
    matmul each (with cuBLAS on CUDA, K1). Its weight concat depends only on parameters, so K0 lifts
    it: the lifted module has fewer matmuls and concatenates no weights per call. bf16 logits and
    cache match the uncombined build up to accumulation order."""
    from transformers import DynamicCache  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415

    from dlmeval.build import lift  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf(arch)
    spec = BareSpec(_bare_config(m), KINDS, _route)
    tdev = "cuda:0" if device == "cuda" else "cpu"
    outs = []
    for combine in (False, True):
        loaded = _compile_loaded(spec, m.state_dict(), device, dtype="bfloat16", lift=True,
                                 cublas=device == "cuda", combine=combine)
        shim = BareForward(loaded, spec, tdev)
        torch.manual_seed(1)
        prompt = torch.randint(0, VOCAB, (1, 5), device=tdev)
        step = torch.randint(0, VOCAB, (1, 3), device=tdev)
        cache = DynamicCache()
        with torch.no_grad():
            logits = [shim(prompt, past_key_values=cache, use_cache=True).logits,
                      shim(step, past_key_values=cache, use_cache=True).logits]
        outs.append(logits + [cache.layers[i].keys.clone() for i in range(LAYERS)])
    for a, b in zip(*outs):
        a, b = a.float(), b.float()
        assert (a - b).abs().max() <= 0.02 * a.abs().max() + 1e-2, (a - b).abs().max()

    dec = NaiveDecoder(spec.config, "bfloat16", KINDS)
    mod, _ = dec.export_tvm(spec=dec.get_default_spec())
    combined, removed = pipeline.combine_parallel_matmul(mod)
    assert removed > 0

    def ops(f, name):
        n = []
        relax.analysis.post_order_visit(f.body, lambda e: n.append(e) if isinstance(e, relax.Call)
                                        and getattr(e.op, "name", None) == name else None)
        return len(n)

    def matmuls(m):
        return sum(ops(f, "relax.matmul") for _, f in m.functions.items() if isinstance(f, relax.Function))

    main, tf = lift.lift(combined)
    plain, plain_tf = lift.lift(mod)
    assert matmuls(main) == matmuls(plain) - removed
    assert ops(tf, "relax.concat") > ops(plain_tf, "relax.concat")  # the weight concats run at export


@pytest.mark.parametrize("device", _devices())
def test_reused_inputs_give_identical_outputs(device):
    """A1 (plan 20261128, Phase 4G): persistent input buffers and reused K/V wrappers leave logits and
    cache identical to fresh inputs, across stored steps (the cache tensors are replaced), unstored
    masked steps with the same shape (the buffers are refilled), positions given or derived, and an
    in-place write to a cache tensor between calls (a reused wrapper must see it)."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf("qwen2")
    spec = BareSpec(_bare_config(m), KINDS, _route)
    tdev = "cuda:0" if device == "cuda" else "cpu"
    loaded = _compile_loaded(spec, m.state_dict(), device)
    torch.manual_seed(1)
    prompt = torch.randint(0, VOCAB, (1, 5), device=tdev)
    steps = [torch.randint(0, VOCAB, (1, 3), device=tdev) for _ in range(5)]
    masks = []
    for j in range(3):
        mk = torch.ones(1, 1, 3, 11, dtype=torch.bool, device=tdev)
        mk[..., j, 8 + j:] = False
        masks.append(mk)
    outs = []
    for reuse in (False, True):
        shim = BareForward(loaded, spec, tdev, reuse_inputs=reuse)
        cache = DynamicCache()
        pos = torch.arange(8, 11, device=tdev)[None]
        with torch.no_grad():
            got = [shim(prompt, past_key_values=cache, use_cache=True).logits,
                   shim(steps[0], past_key_values=cache, use_cache=True).logits]
            for j in range(2):  # same shapes, cache unchanged: buffers and wrappers reused
                got.append(shim(steps[1 + j], attention_mask=masks[j], past_key_values=cache, use_cache=True,
                                position_ids=pos).logits)
            cache.layers[0].keys.add_(0.5)  # in place: a reused wrapper must alias the tensor
            got.append(shim(steps[3], attention_mask=masks[2], past_key_values=cache, use_cache=True,
                            position_ids=pos).logits)
            got.append(shim(steps[4], past_key_values=cache, use_cache=True).logits)  # stored again
        outs.append(got + [cache.layers[i].keys.clone() for i in range(LAYERS)]
                    + [cache.layers[i].values.clone() for i in range(LAYERS)])
        if reuse:
            assert set(shim._bufs) == {("prefill", 5), ("step", 3), ("step_masked", 3)}
            assert len(shim._kv_wrapped) == 2 * LAYERS
    for a, b in zip(*outs):
        assert torch.equal(a, b)


_C1_KINDS = [CallKind("prefill", "seq", "causal", has_past=False), CallKind("step", 3, "causal"),
             CallKind("blk", 3, "none"), CallKind("step_masked", 3, "explicit")]


def _c1_route(call):
    if call.past_len == 0:
        return Route("prefill", True)
    if call.attention_mask is not None:
        return Route("step_masked", False)
    return Route(call.kwargs.get("k", "step"), bool(call.kwargs.get("store", True)))


@pytest.mark.skipif("cuda" not in _devices(), reason="kv_cache inplace tests: CUDA only (torch on cuda:0)")
@pytest.mark.parametrize("arch,headroom,attn", [("qwen2", 2048, "dense"), ("qwen3", 2048, "dense"),
                                                ("llama", 2048, "dense"), ("qwen2", 1, "dense"),
                                                ("qwen2", 2048, "op"), ("qwen3", 2048, "op"),
                                                ("llama", 2048, "op"), ("qwen2", 1, "op"),
                                                ("qwen2", 2048, "tir"), ("qwen2", 1, "tir")])
def test_inplace_kv_cache_matches_concat(arch, headroom, attn):
    """C1: the in-place seq-major cache gives the concat build's logits and
    cache: identical with dense attention over a slice of the buffer, and up to rounding with
    relax.nn.attention over views (kv_attn="op"; fp32), over a
    sequence of stored causal calls, unstored unmasked calls (scratch rows), and an explicit-mask
    call on the concat path reading the buffer through the loop's views. The loop's cache layers stay
    views of the shim's buffer, with no fallback copies; headroom=1 forces mid-sequence growth, which
    must stay correct through the fallback path."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf(arch)
    spec = BareSpec(_bare_config(m), _C1_KINDS, _c1_route)
    torch.manual_seed(1)
    prompt = torch.randint(0, VOCAB, (1, 5), device="cuda:0")
    toks = [torch.randint(0, VOCAB, (1, 3), device="cuda:0") for _ in range(6)]
    mask = torch.ones(1, 1, 3, 14, dtype=torch.bool, device="cuda:0")
    mask[..., 1, 12:] = False
    plan = [("blk", False), ("blk", False), ("step", True), ("masked", False), ("blk", False), ("step", True)]
    runs = []
    for kv in ("concat", "inplace"):
        loaded = _compile_loaded(spec, m.state_dict(), "cuda", kv_cache=kv, kv_attn=attn)
        shim = BareForward(loaded, spec, "cuda:0", kv_headroom=headroom)
        cache = DynamicCache()
        with torch.no_grad():
            out = [shim(prompt, past_key_values=cache, use_cache=True).logits]
            for t, (k, store) in zip(toks, plan):
                if k == "masked":
                    out.append(shim(t, attention_mask=mask, past_key_values=cache, use_cache=True,
                                    position_ids=torch.arange(11, 14, device="cuda:0")[None]).logits)
                else:
                    out.append(shim(t, past_key_values=cache, use_cache=True, k=k, store=store).logits)
        runs.append((out, [cache.layers[i].keys.clone() for i in range(LAYERS)],
                     [cache.layers[i].values.clone() for i in range(LAYERS)], shim))
    (ref, rk, rv, _), (got, gk, gv, shim) = runs
    assert cache.get_seq_length() == 11
    for a, b in zip(ref + rk + rv, got + gk + gv):
        if attn == "dense":
            assert torch.equal(a, b)
        else:
            torch.testing.assert_close(b, a, atol=1e-4, rtol=1e-4)
    # headroom 1 grows the buffer mid-sequence: the loop's past is re-pointed at the new buffer
    # (CacheIO.repoint), so no call copies its past back in
    assert shim.kv.fallback_copies == 0 and (shim.kv.grows == 0 if headroom > 1 else shim.kv.grows > 0)
    for i in range(LAYERS):
        assert shim.kv.ours(cache.layers[i].keys, i, "k") and shim.kv.ours(cache.layers[i].values, i, "v")


@pytest.mark.skipif("cuda" not in _devices(), reason="kv_cache inplace tests: CUDA only (torch on cuda:0)")
def test_inplace_kv_buffer_sized_per_sequence():
    """C1: a new sequence sizes the buffer for its own prompt plus the headroom, so a longer second
    prompt does not grow it mid-request (the m4 SDAR gate's 35 fallback copies)."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf("qwen2")
    spec = BareSpec(_bare_config(m), _C1_KINDS, _c1_route)
    loaded = _compile_loaded(spec, m.state_dict(), "cuda", kv_cache="inplace")
    shim = BareForward(loaded, spec, "cuda:0", kv_headroom=6)
    torch.manual_seed(2)
    for plen in (3, 9):  # the second prompt is as long as the first's capacity (3 + 6)
        cache = DynamicCache()
        with torch.no_grad():
            shim(torch.randint(0, VOCAB, (1, plen), device="cuda:0"), past_key_values=cache, use_cache=True)
            for _ in range(2):
                shim(torch.randint(0, VOCAB, (1, 3), device="cuda:0"), past_key_values=cache, use_cache=True,
                     k="step", store=True)
        assert cache.get_seq_length() == plen + 6
    assert shim.kv.cap == 9 + 6 and shim.kv.grows == 0 and shim.kv.fallback_copies == 0


@pytest.mark.skipif("cuda" not in _devices(), reason="cuda graphs: CUDA only")
@pytest.mark.parametrize("arch", ["qwen2", "llama"])
def test_cuda_graph_matches_inplace(arch):
    """R1 (plan 20261128, Phase 4G): CUDA graphs over the in-place kinds give C1's logits and cache,
    identical, over two requests (the second replays the first's graphs: same keys), with earlier
    logits left intact by later replays. The KV buffer is allocated once at kv_cap; a graph key whose
    inputs moved raises instead of replaying stale addresses."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf(arch)
    spec = BareSpec(_bare_config(m), _C1_KINDS, _c1_route)
    torch.manual_seed(2)
    prompts = [torch.randint(0, VOCAB, (1, 5), device="cuda:0") for _ in range(2)]
    toks = [torch.randint(0, VOCAB, (1, 3), device="cuda:0") for _ in range(10)]
    mask = torch.ones(1, 1, 3, 14, dtype=torch.bool, device="cuda:0")
    plan = [("blk", False), ("blk", False), ("step", True), ("masked", False), ("blk", False), ("step", True)]
    runs = []
    for graph in (None, ["step", "blk"]):
        loaded = _compile_loaded(spec, m.state_dict(), "cuda", kv_cache="inplace", cuda_graph=graph, kv_cap=64)
        shim = BareForward(loaded, spec, "cuda:0", reuse_inputs=True)
        out, caches = [], []
        with torch.no_grad():
            for r, prompt in enumerate(prompts):
                cache = DynamicCache()
                out.append(shim(prompt, past_key_values=cache, use_cache=True).logits)
                for t, (k, store) in zip(toks[r * 3:], plan):
                    if k == "masked":
                        out.append(shim(t, attention_mask=mask, past_key_values=cache, use_cache=True,
                                        position_ids=torch.arange(11, 14, device="cuda:0")[None]).logits)
                    else:
                        out.append(shim(t, past_key_values=cache, use_cache=True, k=k, store=store).logits)
                caches += [cache.layers[i].keys.clone() for i in range(LAYERS)]
                caches += [cache.layers[i].values.clone() for i in range(LAYERS)]
        runs.append((out, caches, shim))
    (ref, rc, _), (got, gc, shim) = runs
    for a, b in zip(ref + rc, got + gc):
        assert torch.equal(a, b)
    assert shim.kv.cap == 64 and shim.kv.grows == 0 and shim.kv.fallback_copies == 0
    assert set(shim._graph_ptrs) == {("blk", 3, 5), ("step", 3, 5), ("blk", 3, 8), ("step", 3, 8)}
    shim._bufs[("blk", 3)] = tuple(t.clone() if isinstance(t, torch.Tensor) else t
                                   for t in shim._bufs[("blk", 3)])
    with pytest.raises(RuntimeError, match="moved since capture"):
        shim._graph_guard("blk", 3, 5)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("arch,kv_cache", [("qwen2", "concat"), ("qwen3", "concat"), ("llama_yarn", "concat"),
                                           ("qwen2", "inplace"), ("llama_yarn", "inplace")])
def test_gqa_stack_matches_repeat(device, arch, kv_cache):
    """K7 (plan 20261128, Phase 4G): GQA with the query groups stacked along the rows (no repeat_kv)
    gives the repeat_kv build's logits and cache, up to the batched matmuls' rounding (fp32), over
    every mask path: an explicit-bias call, a causal call (built in the graph) and an unmasked one."""
    if kv_cache == "inplace" and device != "cuda":
        pytest.skip("kv_cache inplace tests: CUDA only (torch on cuda:0)")
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf(arch)
    spec = BareSpec(_bare_config(m), _C1_KINDS, _c1_route)
    assert spec.config.kv_groups > 1
    dev = "cuda:0" if device == "cuda" else "cpu"
    torch.manual_seed(3)
    prompt = torch.randint(0, VOCAB, (1, 5), device=dev)
    toks = [torch.randint(0, VOCAB, (1, 3), device=dev) for _ in range(4)]
    mask = torch.ones(1, 1, 3, 11, dtype=torch.bool, device=dev)
    mask[..., 0, 9:] = False
    runs = []
    for gqa in ("repeat", "stack"):
        loaded = _compile_loaded(spec, m.state_dict(), device, kv_cache=kv_cache, gqa=gqa)
        shim = BareForward(loaded, spec, dev)
        cache = DynamicCache()
        with torch.no_grad():
            out = [shim(prompt, past_key_values=cache, use_cache=True).logits,
                   shim(toks[0], past_key_values=cache, use_cache=True, k="blk", store=False).logits,
                   shim(toks[1], past_key_values=cache, use_cache=True, k="step", store=True).logits,
                   shim(toks[2], attention_mask=mask, past_key_values=cache, use_cache=True,
                        position_ids=torch.arange(8, 11, device=dev)[None]).logits,
                   shim(toks[3], past_key_values=cache, use_cache=True, k="step", store=True).logits]
        runs.append(out + [cache.layers[i].keys.clone() for i in range(LAYERS)]
                    + [cache.layers[i].values.clone() for i in range(LAYERS)])
    for a, b in zip(*runs):
        torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)


def test_export_defaults():
    """The exporter's defaults: in-place overwriting kinds, `<kind>_last` for the kinds a port declares, and
    cuBLAS writing the model dtype (TVM's own matmul never does)."""
    from dlmeval.build.export import build_parser, default_matmul_out  # noqa: PLC0415

    p = build_parser()
    a = p.parse_args(["nemotron_diffusion", "--preset", "ws", "--name", "x"])
    assert a.kv_replace is None and a.matmul_out is None and a.last_logits is None and a.kv_attn == "tir"
    assert p.parse_args(["nemotron_diffusion", "--name", "x", "--no-last-logits"]).last_logits is False
    assert default_matmul_out(True) == "model" and default_matmul_out(False) == "fp32"


def test_last_logits_rows_default():
    """--last-logits-rows: 2 on orin (its cuBLAS runs one row as a slow GEMV), 1 elsewhere and without
    cuBLAS or a last_logits build."""
    from dlmeval.build.export import default_last_logits_rows  # noqa: PLC0415

    assert default_last_logits_rows("orin", True, ("prefill",)) == 2
    assert default_last_logits_rows("orin", False, ("prefill",)) == 1
    assert default_last_logits_rows("orin", True, ()) == 1
    assert default_last_logits_rows("ws", True, ("prefill",)) == 1
    assert default_last_logits_rows("m4", False, ("prefill",)) == 1


def test_dispatch_attention_available():
    """The `tir` attention needs the patched TVM's DispatchAttention."""
    from tvm import relax  # noqa: PLC0415

    assert hasattr(relax.backend, "DispatchAttention")


@pytest.mark.skipif("cuda" not in _devices(), reason="cuBLAS: CUDA only")
@pytest.mark.parametrize("arch,tied,combine", [("qwen2", False, False), ("qwen2", True, True), ("qwen3", True, True),
                                               ("llama", False, True)])
def test_matmul_out_model_matches_fp32_out(arch, tied, combine):
    """matmul_out="model" (plan 20261208, Phase 5): cuBLAS writes every projection and the logits in
    bf16 (bias included), still accumulating in fp32. The logits and cache are as close to HF's bf16
    forward as the fp32-output build's, no cuBLAS call writes fp32, and a projection that cuBLAS did
    not claim is an error, not a bf16-accumulating TVM kernel."""
    from transformers import DynamicCache  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415

    from dlmeval.build.patterns import projection_only_cublas_patterns  # noqa: PLC0415
    from dlmeval.build import lift  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf(arch)
    if tied:
        m.config.tie_word_embeddings = True
        m.lm_head.weight = m.model.embed_tokens.weight
    spec = BareSpec(_bare_config(m), KINDS, _route)
    torch.manual_seed(1)
    prompt = torch.randint(0, VOCAB, (1, 5), device="cuda:0")
    step = torch.randint(0, VOCAB, (1, 3), device="cuda:0")

    def run(fwd):
        cache = DynamicCache()
        with torch.no_grad():
            out = [fwd(prompt, past_key_values=cache, use_cache=True).logits,
                   fwd(step, past_key_values=cache, use_cache=True).logits]
        return [t.float() for t in out + [cache.layers[i].keys.clone() for i in range(LAYERS)]]

    state = {k: v.clone() for k, v in m.state_dict().items()}
    got = {o: run(BareForward(_compile_loaded(spec, state, "cuda", dtype="bfloat16", lift=True, cublas=True,
                                              combine=combine, matmul_out=o), spec, "cuda:0"))
           for o in ("fp32", "model")}
    ref = run(m.to("cuda:0", torch.bfloat16))
    for r, a, b in zip(ref, got["fp32"], got["model"]):
        assert (r - b).abs().mean() <= 1.25 * (r - a).abs().mean() + 1e-3, ((r - b).abs().mean(), (r - a).abs().mean())
        assert (r - b).abs().max() <= 0.02 * r.abs().max() + 1e-2

    dtypes = {}
    for o in ("fp32", "model"):
        dec = NaiveDecoder(spec.config, "bfloat16", KINDS, matmul_out=o)
        mod, _ = dec.export_tvm(spec=dec.get_default_spec())
        if combine:
            mod, _ = pipeline.combine_parallel_matmul(mod)
        mod, _ = lift.lift(mod)
        part = relax.transform.FuseOpsByPattern(projection_only_cublas_patterns(), bind_constants=False,
                                                annotate_codegen=True)(mod)
        dtypes[o] = {str(f.ret_ty.dtype) for _, f in part.functions.items()
                     if (f.attrs or {}).get("Codegen") == "cublas"}
        assert bool(pipeline.unclaimed_direct_matmuls(mod)) == (o == "model")  # before partitioning
        assert pipeline.unclaimed_direct_matmuls(part) == []
    assert dtypes == {"fp32": {"float32"}, "model": {"bfloat16"}}, dtypes


@pytest.mark.parametrize("device", _devices())
def test_last_logits_rows_same_logits(device):
    """--last-logits-rows (plan 20261208, Phase 5 fix 2 follow-up): the `<kind>_last` LM head run over
    the last row repeated returns that row's logits, the same as the one-row head and HF's last row."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf("qwen2")

    def route(call):
        r = _route(call)
        return Route(r.kind, r.store, "last") if r.kind == "prefill" else r

    spec = BareSpec(_bare_config(m), KINDS, route, last_logits=("prefill",))
    torch.manual_seed(1)
    cuda = device == "cuda"
    dev = "cuda:0" if cuda else "cpu"
    prompt = torch.randint(0, VOCAB, (1, 5), device=dev)
    state = {k: v.clone() for k, v in m.state_dict().items()}
    got = {}
    for rows in (1, 16):
        loaded = _compile_loaded(spec, state, device, dtype="bfloat16" if cuda else "float32", cublas=cuda,
                                 matmul_out="model" if cuda else "fp32", last_logits=True, last_logits_rows=rows)
        assert loaded.meta.get("last_logits_rows", 1) == rows and "prefill_last" in loaded.meta["functions"]
        with torch.no_grad():
            got[rows] = BareForward(loaded, spec, dev)(prompt, past_key_values=DynamicCache(), use_cache=True).logits
    assert got[1].shape == got[16].shape == (1, 1, VOCAB)
    assert (got[1].float() - got[16].float()).abs().max() <= (1e-2 if cuda else 1e-5)
    with torch.no_grad():
        ref = m.to(dev, torch.bfloat16 if cuda else torch.float32)(prompt).logits[:, -1:].float()
    assert (got[16].float() - ref).abs().max() <= 0.02 * ref.abs().max() + 1e-2


# -- several states per forward (plan 20261212-ws-multistep-guess-verify, Phase 1) ---------------


def test_segment_bias_layout():
    """Each segment sees its past ranges and its call ranges (default: all of the past, its own rows)."""
    from dlmeval.build.spec import Call, segment_bias  # noqa: PLC0415

    ids = torch.zeros(1, 7, dtype=torch.long)
    segs = [{"rows": 3}, {"rows": 2, "past": [(0, 1), (3, 4)], "call": [(0, 1), (3, 5)]}, {"rows": 2}]
    b = segment_bias(Call(ids, None, None, None, {"dlm_segments": segs}), 7, 11)[0, 0]
    keep = b == 0
    assert keep[:3, :4].all() and keep[:3, 4:7].all() and not keep[:3, 7:].any()
    assert keep[3:5].tolist() == [[True, False, False, True, True, False, False, True, True, False, False]] * 2
    assert keep[5:7, :4].all() and not keep[5:7, 4:9].any() and keep[5:7, 9:].all()
    with pytest.raises(ValueError, match="cover"):
        segment_bias(Call(ids, None, None, None, {"dlm_segments": segs[:2]}), 7, 11)


_SEG_BASE = CallKind("blk", 3, "none")


def _seg_route(call):
    from dlmeval.build.spec import segment_kind, segments_of  # noqa: PLC0415

    if call.past_len == 0:
        return Route("prefill", True)
    if segments_of(call):
        return Route(segment_kind("blk", call), bool(call.kwargs.get("store", False)))
    return Route("blk", bool(call.kwargs.get("store", False)))


@pytest.mark.skipif("cuda" not in _devices(), reason="segment kinds run on the in-place cache: CUDA only")
@pytest.mark.parametrize("attn", ["dense", "tir"])
def test_segment_kinds_match_separate_calls(attn):
    """A `<kind>_m{d}` call on [s | g1 | g2] (the same positions repeated, each segment over the past and
    itself) gives, per segment, the logits of a plain call on that state with the same past; stored,
    only segment 0's rows enter the cache, equal to a plain stored call's; no fallback copy."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415
    from dlmeval.build.spec import multi_kinds  # noqa: PLC0415

    m = _hf("qwen3")
    kinds = [CallKind("prefill", "seq", "causal", has_past=False), _SEG_BASE, *multi_kinds(_SEG_BASE, 3, 2)]
    spec = BareSpec(_bare_config(m), kinds, _seg_route)
    opts = dict(kv_cache="inplace", kv_bias="inplace", kv_attn=attn, gqa="stack" if attn == "tir" else "repeat")
    loaded = _compile_loaded(spec, m.state_dict(), "cuda", **opts)
    assert {"blk_m1", "blk_m2"} <= set(loaded.meta["kv_inplace_kinds"])
    shim = BareForward(loaded, spec, "cuda:0")
    torch.manual_seed(2)
    prompt = torch.randint(0, VOCAB, (1, 6), device="cuda:0")
    states = [torch.randint(0, VOCAB, (1, 3), device="cuda:0") for _ in range(3)]
    pos = torch.arange(6, 9, device="cuda:0")[None]
    tol = dict(atol=1e-5, rtol=1e-5) if attn == "dense" else dict(atol=1e-4, rtol=1e-4)
    with torch.no_grad():
        cache = DynamicCache()
        shim(prompt, past_key_values=cache, use_cache=True)
        ref = [shim(s, past_key_values=cache, position_ids=pos).logits for s in states]
        for d in (1, 2):
            segs = [{"rows": 3}] * (d + 1)
            got = shim(torch.cat(states[:d + 1], 1), past_key_values=cache, position_ids=pos.repeat(1, d + 1),
                       dlm_segments=segs).logits
            for i in range(d + 1):
                torch.testing.assert_close(got[:, 3 * i:3 * i + 3], ref[i], **tol)
        assert cache.get_seq_length() == 6 and shim.calls["blk_m1"] == shim.calls["blk_m2"] == 1
        # stored: segment 0 only, as a plain stored call on s would store it
        ref_cache = DynamicCache()
        shim(prompt, past_key_values=ref_cache, use_cache=True)
        shim(states[0], past_key_values=ref_cache, position_ids=pos, store=True)
        rk = [ref_cache.layers[i].keys.clone() for i in range(LAYERS)]
        cache2 = DynamicCache()
        shim(prompt, past_key_values=cache2, use_cache=True)
        shim(torch.cat(states, 1), past_key_values=cache2, position_ids=pos.repeat(1, 3), store=True,
             dlm_segments=[{"rows": 3}] * 3)
        assert cache2.get_seq_length() == 9 and shim.kv.valid == 9
        for i in range(LAYERS):
            torch.testing.assert_close(cache2.layers[i].keys, rk[i], **tol)
            assert shim.kv.ours(cache2.layers[i].keys, i, "k")
    assert shim.kv.fallback_copies == 0


def test_segment_bias_cached_equals_built():
    """plan 20261214-ws-guessed-forward-host-cost: the cached segment bias equals a fresh build bitwise, is the
    same object for the same layout/rows/total, and a new one when the total changes."""
    import torch

    from dlmeval.build import spec as S

    def call(segs, rows):
        return S.Call(torch.zeros(1, rows, dtype=torch.long), None, None, None, {S.SEGMENTS: segs})

    layouts = [
        [{"rows": 4}] * 3,  # SDAR / Nemotron: each segment sees all of the past and itself
        [{"rows": 8, "past": [(0, 40), (48, 72)]}] * 3,  # Fast-dLLM v2 partial_m2
        [{"rows": 32}] + [{"rows": 8, "call": [(0, 8), (16, 32), (32 + 8 * j, 40 + 8 * j)]} for j in range(2)],
    ]
    for segs in layouts:
        rows = sum(s["rows"] for s in segs)
        for total in (rows + 72, rows + 80):
            c = call(segs, rows)
            a = S.segment_bias(c, rows, total)
            assert torch.equal(a, S._build_segment_bias(c, rows, total))
            assert S.segment_bias(call([dict(s) for s in segs], rows), rows, total) is a
        assert S.segment_bias(c, rows, rows + 72) is not S.segment_bias(c, rows, rows + 80)


@pytest.mark.skipif("cuda" not in _devices(), reason="cuda graphs: CUDA only")
def test_graph_twins_match_inplace_for_every_graph_set():
    """Graphed twins (plan 20261218-ws-hw-aware-configuration, Phase 2a): one build with `<kind>__cg` copies
    gives the plain in-place build's logits and cache, identical, whichever kinds run graphed (none, the
    unbiased ones, all with the explicit-bias kind), over two requests (the second replays the first's
    keys, the biased kind's bias buffer included). Only the graphed kinds get graph keys."""
    from transformers import DynamicCache  # noqa: PLC0415

    from dlmeval.build.pipeline import add_graph_twins  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf("qwen2")
    spec = BareSpec(_bare_config(m), _C1_KINDS, _c1_route)
    torch.manual_seed(2)
    prompts = [torch.randint(0, VOCAB, (1, 5), device="cuda:0") for _ in range(2)]
    toks = [torch.randint(0, VOCAB, (1, 3), device="cuda:0") for _ in range(10)]
    mask = torch.ones(1, 1, 3, 14, dtype=torch.bool, device="cuda:0")
    mask[..., 0, 12:] = False
    plan = [("blk", False), ("blk", False), ("step", True), ("masked", False), ("blk", False), ("step", True)]

    def run(shim):
        out, caches = [], []
        with torch.no_grad():
            for r, prompt in enumerate(prompts):
                cache = DynamicCache()
                out.append(shim(prompt, past_key_values=cache, use_cache=True).logits)
                for t, (k, store) in zip(toks[r * 3:], plan):
                    if k == "masked":
                        out.append(shim(t, attention_mask=mask, past_key_values=cache, use_cache=True,
                                        position_ids=torch.arange(11, 14, device="cuda:0")[None]).logits)
                    else:
                        out.append(shim(t, past_key_values=cache, use_cache=True, k=k, store=store).logits)
                caches += [cache.layers[i].keys.clone() for i in range(LAYERS)]
                caches += [cache.layers[i].values.clone() for i in range(LAYERS)]
        return out + caches

    base = _compile_loaded(spec, m.state_dict(), "cuda", kv_cache="inplace", kv_bias="inplace")
    ref = run(BareForward(base, spec, "cuda:0", reuse_inputs=True, kv_headroom=64))
    twins = ["step", "blk", "step_masked"]
    loaded = _compile_loaded(spec, m.state_dict(), "cuda", kv_cache="inplace", kv_bias="inplace",
                             graph_twins=twins, kv_cap=64)
    assert all(loaded.vm[f"{k}__cg"] is not None for k in twins)
    for kinds, keyed in [("none", set()), ("step+blk", {"step", "blk"}), ("step+blk+step_masked", set(twins))]:
        loaded.reset_vm()  # a fresh VM per graph set: captures hold the previous shim's addresses
        shim = BareForward(loaded, spec, "cuda:0", reuse_inputs=True, graph_kinds=kinds)
        got = run(shim)
        for a, b in zip(ref, got):
            assert torch.equal(a, b), kinds
        assert {k[0] for k in shim._graph_ptrs} == keyed
    # a second shim on the same VM: its buffers moved, the VM's captures did not -> the guard raises
    with pytest.raises(RuntimeError, match="moved since capture"):
        run(BareForward(loaded, spec, "cuda:0", reuse_inputs=True, graph_kinds="step+blk"))
    with pytest.raises(ValueError, match="twins for"):
        BareForward(loaded, spec, "cuda:0", reuse_inputs=True, graph_kinds="prefill")
    import tvm_tirx  # noqa: PLC0415

    with pytest.raises(ValueError, match="no relax function"):
        add_graph_twins(tvm_tirx.ir.IRModule({}), ["blk"])


def test_kind_bench_graph_keys_and_prefill():
    """kind_bench Phase 2b/2c on a twin build: per graphed kind, N keys with plain / first / replay ms and
    the memory the first call took; the prefill sweep times every prefill kind. The graph set is left
    empty and the VM fresh afterwards."""
    from dlmeval.select import kind_bench  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = _hf("qwen2")
    spec = BareSpec(_bare_config(m), _C1_KINDS, _c1_route)
    loaded = _compile_loaded(spec, m.state_dict(), "cuda", kv_cache="inplace", kv_bias="inplace",
                             graph_twins=["step", "blk", "step_masked"], kv_cap=64)
    fwd = BareForward(loaded, spec, "cuda:0", reuse_inputs=True, kv_headroom=0, graph_kinds="none")
    gen = torch.Generator().manual_seed(0)

    def sync():
        torch.cuda.synchronize()

    for name in ("blk", "step_masked"):
        g = kind_bench._graph_keys(fwd, loaded, spec.kind(name), 3, 4, "cuda:0", 2, sync, gen, VOCAB)
        assert [x["past"] for x in g["keys"]] == [4, 4 + g["rows"], 4 + 2 * g["rows"]]
        assert all(x["first_ms"] > 0 and x["replay_ms"] > 0 and x["plain_ms"] > 0 for x in g["keys"])
        assert g["per_key_bytes"] is not None and g["total_bytes"] == g["keys"][-1]["cum_bytes"]
        assert fwd.graph_kinds == set()
        assert loaded.graph_guard is None and fwd._graph_ptrs == {}  # the bench's VM and captures released
    pf = kind_bench._prefill(fwd, spec, [5, 9], "cuda:0", 1, 2, 2, sync, gen, VOCAB)
    assert pf and all(set(v["ms"]) == {"5", "9"} for v in pf.values())
    assert kind_bench._kv_bytes_per_row(fwd) == 2 * LAYERS * fwd.kv.heads * fwd.kv.dim * fwd.kv.k[0].element_size()
