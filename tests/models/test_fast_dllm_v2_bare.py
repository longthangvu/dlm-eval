"""Fast-dLLM v2's bare-TVM spec (plan 20261128, Phase 1) against the checkpoint's own modeling code:
a tiny random fp32 model of the pinned remote class runs its own `generate` (use_block_cache=True)
once with the HF forward and once with the bare shim as `forward`. Every call's logits and the
generated tokens must match. Prompts cover the three entry paths: no prefill (L < 32), prefill plus
a partial block (L = 40), and a block-aligned prompt (L = 64). On CUDA also with the in-place KV
cache, without and with `partial` overwriting its rows in it (kv_replace="inplace")."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tvm")

from dlmeval.models.fast_dllm_v2 import config  # noqa: E402
from dlmeval.models.fast_dllm_v2.bare import spec as bare_spec  # noqa: E402
from dlmeval import hf  # noqa: E402
from dlmeval.build.testing import build_options, compile_loaded, variants  # noqa: E402

VOCAB, MASK, STOP = 128, 127, 126


def _tiny():
    cfg = copy.deepcopy(hf.config(config.HF_ID, config.HF_REVISION))
    for k, v in dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, max_window_layers=2, pad_token_id=STOP,
                     layer_types=["full_attention"] * 2).items():
        setattr(cfg, k, v)
    torch.manual_seed(0)
    m = transformers.AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=torch.float32)
    for p in m.parameters():  # visible norm weights and biases
        p.data.normal_(0, 0.2) if p.dim() == 1 else None
    return m.eval()


def _recording(fn, log, forced=None):
    """`fn`, logging each call's kind, input tokens and logits. `forced`: the log of a reference run,
    whose logits the decoding loop gets instead of fn's."""

    def w(*a, **k):
        out = fn(*a, **k)
        kind = ("upd" if k.get("update_past_key_values") else
                "partial" if k.get("block_past_key_values") is not None else "full")
        ids = a[0] if a else k["input_ids"]
        log.append((kind, ids.cpu().clone(), out.logits.detach().float().cpu()))
        if forced is not None:  # the reference rows the call returned (one: a `<kind>_last` function)
            out.logits = forced[len(log) - 1][2][:, -out.logits.shape[1]:].to(out.logits)
        return out

    return w


def _assert_calls_match(logs):
    """Every call saw the same tokens and gave the same logits (the last row's, from a `_last` function)."""
    assert [k for k, _, _ in logs["bare"]] == [k for k, _, _ in logs["hf"]]
    for i, ((kind, ia, a), (_, ib, b)) in enumerate(zip(logs["hf"], logs["bare"])):
        assert torch.equal(ia, ib), f"call {i} ({kind}): different input tokens"
        assert b.shape[1] in (1, a.shape[1]), f"call {i} ({kind}): {b.shape[1]} of {a.shape[1]} rows"
        a = a[:, -b.shape[1]:]
        torch.testing.assert_close(b, a, atol=2e-4, rtol=2e-4, msg=lambda s, i=i, kind=kind: f"call {i} ({kind}): {s}")


@pytest.fixture(scope="module")
def tiny():
    return _tiny()


@pytest.fixture(scope="module", params=variants(), ids="-".join)
def shim(request, tiny):
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    device, build = request.param
    sp = bare_spec(tiny.config)
    tdev = "cuda:0" if device == "cuda" else "cpu"
    graph = [k.name for k in sp.kinds if k.has_past]
    loaded = compile_loaded(sp, tiny.state_dict(), device, **build_options(build, graph, 256))
    fwd = BareForward(loaded, sp, tdev)
    assert ("partial" in fwd.inplace_kinds) == build.startswith("replace")
    assert ("prefill_last" in fwd.kinds) == (build in ("replace_tir_last", "replace_graph"))
    return device, fwd


@pytest.mark.parametrize("prompt_len", [5, 40, 64])
def test_generate_matches_hf(tiny, shim, prompt_len):
    """The bare run's loop is fed the HF logits: the tiny model's confidences can tie to within rounding
    (8e-10 apart on orin, prompt 64), and the loop would then unmask in another order, so that later
    calls could not be compared."""
    device, fwd = shim
    tdev = "cuda:0" if device == "cuda" else "cpu"
    m = tiny.to(tdev)
    torch.manual_seed(prompt_len)
    prompt = torch.randint(0, VOCAB - 2, (1, prompt_len), device=tdev)
    gen = dict(max_new_tokens=64, mask_id=MASK, stop_token=STOP, block_size=config.BLOCK_SIZE,
               small_block_size=config.SMALL_BLOCK_SIZE, threshold=0.9, use_block_cache=True)
    logs = {"hf": [], "bare": []}
    hf_forward = m.forward
    last = fwd.calls.get("prefill_last")
    try:
        m.forward = _recording(hf_forward, logs["hf"])
        ref = m.generate(prompt.clone(), **gen)
        m.forward = _recording(fwd, logs["bare"], logs["hf"])
        got = m.generate(prompt.clone(), **gen)
    finally:
        m.forward = hf_forward
    assert {k for k, _, _ in logs["hf"]} >= {"full", "partial", "upd"}
    if last is not None:  # the empty-cache commits (the prompt prefill, or a short prompt's first block)
        one_row = [k for k, _, lg in logs["bare"] if lg.shape[1] == 1]
        assert one_row and set(one_row) == {"upd"} and fwd.calls["prefill_last"] - last == len(one_row)
        assert (logs["bare"][0][2].shape[1] == 1) == (prompt_len > config.BLOCK_SIZE)
    _assert_calls_match(logs)
    assert got.tolist() == ref.tolist()
    if fwd.kv is not None:  # the loop's caches stayed views of the buffer
        assert fwd.kv.fallback_copies == 0


def test_partial_without_views(tiny, shim):
    """kv_replace="inplace" when the loop's caches are its own tensors (cloned between calls): the
    shim copies them into the buffer, counts it, and writes the new rows back to the loop's block."""
    device, fwd = shim
    if "partial" not in fwd.inplace_kinds:
        pytest.skip("kv_replace inplace builds")
    m = tiny.to("cuda:0")
    torch.manual_seed(0)
    prompt = torch.randint(0, VOCAB - 2, (1, 40), device="cuda:0")
    gen = dict(max_new_tokens=32, mask_id=MASK, stop_token=STOP, block_size=config.BLOCK_SIZE,
               small_block_size=config.SMALL_BLOCK_SIZE, threshold=0.9, use_block_cache=True)

    def cloning(*a, **k):
        for name in ("past_key_values", "block_past_key_values"):
            for layer in getattr(k.get(name), "layers", None) or []:
                if layer.keys is not None:
                    layer.keys, layer.values = layer.keys.clone(), layer.values.clone()
        return fwd(*a, **k)

    logs = {"hf": [], "bare": []}
    hf_forward, before = m.forward, fwd.kv.fallback_copies
    try:
        m.forward = _recording(hf_forward, logs["hf"])
        ref = m.generate(prompt.clone(), **gen)
        m.forward = _recording(cloning, logs["bare"], logs["hf"])
        got = m.generate(prompt.clone(), **gen)
    finally:
        m.forward = hf_forward
    n = [k for k, _, _ in logs["bare"]].count("partial")
    assert n > 0 and fwd.kv.fallback_copies - before >= n
    _assert_calls_match(logs)
    assert got.tolist() == ref.tolist()
    fwd.kv.fallback_copies = before  # the fixture is shared


def test_loglikelihood_forward_matches_hf(tiny, shim):
    """The runner's single no-cache forward over a padded sequence (block-causal over 64 rows)."""
    device, fwd = shim
    tdev = "cuda:0" if device == "cuda" else "cpu"
    m = tiny.to(tdev)
    x = torch.randint(0, VOCAB - 2, (1, 64), device=tdev)
    with torch.no_grad():
        torch.testing.assert_close(fwd(x).logits.float(), m(x).logits.float(), atol=2e-4, rtol=2e-4)


# -- guessed windows (plan 20261212-ws-multistep-guess-verify, Phase 1) ----------------------------


@pytest.mark.skipif("cuda" not in [d for d, _ in variants()], reason="segment kinds need the in-place cache (CUDA)")
@pytest.mark.parametrize("attn", ["dense", "tir"])
def test_guessed_windows_match_separate_calls(tiny, attn):
    """`block_m2`: the full block S plus two guessed windows of window 1, each seeing the committed
    blocks, S's rows outside window 1, and itself, gives S's `full` logits and each guess's `partial`
    logits over the block cache of S (the reference loop's calls); its block cache is S's.
    `partial_m1`: the window and a guess over the committed blocks and the whole block cache give each
    state's `partial` logits. No fallback copy."""
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    sp = bare_spec(tiny.config, adaptations=("guesses:2",))
    names = [k.name for k in sp.kinds]
    assert names == ["prefill", "block", "partial", "partial_m1", "partial_m2", "block_m1", "block_m2"]
    opts = dict(kv_cache="inplace", kv_replace="inplace", kv_bias="inplace", kv_attn=attn,
                gqa="stack" if attn == "tir" else "repeat")
    loaded = compile_loaded(sp, tiny.state_dict(), "cuda", **opts)
    fwd = BareForward(loaded, sp, "cuda:0")
    B, W = config.BLOCK_SIZE, config.SMALL_BLOCK_SIZE
    torch.manual_seed(3)
    prompt = torch.randint(0, VOCAB - 2, (1, B), device="cuda:0")
    S = torch.randint(0, VOCAB - 2, (1, B), device="cuda:0")
    S[:, W:] = MASK
    G = [S[:, W:2 * W].clone() for _ in range(2)]
    G[0][:, :3] = 5
    G[1][:, :5] = 7
    pos = torch.arange(B, 2 * B, device="cuda:0")[None]
    tol = dict(atol=1e-5, rtol=1e-5) if attn == "dense" else dict(atol=1e-4, rtol=1e-4)
    kw = dict(use_cache=True, use_block_cache=True, update_past_key_values=False)
    with torch.no_grad():
        out = fwd(prompt, use_cache=True, update_past_key_values=True, block_size=B)
        past = out.past_key_values
        full = fwd(S, past_key_values=past, **kw)
        ref_full, bc = full.logits.clone(), full.block_past_key_values
        ref_bk = [bc.layers[i].keys.clone() for i in range(2)]
        ref_g = [fwd(g, past_key_values=past, block_past_key_values=bc, replace_position=W, **kw).logits.clone()
                 for g in G]
        segs = [{"rows": B}] + [{"rows": W, "call": [(0, W), (2 * W, B), (B + j * W, B + (j + 1) * W)]}
                                for j in range(2)]
        got = fwd(torch.cat([S, *G], 1), past_key_values=past, position_ids=torch.cat([pos, pos[:, W:2 * W],
                  pos[:, W:2 * W]], 1), dlm_segments=segs, **kw)
        torch.testing.assert_close(got.logits[:, :B], ref_full, **tol)
        for j in range(2):
            torch.testing.assert_close(got.logits[:, B + j * W:B + (j + 1) * W], ref_g[j], **tol)
        bc2 = got.block_past_key_values
        assert bc2.get_seq_length() == B and fwd.calls["block_m2"] == 1
        for i in range(2):
            torch.testing.assert_close(bc2.layers[i].keys, ref_bk[i], **tol)
        # partial_m1 over the new block cache: window 1's state and one guess
        s1 = G[0]
        refs = [fwd(x, past_key_values=past, block_past_key_values=bc2, replace_position=W, **kw).logits.clone()
                for x in (s1, G[1])]
        lo, hi = past.get_seq_length() + W, past.get_seq_length() + 2 * W
        segs = [{"rows": W, "past": [(0, lo), (hi, past.get_seq_length() + B)]}] * 2
        got = fwd(torch.cat([s1, G[1]], 1), past_key_values=past, block_past_key_values=bc2,
                  position_ids=pos[:, W:2 * W].repeat(1, 2), dlm_segments=segs, **kw)
        for j in range(2):
            torch.testing.assert_close(got.logits[:, j * W:(j + 1) * W], refs[j], **tol)
        assert fwd.calls["partial_m1"] == 1
    assert fwd.kv.fallback_copies == 0


def test_guesses_are_opt_in(tiny):
    assert [k.name for k in bare_spec(tiny.config).kinds] == ["prefill", "block", "partial"]
