"""Fast-dLLM v2's loop with guessed windows (multistep.py, plan 20261212-ws-multistep-guess-verify) on
a tiny random fp32 model: the checkpoint's `generate` tokens at every depth, its forwards at d = 0, and
each accepted guess saving exactly one forward. HF eager emulates segments as separate calls; a bare
build with `guesses:3` runs them as segment calls (CUDA)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from dlmeval.models.fast_dllm_v2 import config  # noqa: E402
from dlmeval.models.fast_dllm_v2.multistep import generate  # noqa: E402
from tests.models.test_fast_dllm_v2_bare import MASK, STOP, VOCAB, _tiny  # noqa: E402
from dlmeval.run.multistep_driver import Stats  # noqa: E402

GEN = dict(max_new_tokens=64, mask_id=MASK, stop_token=STOP, block_size=config.BLOCK_SIZE,
           small_block_size=config.SMALL_BLOCK_SIZE, threshold=0.9)
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def tiny():
    return _tiny().to(DEV)


def _prompt(n):
    torch.manual_seed(n)
    return torch.randint(0, VOCAB - 2, (1, n), device=DEV)


def _counting(fn, log):
    def w(*a, **k):
        log.append(k.get("block_past_key_values") is not None)
        return fn(*a, **k)

    return w


@pytest.mark.parametrize("prompt_len", [5, 32, 40, 64])  # 32: no prefill (the checkpoint's `> block_size`)
def test_loop_matches_generate(tiny, prompt_len):
    prompt = _prompt(prompt_len)
    hf_forward, ref_calls, base = tiny.forward, [], None
    try:
        tiny.forward = _counting(hf_forward, ref_calls)
        with torch.no_grad():
            ref = tiny.generate(prompt.clone(), use_block_cache=True, **GEN)
        tiny.forward = hf_forward
        for d in range(4):
            st, calls = Stats(), []
            tiny.forward = _counting(hf_forward, calls)
            got = generate(tiny, prompt.clone(), guesses=d, stats=st, **GEN)
            tiny.forward = hf_forward
            assert got.tolist() == ref.tolist(), f"d={d}"
            s = st.summary()
            if d == 0:
                assert calls == ref_calls and s["guesses_carried"] == 0
                base = s["forwards"]
            else:
                assert s["forwards"] + s["guesses_accepted"] == base, f"d={d}"
                assert s["calls"] == s["forwards"] + s["guesses_carried"]
                if d == 3 and prompt_len > config.BLOCK_SIZE:  # the acceptance path ran
                    assert s["guesses_accepted"] > 0
    finally:
        tiny.forward = hf_forward


@pytest.mark.skipif(DEV == "cpu", reason="segment calls need the in-place cache (GPU)")
def test_segment_calls_match_generate(tiny):
    pytest.importorskip("tvm")
    from dlmeval.models.fast_dllm_v2.bare import spec as bare_spec  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415
    from dlmeval.build.testing import compile_loaded  # noqa: PLC0415

    sp = bare_spec(tiny.config, adaptations=("guesses:3",))
    loaded = compile_loaded(sp, tiny.state_dict(), "cuda", kv_cache="inplace", kv_replace="inplace",
                            kv_bias="inplace", kv_attn="tir", gqa="stack")
    fwd = BareForward(loaded, sp, DEV)
    hf_forward, accepted = tiny.forward, 0
    try:
        for n in (32, 40, 64):  # 32: the uncached block-sized prompt (IFEval request 109, plan 20261215-ws-paper-accuracy-ws)
            prompt = _prompt(n)
            with torch.no_grad():
                ref = tiny.generate(prompt.clone(), use_block_cache=True, **GEN)
            tiny.forward, tiny.dlm_guesses = fwd, 3
            st = Stats()
            got = generate(tiny, prompt.clone(), guesses=3, stats=st, **GEN)
            tiny.forward = hf_forward
            del tiny.dlm_guesses
            assert got.tolist() == ref.tolist(), f"prompt {n}"
            assert st.calls == st.forwards  # one call per logical forward
            accepted += st.summary()["guesses_accepted"]
    finally:
        tiny.forward = hf_forward
        tiny.__dict__.pop("dlm_guesses", None)
    assert accepted > 0
    assert any(k.startswith("partial_m") and v for k, v in fwd.calls.items())
    assert fwd.kv.fallback_copies == 0


def _nxt_ref(model, state, logits, mask_id, threshold):  # multistep.py's nxt before plan 20261214 (the reference's)
    mask_w = state == mask_id
    x_1, p_1t = model.sample_with_top_p(logits, top_p=0.95, temperature=0.0)
    x1_p = torch.squeeze(torch.gather(p_1t, dim=-1, index=torch.unsqueeze(x_1, -1)), -1)
    x1_p = torch.where(mask_w, x1_p, -torch.inf)
    unmask_idx = x1_p > threshold
    unmask_idx[torch.arange(x_1.shape[0]), x1_p.argmax(dim=-1)] = True
    unmask_idx = unmask_idx & mask_w
    out = state.clone()
    out[unmask_idx] = x_1[unmask_idx]
    return out


def _stop_ref(x_t, prompt_length):  # the reference's stop-token break
    if STOP in x_t[:, prompt_length:]:
        idx = (x_t[:, prompt_length:] == STOP).nonzero()[0][1]
        return bool((x_t[:, prompt_length:prompt_length + idx] == MASK).sum() == 0)
    return False


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_device_transition_and_stop_equal_reference(tiny, dtype):
    """plan 20261214-ws-guessed-forward-host-cost: apply_window(prep_window(logits)) equals the old nxt, and
    stop_break_dev the reference's break, on random states (bf16: many tied probabilities)."""
    from dlmeval.models.fast_dllm_v2.multistep import apply_window, needs_windows, prep_window, stop_break_dev

    g = torch.Generator().manual_seed(1)
    for t in range(300):
        W = 8
        state = torch.randint(0, 6, (1, W), generator=g)
        state[torch.rand(1, W, generator=g) < 0.6] = MASK
        if t % 7 == 0:
            state[:] = MASK
        logits = (torch.randn(1, W, 16, generator=g) * (0.3 if t % 2 else 3)).to(dtype).to(DEV)
        state = state.to(DEV)
        for thr in (0.9, 0.5, 0.0):
            want = _nxt_ref(tiny, state, logits, MASK, thr)
            got = apply_window(state, prep_window(tiny, logits, 0.95, 0.0), MASK, thr)
            assert torch.equal(got, want)
        x = torch.randint(0, 6, (1, 24), generator=g)
        x[torch.rand(1, 24, generator=g) < 0.3] = MASK
        x[torch.rand(1, 24, generator=g) < 0.1] = STOP
        pl = int(torch.randint(0, 12, (1,), generator=g))
        assert bool(stop_break_dev(x.to(DEV), pl, STOP, MASK)) == _stop_ref(x, pl)
        # the batched needs over several window states at x[:, 8:16] equals the per-state reference
        gs = [x[:, 8:16].clone() for _ in range(3)]
        for j, w in enumerate(gs):
            w[torch.rand(1, 8, generator=g) < 0.3 * j] = STOP if j == 2 else MASK
        want = []
        for w in gs:
            y = x.clone()
            y[:, 8:16] = w
            want.append(bool((w == MASK).any()) and not _stop_ref(y, pl))
        got = needs_windows(x.to(DEV), [w.to(DEV) for w in gs], 8, 16, pl, STOP, MASK)
        assert got.tolist() == want


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_batched_prep_and_apply_equal_per_candidate(tiny, dtype):
    """plan 20261215-ws-guessed-call-op-count: prep_window / apply_window over candidates stacked on dim 0
    equal them one candidate at a time, bitwise (bf16: ties; all-masked and no-mask rows)."""
    from dlmeval.models.fast_dllm_v2.multistep import apply_window, prep_window

    g = torch.Generator().manual_seed(5)
    for t in range(200):
        n, W = 1 + t % 4, 8
        states = torch.randint(0, 6, (n, W), generator=g)
        states[torch.rand(n, W, generator=g) < 0.6] = MASK
        states[0] = MASK if t % 5 == 0 else states[0]
        states[-1] = 3 if t % 7 == 0 else states[-1]
        logits = (torch.randn(n, W, 16, generator=g) * (0.3 if t % 2 else 3)).to(dtype).to(DEV)
        states = states.to(DEV)
        x_1, p_1 = prep_window(tiny, logits, 0.95, 0.0)
        for thr in (0.9, 0.0):
            got = apply_window(states, (x_1, p_1), MASK, thr)
            for i in range(n):
                pi = prep_window(tiny, logits[i:i + 1], 0.95, 0.0)
                assert torch.equal(pi[0], x_1[i:i + 1]) and torch.equal(pi[1], p_1[i:i + 1])
                assert torch.equal(got[i:i + 1], apply_window(states[i:i + 1], pi, MASK, thr))
