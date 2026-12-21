"""SDAR's loop with guessed states (decode._guessed_block, plan 20261212-ws-multistep-guess-verify) on a
tiny random fp32 model: the reference loop's tokens and nfe at d = 0 (with and without the fold), its
tokens at every depth, and each accepted guess saving exactly one forward. HF eager emulates segments
as separate calls; a bare fold build with `guesses:3` runs them as segment calls (CUDA)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tvm")

from dlmeval.models.sdar import config  # noqa: E402
from tests.models.test_sdar_bare import MASK, _Model, tiny  # noqa: E402, F401
from dlmeval.build.testing import compile_loaded, devices  # noqa: E402
from dlmeval.run.multistep_driver import Stats  # noqa: E402

DEV = "cuda:0" if "cuda" in devices() else "cpu"


def _run(fn, prompt, merge_commit, guesses=0, ours=False, cap=None):
    from dlmeval.models.sdar.decode import block_diffusion_generate  # noqa: PLC0415

    mm = _Model(fn, DEV)
    if cap is not None:
        mm.dlm_guesses = cap
    st = Stats()
    x, nfe = block_diffusion_generate(mm, prompt, MASK, gen_length=24, block_length=config.BLOCK_LENGTH,
                                      denoising_steps=config.DENOISING_STEPS, confidence_threshold=0.9,
                                      merge_commit=merge_commit, guesses=guesses, stats=st, ours=ours)
    return x, nfe, mm.log, st.summary()


@pytest.mark.parametrize("merge_commit", [False, True])
@pytest.mark.parametrize("prompt_len", [3, 10])
def test_loop_matches_reference(tiny, prompt_len, merge_commit):
    m = tiny.to(DEV)
    prompt = torch.randint(0, 500, (1, prompt_len), generator=torch.Generator().manual_seed(prompt_len)).to(DEV)
    x_ref, n_ref, log_ref, _ = _run(m, prompt, merge_commit)
    x0, n0, log0, s0 = _run(m, prompt, merge_commit, ours=True)
    assert torch.equal(x0, x_ref) and n0 == n_ref
    assert [(r, s) for r, s, _ in log0] == [(r, s) for r, s, _ in log_ref]
    assert s0["guesses_carried"] == 0
    for d in (1, 2, 3):
        x, nfe, _, s = _run(m, prompt, merge_commit, guesses=d)
        assert torch.equal(x, x_ref), f"d={d}"
        assert s["forwards"] + s["guesses_accepted"] == s0["forwards"], f"d={d}"
        assert nfe == n_ref - s["guesses_accepted"]
        assert s["calls"] == s["forwards"] + s["guesses_carried"] and s["guesses_accepted"] > 0


@pytest.mark.skipif(DEV == "cpu", reason="segment calls need the in-place cache (GPU)")
def test_segment_calls_match_reference(tiny):
    from dlmeval.models.sdar.bare import spec as bare_spec  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    m = tiny.to(DEV)
    sp = bare_spec(m.config, adaptations=("fold", "guesses:3"))
    fwd = BareForward(compile_loaded(sp, m.state_dict(), "cuda", kv_cache="inplace", kv_bias="inplace",
                                     kv_attn="tir", gqa="stack"), sp, DEV)
    for n in (3, 10):
        prompt = torch.randint(0, 500, (1, n), generator=torch.Generator().manual_seed(n)).to(DEV)
        x_ref, _, _, _ = _run(m, prompt, True)
        x, _, _, s = _run(fwd, prompt, True, guesses=3, cap=3)
        assert torch.equal(x, x_ref), f"prompt {n}"
        assert s["calls"] == s["forwards"] and s["guesses_accepted"] > 0
    assert any(k.startswith("block_m") and v for k, v in fwd.calls.items())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_transition_dev_equals_transition(dtype):
    """plan 20261214-ws-guessed-forward-host-cost: transition_dev equals transition on random states, both
    branches (enough high-confidence tokens or the topk), ties included (bf16)."""
    from dlmeval.models.sdar.decode import get_num_transfer_tokens, greedy_tokens, transition, transition_dev

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(3)
    ntt = get_num_transfer_tokens(4, 4)
    for t in range(400):
        mask_id = 99
        state = torch.randint(0, 20, (1, 4), generator=g)
        state[torch.rand(1, 4, generator=g) < 0.7] = mask_id
        logits = (torch.randn(1, 4, 24, generator=g) * (0.2 if t % 2 else 4)).to(dtype).to(dev)
        x0, x0_p = greedy_tokens(logits)
        state = state.to(dev)
        for thr in (0.9, 0.2):
            for step in range(4):
                want = transition(state, x0, x0_p, step, ntt, thr, mask_id)
                assert torch.equal(transition_dev(state, x0, x0_p, step, ntt, thr, mask_id), want)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_transition_rows_equals_per_row(dtype):
    """plan 20261215-ws-guessed-call-op-count: transition_rows over stacked candidates, mixed transfer counts,
    equals transition one row at a time, bitwise (bf16: ties); greedy_tokens batched equals per row."""
    from dlmeval.models.sdar.decode import greedy_tokens, transition, transition_rows

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(4)
    mask_id = 99
    for t in range(300):
        n, L = 1 + t % 4, 4 if t % 3 else 16
        states = torch.randint(0, 20, (n, L), generator=g)
        states[torch.rand(n, L, generator=g) < 0.7] = mask_id
        if t % 6 == 0:
            states[0] = mask_id
        logits = (torch.randn(n, L, 24, generator=g) * (0.2 if t % 2 else 4)).to(dtype).to(dev)
        states = states.to(dev)
        tok, prob = greedy_tokens(logits)
        ns = [int(v) for v in torch.randint(1, 3, (n,), generator=g)] if t % 4 else [1] * n
        for thr in (0.9, 0.2):
            got = transition_rows(states, tok, prob, ns, thr, mask_id)
            for i in range(n):
                ti, pi = greedy_tokens(logits[i:i + 1])
                assert torch.equal(ti, tok[i:i + 1]) and torch.equal(pi, prob[i:i + 1])
                want = transition(states[i:i + 1], ti, pi, 0, torch.tensor([ns[i]]), thr, mask_id)
                assert torch.equal(got[i:i + 1], want)
