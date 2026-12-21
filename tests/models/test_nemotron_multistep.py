"""Nemotron-Labs-Diffusion's loop with guessed states (multistep.py, plan
20261212-ws-multistep-guess-verify) on a tiny random fp32 model: the checkpoint's `generate` tokens
and nfe at d = 0, its tokens at every depth, and each accepted guess saving exactly one forward. HF
eager emulates segments as separate calls; a bare build with `guesses:3` runs them as segment calls."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from dlmeval.models.nemotron_diffusion import config  # noqa: E402
from dlmeval.models.nemotron_diffusion.multistep import generate  # noqa: E402
from tests.models.test_nemotron_bare import EOS, VOCAB, tiny  # noqa: E402, F401
from dlmeval.run.multistep_driver import Stats  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
GEN = dict(max_new_tokens=64, block_length=config.BLOCK_LENGTH, threshold=0.9, eos_token_id=EOS)


def _prompt(n):
    return torch.randint(12, VOCAB, (1, n), generator=torch.Generator().manual_seed(n)).to(DEV)


@pytest.mark.parametrize("prompt_len", [5, 37])
def test_loop_matches_generate(tiny, prompt_len):
    m = tiny.to(DEV)
    prompt = _prompt(prompt_len)
    with torch.no_grad():
        ref, ref_nfe = m.generate(prompt.clone(), temperature=0.0, **GEN)
    base = None
    for d in range(4):
        st = Stats()
        got, nfe = generate(m, prompt.clone(), guesses=d, stats=st, **GEN)
        assert torch.equal(got, ref), f"d={d}"
        s = st.summary()
        if d == 0:
            assert nfe == ref_nfe and s["calls"] == s["forwards"]
            base = s["forwards"]
        else:
            assert s["forwards"] + s["guesses_accepted"] == base, f"d={d}"
            assert nfe == ref_nfe - s["guesses_accepted"]
            assert s["calls"] == s["forwards"] + s["guesses_carried"] and s["guesses_accepted"] > 0


@pytest.mark.skipif(DEV == "cpu", reason="segment calls need the in-place cache (GPU)")
def test_segment_calls_match_generate(tiny):
    pytest.importorskip("tvm")
    from dlmeval.models.nemotron_diffusion.bare import spec as bare_spec  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415
    from dlmeval.build.testing import compile_loaded  # noqa: PLC0415

    m = tiny.to(DEV)
    sp = bare_spec(m.config, adaptations=("guesses:3",))
    fwd = BareForward(compile_loaded(sp, m.state_dict(), "cuda", kv_cache="inplace", kv_bias="inplace",
                                     kv_attn="tir", gqa="stack"), sp, DEV)
    hf_forward = m.forward
    try:
        for n in (5, 37):
            prompt = _prompt(n)
            with torch.no_grad():
                ref, _ = m.generate(prompt.clone(), temperature=0.0, **GEN)
            m.forward, m.dlm_guesses = fwd, 3
            st = Stats()
            got, _ = generate(m, prompt.clone(), guesses=3, stats=st, **GEN)
            m.forward = hf_forward
            del m.dlm_guesses
            assert torch.equal(got, ref), f"prompt {n}"
            assert st.calls == st.forwards and st.summary()["guesses_accepted"] > 0
    finally:
        m.forward = hf_forward
        m.__dict__.pop("dlm_guesses", None)
    assert any(k.startswith("block_m") and v for k, v in fwd.calls.items())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_device_transfer_and_eos_equal_reference(tiny, dtype):
    """plan 20261214-ws-guessed-forward-host-cost: apply_transfer(prep_transfer(logits)) equals the checkpoint's
    `_get_transfer_index` and commit, and eos_break_dev its EOS break, on random states (bf16: ties)."""
    import sys

    from dlmeval.models.nemotron_diffusion.multistep import apply_transfer, eos_break_dev, prep_transfer

    ref = sys.modules[type(tiny).generate.__module__]
    mask_id = tiny.mask_token_id

    def eos_ref(block):
        eos_mask = block == EOS
        if not eos_mask.any(dim=1).any():
            return False
        after_eos = eos_mask.cumsum(dim=1).bool()
        mask_before = (block == mask_id) & ~after_eos
        return bool((eos_mask.any(dim=1) & ~mask_before.any(dim=1)).any())

    g = torch.Generator().manual_seed(2)
    for t in range(300):
        L = 16
        state = torch.randint(12, 40, (1, L), generator=g)
        state[torch.rand(1, L, generator=g) < 0.6] = mask_id
        if t % 9 == 0:
            state[:] = mask_id
        if t % 11 == 0:
            state[:] = 13  # no mask: k = 0
        if t % 5 == 0:
            state[0, int(torch.randint(0, L, (1,), generator=g))] = EOS
        logits = (torch.randn(1, L, 48, generator=g) * (0.3 if t % 2 else 3)).to(dtype).to(DEV)
        state = state.to(DEV)
        for thr in (0.9, 0.3, 0.0):
            mask_idx = state == mask_id
            x0, tr = ref._get_transfer_index(logits, 0.0, mask_idx, state, num_transfer_tokens=None, threshold=thr)
            want = state.clone()
            want[tr] = x0[tr]
            assert torch.equal(apply_transfer(state, prep_transfer(ref, logits), mask_id, thr), want)
        assert bool(eos_break_dev(state, EOS, mask_id)) == eos_ref(state)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_batched_prep_and_eos_equal_per_candidate(tiny, dtype):
    """plan 20261215-ws-guessed-call-op-count: prep_transfer over stacked logits and eos_break_rows equal
    prep_transfer / eos_break_dev one candidate at a time, bitwise (bf16: ties)."""
    import sys

    from dlmeval.models.nemotron_diffusion.multistep import eos_break_dev, eos_break_rows, prep_transfer

    ref = sys.modules[type(tiny).generate.__module__]
    mask_id = tiny.mask_token_id
    g = torch.Generator().manual_seed(6)
    for t in range(200):
        n, L = 1 + t % 4, 16
        blocks = torch.randint(12, 40, (n, L), generator=g)
        blocks[torch.rand(n, L, generator=g) < 0.5] = mask_id
        blocks[torch.rand(n, L, generator=g) < 0.1] = EOS
        logits = (torch.randn(n, L, 48, generator=g) * (0.3 if t % 2 else 3)).to(dtype).to(DEV)
        blocks = blocks.to(DEV)
        x0, x0_p, lg = prep_transfer(ref, logits)
        rows = eos_break_rows(blocks, EOS, mask_id)
        for i in range(n):
            a, b, c = prep_transfer(ref, logits[i:i + 1])
            assert torch.equal(a, x0[i:i + 1]) and torch.equal(b, x0_p[i:i + 1]) and torch.equal(c, lg[i:i + 1])
            assert bool(rows[i]) == bool(eos_break_dev(blocks[i:i + 1], EOS, mask_id))
