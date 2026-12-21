"""SDAR's bare-TVM spec (plan 20261128, Phase 1) against the pinned remote modeling code: a tiny
random fp32 SDAR runs `decode.block_diffusion_generate` once with the HF forward and once with the
bare shim as `forward`. Every call's logits and the decoded tokens must match. The prompts cover a
prompt shorter than a block (no prefill) and prefill plus a partial block. The block-causal scoring
forward (`block_logits`) is checked too."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tvm")

from dlmeval.models.sdar import config  # noqa: E402
from dlmeval.models.sdar import hf_compat  # noqa: E402
from dlmeval.build.testing import compile_loaded, devices  # noqa: E402

_TINY = dict(num_hidden_layers=2, hidden_size=128, intermediate_size=256, num_attention_heads=4,
             num_key_value_heads=2, head_dim=32, vocab_size=512, tie_word_embeddings=False)
MASK = 511


@pytest.fixture(scope="module")
def tiny():
    hf_compat.apply()
    try:
        cfg = transformers.AutoConfig.from_pretrained(config.HF_ID, revision=config.HF_REVISION, trust_remote_code=True,
                                                      local_files_only=True)
    except OSError:
        hf_compat.remove()
        pytest.skip("SDAR config not in the local HF cache")
    for k, v in _TINY.items():
        setattr(cfg, k, v)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    m = transformers.AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32)
    for p in m.parameters():  # visible norm weights
        p.data.normal_(1.0, 0.2) if p.dim() == 1 else None
    yield m.eval()
    hf_compat.remove()


class _Model(torch.nn.Module):
    """`fn` as the model the loop calls, recording each call's logits; the mask token's logit is -inf
    (random weights could keep re-predicting it)."""

    def __init__(self, fn, device):
        super().__init__()
        self.fn, self._device, self.log = fn, torch.device(device), []

    @property
    def device(self):
        return self._device

    def forward(self, *args, **kwargs):
        out = self.fn(*args, **kwargs)
        out.logits[..., MASK] = float("-inf")
        self.log.append((args[0].shape[1], bool(kwargs.get("store_kv")), out.logits.detach().float().cpu()))
        return out


@pytest.fixture(scope="module", params=devices())
def shim(request, tiny):
    from dlmeval.models.sdar.bare import spec as bare_spec  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    sp = bare_spec(tiny.config)
    tdev = "cuda:0" if request.param == "cuda" else "cpu"
    return tdev, BareForward(compile_loaded(sp, tiny.state_dict(), request.param), sp, tdev)


@pytest.mark.parametrize("prompt_len", [3, 10])
def test_generate_matches_hf(tiny, shim, prompt_len):
    from dlmeval.models.sdar.decode import block_diffusion_generate  # noqa: PLC0415

    tdev, fwd = shim
    m = tiny.to(tdev)
    prompt = torch.randint(0, 500, (1, prompt_len), generator=torch.Generator().manual_seed(prompt_len)).to(tdev)
    runs = {}
    for name, fn in (("hf", m), ("bare", fwd)):
        mm = _Model(fn, tdev)
        x, nfe = block_diffusion_generate(mm, prompt, MASK, gen_length=24, block_length=config.BLOCK_LENGTH,
                                          denoising_steps=config.DENOISING_STEPS, confidence_threshold=0.9)
        runs[name] = (x, nfe, mm.log)
    (xh, nh, lh), (xb, nb, lb) = runs["hf"], runs["bare"]
    assert [(r, s) for r, s, _ in lb] == [(r, s) for r, s, _ in lh]
    assert any(s for _, s, _ in lh) and any(not s for _, s, _ in lh)
    for i, ((_, _, a), (_, _, b)) in enumerate(zip(lh, lb)):
        torch.testing.assert_close(b, a, atol=2e-4, rtol=2e-4, msg=lambda s, i=i: f"call {i}: {s}")
    assert torch.equal(xb, xh) and nb == nh


def test_block_logits_matches_hf(tiny, shim):
    from dlmeval.models.sdar.decode import block_logits  # noqa: PLC0415

    tdev, fwd = shim
    m = tiny.to(tdev)
    ids = torch.randint(0, 500, (12,), generator=torch.Generator().manual_seed(7)).tolist()
    with torch.no_grad():
        ref = block_logits(m, ids, config.BLOCK_LENGTH)
        got = block_logits(_Model(fwd, tdev), ids, config.BLOCK_LENGTH)
    ref[..., MASK] = float("-inf")
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-4, rtol=2e-4)


# -- the commit fold (plan 20261212, Phase 3): export --fold --kv-bias inplace ---------------------

FOLD_BUILDS = {
    "fold_dense": dict(kv_cache="inplace", kv_bias="inplace"),
    "fold_tir": dict(kv_cache="inplace", kv_bias="inplace", kv_attn="tir", gqa="stack"),
}


@pytest.fixture(scope="module", params=list(FOLD_BUILDS))
def fold_shim(request, tiny):
    if "cuda" not in devices():
        pytest.skip("the in-place cache needs CUDA")
    from dlmeval.models.sdar.bare import spec as bare_spec  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    sp = bare_spec(tiny.config, adaptations=("fold",))
    loaded = compile_loaded(sp, tiny.state_dict(), "cuda", **FOLD_BUILDS[request.param])
    assert "fold" in loaded.meta["kv_inplace_kinds"]
    return BareForward(loaded, sp, "cuda:0")


def _generate(fn, prompt, merge_commit):
    from dlmeval.models.sdar.decode import block_diffusion_generate  # noqa: PLC0415

    mm = _Model(fn, "cuda:0")
    x, nfe = block_diffusion_generate(mm, prompt, MASK, gen_length=24, block_length=config.BLOCK_LENGTH,
                                      denoising_steps=config.DENOISING_STEPS, confidence_threshold=0.9,
                                      merge_commit=merge_commit)
    return x, nfe, mm.log


@pytest.mark.parametrize("prompt_len", [3, 10])
def test_fold_matches_hf_fold(tiny, fold_shim, prompt_len):
    """The bare fold build runs the loop's merged forwards (2B rows, the loop's block-causal mask as
    the bias, all rows stored, then the loop's crop) with every call's logits equal to HF's merged
    loop, the same tokens, no fallback copy of the cache, and the same tokens as the reference loop
    without the fold."""
    m = tiny.to("cuda:0")
    prompt = torch.randint(0, 500, (1, prompt_len), generator=torch.Generator().manual_seed(prompt_len)).to("cuda:0")
    copies = fold_shim.kv.fallback_copies if fold_shim.kv is not None else 0
    xh, nh, lh = _generate(m, prompt, True)
    xb, nb, lb = _generate(fold_shim, prompt, True)
    assert [(r, s) for r, s, _ in lb] == [(r, s) for r, s, _ in lh]
    assert any(r == 2 * config.BLOCK_LENGTH for r, _, _ in lb), "no merged forward ran"
    for i, ((_, _, a), (_, _, b)) in enumerate(zip(lh, lb)):
        torch.testing.assert_close(b, a, atol=2e-4, rtol=2e-4, msg=lambda s, i=i: f"call {i}: {s}")
    assert torch.equal(xb, xh) and nb == nh
    assert fold_shim.calls["fold"] > 0
    assert fold_shim.kv.fallback_copies == copies, "the cropped cache was copied back into the buffer"
    x_ref, n_ref, _ = _generate(m, prompt, False)
    assert torch.equal(xb, x_ref), "the fold changed the decoded tokens"
    assert nb < n_ref


def test_fold_is_opt_in(tiny):
    """Without the adaptation the spec has no `fold` kind and a 2B-row call raises, as before."""
    from dlmeval.models.sdar.bare import spec as bare_spec  # noqa: PLC0415
    from dlmeval.build.spec import Call  # noqa: PLC0415

    sp = bare_spec(tiny.config)
    assert [k.name for k in sp.kinds] == ["prefill", "block"]
    past = transformers.DynamicCache()
    past.update(torch.zeros(1, 2, 4, 32), torch.zeros(1, 2, 4, 32), 0)
    call = Call(torch.zeros(1, 2 * config.BLOCK_LENGTH, dtype=torch.long), None, None, past, {"store_kv": True})
    with pytest.raises(ValueError, match="--fold"):
        sp.route(call)
    fsp = bare_spec(tiny.config, adaptations=("fold",))
    assert [k.name for k in fsp.kinds] == ["prefill", "block", "fold"]
    assert fsp.route(call).kind == "fold"


def test_guesses_are_opt_in_and_route(tiny):
    """plan 20261212-ws-multistep-guess-verify: `block_m{d}` only with the adaptation, next to the fold;
    a segment call routes to it and never stores."""
    from dlmeval.models.sdar.bare import spec as bare_spec  # noqa: PLC0415
    from dlmeval.build.spec import Call  # noqa: PLC0415

    sp = bare_spec(tiny.config, adaptations=("fold", "guesses:2"))
    assert [k.name for k in sp.kinds] == ["prefill", "block", "fold", "block_m1", "block_m2"]
    past = transformers.DynamicCache()
    past.update(torch.zeros(1, 2, 4, 32), torch.zeros(1, 2, 4, 32), 0)
    segs = [{"rows": config.BLOCK_LENGTH}] * 3
    call = Call(torch.zeros(1, 3 * config.BLOCK_LENGTH, dtype=torch.long), None, None, past, {"dlm_segments": segs})
    assert sp.route(call) == __import__("dlmeval.build.spec", fromlist=["Route"]).Route("block_m2", False)
    with pytest.raises(ValueError, match="guesses"):
        bare_spec(tiny.config, adaptations=("guesses:1",)).route(call)
