"""Nemotron-Labs-Diffusion's bare-TVM spec (plan 20261128, Phase 1) against the pinned remote modeling
code: a tiny random fp32 model of the remote class (YaRN RoPE, GQA, head_dim != hidden / heads) runs
its own `generate` (diffusion mode, causal context) once with the HF forward and once with the bare
shim as `forward`. Every call's logits and the decoded tokens must match. The causal loglikelihood
forward is checked too."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tvm")

from dlmeval.models.nemotron_diffusion import config  # noqa: E402
from dlmeval import hf  # noqa: E402
from dlmeval.build.testing import compile_loaded, devices  # noqa: E402

VOCAB, EOS = 256, 11


@pytest.fixture(scope="module")
def tiny():
    try:
        cfg = copy.deepcopy(hf.config(config.HF_ID, config.HF_REVISION))
    except OSError:
        pytest.skip("Nemotron config not in the local HF cache")
    for k, v in dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=32).items():
        setattr(cfg, k, v)
    torch.manual_seed(0)
    m = transformers.AutoModel.from_config(cfg, trust_remote_code=True, dtype=torch.float32)
    for p in m.parameters():  # visible norm weights
        p.data.normal_(1.0, 0.2) if p.dim() == 1 else None
    return m.eval()


_BUILDS = [(d, b) for d in devices() for b in ("concat", "last")] + \
    ([("cuda", "graph")] if "cuda" in devices() else [])


@pytest.fixture(scope="module", params=_BUILDS, ids="-".join)
def shim(request, tiny):
    from dlmeval.models.nemotron_diffusion.bare import spec as bare_spec  # noqa: PLC0415
    from dlmeval.run.bare_runner import BareForward  # noqa: PLC0415

    sp = bare_spec(tiny.config)
    assert sp.config.rope_inv_freq is not None and sp.config.head_dim * sp.config.num_heads != sp.config.hidden_size
    device, build = request.param
    tdev = "cuda:0" if device == "cuda" else "cpu"
    # "graph": the exporter's GPU stack, R1 over the in-place kinds with a past
    opts = (dict(kv_cache="inplace", kv_attn="tir", cuda_graph=["block", "commit"], kv_cap=256)
            if build == "graph" else {})
    fwd = BareForward(compile_loaded(sp, tiny.state_dict(), device, last_logits=build != "concat", **opts), sp, tdev)
    assert ("prefill_last" in fwd.kinds) == (build != "concat") and "commit_last" not in fwd.kinds
    assert ("commit" in fwd.graph_kinds) == (build == "graph")
    return tdev, fwd


def _recording(fn, log):
    def w(*a, **k):
        out = fn(*a, **k)
        log.append((bool(k.get("use_causal_mask")), bool(k.get("use_cache")), out.logits.detach().float().cpu()))
        return out

    return w


@pytest.mark.parametrize("prompt_len", [5, 37])
def test_generate_matches_hf(tiny, shim, prompt_len):
    tdev, fwd = shim
    m = tiny.to(tdev)
    prompt = torch.randint(12, VOCAB, (1, prompt_len), generator=torch.Generator().manual_seed(prompt_len)).to(tdev)
    logs = {"hf": [], "bare": []}
    hf_forward = m.forward
    outs = {}
    try:
        for name, fn in (("hf", hf_forward), ("bare", fwd)):
            m.forward = _recording(fn, logs[name])
            with torch.no_grad():
                outs[name] = m.generate(prompt.clone(), max_new_tokens=64, block_length=config.BLOCK_LENGTH,
                                        threshold=0.9, temperature=0.0, eos_token_id=EOS)
    finally:
        m.forward = hf_forward
    (xh, nh), (xb, nb) = outs["hf"], outs["bare"]
    assert [(c, u) for c, u, _ in logs["bare"]] == [(c, u) for c, u, _ in logs["hf"]]
    assert {(c, u) for c, u, _ in logs["hf"]} == {(True, True), (False, False)}
    last = "prefill_last" in fwd.kinds
    for i, ((c, u, a), (_, _, b)) in enumerate(zip(logs["hf"], logs["bare"])):
        if last and i == 0:  # the stored prompt prefill: its last row only
            assert b.shape[1] == 1
            a = a[:, -1:]
        assert b.shape == a.shape, f"call {i}: {tuple(b.shape)} vs {tuple(a.shape)}"
        torch.testing.assert_close(b, a, atol=2e-4, rtol=2e-4, msg=lambda s, i=i: f"call {i}: {s}")
    assert torch.equal(xb, xh) and nb == nh


def test_causal_loglikelihood_forward_matches_hf(tiny, shim):
    from dlmeval.models.nemotron_diffusion.runners import _set_diffusion_lm  # noqa: PLC0415

    tdev, fwd = shim
    m = tiny.to(tdev)
    x = torch.randint(12, VOCAB, (1, 23), device=tdev)
    _set_diffusion_lm(m, False)
    try:
        with torch.no_grad():
            ref = m(x, use_causal_mask=True).logits
    finally:
        _set_diffusion_lm(m, True)
    with torch.no_grad():
        got = fwd(x, use_causal_mask=True).logits
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-4, rtol=2e-4)


def test_guesses_are_opt_in_and_route(tiny):
    """plan 20261212-ws-multistep-guess-verify: `block_m{d}` only with the adaptation; a segment call of
    32-row states over a cache routes to it and never stores."""
    from dlmeval.models.nemotron_diffusion.bare import spec as bare_spec  # noqa: PLC0415
    from dlmeval.build.spec import Call, Route  # noqa: PLC0415

    assert [k.name for k in bare_spec(tiny.config).kinds] == ["prefill", "block", "commit"]
    sp = bare_spec(tiny.config, adaptations=("guesses:3",))
    assert [k.name for k in sp.kinds][3:] == ["block_m1", "block_m2", "block_m3"]
    past = transformers.DynamicCache()
    past.update(torch.zeros(1, 2, 40, 32), torch.zeros(1, 2, 40, 32), 0)
    B = config.BLOCK_LENGTH
    call = Call(torch.zeros(1, 2 * B, dtype=torch.long), None, None, past, {"dlm_segments": [{"rows": B}] * 2})
    assert sp.route(call) == Route("block_m1", False)
