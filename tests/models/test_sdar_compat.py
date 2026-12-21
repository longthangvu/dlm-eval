"""SDAR compat stubs (CPU): the flash-attn replacements compute what the kernels compute."""

import pytest

torch = pytest.importorskip("torch")

from dlmeval.models.sdar import hf_compat  # noqa: E402


def test_rms_norm_stub_matches_fp32_reference():
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    w = torch.randn(64, dtype=torch.bfloat16)
    y = hf_compat._rms_norm_fn(x, w, eps=1e-6)
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
    assert y.dtype == torch.bfloat16 and torch.equal(y, ref)


def test_flash_attn_func_stub_is_bidirectional_gqa_attention():
    b, s, h, kvh, d = 1, 6, 4, 2, 8
    q, k, v = torch.randn(b, s, h, d), torch.randn(b, s, kvh, d), torch.randn(b, s, kvh, d)
    out = hf_compat._flash_attn_func(q, k, v, causal=False, softmax_scale=d ** -0.5)
    kk, vv = k.repeat_interleave(h // kvh, dim=2), v.repeat_interleave(h // kvh, dim=2)
    att = torch.softmax(torch.einsum("bqhd,bkhd->bhqk", q, kk) * d ** -0.5, dim=-1)
    ref = torch.einsum("bhqk,bkhd->bqhd", att, vv)
    assert out.shape == (b, s, h, d) and torch.allclose(out, ref, atol=1e-5)


def test_apply_is_idempotent_and_installs_loss_kwargs():
    import sys

    try:
        hf_compat.apply()
        hf_compat.apply()
        import flash_attn
        import transformers.utils as tu
        from flash_attn.ops.triton.layer_norm import rms_norm_fn

        assert hasattr(tu, "LossKwargs") and rms_norm_fn is hf_compat._rms_norm_fn
        assert getattr(flash_attn, "__dlm_stub__", False)
    finally:
        hf_compat.remove()
    assert "flash_attn" not in sys.modules  # other tests in this session see no stub


def test_host_block_mask_equals_the_block_rows_of_the_block_causal_mask():
    from dlmeval.models.sdar.decode import host_block_mask

    bl, n = 4, 5
    full = torch.tril(torch.ones(n, n)).repeat_interleave(bl, 0).repeat_interleave(bl, 1).unsqueeze(0)
    for b in range(n):
        rows = full[:, b * bl:(b + 1) * bl, :(b + 1) * bl]
        m = host_block_mask(b, bl)
        assert m.device.type == "cpu" and torch.equal(m, rows.bool())
        assert bool(torch.all(m))  # the decoding branch of SDARAttention.forward


# ---- merge_commit (plan 20261127, Phase 5): a tiny random SDAR from the pinned remote code, CPU fp32

_TINY = dict(num_hidden_layers=2, hidden_size=128, intermediate_size=256, num_attention_heads=4,
             num_key_value_heads=2, head_dim=32, vocab_size=512, tie_word_embeddings=False)


@pytest.fixture(scope="module")
def tiny_sdar():
    transformers = pytest.importorskip("transformers")
    from dlmeval.models.sdar import config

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
    model = transformers.AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32)
    yield model.eval()
    hf_compat.remove()


class _NoMask(torch.nn.Module):
    """The tiny model with the mask token's logit at -inf (random weights could otherwise keep
    re-predicting it, and a block would never finish)."""

    def __init__(self, model, mask_id):
        super().__init__()
        self.inner, self.mask_id = model, mask_id
        self.calls = []

    @property
    def device(self):
        return self.inner.device

    def forward(self, *args, **kwargs):
        self.calls.append((args[0].shape[1], bool(kwargs.get("store_kv"))))
        out = self.inner(*args, **kwargs)
        out.logits[..., self.mask_id] = float("-inf")
        return out


@pytest.mark.parametrize("prompt_len", [8, 10])
def test_merge_commit_decodes_the_same_tokens_with_fewer_forwards(tiny_sdar, prompt_len):
    from dlmeval.models.sdar.decode import block_diffusion_generate

    mask = 511
    prompt = torch.randint(0, 500, (1, prompt_len), generator=torch.Generator().manual_seed(prompt_len))
    runs = {}
    for merge in (False, True):
        m = _NoMask(tiny_sdar, mask)
        x, nfe = block_diffusion_generate(m, prompt, mask, gen_length=24, block_length=4, denoising_steps=4,
                                          confidence_threshold=0.9, merge_commit=merge)
        runs[merge] = (x, nfe, m.calls)
    (x0, nfe0, calls0), (x1, nfe1, calls1) = runs[False], runs[True]
    assert torch.equal(x0, x1)
    # calls[0] is the 8-row prefill (store_kv too); after it, every finished block's commit (4 rows) and,
    # with merge_commit, the merged first steps (8 rows)
    commits = sum(1 for rows, store in calls0[1:] if store and rows == 4)
    merged = sum(1 for rows, store in calls1[1:] if store and rows == 8)
    assert commits > 2 and not any(store and rows == 4 for rows, store in calls1[1:])
    assert merged == commits - 1  # the last block's commit is not needed either
    assert nfe1 == nfe0 - commits


def test_merged_forward_commits_the_same_cache(tiny_sdar):
    """After the merged forward + crop, the cache holds what a separate commit forward stores."""
    from transformers.cache_utils import DynamicCache

    from dlmeval.models.sdar.decode import _merged_forward

    B, k = 4, 2  # blocks 0..1 committed (prefill), block 2 finished, block 3 next
    ids = torch.randint(0, 500, (1, 4 * B), generator=torch.Generator().manual_seed(1))
    n = 4
    mask = torch.tril(torch.ones(n, n)).repeat_interleave(B, 0).repeat_interleave(B, 1).unsqueeze(0)
    pos = torch.arange(n * B).unsqueeze(0)

    def prefilled():
        c = DynamicCache()
        tiny_sdar(ids[:, :k * B], attention_mask=mask[:, :k * B, :k * B], position_ids=pos[:, :k * B],
                  past_key_values=c, use_cache=True, store_kv=True)
        return c

    ref = prefilled()
    blk = slice(k * B, (k + 1) * B)
    tiny_sdar(ids[:, blk], attention_mask=torch.ones(1, B, (k + 1) * B, dtype=torch.bool), position_ids=pos[:, blk],
              past_key_values=ref, use_cache=True, store_kv=True)
    want = tiny_sdar(ids[:, (k + 1) * B:], attention_mask=torch.ones(1, B, (k + 2) * B, dtype=torch.bool),
                     position_ids=pos[:, (k + 1) * B:], past_key_values=ref, use_cache=True, store_kv=False).logits

    got_cache = prefilled()
    got = _merged_forward(tiny_sdar, ids[:, blk], ids[:, (k + 1) * B:], got_cache, mask, pos, k + 1, B)
    assert got_cache.get_seq_length() == (k + 1) * B
    for layer in range(len(ref)):
        for a, b in zip(ref[layer], got_cache[layer]):
            torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
