"""Hugging Face loading at a pinned revision (weights and trust_remote_code modeling code)."""

from __future__ import annotations

import os


def _kw(revision: str | None) -> dict:
    return {"trust_remote_code": True, "revision": revision, "token": os.getenv("HF_TOKEN")}


def config(hf_id: str, revision: str | None):
    from transformers import AutoConfig  # noqa: PLC0415

    return AutoConfig.from_pretrained(hf_id, **_kw(revision))


def tokenizer(hf_id: str, revision: str | None):
    from transformers import AutoTokenizer  # noqa: PLC0415

    return AutoTokenizer.from_pretrained(hf_id, **_kw(revision))


AUTO_CLASSES = {"causal_lm": "AutoModelForCausalLM", "model": "AutoModel", "masked_lm": "AutoModelForMaskedLM"}


def _dtype(torch_dtype):
    import torch  # noqa: PLC0415

    return getattr(torch, torch_dtype) if isinstance(torch_dtype, str) and torch_dtype != "auto" else torch_dtype


def model(hf_id: str, revision: str | None, device: str = "cuda:0", torch_dtype="auto", auto_class: str = "causal_lm",
          **load_kwargs):
    """The model at a pinned revision, in eval mode on `device`.

    auto_class: which transformers Auto class the checkpoint's `auto_map` registers ("causal_lm",
    "model", "masked_lm"). MPS: loaded on CPU then moved, because `device_map="mps"` is not reliable
    with accelerate 0.34."""
    import transformers  # noqa: PLC0415

    if revision is None:
        raise ValueError(f"{hf_id}: refusing to load an unpinned revision")
    cls = getattr(transformers, AUTO_CLASSES[auto_class])
    kw = {"dtype": _dtype(torch_dtype), **_kw(revision), **load_kwargs}  # 4.56+ name of torch_dtype
    if device.startswith("mps"):
        m = cls.from_pretrained(hf_id, **kw).to(device)
    else:
        m = cls.from_pretrained(hf_id, device_map=device, **kw)
    check_tied_head(m, hf_id, revision)
    drop_checkpoint_cache(hf_id, revision)
    return m.eval()


def drop_checkpoint_cache(hf_id: str, revision: str) -> None:
    """Evict a loaded checkpoint's safetensors from the page cache (Linux; a no-op elsewhere).

    On orin a freshly downloaded or loaded snapshot left 5-7 GB of cache that CUDA allocations could
    not reclaim in time. This is the
    rule `dlmeval.artifact.drop_page_cache` already applies to TVM params."""
    from dlmeval.artifact import drop_page_cache  # noqa: PLC0415

    try:
        files = set(_checkpoint_files(hf_id, revision).values())
    except Exception:  # noqa: BLE001  not a safetensors checkpoint
        return
    for path in files:
        drop_page_cache(path)


def _checkpoint_files(hf_id: str, revision: str) -> dict[str, str]:
    """{tensor name: local safetensors path} of a checkpoint."""
    import json  # noqa: PLC0415

    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    tok = os.getenv("HF_TOKEN")
    try:
        index = hf_hub_download(hf_id, "model.safetensors.index.json", revision=revision, token=tok)
        with open(index, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        return {k: hf_hub_download(hf_id, v, revision=revision, token=tok) for k, v in wm.items()}
    except Exception:  # noqa: BLE001  single-file checkpoint
        from safetensors import safe_open  # noqa: PLC0415

        path = hf_hub_download(hf_id, "model.safetensors", revision=revision, token=tok)
        with safe_open(path, "pt") as f:
            return {k: path for k in f.keys()}


def checkpoint_tensors(hf_id: str, revision: str, names) -> dict:
    """The named tensors as the checkpoint's safetensors store them (CPU, stored dtype), without
    building the model. Missing names raise KeyError."""
    from safetensors import safe_open  # noqa: PLC0415

    files = _checkpoint_files(hf_id, revision)
    missing = [n for n in names if n not in files]
    if missing:
        raise KeyError(f"{hf_id}: not in the checkpoint: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    by_file: dict[str, list[str]] = {}
    for n in names:
        by_file.setdefault(files[n], []).append(n)
    out = {}
    for path, ns in by_file.items():
        with safe_open(path, "pt") as f:
            for n in ns:
                out[n] = f.get_tensor(n)
    from dlmeval.artifact import drop_page_cache  # noqa: PLC0415

    for path in by_file:  # see drop_checkpoint_cache
        drop_page_cache(path)
    return out


def _checkpoint_keys(hf_id: str, revision: str) -> set[str]:
    return set(_checkpoint_files(hf_id, revision))


def check_tied_head(m, hf_id: str, revision: str) -> None:
    """Refuse a model whose output head was tied to the input embedding although the checkpoint
    ships a *different* head weight: transformers then silently drops the trained head (CoDA on
    4.57). Ports fix it with `tie_word_embeddings=False` in their load kwargs.
    A checkpoint that stores an identical copy of the embedding as the head (qwen3_bd3lm) is fine."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    out, inp = m.get_output_embeddings(), m.get_input_embeddings()
    if out is None or inp is None or out.weight.data_ptr() != inp.weight.data_ptr():
        return
    head = next((n for n, p in m.named_parameters(remove_duplicate=False) if p is out.weight and "embed" not in n), None)
    files = _checkpoint_files(hf_id, revision) if head is not None else {}
    emb = next((n for n in files if n.endswith("embed_tokens.weight")), None)
    if head not in files or emb is None:
        return
    with safe_open(files[head], "pt") as f:
        h = f.get_tensor(head)
    with safe_open(files[emb], "pt") as f:
        e = f.get_tensor(emb)
    if not torch.equal(h, e):
        raise RuntimeError(f"{hf_id}: '{head}' is tied to the input embedding but the checkpoint's '{head}' "
                           f"differs from '{emb}'; load with tie_word_embeddings=False")


def state_dict(hf_id: str, revision: str | None) -> dict:
    """A CPU copy of the checkpoint's state_dict, in the checkpoint's dtype."""
    m = model(hf_id, revision, device="cpu")
    return {k: v.detach() for k, v in m.state_dict().items()}
