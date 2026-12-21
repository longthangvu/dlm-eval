"""Log-likelihood scoring rules shared by the HF ports (MMLU, GPQA).

Two rules:

* `ar_loglik`: causal LMs (WeDLM; Nemotron in AR mode). One forward over context+continuation,
  sum of log p(token_i | tokens_<i) over the continuation.
* `masked_loglik`: diffusion LMs. The continuation is replaced with mask tokens and scored in one
  forward pass, the rule Fast-dLLM v2's HF runner uses (`dlmeval/models/fast_dllm_v2/runners.py`).
  `shift=True` for models that predict position i from position i-1's output (Dream-style CoDA,
  Fast-dLLM v2); `shift=False` for models that predict a masked position at that position (LLaDA,
  BD3LM, SDAR). `block_size` pads the sequence with masks to a whole number of blocks, with an EOS
  right after the continuation, as Fast-dLLM v2 does for its block-causal attention.

`logits_fn(ids: list[int]) -> torch.Tensor[len(ids), vocab]` runs the model; the port supplies it
(it knows the model's call convention and attention mask).
"""

from __future__ import annotations

from typing import Callable


def _sum_logprob(logits, targets) -> float:
    import torch  # noqa: PLC0415

    lp = torch.log_softmax(logits.float(), dim=-1)
    t = torch.tensor(targets, device=lp.device)
    return float(lp.gather(-1, t.unsqueeze(-1)).squeeze(-1).sum().item())


def ar_loglik(logits_fn: Callable, context: list[int], continuation: list[int]) -> tuple[float, bool]:
    """Causal-LM log-likelihood and whether the continuation is the greedy one."""
    seq = context + continuation
    logits = logits_fn(seq)  # [len(seq), V]
    pred = logits[len(context) - 1: len(seq) - 1]
    greedy = bool((pred.argmax(-1).tolist() == continuation))
    return _sum_logprob(pred, continuation), greedy


def masked_loglik(logits_fn: Callable, context: list[int], continuation: list[int], *, mask_id: int,
                  shift: bool, block_size: int | None = None, eos_id: int | None = None) -> tuple[float, bool]:
    """Mask the whole continuation and score it in one forward pass. is_greedy is always False,
    as in the Fast-dLLM v2 runner (lm-eval only uses it for greedy-match metrics)."""
    x = context + [mask_id] * len(continuation)
    end = len(x)
    if block_size:
        pad = -len(x) % block_size
        if pad:
            x += [mask_id] * pad
            if eos_id is not None:
                x[end] = eos_id
    logits = logits_fn(x)
    if shift:
        import torch  # noqa: PLC0415

        logits = torch.cat([logits[:1], logits[:-1]], dim=0)
    return _sum_logprob(logits[len(context):end], continuation), False
