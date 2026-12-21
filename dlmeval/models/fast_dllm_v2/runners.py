"""Fast-dLLM v2's HF reference runner: the checkpoint's own trust_remote_code `generate`, or this
port's loop (multistep.py) when guesses are verified per forward."""

from __future__ import annotations

import time


from dlmeval.run.runner import HFRunner

from dlmeval.models.fast_dllm_v2 import config

GEN_KEYS = ("small_block_size", "threshold", "top_p", "temperature", "use_block_cache")


def _check_sampling(gen: dict) -> None:
    if gen["temperature"] != 0.0:
        raise NotImplementedError("only greedy decoding (temperature=0) is supported")
    if gen["top_p"] <= 0:
        raise ValueError("top_p must be positive")


class _Decoding:
    """Decoding settings shared by both runners; per-request overrides come from lm-eval gen kwargs."""

    def _init_decoding(self, block_size, small_block_size, threshold, top_p, temperature, use_block_cache,
                       mask_id, stop_token):
        self.block_size = int(block_size)
        self.gen = {"small_block_size": int(small_block_size), "threshold": float(threshold), "top_p": float(top_p),
                    "temperature": float(temperature), "use_block_cache": bool(use_block_cache)}
        self.mask_id, self.stop_token = mask_id, stop_token

    def _resolve_tokens(self) -> None:
        def first(*values):
            return next(v for v in values if v is not None)

        if self.mask_id is None:
            self.mask_id = first(getattr(self.tokenizer, "mask_token_id", None), config.MASK_ID)
        if self.stop_token is None:
            self.stop_token = first(getattr(self.tokenizer, "eos_token_id", None), config.STOP_TOKEN)

    def _request_gen(self, overrides: dict) -> dict:
        if "block_size" in overrides and int(overrides["block_size"]) != self.block_size:
            raise ValueError("block_size is fixed per runner")
        gen = dict(self.gen, **{k: overrides[k] for k in GEN_KEYS if k in overrides})
        _check_sampling(gen)
        return gen

    def _decoding_summary(self) -> dict:
        return {"generation_config": {"max_new_tokens": self.max_new_tokens, "block_size": self.block_size,
                                      **self.gen, "mask_id": self.mask_id, "stop_token": self.stop_token}}


class FastDLLMHFRunner(_Decoding, HFRunner):
    """The checkpoint's own block-diffusion `generate` (trust_remote_code) at the pinned revision."""

    def __init__(self, *, block_size: int = config.BLOCK_SIZE, small_block_size: int = config.SMALL_BLOCK_SIZE,
                 threshold: float = config.THRESHOLD, top_p: float = 0.95, temperature: float = 0.0,
                 use_block_cache: bool = True, mask_id: int | None = None, stop_token: int | None = None,
                 guesses: int | str = 0, guesses_impl: str = "auto", **kwargs):
        super().__init__(config.HF_ID, config.HF_REVISION, **kwargs)
        self._init_decoding(block_size, small_block_size, threshold, top_p, temperature, use_block_cache,
                            mask_id, stop_token)
        # guesses: guessed window states per window step.
        # guesses_impl: "auto" = our loop (multistep.py) only when guesses > 0, "ours" = always (the d=0
        # identity check against the checkpoint's generate)
        self.guesses, self.guesses_impl = int(guesses), str(guesses_impl)
        if self.guesses_impl not in ("auto", "ours"):
            raise ValueError("guesses_impl must be auto or ours")

    def load(self) -> None:
        if self.model is None:
            super().load()
            self._resolve_tokens()

    def _generate(self, prompt_ids, max_new_tokens, **overrides):
        import torch  # noqa: PLC0415

        gen = self._request_gen(overrides)
        start = time.perf_counter()
        prefill: dict = {}

        # The remote generate() calls the module once on the near-full prompt before its block
        # loop (true prefill whenever the prompt exceeds a block); time that boundary.
        def mark_prefill(*_args):
            if "s" not in prefill:
                self._sync()
                prefill["s"] = time.perf_counter() - start
                hook.remove()

        hook = self.model.register_forward_hook(mark_prefill)
        stats = None
        try:
            if self.guesses or self.guesses_impl == "ours":
                if not gen["use_block_cache"]:
                    raise ValueError("guesses: use_block_cache only")
                from dlmeval.run.multistep_driver import Stats  # noqa: PLC0415

                from dlmeval.models.fast_dllm_v2.multistep import generate  # noqa: PLC0415

                stats = Stats()
                out = generate(self.model, torch.tensor([prompt_ids], device=self.model.device),
                               max_new_tokens=max_new_tokens, mask_id=int(self.mask_id),
                               threshold=gen["threshold"], small_block_size=gen["small_block_size"],
                               block_size=self.block_size, stop_token=int(self.stop_token), top_p=gen["top_p"],
                               temperature=gen["temperature"], guesses=self.guesses, stats=stats)
            else:
                out = self.model.generate(
                    torch.tensor([prompt_ids], device=self.model.device), tokenizer=self.tokenizer,
                    block_size=self.block_size, max_new_tokens=max_new_tokens, mask_id=int(self.mask_id),
                    stop_token=int(self.stop_token), **gen,
                )
        finally:
            hook.remove()
        extra = {"prefill_latency_s": prefill.get("s", 0.0),
                 **({"multistep": stats.summary()} if stats is not None else {})}
        return out[0][len(prompt_ids):].tolist(), extra

    def _loglikelihood(self, context_ids, continuation_ids):
        """Mask the whole continuation and score it in one forward pass (the official harness masks
        only the first continuation token; identical for single-token MMLU choices)."""
        import torch  # noqa: PLC0415

        seq = context_ids + continuation_ids
        x = context_ids + [self.mask_id] * len(continuation_ids)
        pad = -len(seq) % self.block_size
        if pad:
            x += [self.mask_id] * pad
            if self.tokenizer.eos_token_id is not None:
                x[len(seq)] = self.tokenizer.eos_token_id
        with torch.no_grad():
            logits = self.model(torch.tensor([x], device=self.model.device)).logits
        shifted = torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)
        log_probs = torch.log_softmax(shifted[0, len(context_ids):len(seq), :].float(), dim=-1)
        target = torch.tensor(continuation_ids, device=self.model.device)
        return float(log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum().item()), False

    def summary_extra(self) -> dict:
        # keep HFRunner's block (device name, versions, peak memory): profile reports read "memory"
        out = {**super().summary_extra(), "device": self.device, **self._decoding_summary()}
        out["generation_config"].update(guesses=self.guesses, guesses_impl=self.guesses_impl)
        return out
