"""HF runner for Nemotron-Labs-Diffusion-3B: the checkpoint's own `generate` (diffusion),
`ar_generate` (AR) and `linear_spec_generate` (self-speculation, no LoRA)."""

from __future__ import annotations

from dlmeval.run.runner import HFRunner
from dlmeval.run.scoring import ar_loglik

from dlmeval.models.nemotron_diffusion import config


def _set_diffusion_lm(model, value: bool) -> None:
    for layer in model.encoder.layers:
        if hasattr(layer.self_attn, "diffusion_lm"):
            layer.self_attn.diffusion_lm = value


class NemotronDiffusionHFRunner(HFRunner):
    AUTO_CLASS = "model"

    def __init__(self, *, mode: str = "diffusion", block_length: int = config.BLOCK_LENGTH,
                 threshold: float = config.THRESHOLD, weights: str = "bf16", torch_dtype="bfloat16",
                 guesses: int | str = 0, guesses_impl: str = "auto", **kwargs):
        if mode not in config.MODES:
            raise ValueError(f"mode must be one of {config.MODES}")
        kwargs.setdefault("max_new_tokens", config.MAX_NEW_TOKENS)
        super().__init__(config.HF_ID, config.HF_REVISION, torch_dtype=torch_dtype, **kwargs)
        self.mode, self.block_length, self.threshold, self.weights = mode, int(block_length), float(threshold), weights
        self.quant_report: dict | None = None
        # guesses: guessed block states per denoising step.
        # guesses_impl: "auto" = our loop (multistep.py) only when guesses > 0, "ours" = always (the d=0
        # identity check against the checkpoint's generate)
        self.guesses, self.guesses_impl = int(guesses), str(guesses_impl)
        if self.guesses_impl not in ("auto", "ours"):
            raise ValueError("guesses_impl must be auto or ours")
        if (self.guesses or self.guesses_impl == "ours") and mode != "diffusion":
            raise ValueError("guesses: mode=diffusion only")

    def _after_load(self) -> None:
        if self.weights != "bf16":
            raise ValueError("weights: bf16 only (the quantized variants are not part of this evaluation)")
        _set_diffusion_lm(self.model, True)

    def _generate(self, prompt_ids, max_new_tokens, **gen):
        import torch  # noqa: PLC0415

        eos = self.tokenizer.eos_token_id
        x = torch.tensor([prompt_ids], device=self.model.device)
        with torch.no_grad():
            stats = None
            if self.mode == "diffusion" and (self.guesses or self.guesses_impl == "ours"):
                from dlmeval.run.multistep_driver import Stats  # noqa: PLC0415

                from dlmeval.models.nemotron_diffusion.multistep import generate  # noqa: PLC0415

                stats = Stats()
                n = -(-max_new_tokens // self.block_length) * self.block_length
                out, nfe = generate(self.model, x, max_new_tokens=n, block_length=self.block_length,
                                    threshold=self.threshold, eos_token_id=eos, guesses=self.guesses, stats=stats)
            elif self.mode == "diffusion":
                n = -(-max_new_tokens // self.block_length) * self.block_length
                out, nfe = self.model.generate(x, max_new_tokens=n, block_length=self.block_length,
                                               threshold=self.threshold, temperature=0.0, eos_token_id=eos)
            elif self.mode == "ar":
                out, nfe = self.model.ar_generate(x, max_new_tokens=max_new_tokens, temperature=0.0, eos_token_id=eos)
                _set_diffusion_lm(self.model, True)  # ar_generate leaves the layers in causal mode
            else:
                out, nfe = self.model.linear_spec_generate(x, max_new_tokens=max_new_tokens,
                                                           block_length=self.block_length, temperature=0.0,
                                                           eos_token_id=eos)
                _set_diffusion_lm(self.model, True)
        ids = out[0, len(prompt_ids):].tolist()
        ids = ids[:max_new_tokens]
        if eos in ids:
            ids = ids[: ids.index(eos) + 1]
        mask_id = self.model.config.mask_token_id
        extra = {"nfe": int(nfe), **({"multistep": stats.summary()} if stats is not None else {})}
        return [t for t in ids if t != mask_id], extra

    def _logits_causal(self, ids):
        import torch  # noqa: PLC0415

        _set_diffusion_lm(self.model, False)
        try:
            return self.model(torch.tensor([ids], device=self.model.device), use_causal_mask=True).logits[0]
        finally:
            _set_diffusion_lm(self.model, True)

    def _loglikelihood(self, context_ids, continuation_ids):
        import torch  # noqa: PLC0415

        with torch.no_grad():
            return ar_loglik(self._logits_causal, context_ids, continuation_ids)

    def summary_extra(self) -> dict:
        return {**super().summary_extra(), "weights": self.weights, "quant_report": self.quant_report,
                "generation_config": {"mode": self.mode, "max_new_tokens": self.max_new_tokens,
                                      "block_length": self.block_length, "threshold": self.threshold,
                                      "guesses": self.guesses, "guesses_impl": self.guesses_impl,
                                      "temperature": 0.0}}
