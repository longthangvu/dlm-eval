"""HF runner for SDAR-1.7B-Chat: the SDAR repo's block_diffusion_generate (decode.py)."""

from __future__ import annotations

from dlmeval.run.runner import HFRunner
from dlmeval.run.scoring import masked_loglik

from dlmeval.models.sdar import config


class SDARHFRunner(HFRunner):
    AUTO_CLASS = "causal_lm"
    LOAD_KWARGS = {"attn_implementation": "sdpa"}

    def __init__(self, *, block_length: int = config.BLOCK_LENGTH, denoising_steps: int = config.DENOISING_STEPS,
                 confidence_threshold: float = config.CONFIDENCE_THRESHOLD, torch_dtype="bfloat16",
                 merge_commit: bool | int | str = False, guesses: int | str = 0,
                 guesses_impl: str = "auto", **kwargs):
        kwargs.setdefault("max_new_tokens", config.MAX_NEW_TOKENS)
        super().__init__(config.HF_ID, config.HF_REVISION, torch_dtype=torch_dtype, **kwargs)
        self.block_length, self.denoising_steps = int(block_length), int(denoising_steps)
        self.confidence_threshold = float(confidence_threshold)
        # merge_commit: fold each commit forward into the next block's first step
        self.merge_commit = merge_commit not in (False, 0, "0", "False", "false", None)
        # guesses: guessed block states per denoising step
        self.guesses, self.guesses_impl = int(guesses), str(guesses_impl)
        if self.guesses_impl not in ("auto", "ours"):  # ours: _guessed_block even at d = 0
            raise ValueError("guesses_impl must be auto or ours")
        self.patches: list[str] = []

    def _before_load(self) -> None:
        from dlmeval.models.sdar import hf_compat  # noqa: PLC0415

        self.patches = hf_compat.apply()

    def _stop_ids(self) -> list[int]:
        from transformers import GenerationConfig  # noqa: PLC0415

        eos = GenerationConfig.from_pretrained(config.HF_ID, revision=config.HF_REVISION).eos_token_id
        return list(eos) if isinstance(eos, (list, tuple)) else [eos]

    def _generate(self, prompt_ids, max_new_tokens, **gen):
        import torch  # noqa: PLC0415

        from dlmeval.models.sdar.decode import block_diffusion_generate  # noqa: PLC0415

        stops = self._stop_ids()
        x = torch.tensor([prompt_ids], device=self.model.device)
        from dlmeval.run.multistep_driver import Stats  # noqa: PLC0415

        ours = self.guesses_impl == "ours"
        stats = Stats() if self.guesses or ours else None
        seq, nfe = block_diffusion_generate(self.model, x, self.tokenizer.mask_token_id, gen_length=max_new_tokens,
                                            block_length=self.block_length, denoising_steps=self.denoising_steps,
                                            confidence_threshold=self.confidence_threshold,
                                            stopping_criteria_idx=stops, merge_commit=self.merge_commit,
                                            guesses=self.guesses, stats=stats, ours=ours)
        out = seq[0, len(prompt_ids):len(prompt_ids) + max_new_tokens].tolist()
        cut = min((out.index(s) for s in stops if s in out), default=None)
        if cut is not None:
            out = out[: cut + 1]
        extra = {"nfe": nfe, **({"multistep": stats.summary()} if stats is not None else {})}
        return [t for t in out if t != self.tokenizer.mask_token_id], extra

    def _loglikelihood(self, context_ids, continuation_ids):
        import torch  # noqa: PLC0415

        from dlmeval.models.sdar.decode import block_logits  # noqa: PLC0415

        with torch.no_grad():
            return masked_loglik(lambda ids: block_logits(self.model, ids, self.block_length), context_ids,
                                 continuation_ids, mask_id=self.tokenizer.mask_token_id, shift=False,
                                 block_size=self.block_length, eos_id=self.tokenizer.eos_token_id)

    def summary_extra(self) -> dict:
        from dlmeval.models.sdar.decode import SDAR_COMMIT  # noqa: PLC0415

        return {**super().summary_extra(), "patches": self.patches, "generation_config": {
            "decoder": f"SDAR generate.py @ {SDAR_COMMIT}", "max_new_tokens": self.max_new_tokens,
            "block_length": self.block_length, "denoising_steps": self.denoising_steps,
            "remasking": "low_confidence_dynamic", "confidence_threshold": self.confidence_threshold,
            "guesses": self.guesses, "guesses_impl": self.guesses_impl,
            "merge_commit": self.merge_commit,
            "temperature": 0.0}}
