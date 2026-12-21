"""Fast-dLLM v2 (1.5B): checkpoint, model config and decoding defaults."""

from __future__ import annotations

import dataclasses

HF_ID = "Efficient-Large-Model/Fast_dLLM_v2_1.5B"
# The snapshot every reference was produced from (weights + trust_remote_code modeling code).
HF_REVISION = "25093b6f63300adfd57f72145083c8a528fe4f16"

# Block-diffusion decoding (the Fast-dLLM v2 paper's settings).
BLOCK_SIZE = 32          # decoded block; the KV cache commits whole blocks
SMALL_BLOCK_SIZE = 8     # refinement window inside a block
THRESHOLD = 0.9          # unmask every position whose confidence exceeds this (at least one per step)
MASK_ID = 151665         # fallbacks when the tokenizer does not define them
STOP_TOKEN = 151645


@dataclasses.dataclass(frozen=True)
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    bd_size: int

    @classmethod
    def from_hf(cls, hf) -> Config:
        return cls(
            vocab_size=hf.vocab_size,
            hidden_size=hf.hidden_size,
            intermediate_size=hf.intermediate_size,
            num_hidden_layers=hf.num_hidden_layers,
            num_attention_heads=hf.num_attention_heads,
            num_key_value_heads=hf.num_key_value_heads,
            head_dim=getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads),
            rms_norm_eps=hf.rms_norm_eps,
            rope_theta=float(hf.rope_theta),
            tie_word_embeddings=bool(hf.tie_word_embeddings),
            bd_size=int(getattr(hf, "bd_size", BLOCK_SIZE)),
        )
