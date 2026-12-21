"""NVIDIA Nemotron-Labs-Diffusion-3B: checkpoint and decoding settings."""

HF_ID = "nvidia/Nemotron-Labs-Diffusion-3B"
HF_REVISION = "0d51902da1f8869f83413ce642fab402fa5641e0"

# Model card, "Chat in dLM Mode": generate(block_length=32, threshold=0.9). Greedy.
BLOCK_LENGTH = 32
THRESHOLD = 0.9
MAX_NEW_TOKENS = 2048  # a multiple of BLOCK_LENGTH (generate() asserts it)
MODES = ("diffusion", "ar", "spec")  # generate / ar_generate / linear_spec_generate (no LoRA)

EVAL_DEFAULTS = {"max_new_tokens": MAX_NEW_TOKENS}
