"""JetLM SDAR-1.7B-Chat: checkpoint and decoding settings (HF-only port)."""

HF_ID = "JetLM/SDAR-1.7B-Chat"
HF_REVISION = "14fcc4b796f05b9a11aa565b2353199af757d079"

# SDAR README / JetEngine example: block_length 4, denoising_steps 4, low_confidence_dynamic with
# dynamic_threshold 0.9, greedy ("(G)"). The repo's generate.py defaults the threshold to 0.85; we
# follow the README's reported setting.
BLOCK_LENGTH = 4
DENOISING_STEPS = 4
CONFIDENCE_THRESHOLD = 0.9
MAX_NEW_TOKENS = 2048

EVAL_DEFAULTS = {"max_new_tokens": MAX_NEW_TOKENS}
