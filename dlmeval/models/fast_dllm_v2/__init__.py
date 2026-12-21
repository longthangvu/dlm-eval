"""Fast-dLLM v2 (1.5B): the HF reference loop and the bare-TVM spec."""

from dlmeval.port import ModelPort

from dlmeval.models.fast_dllm_v2 import config


def _hf_runner(**kwargs):
    from dlmeval.models.fast_dllm_v2.runners import FastDLLMHFRunner  # noqa: PLC0415

    return FastDLLMHFRunner(**kwargs)


def _bare(hf_config, adaptations: tuple = ()):
    from dlmeval.models.fast_dllm_v2.bare import spec  # noqa: PLC0415

    return spec(hf_config, adaptations=adaptations)


PORT = ModelPort(
    name="fast_dllm_v2",
    hf_id=config.HF_ID,
    hf_revision=config.HF_REVISION,
    hf_runner=_hf_runner,
    bare=_bare,
    last_row_read=("prefill",),  # the prompt's next token (shifted logits)
)
