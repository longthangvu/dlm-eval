"""NVIDIA Nemotron-Labs-Diffusion-3B: the HF reference loop and the bare-TVM spec."""

from dlmeval.port import ModelPort

from dlmeval.models.nemotron_diffusion import config


def _hf_runner(**kwargs):
    from dlmeval.models.nemotron_diffusion.runners import NemotronDiffusionHFRunner  # noqa: PLC0415

    return NemotronDiffusionHFRunner(**kwargs)


def _bare(hf_config, adaptations: tuple = ()):
    from dlmeval.models.nemotron_diffusion.bare import spec  # noqa: PLC0415

    return spec(hf_config, adaptations=adaptations)


PORT = ModelPort(
    name="nemotron_diffusion",
    hf_id=config.HF_ID,
    hf_revision=config.HF_REVISION,
    hf_runner=_hf_runner,
    eval_defaults=config.EVAL_DEFAULTS,
    bare=_bare,
    last_row_read=("prefill",),  # the causal prefill's next-block seed
)
