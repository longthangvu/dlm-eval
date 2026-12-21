"""JetLM SDAR-1.7B-Chat: the HF reference loop and the bare-TVM spec."""

from dlmeval.port import ModelPort

from dlmeval.models.sdar import config


def _hf_runner(**kwargs):
    from dlmeval.models.sdar.runners import SDARHFRunner  # noqa: PLC0415

    return SDARHFRunner(**kwargs)


def _bare(hf_config, adaptations: tuple = ()):
    from dlmeval.models.sdar.bare import spec  # noqa: PLC0415

    return spec(hf_config, adaptations=adaptations)


PORT = ModelPort(
    name="sdar",
    hf_id=config.HF_ID,
    hf_revision=config.HF_REVISION,
    hf_runner=_hf_runner,
    eval_defaults=config.EVAL_DEFAULTS,
    bare=_bare,
)
