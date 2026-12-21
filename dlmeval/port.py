"""What a model port provides to dlmeval.

A model package `dlmeval.models.<name>` exposes `PORT = ModelPort(...)`. dlmeval drives export,
running and evaluation through it and knows nothing else about the model.
"""

from __future__ import annotations

import dataclasses
import importlib
from typing import Callable


@dataclasses.dataclass(frozen=True)
class ModelPort:
    name: str
    hf_id: str
    hf_revision: str
    # (**kwargs) -> dlmeval.run.runner.HFRunner: the HF-eager reference (and the loop the bare runner drives)
    hf_runner: Callable
    # (hf_config[, adaptations=(...)]) -> dlmeval.build.spec.BareSpec: the bare-TVM build. `adaptations`
    # (export --fold, --guesses) is passed only when non-empty
    bare: Callable | None = None
    # Profile call kinds (the port's ProfileSpec.classify) whose last row's logits the decoding loop
    # reads besides the masked rows: a causal prefill's next-token row. The ledger's LM-head bound and
    # its read / ignored split count that row
    last_row_read: tuple[str, ...] = ()
    # runner kwargs every lm-eval run gets, e.g. {"max_new_tokens": 2048}. With "max_new_tokens" set,
    # generative tasks use exactly that budget; without it max(2048, task max_gen_toks).
    # "max_new_tokens_by_task" ({task: n}) overrides it per benchmark
    eval_defaults: dict = dataclasses.field(default_factory=dict)

    def require_bare(self) -> None:
        if self.bare is None:
            raise SystemExit(f"{self.name}: no bare-TVM spec (ModelPort.bare)")


def get(name: str) -> ModelPort:
    return importlib.import_module(f"dlmeval.models.{name}").PORT
