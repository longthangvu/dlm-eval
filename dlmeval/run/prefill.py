"""Prefill timing for instrumented runs (runner argument `instrumented=1`; docs/05_end_to_end.md, "Prefill and decode").

`PrefillTimer(model, classify, sync)` wraps the *instance* attribute `model.forward`, like dlmeval.profile.hooks, so
both `model(...)` and the `self.forward(...)` calls of remote `generate` methods go through it, on top of whatever
forward is there (the torch.compile'd forward of B1, the bare-TVM shim). A forward the port's profile spec classifies
as `prefill` is timed with a device sync before and after it; every other forward runs untouched, with no sync.

Per request: `prefill_latency_s` (the sum over its prefill forwards) and `prefill_forwards` (how many). A request
without a prefill forward (a prompt that fits in the first block) records 0 forwards and 0.0 s, and its decode time is
the whole request. The two syncs are the instrumentation's cost; headline latency comes from uninstrumented runs.
"""

from __future__ import annotations

import functools
import importlib
import time
from typing import Callable

from dlmeval.cache import past_len

PREFILL = "prefill"


def classifier(runner) -> Callable:
    """The port's call classifier (dlmeval.models.<port>.profile.spec(runner).classify)."""
    pkg = type(runner).__module__.rsplit(".", 1)[0]  # dlmeval.models.<port>.runners -> dlmeval.models.<port>
    return importlib.import_module(f"{pkg}.profile").spec(runner).classify


class PrefillTimer:
    def __init__(self, model, classify: Callable, sync: Callable[[], None]):
        from dlmeval.profile.hooks import Call  # noqa: PLC0415

        self.model, self.classify, self.sync = model, classify, sync
        self.seconds, self.forwards = 0.0, 0
        self._had_instance = "forward" in model.__dict__
        self._orig = orig = model.forward
        depth = {"n": 0}

        @functools.wraps(orig)
        def forward(*args, **kwargs):
            if depth["n"] or self.classify(Call(args, kwargs, past_len(kwargs.get("past_key_values")))) != PREFILL:
                return orig(*args, **kwargs)
            depth["n"] += 1
            try:
                self.sync()
                t = time.perf_counter()
                out = orig(*args, **kwargs)
                self.sync()
                self.seconds += time.perf_counter() - t
                self.forwards += 1
            finally:
                depth["n"] -= 1
            return out

        model.forward = forward

    def begin(self) -> None:
        self.seconds, self.forwards = 0.0, 0

    def take(self) -> dict:
        return {"prefill_latency_s": self.seconds, "prefill_forwards": self.forwards}

    def uninstall(self) -> None:
        if self._had_instance:
            self.model.forward = self._orig
        else:
            del self.model.forward
