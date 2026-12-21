"""Host-sync counting for the count run: a TorchDispatchMode that counts the eager ops which block the
host on the device (on a non-CPU tensor):

  aten._local_scalar_dense   .item(), bool(t), int(t), `x in t`, Python `if t.any():`
  aten._to_copy / copy_      to the CPU (.cpu(), .tolist() of a device tensor, .numpy() after .cpu())
  aten.nonzero, masked_select, unique, repeat_interleave(Tensor)   data-dependent output shapes

Counts are per kind and are reset / taken per forward window by `hooks.Recorder`. This is an eager
PyTorch view only: syncs made by TVM's own runtime (e.g. host-to-device copies of new tensors) are
not seen here; the nsys CUPTI_ACTIVITY_KIND_SYNCHRONIZATION table counts those on CUDA.
"""

from __future__ import annotations

import collections
import contextlib

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_SHAPE_DEPENDENT = {"nonzero", "masked_select", "unique", "_unique2", "unique_consecutive", "unique_dim"}


def _is_dev(t) -> bool:
    return isinstance(t, torch.Tensor) and t.device.type != "cpu"


def classify(func, args, kwargs) -> str | None:
    name = func._schema.name.split("::")[-1]
    base = func.__name__.split(".")[0] if hasattr(func, "__name__") else name
    first = args[0] if args else None
    if name == "_local_scalar_dense":
        return "item" if _is_dev(first) else None
    if name in ("_to_copy", "to"):
        dev = kwargs.get("device")
        if _is_dev(first) and dev is not None and torch.device(dev).type == "cpu":
            return "d2h"
        return None
    if name == "copy_":
        dst, src = args[0], args[1]
        if isinstance(dst, torch.Tensor) and dst.device.type == "cpu" and _is_dev(src):
            return "d2h"
        return None
    if name in _SHAPE_DEPENDENT or base in _SHAPE_DEPENDENT:
        return "shape" if _is_dev(first) else None
    if name == "repeat_interleave" and _is_dev(first) and isinstance(args[1] if len(args) > 1 else None, torch.Tensor):
        return "shape"
    return None


class SyncCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = collections.Counter()
        self._paused = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if not self._paused:
            kind = classify(func, args, kwargs)
            if kind:
                self.counts[kind] += 1
        return func(*args, **kwargs)

    @contextlib.contextmanager
    def paused(self):
        self._paused += 1
        try:
            yield
        finally:
            self._paused -= 1

    def reset(self) -> None:
        self.counts.clear()

    def take(self) -> dict:
        out = dict(self.counts)
        out["total"] = sum(self.counts.values())
        self.counts.clear()
        return out
