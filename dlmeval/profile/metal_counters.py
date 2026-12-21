"""TVM Metal runtime counters per forward (count run, TVM backend on Metal).

The Metal runtime keeps per-stream counters (`metal.GetProfileCounters`, tvm-tirx
`metal_device_api.mm`): dispatches, flushes, syncs, blits, gpu_to_cpu / cpu_to_gpu / gpu_to_gpu
copies and free_syncs (buffer frees that had to wait for pending GPU work). `MetalCounter` has
`SyncCounter`'s reset/take interface, so `hooks.Recorder` attributes each forward the counter
deltas from its start to the next forward's start (the last one: to the request end).
"""

from __future__ import annotations

FIELDS = ("dispatches", "flushes", "syncs", "blits", "gpu_to_cpu", "cpu_to_gpu", "gpu_to_gpu", "free_syncs")


def _getter():
    import tvm_ffi  # noqa: PLC0415
    import tvm_tirx  # noqa: F401, PLC0415  (loading the runtime registers metal.GetProfileCounters)

    return tvm_ffi.get_global_func("metal.GetProfileCounters", allow_missing=True)


def snapshot(device_id: int = 0, getter=None) -> dict | None:
    """The stream's counters now, or None when the runtime has no Metal counters."""
    f = getter if getter is not None else _getter()
    if f is None:
        return None
    m = f(int(device_id))
    return {k: int(m[k]) for k in FIELDS if k in m}


def delta(a: dict | None, b: dict | None) -> dict:
    if a is None or b is None:
        return {}
    return {k: b[k] - a.get(k, 0) for k in b}


class MetalCounter:
    """reset() marks a start; take() returns the deltas since the last mark and marks again."""

    def __init__(self, device_id: int = 0, getter=None):
        self.device_id = int(device_id)
        self._get = getter if getter is not None else _getter()
        self._last = None

    @property
    def available(self) -> bool:
        return self._get is not None

    def reset(self) -> None:
        self._last = snapshot(self.device_id, self._get)

    def take(self) -> dict:
        now = snapshot(self.device_id, self._get)
        out = delta(self._last, now)
        self._last = now
        return out
