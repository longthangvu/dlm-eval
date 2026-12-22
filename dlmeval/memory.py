"""Peak memory per request: one counter per platform, read by a host thread that never synchronizes the device.

    python -m dlmeval.memory read  --device cuda:0        # the counter for a device, and its value now
    python -m dlmeval.memory check --device cuda:0        # the 1 GiB validation (torch and TVM), JSON out

Counters (docs/05_end_to_end.md, "Peak memory"):

| device                  | counter              | scope            | what it reads                                         |
|---|---|---|---|
| CUDA, discrete GPU (ws) | `nvml_used`          | device           | NVML device memory in use (every process on the GPU) |
| CUDA on Jetson (orin)   | `meminfo_used`       | system, unified  | `MemTotal - MemAvailable` from /proc/meminfo         |
| MPS / Metal (m4)        | `phys_footprint`     | process          | the process's `phys_footprint` (task_vm_info); it includes Metal allocations |
| CPU, Linux              | `rss`                | process          | resident set size (/proc/self/statm); tests only     |

None of them synchronizes the device: NVML and the kernel answer from their own bookkeeping. A request's peak is the
largest of the reading taken when it starts, the thread's samples during it (every `interval_ms`, default 5) and the
reading taken when it ends. The baseline is read before the model loads (`Sampler.start`); records carry the absolute
peak and the peak above that baseline.

On ws the counter is device-wide, so another process's allocations would count: `Sampler.start` records the other
processes using the GPU (NVML), and the protocol requires there be none. On orin the counter is system-wide by nature
(unified memory); its scope says so.

`check` validates a counter: it allocates a known 1 GiB buffer from torch and then from TVM, writes every byte, and
reads the counter (main thread and sampler) against a baseline taken after both runtimes are initialized. A counter
passes when each allocation moves it by 0.95-1.10 GiB and the sampler's peak sees it too.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

GIB = 1 << 30


# --- counters --------------------------------------------------------------------------------------------------------
class Counter:
    name = "none"
    scope = "none"

    def read(self) -> int:
        raise NotImplementedError

    def info(self) -> dict:
        return {"counter": self.name, "scope": self.scope}


class NvmlUsed(Counter):
    """NVML device memory in use (bytes). One GPU: NVML index 0; several: the CUDA device's UUID (via torch)."""

    name, scope = "nvml_used", "device"

    def __init__(self, cuda_index: int = 0):
        import pynvml  # noqa: PLC0415

        self.nvml = pynvml
        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() == 1:
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        else:  # CUDA's device order need not be NVML's: match by UUID
            import torch  # noqa: PLC0415

            uuid = "GPU-" + str(torch.cuda.get_device_properties(cuda_index).uuid)
            self.handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        self.gpu = pynvml.nvmlDeviceGetName(self.handle)

    def read(self) -> int:
        return int(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)

    def other_processes(self) -> list[dict]:
        """Processes other than this one holding a compute or graphics context on the GPU."""
        out = []
        for kind, fn in (("compute", self.nvml.nvmlDeviceGetComputeRunningProcesses),
                         ("graphics", self.nvml.nvmlDeviceGetGraphicsRunningProcesses)):
            try:
                procs = fn(self.handle)
            except self.nvml.NVMLError:
                continue
            for p in procs:
                if p.pid != os.getpid():
                    used = p.usedGpuMemory
                    out.append({"pid": int(p.pid), "kind": kind, "used_bytes": None if used is None else int(used)})
        return out

    def info(self) -> dict:
        return {**super().info(), "gpu": str(self.gpu)}


class MeminfoUsed(Counter):
    """System memory in use, MemTotal - MemAvailable (bytes): unified memory on Jetson."""

    name, scope = "meminfo_used", "system, unified"
    PATH = "/proc/meminfo"
    # The Tegra nvmap page pool keeps freed GPU pages, counted as used: while it holds pages, an allocation it serves
    # does not move MemAvailable, and a peak above the baseline undercounts by up to the pool's size. Memory is
    # measured with the pool off (docs/05_end_to_end.md, "Memory on orin"); its state is recorded with every reading.
    NVMAP = "/sys/module/nvmap/parameters"

    @classmethod
    def nvmap(cls) -> dict:
        out = {}
        for k in ("enable_page_pools", "pool_size", "shrink_page_pools"):
            try:
                out[k] = Path(cls.NVMAP, k).read_text().strip()
            except OSError:
                out[k] = None
        return out

    def info(self) -> dict:
        return {**super().info(), "nvmap": self.nvmap()}

    def read(self) -> int:
        total = avail = None
        with open(self.PATH, "rb") as f:
            for line in f:
                if line.startswith(b"MemTotal:"):
                    total = int(line.split()[1])
                elif line.startswith(b"MemAvailable:"):
                    avail = int(line.split()[1])
                if total is not None and avail is not None:
                    return (total - avail) * 1024
        raise RuntimeError(f"{self.PATH}: no MemTotal / MemAvailable")


class Rss(Counter):
    """This process's resident set size (Linux)."""

    name, scope = "rss", "process"
    PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096

    def read(self) -> int:
        with open("/proc/self/statm", "rb") as f:
            return int(f.read().split()[1]) * self.PAGE


class _TaskVmInfo(ctypes.Structure):
    """<mach/task_info.h> task_vm_info, through rev 2 (phys_footprint is rev 1)."""

    _pack_ = 4
    _fields_ = [("virtual_size", ctypes.c_uint64), ("region_count", ctypes.c_int32), ("page_size", ctypes.c_int32),
                *((n, ctypes.c_uint64) for n in (
                    "resident_size", "resident_size_peak", "device", "device_peak", "internal", "internal_peak",
                    "external", "external_peak", "reusable", "reusable_peak", "purgeable_volatile_pmap",
                    "purgeable_volatile_resident", "purgeable_volatile_virtual", "compressed", "compressed_peak",
                    "compressed_lifetime", "phys_footprint", "min_address", "max_address"))]


class PhysFootprint(Counter):
    """The process's phys_footprint (macOS task_vm_info): what Activity Monitor shows as Memory; Metal buffers of
    the process are charged to it."""

    name, scope = "phys_footprint", "process"
    TASK_VM_INFO = 22

    def __init__(self):
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        self._task = ctypes.c_uint32.in_dll(lib, "mach_task_self_").value
        self._info = lib.task_info
        self._info.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        self._info.restype = ctypes.c_int32
        self._buf = _TaskVmInfo()
        self._count = ctypes.c_uint32()
        self.read()

    def read(self) -> int:
        self._count.value = ctypes.sizeof(_TaskVmInfo) // 4
        kr = self._info(self._task, self.TASK_VM_INFO, ctypes.byref(self._buf), ctypes.byref(self._count))
        if kr != 0:
            raise OSError(f"task_info(TASK_VM_INFO) returned {kr}")
        return int(self._buf.phys_footprint)


def is_jetson() -> bool:
    return Path("/etc/nv_tegra_release").exists()


def for_device(device: str) -> Counter:
    """The protocol's counter for a torch device string."""
    kind, _, index = str(device).partition(":")
    if kind == "cuda":
        return MeminfoUsed() if is_jetson() else NvmlUsed(int(index or 0))
    if kind == "mps" or platform.system() == "Darwin":
        return PhysFootprint()
    if kind == "cpu" and sys.platform.startswith("linux"):
        return Rss()
    raise ValueError(f"no memory counter for device {device!r}")


# --- the sampler -----------------------------------------------------------------------------------------------------
class Sampler:
    """Reads a counter every `interval_ms` on a daemon thread; window peaks per request.

    start() reads the baseline and starts the thread; begin() opens a window (its peak starts at the reading now);
    end() closes it and returns the window's peak. The thread only reads the counter: it never touches the device."""

    def __init__(self, counter: Counter, interval_ms: float = 5.0):
        self.counter = counter
        self.interval = float(interval_ms) / 1000.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._window: int | None = None
        self.baseline: int | None = None
        self.peak = 0  # since start
        self.samples = 0
        self.errors = 0
        self.other_processes: list[dict] | None = None

    def start(self) -> "Sampler":
        if self._thread is not None:
            return self
        self.baseline = self.peak = self.counter.read()
        if hasattr(self.counter, "other_processes"):
            self.other_processes = self.counter.other_processes()
        self._thread = threading.Thread(target=self._run, name="dlmeval-memory", daemon=True)
        self._thread.start()
        return self

    def _note(self, v: int) -> None:
        with self._lock:
            self.samples += 1
            if v > self.peak:
                self.peak = v
            if self._window is not None and v > self._window:
                self._window = v

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                v = self.counter.read()
            except Exception:  # noqa: BLE001  a failed read is counted, never fatal to the run
                with self._lock:
                    self.errors += 1
                continue
            self._note(v)

    def begin(self) -> None:
        v = self.counter.read()
        with self._lock:
            self._window = v
            self.peak = max(self.peak, v)

    def end(self) -> int:
        v = self.counter.read()
        self._note(v)
        with self._lock:
            w, self._window = self._window, None
        return int(w if w is not None else v)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def summary(self) -> dict:
        out = {**self.counter.info(), "interval_ms": self.interval * 1000.0, "baseline_bytes": self.baseline,
               "peak_bytes": self.peak, "peak_above_baseline_bytes": None if self.baseline is None else
               self.peak - self.baseline, "samples": self.samples, "read_errors": self.errors}
        if self.other_processes is not None:
            out["other_processes_at_start"] = self.other_processes
        return out


# --- the 1 GiB validation --------------------------------------------------------------------------------------------
def _settle(sampler: Sampler, s: float = 0.25) -> int:
    """The counter after a pause long enough for several samples (and for lazily reported frees)."""
    time.sleep(s)
    return sampler.counter.read()


def _torch_step(device: str, sampler: Sampler, nbytes: int) -> dict:
    import torch  # noqa: PLC0415

    sync = (torch.cuda.synchronize if device.startswith("cuda") else
            torch.mps.synchronize if device.startswith("mps") else (lambda: None))
    empty = (torch.cuda.empty_cache if device.startswith("cuda") else
             torch.mps.empty_cache if device.startswith("mps") else (lambda: None))
    before = _settle(sampler)
    sampler.begin()
    t = torch.empty(nbytes // 4, dtype=torch.float32, device=device)
    t.fill_(1.0)  # every page written
    sync()
    held = _settle(sampler)
    peak = sampler.end()
    del t
    empty()
    sync()
    after = _settle(sampler)
    return {"before": before, "held": held, "window_peak": peak, "after_free": after}


def _tvm_step(device: str, sampler: Sampler, nbytes: int) -> dict:
    import numpy as np  # noqa: PLC0415
    import tvm_tirx  # noqa: PLC0415

    from dlmeval import artifact, presets  # noqa: PLC0415

    dev = artifact.device(presets.tvm_device(device))
    chunk = 64 << 20
    src = np.ones(chunk // 4, dtype="float32")  # 64 MiB host buffer, copied 16 times: no 1 GiB host array
    before = _settle(sampler)
    sampler.begin()
    a = tvm_tirx.runtime.empty((nbytes // 4,), "float32", dev)
    for off in range(0, nbytes, chunk):
        a._create_view((chunk // 4,), "float32", relative_byte_offset=off).copyfrom(src)
    dev.sync()
    held = _settle(sampler)
    peak = sampler.end()
    del a
    dev.sync()
    after = _settle(sampler)
    return {"before": before, "held": held, "window_peak": peak, "after_free": after}


def check(device: str, backends=("torch", "tvm"), interval_ms: float = 5.0, lo: float = 0.95, hi: float = 1.10) -> dict:
    """Allocate 1 GiB from each backend and check the counter (and the sampler) see it."""
    import torch  # noqa: PLC0415

    counter = for_device(device)
    sampler = Sampler(counter, interval_ms).start()
    # initialize both runtimes first: their contexts are not part of the 1 GiB
    if device != "cpu":
        torch.empty(1, device=device)
    if "tvm" in backends:
        import tvm_tirx  # noqa: PLC0415

        from dlmeval import artifact, presets  # noqa: PLC0415

        tdev = artifact.device(presets.tvm_device(device))
        tvm_tirx.runtime.empty((1,), "float32", tdev)
        tdev.sync()
    steps = {}
    for b in backends:
        r = (_torch_step if b == "torch" else _tvm_step)(device, sampler, GIB)
        r["held_delta_gib"] = (r["held"] - r["before"]) / GIB
        r["window_peak_delta_gib"] = (r["window_peak"] - r["before"]) / GIB
        r["freed_gib"] = (r["held"] - r["after_free"]) / GIB
        r["pass"] = lo <= r["held_delta_gib"] <= hi and lo <= r["window_peak_delta_gib"] <= hi
        steps[b] = r
    sampler.stop()
    return {"device": device, **counter.info(), "allocation_gib": 1.0, "accept_gib": [lo, hi],
            "steps": steps, "sampler": sampler.summary(), "pass": all(r["pass"] for r in steps.values()),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("read", "check"))
    p.add_argument("--device", required=True, help="torch device: cuda:0, mps, cpu")
    p.add_argument("--backends", default="torch,tvm")
    p.add_argument("--interval-ms", type=float, default=5.0)
    p.add_argument("--out", help="check: also write the JSON here (a new file)")
    a = p.parse_args(argv)
    if a.cmd == "read":
        c = for_device(a.device)
        rec = {**c.info(), "bytes": c.read()}
        if hasattr(c, "other_processes"):
            rec["other_processes"] = c.other_processes()
        print(json.dumps(rec, indent=2))
        return 0
    rec = check(a.device, tuple(a.backends.split(",")), a.interval_ms)
    text = json.dumps(rec, indent=2)
    print(text)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x", encoding="utf-8") as f:
            f.write(text + "\n")
    for b, r in rec["steps"].items():
        print(f"[memory] {b}: held +{r['held_delta_gib']:.3f} GiB, sampler peak +{r['window_peak_delta_gib']:.3f} GiB, "
              f"freed {r['freed_gib']:.3f} GiB -> {'PASS' if r['pass'] else 'FAIL'}", file=sys.stderr)
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
