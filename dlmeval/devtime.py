"""Device busy time of a stage (dlmeval.stages): the GPU's utilization, sampled and integrated over the stage's wall time.

| host | source | resolution |
|---|---|---|
| CUDA, discrete (ws) | NVML `nvmlDeviceGetUtilizationRates().gpu`: % of the last sample period a kernel ran | 0.2 s polls |
| Jetson (orin) | the GPU's sysfs `load` (per mille) | 0.2 s polls |
| macOS (m4) | `ioreg -c IOAccelerator`: PerformanceStatistics "Device Utilization %" | 1 s polls |

busy_s = sum over polls of utilization x the time since the previous poll. It is an estimate: the counters are device
wide (another process's kernels count) and coarse (a busy % says a kernel ran, not how much of the GPU it used), so the
configuration-cost report marks it `estimate`, never `measured`. With no readable source the stage records
`device_busy_s: null` and the source `none`.
"""

from __future__ import annotations

import glob
import re
import subprocess
import sys
import threading
import time

JETSON_LOAD = ("/sys/devices/platform/bus@0/17000000.gpu/load", "/sys/devices/platform/17000000.gpu/load",
               "/sys/devices/platform/17000000.ga10b/load", "/sys/devices/gpu.0/load")


class _Nvml:
    name, interval = "nvml_utilization", 0.2

    def __init__(self):
        import pynvml  # noqa: PLC0415

        pynvml.nvmlInit()
        self.nvml, self.handle = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)

    def read(self) -> float:
        return self.nvml.nvmlDeviceGetUtilizationRates(self.handle).gpu / 100.0


class _JetsonLoad:
    name, interval = "jetson_gpu_load", 0.2

    def __init__(self):
        found = [p for pat in JETSON_LOAD for p in glob.glob(pat)]
        if not found:
            raise FileNotFoundError("no Jetson GPU load file")
        self.path = found[0]
        self.read()

    def read(self) -> float:
        with open(self.path, encoding="ascii") as f:
            return int(f.read().strip()) / 1000.0


class _IoregUtil:
    name, interval = "ioreg_device_utilization", 1.0
    PAT = re.compile(r'"Device Utilization %"\s*=\s*(\d+)')

    def __init__(self):
        self.read()

    def read(self) -> float:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True,
                             text=True, timeout=5).stdout
        m = self.PAT.search(out)
        if not m:
            raise RuntimeError("ioreg: no Device Utilization %")
        return int(m.group(1)) / 100.0


def source():
    """This machine's utilization source, or None."""
    from dlmeval.memory import is_jetson  # noqa: PLC0415

    cands = [_JetsonLoad] if is_jetson() else [_IoregUtil] if sys.platform == "darwin" else [_Nvml]
    for c in cands:
        try:
            return c()
        except Exception:  # noqa: BLE001  no driver, no file, no permission
            continue
    return None


class BusyTime:
    """Integrates a utilization source on a daemon thread between start() and stop()."""

    def __init__(self, src="auto"):
        self.src = source() if src == "auto" else src  # None: no source (device_busy_s null)
        self.busy_s = 0.0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = None

    def _run(self) -> None:
        last = time.monotonic()
        while not self._stop.wait(self.src.interval):
            try:
                u = self.src.read()
            except Exception:  # noqa: BLE001
                continue
            now = time.monotonic()
            self.busy_s += u * (now - last)
            self.samples += 1
            last = now

    def start(self) -> "BusyTime":
        if self.src is not None:
            self._thread = threading.Thread(target=self._run, name="dlmeval-devtime", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self.src is None:
            return {"device_busy_s": None, "device_busy_source": "none"}
        return {"device_busy_s": round(self.busy_s, 3), "device_busy_source": self.src.name,
                "device_busy_samples": self.samples}
