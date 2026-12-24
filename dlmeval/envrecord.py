"""The environment record of a run (docs/05_end_to_end.md, "Environment"): software versions, the
device, and the power, clock and thermal state, best effort. Written beside a run's manifest at its
start and again at its end, so drift during a run shows.

    python -m dlmeval.envrecord            # print this machine's record
"""

from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time


def _cmd(*args: str, timeout: float = 10.0) -> str | None:
    if not shutil.which(args[0]):
        return None
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except Exception:  # noqa: BLE001
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "lm_eval", "datasets", "numpy", "tvm_ffi"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            out[mod] = None
    try:
        import torch  # noqa: PLC0415

        out["torch_cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    return out


def _nvidia() -> dict | None:
    q = ("name,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.draw,power.limit,"
         "temperature.gpu,clocks_throttle_reasons.active,persistence_mode")
    s = _cmd("nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader")
    if not s:
        return None
    vals = [v.strip() for v in s.splitlines()[0].split(",")]
    rec = dict(zip(q.split(","), vals))
    apps = _cmd("nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader")
    rec["compute_processes"] = [line.strip() for line in (apps or "").splitlines() if line.strip()]
    return rec


def _jetson() -> dict | None:
    if not shutil.which("nvpmodel") and not _read("/etc/nv_tegra_release"):
        return None
    rec = {"nvpmodel": _cmd("nvpmodel", "-q"), "l4t": _read("/etc/nv_tegra_release"),
           "jetson_clocks": _cmd("jetson_clocks", "--show")}  # None where it needs root
    gpu = _gpu_devfreq()
    for name in ("cur_freq", "min_freq", "max_freq"):
        rec[f"gpu_{name}"] = _read(f"{gpu}/{name}") if gpu else None
    rec["gpu_devfreq"] = gpu
    rec["emc_rate"] = _read("/sys/kernel/debug/bpmp/debug/clk/emc/rate")  # root only on L4T 36
    rec["nvmap"] = {k: _read(f"/sys/module/nvmap/parameters/{k}")  # the page pool (dlmeval.memory.MeminfoUsed)
                    for k in ("enable_page_pools", "pool_size", "shrink_page_pools")}
    rec["thermal_mC"] = {_read(f"{z}/type") or z.rsplit("/", 1)[-1]: _read(f"{z}/temp")
                         for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*"))}
    return rec


# the GPU's devfreq node: /sys/devices/platform/17000000.ga10b/... before L4T 36, /sys/devices/platform/bus@0/
# 17000000.gpu/... on L4T 36 (orin, JetPack 6; hosts/orin note 20261125, `jetson_clocks` check)
GPU_DEVFREQ = ("/sys/devices/platform/*17000000*/devfreq/17000000*", "/sys/devices/platform/*/*17000000*/devfreq/17000000*")


def _gpu_devfreq() -> str | None:
    for pat in GPU_DEVFREQ:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def _mac() -> dict | None:
    if platform.system() != "Darwin":
        return None
    return {"chip": _cmd("sysctl", "-n", "machdep.cpu.brand_string"), "memsize": _cmd("sysctl", "-n", "hw.memsize"),
            "macos": platform.mac_ver()[0], "pmset_therm": _cmd("pmset", "-g", "therm"),
            "power_source": _cmd("pmset", "-g", "ps"), "lowpowermode": _cmd("pmset", "-g")}


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def record() -> dict:
    from dlmeval import presets  # noqa: PLC0415

    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "platform": platform.platform(),
           "machine": platform.machine(), "versions": _versions(), **presets.provenance()}
    if hasattr(os, "getloadavg"):
        rec["load_average"] = [round(x, 2) for x in os.getloadavg()]
    for key, fn in (("nvidia", _nvidia), ("jetson", _jetson), ("mac", _mac)):
        v = fn()
        if v:
            rec[key] = v
    return rec


if __name__ == "__main__":
    json.dump(record(), sys.stdout, indent=2)
    print()
