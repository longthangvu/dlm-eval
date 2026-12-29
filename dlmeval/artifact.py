"""Artifact directory layout, parameter storage and loading.

    <DLMEVAL_ARTIFACTS>/<name>/
        model.so
        params.npz             arr_0..arr_{n-1} in param_names order; bf16 stored as uint16 bits
        artifact.json          everything else: param_names, functions, dtype, model metadata,
                               target, pipeline, provenance
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import weakref
from pathlib import Path
from typing import Any

import numpy as np

from dlmeval import paths

LIB = "model"
PARAMS = "params.npz"
META = "artifact.json"
DTYPE_SHORT = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


def resolve(path: str | Path) -> Path:
    """An artifact directory (dlmeval.paths.artifact)."""
    return paths.artifact(path)


def to_numpy(tensor, dtype: str) -> np.ndarray:
    """A torch tensor as a numpy array for params.npz (bfloat16 as its uint16 bits)."""
    import torch  # noqa: PLC0415

    if dtype == "bfloat16":
        return tensor.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    return tensor.detach().to(getattr(torch, dtype)).cpu().numpy()


def save(out: Path, ex, params: list[np.ndarray], meta: dict, *, cross: bool) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    lib = out / f"{LIB}.{'tar' if cross else 'so'}"
    ex.export_library(str(lib))
    np.savez(out / PARAMS, *params)
    write_meta(out, meta)
    # a freshly written params.npz left in the page cache made the next load fail on orin
    #; see drop_page_cache
    for path in (out / PARAMS, lib):
        drop_page_cache(path)
    return lib


def write_meta(out: Path, meta: dict) -> None:
    (out / META).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_meta(d: Path) -> dict:
    path = Path(d) / META
    if not path.exists():
        raise FileNotFoundError(f"{d} has no {META}: not a dlmeval artifact (export with python -m dlmeval.build.export)")
    return json.loads(path.read_text(encoding="utf-8"))


def device(spec: str):
    """A TVM device from "cuda", "cuda:1", "rocm:0", "metal:0", "cpu"."""
    import tvm_ffi  # noqa: PLC0415

    kind, _, index = spec.partition(":")
    if kind not in ("cuda", "rocm", "metal", "cpu"):
        raise ValueError(f"unsupported device {spec!r} (expected cuda[:N], rocm[:N], metal[:N] or cpu[:N])")
    return tvm_ffi.device(kind, int(index or 0))


def make_param(arr: np.ndarray, dtype: str, dev):
    import tvm_tirx  # noqa: PLC0415

    if dtype == "bfloat16":
        return tvm_tirx.runtime.empty(arr.shape, "bfloat16", dev).copyfrom(arr)
    return tvm_tirx.runtime.tensor(arr, device=dev)


def drop_page_cache(path: str | Path) -> None:
    """Ask the kernel to evict `path`'s pages from the page cache (no root needed; Linux only).

    On orin (Jetson, CPU and GPU share 16 GB) the cache left behind by reading params.npz or hashing
    artifacts is not reclaimed in time for CUDA allocations, so evals failed at start-up with
    cudaErrorMemoryAllocation. Drop each big
    file's pages right after its last read. A no-op where posix_fadvise is missing (macOS).
    """
    if not hasattr(os, "posix_fadvise"):
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)  # DONTNEED skips dirty pages, e.g. a file just written by rsync
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def sha256(path: str | Path, drop_cache: bool = True) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if drop_cache:
        drop_page_cache(path)
    return h.hexdigest()


def load_params(d: Path, dtype: str, dev, dtypes: list[str] | None = None) -> list:
    """`dtypes`: per-param dtypes (artifact.json `param_dtypes`, written when they differ from the
    model dtype, e.g. after dlmeval.build.lift); default `dtype` for every param."""
    path = Path(d) / PARAMS
    # The weights end up on the device; any cached page of the file is a second copy. On orin's 16 GB of unified
    # memory a 7 GB params.npz cached whole while its arrays go to the device made the next allocation fail
    # (cudaErrorMemoryAllocation; Nemotron B4 loaded right after B2). So the file's pages are dropped before the load
    # and after every array, and at most one array's pages are ever cached.
    drop_page_cache(path)
    params = []
    with np.load(path) as arrays:
        for i in range(len(arrays.files)):
            params.append(make_param(arrays[f"arr_{i}"], dtypes[i] if dtypes else dtype, dev))
            drop_page_cache(path)
    return params


@dataclasses.dataclass(eq=False)
class Loaded:
    dir: Path
    meta: dict
    dev: Any
    vm: Any
    params: list
    lib: Any = None  # the loaded runtime module, to rebuild `vm` (reset_vm)

    def has(self, fn: str) -> bool:
        return fn in self.meta["functions"]

    def reset_vm(self) -> None:
        """Replace `vm` by a fresh VirtualMachine over the same library and device. Since
        apache/tvm#20670 each VM owns its tensor pool and nothing can clear it, so this is how idle
        pooled buffers go back to the driver: the old pool is freed once its last tensor is. The
        params are not pool memory and stay. Callers must look functions up through `self.vm`."""
        from tvm import relax  # noqa: PLC0415

        if self.lib is not None:
            self.vm = relax.VirtualMachine(self.lib, self.dev)


_LOADED: "weakref.WeakSet[Loaded]" = weakref.WeakSet()  # every live artifact (release_memory_pool)


def load(d: str | Path, device_spec: str) -> Loaded:
    """Load an artifact's VM and parameters onto a device."""
    import tvm_tirx  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415

    d = resolve(d)
    meta = read_meta(d)
    lib = d / f"{LIB}.so"
    if not lib.exists():
        raise FileNotFoundError(f"{lib} missing ")
    dev = device(device_spec)
    rt = tvm_tirx.runtime.load_module(str(lib))
    vm = relax.VirtualMachine(rt, dev)
    params = load_params(d, meta["dtype"], dev, meta.get("param_dtypes"))
    if len(params) != len(meta["param_names"]):
        raise ValueError(f"{d}: {len(params)} arrays for {len(meta['param_names'])} param names")
    loaded = Loaded(d, meta, dev, vm, params, rt)
    _LOADED.add(loaded)
    return loaded


_memory_clear = None


def release_memory_pool() -> None:
    """Return the VM allocator's idle pooled buffers to the driver. Safe at any point: it only
    touches buffers the allocator already freed. Long evals with varying sequence lengths
    otherwise accumulate idle buffers until OOM.

    Older TVM had a global `vm.builtin.memory_manager.clear`. apache/tvm#20670 moved the pool into
    each VM and removed it, which made this a silent no-op (found 2026-11-29: LLaDA-8B bare OOM after
    8 GSM8K requests, ~0.7 GB idle pool growth per request). Without the global, every live artifact
    gets a fresh VM (`Loaded.reset_vm`)."""
    global _memory_clear
    if _memory_clear is None:
        import tvm_ffi  # noqa: PLC0415

        _memory_clear = tvm_ffi.get_global_func("vm.builtin.memory_manager.clear", allow_missing=True) or False
    if _memory_clear:
        _memory_clear()
        return
    for loaded in list(_LOADED):
        loaded.reset_vm()
