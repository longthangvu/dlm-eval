"""Machine presets (configs/presets.toml): compile targets, devices and machine facts.

A preset names one machine configuration: ws, orin and m4 are the machines of the published
evaluation, cuda and metal generic ones. The current preset comes from $DLMEVAL_PRESET (written by
scripts/01_setup.sh; the development workspace's $DLM_HOST_PRESET is accepted too).
"""

from __future__ import annotations

import functools
import os
import subprocess
import tarfile
import tempfile
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (JetPack 6)
    import tomli as tomllib
from pathlib import Path

from dlmeval import paths

TORCH_DEVICE = {"cuda": "cuda", "rocm": "cuda", "metal": "mps"}  # backend -> torch device type


@functools.cache
def table() -> dict[str, dict]:
    return tomllib.loads((paths.REPO / "configs" / "presets.toml").read_text(encoding="utf-8"))


def names() -> tuple[str, ...]:
    return tuple(table())


def get(name: str) -> dict:
    try:
        return table()[name]
    except KeyError:
        raise ValueError(f"unknown preset {name!r}; presets: {', '.join(names())} (configs/presets.toml)") from None


def backend(name: str) -> str:
    """cuda | rocm | metal."""
    return get(name)["backend"]


def current() -> str:
    """This machine's preset."""
    name = os.environ.get("DLMEVAL_PRESET") or os.environ.get("DLM_HOST_PRESET")
    if not name:
        raise SystemExit("no preset: set DLMEVAL_PRESET (one of " + ", ".join(names()) + ") or rerun scripts/01_setup.sh with DLMEVAL_PRESET set")
    get(name)
    return name


def tvm_device(torch_device) -> str:
    """The TVM device spec ("cuda:0", "metal:0") for a torch device. ROCm builds of torch also call
    their GPU "cuda"; a ROCm preset maps it here (backend "rocm" -> TVM "rocm")."""
    kind, _, index = str(torch_device).partition(":")
    kind = {"mps": "metal"}.get(kind, kind)
    if kind == "cuda":
        kind = backend(current())
    return f"{kind}:{index or 0}"


def local_device(name: str):
    """TVM's device 0 of preset `name`'s backend: tvm_tirx.cuda(0), .rocm(0) or .metal(0)."""
    import tvm_tirx  # noqa: PLC0415

    return getattr(tvm_tirx, backend(name))(0)


def make_target(name: str):
    """The compile target of preset `name` ("local": from this machine's CUDA device)."""
    import tvm_tirx  # noqa: PLC0415

    p = get(name)
    if p["target"] == "local":
        # from_device leaves out the L2 size, which DispatchAttention's kernels use
        dev = tvm_tirx.cuda(0)
        attrs = dict(tvm_tirx.target.Target.from_device(dev).attrs)
        return tvm_tirx.target.Target({"kind": "cuda", **attrs, "l2_cache_size_bytes": int(dev.l2_cache_size_bytes)})
    return tvm_tirx.target.Target(dict(p["target"]), host=dict(p["host_target"]))


def attention_min_ctas(target) -> int | None:
    """DispatchAttention's `min_ctas` for `target`: blocks per SM times the SM (GPU core) count of the
    preset the target belongs to; None (the pass default) when no preset matches."""
    import tvm_tirx  # noqa: PLC0415

    attrs = dict(target.attrs)
    kind = target.kind.name
    # fixed targets first: on a Jetson the local device also matches its own fixed preset (orin)
    for name, p in sorted(table().items(), key=lambda kv: kv[1]["target"] == "local"):
        if p["backend"] != kind:
            continue
        if p["target"] == "local":
            if kind != "cuda" or not tvm_tirx.cuda(0).exist:
                continue
            dev = tvm_tirx.cuda(0)
            if str(attrs.get("arch")) != f"sm_{dev.compute_version.replace('.', '')}":
                continue
            units = int(dev.multi_processor_count)
        else:
            if kind == "cuda" and str(attrs.get("arch")) != p["target"]["arch"]:
                continue
            units = int(p["gpu_units"])
        return int(os.environ.get("DLM_ATTN_CTAS_PER_SM", p["ctas_per_sm"])) * units
    return None


def link_tar(tar_path: Path, so_path: Path) -> Path:
    """Link a cross-compiled `.tar` (object files) into a loadable `.so` with this machine's compiler."""
    from tvm_tirx.support import cc  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tar_path) as tf:
            tf.extractall(tmp, filter="data")
        objs = sorted(str(p) for p in Path(tmp).glob("*.o"))
        if not objs:
            raise RuntimeError(f"no object files in {tar_path}")
        cc.create_shared(str(so_path), objs)
    return so_path


def _git(cwd: Path, *args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, check=True, text=True, capture_output=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def tvm_dir() -> Path | None:
    """The TVM checkout the imported `tvm` package comes from."""
    try:
        import tvm  # noqa: PLC0415
    except ImportError:
        return None
    return Path(tvm.__file__).resolve().parents[2]


def code_commit() -> str:
    """This repository's commit (+ " (dirty)"). A copy without git history of its own carries a SOURCE file naming
    the commit it was made from: history/e34/copy.sh's patched copies (commit + patches), or a tree pushed to another
    machine (commit + "(pushed copy)")."""
    source = paths.REPO / "SOURCE"
    if source.is_file():
        return source.read_text(encoding="utf-8").strip()
    sha = _git(paths.REPO, "rev-parse", "--short=12", "HEAD")
    if sha == "unknown":
        return sha
    return sha + (" (dirty)" if _git(paths.REPO, "status", "--porcelain", "--untracked-files=no") else "")


def provenance() -> dict[str, str]:
    t = tvm_dir()
    return {
        "tvm_branch": _git(t, "rev-parse", "--abbrev-ref", "HEAD") if t else "unknown",
        "tvm_commit": _git(t, "rev-parse", "--short=12", "HEAD") if t else "unknown",
        "tvm_tirx_commit": _git(t / "3rdparty" / "tvm-tirx", "rev-parse", "--short=12", "HEAD") if t else "unknown",
        "code_commit": code_commit(),
    }
