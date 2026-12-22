"""Range markers with a process-wide backend chosen by DLM_PROFILE=off|nvtx|signpost|log (default off).

    with ranges.range("fwd", i=3, k="full"): ...

nvtx: torch.cuda.nvtx start/end ranges (push/pop for PROFILE only), message "name|k=v,...". signpost: os_signpost intervals through the
small dylib built from signpost.c (DLM_SIGNPOST_LIB, default dlmeval/profile/libdlmsignpost.dylib),
subsystem "dlm.profile". log: (name, attrs, t_begin_ns, t_end_ns, depth) in `LOG`, perf_counter_ns
(mach_absolute_time on macOS, the Instruments clock). off: no-op. No backend synchronizes a device.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import pathlib
import time

BACKENDS = ("off", "nvtx", "signpost", "log")
LOG: list[tuple[str, dict, int, int, int]] = []
_stack: list[tuple[str, dict, int, object]] = []
_backend = None
_push = _pop = None


def message(name: str, attrs: dict) -> str:
    return name if not attrs else name + "|" + ",".join(f"{k}={v}" for k, v in attrs.items())


def parse(msg: str) -> tuple[str, dict]:
    name, _, rest = msg.partition("|")
    attrs = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        attrs[k] = v
    return name, attrs


SIGNPOST_LIB = "libdlmsignpost.dylib"


def _signpost_path() -> str:
    """DLM_SIGNPOST_LIB, else <repo>/.run/libdlmsignpost.dylib (scripts/01_setup.sh metal builds it from
    dlmeval/profile/signpost.c), else one next to this file. A missing library is an error that says how to build it."""
    env = os.environ.get("DLM_SIGNPOST_LIB")
    if env:
        return env
    here = pathlib.Path(__file__).resolve()
    for p in (here.parents[2] / ".run" / SIGNPOST_LIB, here.with_name(SIGNPOST_LIB)):
        if p.is_file():
            return str(p)
    raise FileNotFoundError(f"{SIGNPOST_LIB} not found (DLM_PROFILE=signpost needs it): run scripts/01_setup.sh metal, "
                            f"or `clang -O2 -dynamiclib -o .run/{SIGNPOST_LIB} dlmeval/profile/signpost.c` in "
                            f"{here.parents[2]}, or set DLM_SIGNPOST_LIB")


def _load_signpost():
    lib = ctypes.CDLL(_signpost_path())
    lib.dlm_sp_begin.argtypes = [ctypes.c_char_p]
    lib.dlm_sp_begin.restype = ctypes.c_uint64
    lib.dlm_sp_end.argtypes = [ctypes.c_uint64, ctypes.c_char_p]
    lib.dlm_sp_end.restype = None
    return lib


def set_backend(name: str | None = None) -> str:
    global _backend, _push, _pop
    name = name or os.environ.get("DLM_PROFILE", "off") or "off"
    if name not in BACKENDS:
        raise ValueError(f"DLM_PROFILE must be one of {BACKENDS}, got {name!r}")
    _backend = name
    if name == "nvtx":
        import torch  # noqa: PLC0415

        # start/end ranges (closed by id), push/pop only for PROFILE, which triggers nsys's capture
        # range. Push/pop pairs by nsys's per-thread stack: under nsys one pop went missing inside LLaDA's
        # first SDPA call on a new shape, so every later range paired one level off and a request swallowed
        # the next eight. Start/end can't shift
        _push = lambda msg, attrs: (torch.cuda.nvtx.range_push(msg) and None) if msg == "PROFILE" \
            else torch.cuda.nvtx.range_start(msg)  # noqa: E731
        _pop = lambda token, msg: torch.cuda.nvtx.range_pop() if msg == "PROFILE" \
            else torch.cuda.nvtx.range_end(token)  # noqa: E731
    elif name == "signpost":
        lib = _load_signpost()
        _push = lambda msg, attrs: lib.dlm_sp_begin(msg.encode())  # noqa: E731
        _pop = lambda token, msg: lib.dlm_sp_end(token, msg.encode())  # noqa: E731
    elif name == "log":
        _push = lambda msg, attrs: time.perf_counter_ns()  # noqa: E731
        _pop = None
    else:
        _push = _pop = None
    _stack.clear()
    return name


def backend() -> str:
    if _backend is None:
        set_backend()
    return _backend


def enabled() -> bool:
    return backend() != "off"


def push(name: str, **attrs) -> None:
    if backend() == "off":
        return
    msg = message(name, attrs)
    _stack.append((name, attrs, len(_stack), _push(msg, attrs)))


def is_open(name: str) -> bool:
    """Whether a range called `name` is open (on this process's range stack)."""
    return any(n == name for n, *_ in _stack)


def pop() -> None:
    if backend() == "off":
        return
    name, attrs, depth, token = _stack.pop()
    if _backend == "log":
        LOG.append((name, attrs, token, time.perf_counter_ns(), depth))
    else:
        _pop(token, message(name, attrs))


@contextlib.contextmanager
def range(name: str, **attrs):  # noqa: A001
    push(name, **attrs)
    try:
        yield
    finally:
        pop()


# A decoder can name the kind of the next forward it issues (e.g. TVM block-append "commit"), for
# forwards whose kind its call signature does not tell.
_next_kind: list[str] = []


@contextlib.contextmanager
def forward_kind(kind: str):
    _next_kind.append(kind)
    try:
        yield
    finally:
        _next_kind.pop()


def current_forward_kind(default: str) -> str:
    return _next_kind[-1] if _next_kind else default
