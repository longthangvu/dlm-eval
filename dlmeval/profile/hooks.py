"""Instrument a loaded model without editing its code.

`install(model, spec, recorder)`:
  * replaces the *instance* attribute `model.forward` by a wrapper, so both `model(...)` and the
    `self.forward(...)` calls of remote `generate` methods (Fast-dLLM v2) go through it. Each
    top-level call is one range "fwd" (attrs i=<ordinal in the request>, k=<kind>);
  * forward pre/post hooks give the submodules in `spec.modules` ({glob: range name}) a range, and
    `spec.methods` ({glob: (method, range name)}) wraps instance methods (LLaDA's block attention);
  * with a `Recorder` (the count run only), each forward's ids are copied to the host to track which
    positions it commits; host-sync counting is paused for that copy.

Spec callbacks get a `Call` (args, kwargs, past length) and must not synchronize the device: the
kind of a forward is decided from its signature only.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import functools
from typing import Any, Callable

from dlmeval.cache import past_len
from dlmeval.profile import ranges


@dataclasses.dataclass
class Call:
    args: tuple
    kwargs: dict
    past: int

    @property
    def input_ids(self):
        return self.kwargs["input_ids"] if "input_ids" in self.kwargs else self.args[0]

    @property
    def rows(self) -> int:
        return int(self.input_ids.shape[-1])


def default_start(call: Call) -> int:
    return call.past


@dataclasses.dataclass
class ProfileSpec:
    """How to read a port's forwards. classify(call) -> kind; kinds in STEP_KINDS are denoising steps."""

    classify: Callable[[Call], str]
    mask_id: int
    modules: dict[str, str] = dataclasses.field(default_factory=dict)
    # {module glob: (method, range) or a list of them}
    methods: dict[str, tuple[str, str] | list[tuple[str, str]]] = dataclasses.field(default_factory=dict)
    # absolute position of input row 0 (ignored when the call passes position_ids)
    start: Callable[[Call], int] = default_start
    # blocks: size and origin ("abs": multiples of block_size; "prompt": from the prompt end; None: no blocks)
    block_size: int | None = None
    block_origin: str | None = None


STEP_KINDS = {"full", "partial", "step", "refresh", "window", "merged"}  # merged: SDAR's folded commit + first step
EXTRA_KINDS = {"prefill": "request", "commit": "block"}


def block_start(spec: ProfileSpec, pos: int, prompt_len: int) -> int | None:
    if spec.block_size is None or spec.block_origin is None:
        return None
    origin = 0 if spec.block_origin == "abs" else prompt_len
    return origin + spec.block_size * ((pos - origin) // spec.block_size)


class Recorder:
    """Count-run state: per forward of the current request its kind, rows, past, start, block,
    masks in its input, tokens it committed, and host syncs in its window."""

    def __init__(self, spec: ProfileSpec, sync_counter=None, extra_counters: dict | None = None):
        self.spec = spec
        self.sync = sync_counter
        # {field: counter with reset() / take() -> dict}, e.g. {"metal": MetalCounter}; each forward
        # record gets field = the counter's deltas over its window (like "syncs")
        self.extra = dict(extra_counters or {})
        self.forwards: list[dict] = []
        self.requests: list[dict] = []
        self._req: dict | None = None

    def _take_extra(self, into: dict) -> None:
        for name, c in self.extra.items():
            into[name] = c.take()

    # -- requests ---------------------------------------------------------------------------
    def begin_request(self, request_id, prompt_len: int) -> None:
        self._req = {"request_id": request_id, "prompt_len": int(prompt_len), "forwards": [], "state": {}}
        if self.sync is not None:
            self.sync.reset()
        for c in self.extra.values():
            c.reset()

    def end_request(self, generated: int) -> None:
        req = self._req
        fw = req["forwards"]
        if fw and self.sync is not None:
            fw[-1]["syncs"] = self.sync.take()
        if fw:
            self._take_extra(fw[-1])
        end = req["prompt_len"] + int(generated)
        for p, (is_mask, observer) in req["state"].items():
            if is_mask and p < end and observer is not None:
                fw[observer]["committed"] += 1
        self.forwards.extend(fw)
        self.requests.append({"request_id": req["request_id"], "prompt_len": req["prompt_len"],
                              "generated": int(generated), "forwards": len(fw),
                              "setup_syncs": req.get("setup_syncs", {})})
        self._req = None

    # -- forwards ---------------------------------------------------------------------------
    def on_logits(self, rows: int | None) -> None:
        """The rows of the last forward's logits: the ledger splits that forward's LM head by them instead of by its input rows."""
        if self._req is not None and self._req["forwards"] and rows is not None:
            self._req["forwards"][-1]["logits_rows"] = int(rows)

    def on_forward(self, kind: str, rows: int, past: int, positions: list[int], ids: list[int],
                   segments: int = 1) -> None:
        req = self._req
        if req is None:
            return
        fw = req["forwards"]
        if self.sync is not None:
            if fw:
                fw[-1]["syncs"] = self.sync.take()
            else:
                req["setup_syncs"] = self.sync.take()
        if fw:
            self._take_extra(fw[-1])
        else:
            for c in self.extra.values():  # setup work before the first forward is not attributed
                c.reset()
        j = len(fw)
        mask = self.spec.mask_id
        state = req["state"]
        last_extra = next((k for k in range(j - 1, -1, -1) if fw[k]["kind"] in EXTRA_KINDS), None)
        masked, first_mask = 0, None
        for p, t in zip(positions, ids):
            prev = state.get(p)
            if t == mask:
                masked += 1
                first_mask = p if first_mask is None else min(first_mask, p)
                state[p] = (True, j)
            else:
                if prev is not None and prev[0] and prev[1] is not None:
                    fw[prev[1]]["committed"] += 1  # unmasked after the forward that last saw it masked
                elif prev is None and p >= req["prompt_len"] and last_extra is not None:
                    fw[last_extra]["committed"] += 1  # appended token (block-append / next-block seed)
                state[p] = (False, None)
        anchor = first_mask if first_mask is not None else (positions[0] if positions else 0)
        fw.append({"request_id": req["request_id"], "i": j, "kind": kind, "is_step": kind in STEP_KINDS,
                   "rows": int(rows), "past": int(past), "start": int(positions[0]) if positions else 0,
                   "block_start": block_start(self.spec, anchor, req["prompt_len"]),
                   "masked_in": masked, "committed": 0, "syncs": 0, "segments": int(segments)})


def logits_rows(out) -> int | None:
    """Rows of a forward's logits ([..., rows, vocab]: `.logits` or the first element), from the shape
    only (no sync); None when the output has no logits tensor."""
    t = getattr(out, "logits", None)
    if t is None and isinstance(out, (tuple, list)) and out:
        t = out[0]
    shape = getattr(t, "shape", None)
    return int(shape[-2]) if shape is not None and len(shape) >= 2 else None


class _Request:
    ordinal = 0


_current = _Request()


def new_request() -> None:
    _current.ordinal = 0


def _host_list(t) -> list[int]:
    return [int(v) for v in t.reshape(-1).tolist()]


def install(model, spec: ProfileSpec, recorder: Recorder | None = None,
            skip: tuple[str, ...] = ()) -> Callable[[], None]:
    """Instrument `model`; returns an uninstall function. Sub-ranges named in `skip` (e.g. "attn",
    "attn_core") are not installed: run.py drops the per-layer attn ranges under os_signpost, whose ~8k-interval cap per
    Instruments recording they would exceed (about 30 per forward on HF)."""
    handles = []
    orig_forward = model.forward
    # an instance-level forward already there (HFRunner compile=: the torch.compile'd forward) is put back
    # on uninstall; otherwise the attribute is removed and the class's forward shows through again
    had_instance_forward = "forward" in model.__dict__
    depth = {"n": 0}

    @functools.wraps(orig_forward)
    def forward(*args, **kwargs):
        if depth["n"]:
            return orig_forward(*args, **kwargs)
        call = Call(args, kwargs, past_len(kwargs.get("past_key_values")))
        kind = spec.classify(call)
        i = _current.ordinal
        _current.ordinal += 1
        if recorder is not None:
            paused = recorder.sync.paused() if recorder.sync is not None else _nullctx()
            with paused:
                ids = _host_list(call.input_ids)
                pid = kwargs.get("position_ids")
                positions = _host_list(pid) if pid is not None else list(range(spec.start(call), spec.start(call) + len(ids)))
                segs = kwargs.get("dlm_segments")
                if segs:  # several states per forward: the real state (segment 0) is the loop's state
                    n0 = int(segs[0]["rows"])
                    ids, positions = ids[:n0], positions[:n0]
            recorder.on_forward(kind, call.rows, call.past, positions, ids, segments=len(segs) if segs else 1)
        depth["n"] += 1
        ranges.push("fwd", i=i, k=kind, rows=call.rows, past=call.past)
        try:
            out = orig_forward(*args, **kwargs)
        finally:
            ranges.pop()
            depth["n"] -= 1
        if recorder is not None:
            recorder.on_logits(logits_rows(out))
        return out

    model.forward = forward
    names = dict(model.named_modules())
    for glob, rname in spec.modules.items():
        if rname in skip:
            continue
        for name, mod in names.items():
            if fnmatch.fnmatchcase(name, glob):
                handles.append(mod.register_forward_pre_hook(lambda m, a, _n=rname: ranges.push(_n)))
                handles.append(mod.register_forward_hook(lambda m, a, o: ranges.pop()))
    wrapped = []
    for glob, entry in spec.methods.items():
        for meth, rname in (entry if isinstance(entry, list) else [entry]):
            if rname in skip:
                continue
            for name, mod in names.items():
                if fnmatch.fnmatchcase(name, glob) and hasattr(mod, meth):
                    orig = getattr(mod, meth)

                    def w(*a, _o=orig, _n=rname, **k):
                        with ranges.range(_n):
                            return _o(*a, **k)

                    setattr(mod, meth, w)
                    wrapped.append((mod, meth))

    # the attention core: every HF port here computes attention through F.scaled_dot_product_attention
    # (transformers' sdpa path, LLaDA's _scaled_dot_product_attention, SDAR's prefill and its flash_attn
    # stub). With a mask torch runs it as matmuls + softmax, which classify as gemm by name; the parsers
    # class every kernel inside "attn_core" as attention
    sdpa_orig = None
    if "attn_core" not in skip:
        import torch.nn.functional as F  # noqa: N812, PLC0415

        sdpa_orig = F.scaled_dot_product_attention

        import torch  # noqa: PLC0415

        @functools.wraps(sdpa_orig)
        def sdpa(*a, **k):
            # nothing while dynamo traces (LLaDA's vendored model calls F.sdpa from a @torch.compile
            # function: tracing a recompile ran the range's start without its end, and every later NVTX
            # range paired one level off), nor inside an open attn_core (a port's own method range)
            if torch.compiler.is_compiling() or ranges.is_open("attn_core"):
                return sdpa_orig(*a, **k)
            with ranges.range("attn_core"):
                return sdpa_orig(*a, **k)

        F.scaled_dot_product_attention = sdpa

    def uninstall():
        if sdpa_orig is not None:
            import torch.nn.functional as F  # noqa: N812, PLC0415

            F.scaled_dot_product_attention = sdpa_orig
        for h in handles:
            h.remove()
        for mod, meth in wrapped:
            delattr(mod, meth)
        if model.__dict__.get("forward") is forward:
            if had_instance_forward:
                model.forward = orig_forward
            else:
                del model.forward

    return uninstall


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
