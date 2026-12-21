"""Run a bare-TVM artifact inside a model's unchanged HF decoding loop.

`make_runner(port, artifact_dir, **kw)` builds the port's HF runner, then changes only its weight load
(`HFRunner._load_model`; the port's own `load` runs around it):
  - the HF model is built from its config on the meta device: no weights, but the remote code's
    classes, methods, config and generation config, which the decoding loop uses;
  - `model.device` reports the real torch device;
  - `model.forward` (an instance attribute, as dlmeval.profile.hooks installs it) becomes a
    `BareForward` shim. Each call: the port's `route` picks the call kind; inputs go to TVM by DLPack;
    the VM function runs; logits come back by DLPack; with `store`, the K/V rows go into the HF cache
    objects through the port's `CacheIO` (default: the cache's own `update`). The loop, its policy and
    its cache logic are the HF code's.

By default the inputs are fresh tensors on every call, as an eager loop makes them. With
`reuse_inputs=True` (adaptation A1) the shim keeps persistent device buffers per call
kind and row count (input ids, positions; the bias also per total length), fills them in place, and
passes the same TVM tensors every call; past K/V tensors the loop did not replace since the last call
keep their TVM wrappers. The values the VM sees are the same, so outputs are identical.

An artifact exported with `--kv-cache inplace` (row C1; nn_decoder's kv_cache="inplace") runs its
appending, unbiased call kinds on one seq-major buffer per layer, [1, cap, kv_heads, head_dim], that
the shim owns (`_KVBuffer`). The loop's cache objects then hold views of it:
  - a stored call's rows are written in place by the VM, and the loop's cache layers become longer
    views (`spec.append_rows`), with no torch.cat;
  - a call whose past is a view of the buffer's leading rows (and no longer than the rows known to be
    valid) runs in place; otherwise its past is copied into the buffer first (`kv_fallback_copies`);
  - rows of calls that are not stored are scratch, overwritten by the next call;
  - the other kinds (explicit bias, `writes="replace"`) run the concat path; their stored appending
    rows are copied into the buffer, and replace writes go through the loop's views into it;
  - in an artifact exported with `--kv-bias inplace`, appending explicit kinds with a past (the commit
    fold) run in place too, their bias an input before the buffers. A fold stores 2B rows; the loop
    then crops its cache to the first B (`DynamicCache.crop`), which leaves views of the buffer, and
    the next call's rows overwrite the other B (`_KVBuffer.wrote`);
  - in an artifact exported with `--kv-replace inplace`, `writes="replace"` kinds overwrite their rows
    in the buffer and attend over it, with no copy, when the cache they change (`spec.replaced`) is
    views of the buffer. Otherwise it is copied into the buffer first, and the rows back to the loop.
The buffer is sized at each call without past (a new sequence) to rows + `kv_headroom`; growing it
later copies it, and the loop's old views then take the fallback path.

An artifact exported with `--cuda-graph` (row R1) replays a CUDA graph per (kind, symbolic dims) for
its graphed kinds. A replay uses the addresses seen at capture, so the shim then keeps every input
fixed: A1 is forced on, and the KV buffer is allocated once at the artifact's `kv_cap` rows and never
grows (a call that needs more raises). A guard records each graph key's input addresses and raises
if one changes, instead of letting a replay read stale memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dlmeval import artifact, presets
from dlmeval.build.nn_decoder import inplace_kind, last_kind
from dlmeval.build.spec import BareSpec, Call, guesses_of, segment_bias, segments_of


def default_bias(call: Call, rows: int, total: int):
    """The call's attention_mask as an fp32 additive bias [1, 1, rows, total]."""
    import torch  # noqa: PLC0415

    m = call.attention_mask
    if m is None:
        raise ValueError("an 'explicit' call kind got no attention_mask")
    if m.dim() == 2:  # [1, total] padding mask
        m = m[:, None, None, :].expand(1, 1, rows, total)
    m = m[..., -rows:, -total:] if m.shape[-2] != rows or m.shape[-1] != total else m
    if m.dtype == torch.bool:
        return torch.zeros(m.shape, dtype=torch.float32, device=m.device).masked_fill_(~m, float("-inf"))
    if m.dtype.is_floating_point:
        return m.to(torch.float32)
    return torch.zeros(m.shape, dtype=torch.float32, device=m.device).masked_fill_(m == 0, float("-inf"))


def torch_cat(tensors: list):
    """The tensors joined along the sequence axis, as a new tensor."""
    import torch  # noqa: PLC0415

    return torch.cat(tensors, dim=-2) if len(tensors) > 1 else tensors[0].clone()


class _KVBuffer:
    """The in-place cache of an inplace artifact (see the module docstring)."""

    def __init__(self, fwd: "BareForward", headroom: int, fixed: int = 0):
        import torch  # noqa: PLC0415

        cfg = fwd.spec.config
        self.fwd, self.headroom = fwd, int(headroom)
        self.layers, self.heads, self.dim = cfg.num_layers, cfg.num_kv_heads, cfg.head_dim
        self.dtype = getattr(torch, fwd.loaded.meta.get("dtype", "float16"))
        self.k: list = []
        self.v: list = []
        self.k_tvm: list = []
        self.v_tvm: list = []
        self.cap = 0
        self.valid = 0  # leading rows known to equal the loop's cache
        self.grows = 0
        self.fallback_copies = 0
        self.fixed = int(fixed)  # R1: one allocation of this many rows, never grown

    def ensure(self, need: int, keep: int) -> None:
        """Capacity >= need rows, keeping rows [0, keep)."""
        import torch  # noqa: PLC0415

        if need <= self.cap:
            return
        if self.fixed:
            if need > self.fixed:
                raise RuntimeError(f"cuda graph: the call needs {need} cache rows, the artifact's kv_cap is "
                                   f"{self.fixed} (re-export with a larger --kv-cap)")
            if self.cap:
                raise AssertionError("fixed KV buffer reallocated")
        self._alloc(self.fixed or max(need + self.headroom, 2 * self.cap), keep)

    def fresh(self, rows: int) -> None:
        """A new sequence of `rows` prompt rows: size the buffer for them plus the headroom now, while
        nothing needs keeping, so a longer prompt than the process's first doesn't grow it mid-request."""
        if self.fixed or rows + self.headroom <= self.cap:
            self.ensure(rows, 0)
        else:
            self._alloc(rows + self.headroom, 0)

    def _alloc(self, cap: int, keep: int) -> None:
        import torch  # noqa: PLC0415

        shape = (1, cap, self.heads, self.dim)
        k = [torch.empty(shape, dtype=self.dtype, device=self.fwd._device) for _ in range(self.layers)]
        v = [torch.empty(shape, dtype=self.dtype, device=self.fwd._device) for _ in range(self.layers)]
        if keep and self.cap:
            for i in range(self.layers):
                k[i][:, :keep].copy_(self.k[i][:, :keep])
                v[i][:, :keep].copy_(self.v[i][:, :keep])
            self.grows += 1
        before = self.fwd.host_copies
        self.k_tvm = [self.fwd._to_tvm(t) for t in k]
        self.v_tvm = [self.fwd._to_tvm(t) for t in v]
        if self.fwd.host_copies != before:
            raise RuntimeError("kv_cache inplace: the device buffers do not export by DLPack (MPS fallback)")
        self.k, self.v, self.cap = k, v, cap
        self.valid = min(self.valid, keep)

    def ours(self, t, i: int, kv: str, row: int = 0) -> bool:
        """Whether `t` ([1, heads, len, dim]) is a view of layer i's buffer from row `row` on."""
        buf = (self.k if kv == "k" else self.v)[i] if self.cap else None
        return (buf is not None and t.storage_offset() == row * self.heads * self.dim and t.dtype == buf.dtype
                and t.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
                and t.stride() == buf.permute(0, 2, 1, 3).stride())

    def adopt(self, past_k: list, past_v: list) -> None:
        """Make rows [0, past) of the buffer equal the loop's past: free when they are views of it."""
        past = int(past_k[0].shape[-2]) if past_k else 0
        if past <= self.valid and all(self.ours(t, i, "k") for i, t in enumerate(past_k)) \
                and all(self.ours(t, i, "v") for i, t in enumerate(past_v)):
            return
        self.ensure(past, 0)
        for i in range(self.layers):
            self.k[i][:, :past].copy_(past_k[i].permute(0, 2, 1, 3))
            self.v[i][:, :past].copy_(past_v[i].permute(0, 2, 1, 3))
        self.valid = past
        self.fallback_copies += 1

    def adopt_pieces(self, pieces_k: list, pieces_v: list) -> int:
        """As `adopt`, for a cache given per layer as consecutive tensors. Returns its rows."""
        lens = [int(t.shape[-2]) for t in pieces_k[0]]
        rows = [sum(lens[:j]) for j in range(len(lens))]
        total = sum(lens)
        if total <= self.valid and all(self.ours(t, i, kv, rows[j])
                                       for kv, layers in (("k", pieces_k), ("v", pieces_v))
                                       for i, ts in enumerate(layers) for j, t in enumerate(ts)):
            return total
        # a piece may view the buffer at other rows: read every piece before writing any
        cat = [(torch_cat(pieces_k[i]), torch_cat(pieces_v[i])) for i in range(self.layers)]
        self.ensure(total, 0)
        for i, (k, v) in enumerate(cat):
            self.k[i][:, :total].copy_(k.permute(0, 2, 1, 3))
            self.v[i][:, :total].copy_(v.permute(0, 2, 1, 3))
        self.valid = total
        self.fallback_copies += 1
        return total

    def views(self, a: int, b: int) -> tuple[list, list]:
        """Rows [a, b) of every layer as [1, heads, b - a, dim] views (the loop's layout)."""
        return ([t[:, a:b].permute(0, 2, 1, 3) for t in self.k], [t[:, a:b].permute(0, 2, 1, 3) for t in self.v])

    def wrote(self, start: int, rows: int, stored: bool) -> None:
        """Rows [start, start + rows) were written: valid if stored, else scratch."""
        if stored:
            if start <= self.valid:
                self.valid = max(self.valid, start + rows)
        else:
            self.valid = min(self.valid, start)


class BareForward:
    """The model call, run by the artifact's VM (see the module docstring)."""

    def __init__(self, loaded: artifact.Loaded, spec: BareSpec, torch_device: str, reuse_inputs: bool = False,
                 kv_headroom: int = 2048, graph_kinds: str | None = None):
        import tvm_ffi  # noqa: PLC0415

        self.loaded, self.spec, self.torch_device = loaded, spec, torch_device
        self.reuse_inputs = bool(reuse_inputs)
        self._bufs: dict = {}  # (kind, rows) -> (ids, pos, arange, their TVM tensors); A1
        self._bias_bufs: dict = {}  # (kind, rows) -> [shape, bias buffer, its TVM tensor, last source]; A1
        self._kv_wrapped: dict = {}  # id(torch tensor) -> (tensor, TVM tensor), last call's past K/V; A1
        self._from_dlpack = tvm_ffi.from_dlpack
        import torch  # noqa: PLC0415

        self._device = torch.device(torch_device)
        self.metal = torch_device.startswith("mps")
        self.host_copies = 0  # DLPack fallbacks (MPS)
        # export --last-logits: `<kind>_last`, the last row's logits only, for routes with logits="last"
        last = set((loaded.meta or {}).get("last_logits", ()))
        self.kinds = {k.name: k for k in spec.kinds}
        self.kinds.update({lk.name: lk for lk in (last_kind(k) for k in spec.kinds if k.name in last)})
        self.calls: dict[str, int] = {name: 0 for name in self.kinds}
        self.kv_cache = (loaded.meta or {}).get("kv_cache", "concat")
        # artifacts from before `kv_inplace_kinds` / `kv_replace`: the appending, unbiased kinds
        names = (loaded.meta or {}).get("kv_inplace_kinds")
        replace = (loaded.meta or {}).get("kv_replace", "concat")
        bias = (loaded.meta or {}).get("kv_bias", "concat")
        self.inplace_kinds = (set() if self.kv_cache != "inplace" else set(names) if names is not None
                              else {k.name for k in spec.kinds if inplace_kind(k, replace, bias)})
        graph = (loaded.meta or {}).get("cuda_graph")
        self.graph_kinds = set(graph["kinds"]) if graph else set()
        # export --cuda-graph-twins: every listed kind has a graphed
        # copy <kind>__cg; `graph_kinds` ("a+b", or "none") picks the ones that run graphed, default all
        self.graph_twins = bool(graph and graph.get("twins"))
        if graph_kinds is not None:
            want = set() if graph_kinds in ("", "none") else set(str(graph_kinds).split("+"))
            if not self.graph_twins and want != self.graph_kinds:
                raise ValueError(f"graph_kinds={graph_kinds}: the artifact graphs {sorted(self.graph_kinds)} at "
                                 "export (only an export with --cuda-graph-twins picks at run time)")
            if not want <= self.graph_kinds:
                raise ValueError(f"graph_kinds={graph_kinds}: the artifact has twins for {sorted(self.graph_kinds)}")
            self.graph_kinds = want
        self._last_bias: dict = {}  # kind -> data_ptr of the bias buffer of its last call (R1 guard)
        if graph:
            self.reuse_inputs = True  # R1 replays with the captured addresses: A1's fixed buffers
        self._graph_ptrs: dict = {}  # (kind, rows, past[, total]) -> input addresses at capture; R1 guard
        #: calls per executed key (kind, rows, *symbolic ints) in the
        # current request, for every VM call; take_request_keys() closes a request
        self._exec_keys: dict = {}
        self.exec_keys_total: dict = {}  # kind -> {"N", "K", "requests"} over the run (K summed per request)
        self._graph_vm = None
        self.kv = (_KVBuffer(self, kv_headroom, graph["kv_cap"] if graph else 0)
                   if self.kv_cache == "inplace" else None)
        self._shape = tvm_ffi.Shape

    def _to_tvm(self, t):
        if t.device != self._device:  # e.g. a host-side mask the loop builds on purpose (SDAR)
            t = t.to(self._device)
        t = t.contiguous()
        if self.metal:
            try:
                return self._from_dlpack(t)
            except Exception:  # noqa: BLE001  MPS tensors may not export by DLPack
                import tvm_tirx  # noqa: PLC0415

                self.host_copies += 1
                return tvm_tirx.runtime.tensor(t.cpu().numpy(), device=self.loaded.dev)
        return self._from_dlpack(t)

    def _wrap(self, buf):
        """(TVM tensor of a persistent torch buffer, whether it aliases the buffer). On MPS the DLPack
        export may fail; the TVM tensor is then a copy and is refreshed each call (`_sync`)."""
        before = self.host_copies
        t = self._to_tvm(buf)
        return t, self.host_copies == before

    @staticmethod
    def _sync(buf, wrapped):
        t, aliased = wrapped
        if not aliased:
            t.copyfrom(buf.cpu().numpy())
        return t

    def _inputs(self, kind: str, input_ids, pos, start: int | None):
        """A1: the persistent ids / positions buffers of (kind, rows), filled in place. `pos` None: the
        positions are start + arange(rows), written straight into the buffer."""
        import torch  # noqa: PLC0415

        rows = int(input_ids.shape[-1])
        b = self._bufs.get((kind, rows))
        if b is None:
            ids = torch.empty((1, rows), dtype=torch.int32, device=self._device)
            pb = torch.empty((1, rows), dtype=torch.int32, device=self._device)
            ar = torch.arange(rows, dtype=torch.int32, device=self._device)[None]
            b = self._bufs[(kind, rows)] = (ids, pb, ar, self._wrap(ids), self._wrap(pb))
        ids, pb, ar, ids_t, pos_t = b
        ids.copy_(input_ids.reshape(1, rows))
        if pos is None:
            torch.add(ar, start, out=pb)
        else:
            pb.copy_(pos.reshape(1, rows))
        return self._sync(ids, ids_t), self._sync(pb, pos_t)

    def _bias_input(self, kind: str, bias):
        """A1: the persistent bias buffer of (kind, rows), reallocated when the total length changes. A graphed
        kind keeps one buffer per total length instead (its graph key): a replay reads the captured address."""
        import torch  # noqa: PLC0415

        key = (kind, int(bias.shape[-2])) + ((int(bias.shape[-1]),) if kind in self.graph_kinds else ())
        b = self._bias_bufs.get(key)
        if b is None or b[0] != tuple(bias.shape):
            buf = torch.empty(tuple(bias.shape), dtype=torch.float32, device=self._device)
            b = self._bias_bufs[key] = [tuple(bias.shape), buf, self._wrap(buf), None]
        _, buf, wrapped, src = b
        self._last_bias[kind] = buf.data_ptr()
        if src is bias:  # the cached segment biases (spec.segment_bias) are never written: the same object
            return wrapped[0]  # holds the same values, which the buffer (and its TVM tensor) already hold
        buf.copy_(bias)
        b[3] = bias  # kept alive, so its id can't be reused by another tensor
        return self._sync(buf, wrapped)

    def _kv_inputs(self, tensors: list) -> list:
        """A1: TVM wrappers of past K/V, reused for tensors the loop has not replaced since the last
        call. The cache holds the last call's tensors (and so keeps them alive): ids stay unique. Only
        wrappers that alias the tensor are kept: a copy (non-contiguous, other device, MPS fallback)
        would miss the loop's in-place writes."""
        prev, cur, out = self._kv_wrapped, {}, []
        for t in tensors:
            hit = prev.get(id(t))
            if hit is None or hit[0] is not t:
                before = self.host_copies
                w = self._to_tvm(t)
                aliased = (self.host_copies == before and t.device == self._device and t.is_contiguous())
                if not aliased:
                    out.append(w)
                    continue
                hit = (t, w)
            cur[id(t)] = hit
            out.append(hit[1])
        self._kv_wrapped = cur
        return out

    def _to_torch(self, x):
        import torch  # noqa: PLC0415

        if self.metal:
            try:
                return torch.from_dlpack(x)
            except Exception:  # noqa: BLE001
                self.host_copies += 1
                return torch.from_numpy(x.numpy()).to(self.torch_device)
        return torch.from_dlpack(x)

    def __call__(self, *args, **kwargs):
        import torch  # noqa: PLC0415
        from transformers.modeling_outputs import CausalLMOutputWithPast  # noqa: PLC0415

        input_ids = kwargs.pop("input_ids", None)
        if input_ids is None:
            input_ids, args = args[0], args[1:]
        if args:
            raise TypeError(f"bare forward: unexpected positional args after input_ids ({len(args)})")
        call = Call(input_ids, kwargs.pop("attention_mask", None), kwargs.pop("position_ids", None),
                    kwargs.pop("past_key_values", None), kwargs)
        route = self.spec.route(call)
        kind = self.spec.kind(route.kind)
        if route.logits == "last" and f"{kind.name}_last" in self.kinds:
            kind = self.kinds[f"{kind.name}_last"]
        self.calls[kind.name] += 1
        io = self.spec.cache
        rows = call.rows
        replace = kind.writes == "replace" and kind.name in self.inplace_kinds
        nl = self.spec.config.num_layers
        pieces = io.pieces(call, nl) if kind.has_past and kind.name in self.inplace_kinds else None
        past_k, past_v = io.past(call, nl) if kind.has_past and not replace and pieces is None else ([], [])
        past = int(past_k[0].shape[-2]) if past_k else (sum(int(t.shape[-2]) for t in pieces[0][0]) if pieces else 0)
        pos = call.position_ids
        start = None
        if pos is None:
            start = io.start(call) if kind.has_past else 0
            if segments_of(call):  # every segment repeats the real state's positions
                spans = {int(s["rows"]) for s in segments_of(call)}
                if len(spans) != 1:
                    raise ValueError(f"segment call with unequal segments {sorted(spans)}: pass position_ids")
                span = spans.pop()
                pos = torch.arange(start, start + span, device=input_ids.device).repeat(rows // span)[None]
        if self.reuse_inputs:
            args_tvm = list(self._inputs(kind.name, input_ids, pos, start))
        else:
            if pos is None:
                pos = torch.arange(start, start + rows, device=input_ids.device)[None]
            args_tvm = [self._to_tvm(input_ids.to(torch.int32)), self._to_tvm(pos.to(torch.int32).reshape(1, rows))]
        if kind.mask == "explicit":
            bias = (segment_bias if segments_of(call) else (self.spec.bias or default_bias))(call, rows, past + rows)
            args_tvm.append(self._bias_input(kind.name, bias) if self.reuse_inputs else self._to_tvm(bias))
        if segments_of(call) and kind.name not in self.inplace_kinds:
            raise RuntimeError(f"segment call {kind.name}: needs the in-place cache (export --kv-bias inplace)")
        if replace:
            return self._call_replace(call, route, kind, args_tvm)
        if kind.name in self.inplace_kinds:
            return self._call_inplace(call, route, kind, args_tvm, past_k, past_v, past, pieces)
        if kind.has_past:
            if self.reuse_inputs:  # one call: the wrapper cache holds this call's K and V together
                kv = self._kv_inputs([*past_k, *past_v])
                args_tvm += [kv[:len(past_k)], kv[len(past_k):]]
            else:
                args_tvm.append([self._to_tvm(k) for k in past_k])
                args_tvm.append([self._to_tvm(v) for v in past_v])
        if self.metal:
            torch.mps.synchronize()  # torch and TVM use different Metal command queues
        # looked up per call: release_memory_pool replaces loaded.vm, and a cached function would keep
        # the old VM (and its pool) alive
        self._count_key(kind.name, rows, *([past] if kind.has_past else []))
        out = self.loaded.vm[self._fn(kind.name)](*args_tvm, self.loaded.params)
        if self.metal:
            self.loaded.dev.sync()
        logits = self._to_torch(out[0])
        n = self.spec.config.num_layers
        if not route.store:
            return self._result(logits, {"past_key_values": call.past_key_values})
        keys = [self._to_torch(out[1][i]) for i in range(n)]
        values = [self._to_torch(out[2][i]) for i in range(n)]
        if self.kv is not None and kind.writes == "append":  # e.g. an explicit-bias prefill
            start = io.start(call) if kind.has_past else 0
            if not kind.has_past:
                self.kv.fresh(rows)
            else:
                grows = self.kv.grows
                self.kv.ensure(start + rows, self.kv.valid)
                if self.kv.grows != grows and start and start == call.past_len and self.kv.valid >= start:
                    io.repoint(call, *self.kv.views(0, start))
            for i in range(n):
                self.kv.k[i][:, start:start + rows].copy_(keys[i].permute(0, 2, 1, 3))
                self.kv.v[i][:, start:start + rows].copy_(values[i].permute(0, 2, 1, 3))
            if not kind.has_past:
                self.kv.valid = 0
            self.kv.wrote(start, rows, True)
            keys, values = self.kv.views(start, start + rows)
        return self._result(logits, io.store(call, route, keys, values))

    @staticmethod
    def _result(logits, fields: dict):
        from transformers.modeling_outputs import CausalLMOutputWithPast  # noqa: PLC0415

        result = CausalLMOutputWithPast(logits=logits, past_key_values=fields.pop("past_key_values", None))
        for k, v in fields.items():  # loop-specific fields (e.g. block_past_key_values)
            setattr(result, k, v)
        return result

    def _call_inplace(self, call: Call, route, kind, args_tvm: list, past_k: list, past_v: list, past: int,
                      pieces=None):
        """An inplace kind (row C1): the buffers in, rows written at [past, past + rows), logits out.
        A segment call stores segment 0's rows at most; its
        other rows are scratch."""
        io, kv, rows = self.spec.cache, self.kv, call.rows
        if kind.has_past:
            start = io.start(call)
            if start != past:
                raise RuntimeError(f"kv_cache inplace: {kind.name} starts at {start}, its past has {past} rows")
            if pieces is not None:
                kv.adopt_pieces(*pieces)
            else:
                kv.adopt(past_k, past_v)
            grows = kv.grows
            kv.ensure(past + rows, past)
            if kv.grows != grows and past:  # the loop's past views the old buffer: point it at the new one
                io.repoint(call, *kv.views(0, past))
        else:
            kv.fresh(rows)  # a new sequence
        logits = self._run_inplace(kind, rows, args_tvm, [past] if kind.has_past else [])
        if not kind.has_past:
            kv.valid = 0
        segs = segments_of(call)
        kept = int(segs[0]["rows"]) if segs else rows  # only the real state's rows are ever stored
        if segs and route.store:
            kv.wrote(past, rows, False)  # the guesses' rows: scratch
        kv.wrote(past, kept, bool(route.store))
        if not route.store:
            return self._result(logits, {"past_key_values": call.past_key_values})
        keys, values = kv.views(past, past + kept)
        return self._result(logits, io.store(call, route, keys, values))

    def _run_inplace(self, kind, rows: int, args_tvm: list, ints: list):
        """The VM call of an in-place kind: the buffers, then its int arguments. Returns the logits."""
        import torch  # noqa: PLC0415

        args_tvm = [*args_tvm, self.kv.k_tvm, self.kv.v_tvm, *(self._shape([n]) for n in ints)]
        self._count_key(kind.name, rows, *ints)
        if kind.name in self.graph_kinds:
            self._graph_guard(kind.name, rows, *ints)
        if self.metal:
            torch.mps.synchronize()
        out = self.loaded.vm[self._fn(kind.name)](*args_tvm, self.loaded.params)
        if self.metal:
            self.loaded.dev.sync()
        return self._to_torch(out)

    def _call_replace(self, call: Call, route, kind, args_tvm: list):
        """A writes="replace" kind on the buffers: rows [start, start + rows) overwritten, [0, total)
        attended."""
        io, kv, rows = self.spec.cache, self.kv, call.rows
        if not route.store:  # the overwritten rows belong to the loop's cache
            raise RuntimeError(f"kv_replace inplace: {kind.name} overwrites cache rows, but its rows are not stored")
        start, total = io.start(call), kv.adopt_pieces(*io.replaced(call, self.spec.config.num_layers))
        if not 0 <= start <= total - rows:
            raise RuntimeError(f"kv_replace inplace: {kind.name} writes rows [{start}, {start + rows}) of {total}")
        logits = self._run_inplace(kind, rows, args_tvm, [start, total])
        return self._result(logits, io.store(call, route, *kv.views(start, start + rows)))

    def _fn(self, kind: str) -> str:
        """The VM function of a kind: its graphed twin when the artifact has twins and the kind is graphed."""
        return kind + "__cg" if self.graph_twins and kind in self.graph_kinds else kind

    def _count_key(self, kind: str, rows: int, *dims: int) -> None:
        key = (kind, rows, *dims)
        self._exec_keys[key] = self._exec_keys.get(key, 0) + 1

    def take_request_keys(self) -> dict:
        """Per kind, this request's calls N and distinct executed keys K (the CUDA-graph key: kind, rows and
        the symbolic ints), then start the next request. dlmeval.select.workload predicts the same."""
        out: dict = {}
        for (kind, *_), n in self._exec_keys.items():
            o = out.setdefault(kind, {"N": 0, "K": 0})
            o["N"] += n
            o["K"] += 1
        for kind, o in out.items():
            t = self.exec_keys_total.setdefault(kind, {"N": 0, "K": 0, "requests": 0})
            t["N"] += o["N"]
            t["K"] += o["K"]
            t["requests"] += 1
        self._exec_keys = {}
        return dict(sorted(out.items()))

    def _graph_guard(self, kind: str, rows: int, *dims: int) -> None:
        """R1: raise if a graph key's inputs moved since its capture (a replay would read stale memory)."""
        vm = self.loaded.vm
        if vm is not self._graph_vm:  # a new VM (release_memory_pool) captures afresh
            # the records live with the VM (its captures), not the shim: a second shim on the same VM
            # (another BareForward, a bench) must see the first one's captured addresses
            g = getattr(self.loaded, "graph_guard", None)
            if g is None or g[0] is not vm:
                g = self.loaded.graph_guard = (vm, {})
            self._graph_vm, self._graph_ptrs = vm, g[1]
        ids, pb = self._bufs[(kind, rows)][:2]
        ptrs = (ids.data_ptr(), pb.data_ptr(), self.kv.k[0].data_ptr(), self.kv.v[-1].data_ptr(),
                self._last_bias.get(kind) if self.kinds[kind].mask == "explicit" else None)
        seen = self._graph_ptrs.setdefault((kind, rows, *dims), ptrs)
        if seen != ptrs:
            raise RuntimeError(f"cuda graph: inputs of {kind} (rows {rows}, dims {dims}) moved since capture")


def _meta_model(runner, torch_device: str):
    """The HF model of `runner` built from its config on the meta device, reporting `torch_device`."""
    import torch  # noqa: PLC0415
    from transformers import GenerationConfig  # noqa: PLC0415

    with torch.device("meta"):
        model = runner._model_from_config()
    real = [n for n, t in [*model.named_parameters(), *model.named_buffers()]
            if t.device.type != "meta" and t.numel() > 1 << 20]
    if real:  # a module that passes an explicit device ignores the meta context: weights in host RAM
        raise RuntimeError(f"bare: {len(real)} large tensors of the meta model are not on the meta device "
                           f"(e.g. {real[0]}); make the port's _model_from_config build on meta")
    try:
        model.generation_config = GenerationConfig.from_pretrained(runner.model_name, revision=runner.hf_revision)
    except Exception:  # noqa: BLE001  checkpoints without generation_config.json
        pass
    dev = torch.device(torch_device)
    model.__class__ = type(f"Bare{type(model).__name__}", (type(model),), {"device": property(lambda self: dev)})
    return model.eval()


def make_runner(port, artifact_dir: str | Path, **kwargs):
    """The port's HF runner, loading a bare-TVM artifact instead of the HF weights."""
    if port.bare is None:
        raise SystemExit(f"{port.name}: no bare-TVM spec (ModelPort.bare)")
    reuse_inputs = bool(kwargs.pop("reuse_inputs", False))  # adaptation A1
    graph_kinds = kwargs.pop("graph_kinds", None)  # export --cuda-graph-twins: the graphed set ("a+b" or "none")
    kv_headroom = int(kwargs.pop("kv_headroom", 2048))  # row C1 (inplace artifacts)
    runner = port.hf_runner(**kwargs)
    runner.backend = "bare"
    runner.recorder.backend = "bare"
    state: dict[str, Any] = {"mem_peak": None, "mem_base": None}

    def device_used():
        if not runner.device.startswith("cuda"):
            return None
        import torch  # noqa: PLC0415

        free, total = torch.cuda.mem_get_info(torch.device(runner.device))
        return total - free

    def load_model():
        """In place of the runner's weight load (`HFRunner._load_model`): the meta model + shim. The
        port's own `load` runs around it (hooks, tokenizer, token resolution)."""
        from dlmeval import hf  # noqa: PLC0415

        state["mem_base"] = device_used()
        dev_spec = presets.tvm_device(runner.device)
        loaded = artifact.load(artifact_dir, dev_spec)
        # export --fold etc.: the spec the artifact was built from
        adaptations = tuple((loaded.meta or {}).get("adaptations", ()))
        cfg = hf.config(runner.model_name, runner.hf_revision)
        spec = port.bare(cfg, adaptations=adaptations) if adaptations else port.bare(cfg)
        model = _meta_model(runner, runner.device)
        model.forward = state["fwd"] = BareForward(loaded, spec, runner.device, reuse_inputs=reuse_inputs,
                                                   kv_headroom=kv_headroom,
                                                   graph_kinds=None if graph_kinds is None else str(graph_kinds))
        #: the loops run guessed states as one segment call
        model.dlm_guesses = guesses_of(adaptations)
        runner.bare_loaded, runner.bare_spec = loaded, spec
        return model

    hf_after_request = runner._after_request
    hf_metrics_end = runner._request_metrics_end

    def request_metrics_end(st):
        """The request's executed keys per kind, in its metrics."""
        out = hf_metrics_end(st)
        fwd = state.get("fwd")  # not runner.model.forward: hooks (loopstudy.log, profile) wrap it
        if fwd is not None:
            out = {**out, "bare_keys": fwd.take_request_keys()}
        return out

    def after_request():
        hf_after_request()
        used = device_used()
        if used is not None:
            state["mem_peak"] = max(state["mem_peak"] or 0, used)

    hf_summary = runner.summary_extra

    def summary_extra():
        out = hf_summary()
        meta = runner.bare_loaded.meta if getattr(runner, "bare_loaded", None) else {}
        gib = lambda b: round(b / 2**30, 3)  # noqa: E731
        mem = dict(out.get("memory", {}))
        if state["mem_peak"] is not None:
            mem.update(device_used_peak_gib=gib(state["mem_peak"]),
                       device_used_before_load_gib=gib(state["mem_base"] or 0),
                       device_used_delta_peak_gib=gib(state["mem_peak"] - (state["mem_base"] or 0)))
        fwd = state.get("fwd")  # the BareForward itself: hooks may wrap runner.model.forward
        return {**out, "memory": mem, "artifact_dir": str(artifact_dir),
                "artifact": {k: meta.get(k) for k in ("design", "dtype", "runs_on", "tvm_commit", "workspace_commit",
                                                      "tune")},
                "bare": {"calls": getattr(fwd, "calls", None), "host_copies": getattr(fwd, "host_copies", None),
                         "reuse_inputs": getattr(fwd, "reuse_inputs", None),
                         "kv_cache": getattr(fwd, "kv_cache", None),
                         "inplace_kinds": sorted(getattr(fwd, "inplace_kinds", ())),
                         "cuda_graph": {"kinds": sorted(fwd.graph_kinds), "keys": len(fwd._graph_ptrs),
                                        **({"twins": True} if getattr(fwd, "graph_twins", False) else {})}
                         if getattr(fwd, "graph_kinds", None) or getattr(fwd, "graph_twins", False) else None,
                         "exec_keys": dict(sorted(getattr(fwd, "exec_keys_total", {}).items())),
                         **({"kv_buffer": {"cap": fwd.kv.cap, "grows": fwd.kv.grows,
                                           "fallback_copies": fwd.kv.fallback_copies}}
                            if getattr(fwd, "kv", None) is not None else {})}}

    runner._load_model, runner._after_request, runner.summary_extra = load_model, after_request, summary_extra
    runner._request_metrics_end = request_metrics_end
    runner.artifact_dir = artifact_dir
    return runner
