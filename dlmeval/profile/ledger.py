"""The DLM headroom ledger.

Every millisecond of an untraced request lands in exactly one (cell, group). The groups partition
the request:  floor + G + B1 + B2 + B3 + B4 + B5 = request wall.

Inputs are joined per-window records (analyze.py, Phase 1): the window's untraced wall (budget pass),
its GPU busy time and per-class GPU durations (attribution pass), and how the policy treated it.

Cells of a forward window (ms; GPU cells are scaled to the window's GPU busy, which is capped at its
wall; exposed host = wall - GPU busy, split into the forward and policy segments):

  gemm, attn_cache, kv_copy, elementwise, weight_copy, other_gpu, unattributed_gpu
  lm_head_read     the LM head at the best measured width covering the rows the policy reads
  lm_head_ignored  the rest of the LM head (rows nobody reads)
  policy_gpu       kernels launched between forwards
  host_launch      exposed host in the forward segment (launches, framework)
  host_policy      exposed host in the policy segment (readback, torch policy, syncs)

Each cell's floor (roofline.py) goes to group "floor" and its headroom (measured - floor, >= 0) to
one group, by these rules in order:

  1. B4  every cell of a commit forward, and of a step or refresh that commits nothing: the whole
         window, floor included (a forward whose output nobody uses has no floor)
  2. B5  kv_copy and host_launch of a replace-kind window (Fast-dLLM v2 `partial`, LLaDA dual `step`)
  3. B1  lm_head_ignored
  4. B2  policy_gpu, host_policy
  5. B3  attn_cache; kv_copy (outside B5)
  6. G   everything else: gemm, elementwise, weight_copy, lm_head_read, host_launch (outside B5),
         other_gpu, unattributed_gpu, every cell of a prefill window, and request time outside the
         windows (setup)

A cell measured below its floor puts all of its time in "floor". It is flagged only when it is more
than FLOOR_TOL below (the peaks are then too low, or the cell's model is wrong): a weight-bound GEMV
can stream a little faster than the measured peak (ws: the LM head at 403 GB/s against 400).
"""

from __future__ import annotations

import dataclasses

GPU_CELLS = ("gemm", "attn_cache", "kv_copy", "elementwise", "weight_copy", "lm_head", "policy_gpu", "other_gpu",
             "unattributed_gpu")
CELLS = ("gemm", "attn_cache", "kv_copy", "elementwise", "weight_copy", "lm_head_read", "lm_head_ignored",
         "policy_gpu", "other_gpu", "unattributed_gpu", "host_launch", "host_policy", "setup")
GROUPS = ("floor", "G", "B1", "B2", "B3", "B4", "B5")
ROLES = ("step", "commit", "refresh", "prefill")
FLOOR_TOL = 0.03


@dataclasses.dataclass
class Window:
    """One forward window: the forward's launch to the next forward's launch (the last: to the request
    end). `gpu` holds measured GPU ms per class (GPU_CELLS; `lm_head` is split here). `fwd_host_share`
    is the share of the window's exposed host that falls in the forward segment."""

    role: str
    wall_ms: float
    gpu_busy_ms: float
    gpu: dict
    rows: int = 0
    past: int = 0
    read_rows: int | None = None
    committed: int = 1
    replace: bool = False
    fwd_host_share: float = 0.0
    lm_read_ratio: float = 1.0  # t(best width covering read rows) / t(rows), from peaks' LM-head table


@dataclasses.dataclass
class Entry:
    cell: str
    group: str
    ms: float


@dataclasses.dataclass
class WindowLedger:
    entries: list[Entry]
    overflow_ms: float  # traced GPU busy above the untraced wall (GPU ran ahead), dropped from the cells
    below_floor: list[str]

    def by_group(self) -> dict:
        out = dict.fromkeys(GROUPS, 0.0)
        for e in self.entries:
            out[e.group] += e.ms
        return out

    def by_cell(self) -> dict:
        out = dict.fromkeys(CELLS, 0.0)
        for e in self.entries:
            out[e.cell] += e.ms
        return out

    @property
    def total(self) -> float:
        return sum(e.ms for e in self.entries)


def measured_cells(w: Window) -> tuple[dict, float]:
    """{cell: ms} summing exactly to w.wall_ms, and the GPU overflow dropped to get there."""
    if w.role not in ROLES:
        raise ValueError(f"unknown role {w.role!r}")
    unknown = set(w.gpu) - set(GPU_CELLS)
    if unknown:
        raise ValueError(f"unknown GPU classes {sorted(unknown)}")
    busy = max(0.0, float(w.gpu_busy_ms))
    wall = max(0.0, float(w.wall_ms))
    overflow = max(0.0, busy - wall)
    busy = min(busy, wall)
    gpu = {k: max(0.0, float(v)) for k, v in w.gpu.items()}
    total = sum(gpu.values())
    if total <= 0.0 and busy > 0.0:  # budget-level host (no per-kernel attribution)
        gpu, total = {"unattributed_gpu": busy}, busy
    scale = busy / total if total > 0 else 0.0
    cells = dict.fromkeys(CELLS, 0.0)
    for k, v in gpu.items():
        if k == "lm_head":
            ratio = min(1.0, max(0.0, w.lm_read_ratio))
            cells["lm_head_read"] += v * scale * ratio
            cells["lm_head_ignored"] += v * scale * (1.0 - ratio)
        else:
            cells[k] += v * scale
    host = wall - busy
    share = min(1.0, max(0.0, w.fwd_host_share))
    cells["host_launch"] = host * share
    cells["host_policy"] = host * (1.0 - share)
    return cells, overflow


def _group(cell: str, w: Window) -> str:
    if w.role == "prefill":
        return "G"
    if w.replace and cell in ("kv_copy", "host_launch"):
        return "B5"
    if cell == "lm_head_ignored":
        return "B1"
    if cell in ("policy_gpu", "host_policy"):
        return "B2"
    if cell in ("attn_cache", "kv_copy"):
        return "B3"
    return "G"


def no_new_token(w: Window) -> bool:
    return w.role == "commit" or (w.role in ("step", "refresh") and w.committed == 0)


def window(w: Window, floors: dict | None = None) -> WindowLedger:
    """The ledger of one window. `floors`: {cell: floor ms} (roofline.floors), None for no floors."""
    cells, overflow = measured_cells(w)
    # The LM head over the read rows can't cost less than its floor (the whole weight read once): the
    # t(read)/t(rows) ratio comes from torch's table, and applied to a head already at the weight-read
    # floor it would cut below it (m4 stack: 161 windows). B1 gives the difference back.
    lm_floor = float((floors or {}).get("lm_head_read", 0.0) or 0.0)
    short = min(max(0.0, lm_floor - cells["lm_head_read"]), cells["lm_head_ignored"])
    cells["lm_head_read"] += short
    cells["lm_head_ignored"] -= short
    # The K/V read can be paid by the copy before it: HF's torch.cat rewrites each layer's cache (SDAR at
    # 2k: 9 MB, inside L2) just before attention reads it, so attention ran at 0.91x its DRAM floor.
    # kv_copy above its own floor gives attn_cache the difference back (both are B3).
    fl = floors or {}
    short = min(max(0.0, float(fl.get("attn_cache", 0.0) or 0.0) - cells["attn_cache"]),
                max(0.0, cells["kv_copy"] - float(fl.get("kv_copy", 0.0) or 0.0)))
    cells["attn_cache"] += short
    cells["kv_copy"] -= short
    entries, below = [], []
    if no_new_token(w):
        entries = [Entry(c, "B4", ms) for c, ms in cells.items() if ms > 0.0]
        return WindowLedger(entries, overflow, below)
    for c, ms in cells.items():
        if ms <= 0.0:
            continue
        floor = float((floors or {}).get(c, 0.0) or 0.0)
        if floor > ms:
            if ms < floor * (1.0 - FLOOR_TOL):
                below.append(c)
            floor = ms
        if floor > 0.0:
            entries.append(Entry(c, "floor", floor))
        if ms - floor > 0.0:
            entries.append(Entry(c, _group(c, w), ms - floor))
    return WindowLedger(entries, overflow, below)


@dataclasses.dataclass
class RequestLedger:
    wall_ms: float
    windows: list[WindowLedger]
    setup_ms: float  # request time outside every window (before the first forward); group G
    closure: float  # (sum of all entries) / wall_ms

    def by_group(self) -> dict:
        out = dict.fromkeys(GROUPS, 0.0)
        for wl in self.windows:
            for g, ms in wl.by_group().items():
                out[g] += ms
        out["G"] += self.setup_ms
        return out

    def by_cell(self) -> dict:
        out = dict.fromkeys(CELLS, 0.0)
        for wl in self.windows:
            for c, ms in wl.by_cell().items():
                out[c] += ms
        out["setup"] += self.setup_ms
        return out

    @property
    def overflow_ms(self) -> float:
        return sum(wl.overflow_ms for wl in self.windows)


def request(wall_ms: float, windows: list[tuple[Window, dict | None]]) -> RequestLedger:
    """The ledger of one request: its untraced wall and its windows with their floors. Time outside
    the windows is setup (G); windows longer than the request make closure > 1, which the caller
    checks (`ok`)."""
    wls = [window(w, f) for w, f in windows]
    inside = sum(wl.total for wl in wls)
    setup = max(0.0, wall_ms - inside)
    closure = (inside + setup) / wall_ms if wall_ms > 0 else 0.0
    return RequestLedger(wall_ms, wls, setup, closure)


def ok(rl: RequestLedger, tol: float = 1e-6) -> bool:
    return abs(rl.closure - 1.0) <= tol


def lm_read_ratio(table: dict | None, read_rows: int, rows: int) -> float:
    """t(best width in [read_rows, rows]) / t(rows) of the LM-head GEMM: what the LM head costs if it
    ran only over the read rows, padded to its fastest width (never more than the full head). `table`
    maps str(width) -> ms (peaks.json `lm_head`, lm_scale.json per model). t(rows) is interpolated
    linearly between the measured widths around it when `rows` itself isn't measured (LLaDA's windows
    run 64-398 rows); linear read_rows / rows only outside the measured widths. read_rows need not be a
    measured width: the head over 7 rows can run padded to 8 (or any wider measured width)."""
    if rows <= 0:
        return 1.0
    if read_rows <= 0:
        return 0.0
    if read_rows >= rows:
        return 1.0
    t_rows = _interp({int(k): float(v) for k, v in (table or {}).items()}, rows)
    if t_rows:
        cover = [float(v) for k, v in table.items() if read_rows <= int(k) <= rows] + [t_rows]
        return min(1.0, min(cover) / t_rows)
    return read_rows / rows


def _interp(t: dict, x: int) -> float | None:
    """t(x) from {width: ms}, linear between the nearest measured widths; None outside them."""
    if x in t:
        return t[x]
    lo = max((k for k in t if k < x), default=None)
    hi = min((k for k in t if k > x), default=None)
    if lo is None or hi is None:
        return None
    return t[lo] + (t[hi] - t[lo]) * (x - lo) / (hi - lo)
