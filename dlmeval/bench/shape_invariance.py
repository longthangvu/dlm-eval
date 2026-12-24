"""Row-count (shape) invariance of the stack's GEMM and attention kernels, and its cost. Kernel-level only: no model, no weights.

    python -m dlmeval.bench.shape_invariance --host ws
    python -m dlmeval.bench.shape_invariance --host orin
    python -m dlmeval.bench.shape_invariance --host m4 --models sdar      # a subset

Question: in a forward over M rows, is row r's output bit-identical for every M (and, for attention,
for extra keys masked out)? If it is, merged forwards (the commit fold, guessed segments, wider
windows) give bitwise the logits of the unmerged ones. If not, what does a kernel that is
invariant by construction cost in this small-M, weight-read-bound regime?

GEMM `x[M, K] @ wt[K, N]` with the three ports' projection shapes after K2 (qkv, o, gate_up,
down, lm_head), M in ROWS. Implementations:
  - `torch`: torch.matmul in bf16 (cuBLAS on CUDA, MPS on Metal);
  - `tvm_cublas` (CUDA): the stack's K1 path (pipeline.offload_cublas, bf16 out, symbolic M);
  - `tvm_static` : TVM bare pipeline, one kernel per static M (dlight; fp32 out + cast), as each
    stack kind is compiled for its own rows (no MetaSchedule record here);
  - `tvm_dyn`    : the same with symbolic M: one kernel for every M (invariant candidate);
  - `triton_inv` (CUDA, when triton imports): a fixed-tile GEMM whose tile and split-K count depend
    on (N, K) and the SM count only, with the split partials summed in a fixed order: invariant by
    construction (the batch-invariant recipe, not tuned).
Bitwise check: rows [0, M) of each M's output against the M = max(ROWS) output, per implementation.
Timing: weights rotated over R distinct copies (>= ROTATE_BYTES in all) so they come from DRAM, as
in a forward whose layers each read new weights; median per call. CUDA torch/triton calls are
captured in a CUDA graph; TVM functions run R matmuls in one VM call (time_evaluator).

Attention: the stack's `tir` attention (DispatchAttention) via dlmeval.bench.attention.build_tvm:
  - causal block over the cache (`commit_r<M>`, BottomRight): row i sees past + i + 1 keys for
    every M, so rows must agree bitwise across M;
  - the fold: `fold_r<2B>` (the first B rows see past + B keys, B more keys masked by a bias)
    against `step_r<B>` (no mask, past + B keys): mathematically equal rows.

Writes <DLMEVAL_OUT>/bench/shapeinv_<host>.json and .md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from dlmeval import paths
from dlmeval import presets

# (N, K) after K2 (q|k|v and gate|up combined), from the ports' HF configs:
#   sdar 1.7B: h 2048, 16 q x 128, 8 kv, ffn 6144, vocab 151936
#   fast_dllm_v2 1.5B: h 1536, 12 q x 128, 2 kv, ffn 8960, vocab 151936
#   nemotron_diffusion 3B: h 3072, 32 q x 128, 8 kv, ffn 9216, vocab 131072
SHAPES = {
    "sdar": {"qkv": (4096, 2048), "o": (2048, 2048), "gate_up": (12288, 2048), "down": (2048, 6144),
             "lm_head": (151936, 2048)},
    "fast_dllm_v2": {"qkv": (2048, 1536), "o": (1536, 1536), "gate_up": (17920, 1536), "down": (1536, 8960),
                     "lm_head": (151936, 1536)},
    "nemotron_diffusion": {"qkv": (6144, 3072), "o": (3072, 4096), "gate_up": (18432, 3072),
                           "down": (3072, 9216), "lm_head": (131072, 3072)},
}
ATTN = {"sdar": {"h": 16, "kv": 8, "d": 128, "block": 4},
        "fast_dllm_v2": {"h": 12, "kv": 2, "d": 128, "block": 32},
        "nemotron_diffusion": {"h": 32, "kv": 8, "d": 128, "block": 32}}
ROWS = (1, 2, 4, 8, 16, 32, 40, 64, 96, 128, 256)
ATTN_ROWS = (1, 4, 8, 16, 32, 64, 128)
ROTATE_BYTES = 256 << 20
DTYPE = "bfloat16"


# -- helpers ---------------------------------------------------------------------------------------

def bits(a) -> np.ndarray:
    """A 16-bit float array (torch tensor, TVM tensor or numpy) as its uint16 bits."""
    import torch  # noqa: PLC0415

    if isinstance(a, torch.Tensor):
        return a.detach().to(getattr(torch, DTYPE)).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    x = a.numpy() if hasattr(a, "numpy") else np.asarray(a)
    return x.view(np.uint16) if x.dtype.itemsize == 2 else x


def bf16_to_f32(u: np.ndarray) -> np.ndarray:
    """16-bit float bits (DTYPE) as float32 values."""
    if DTYPE == "float16":
        return u.view(np.float16).astype(np.float32)
    return (u.astype(np.uint32) << 16).view(np.float32)


def ordered(u: np.ndarray) -> np.ndarray:
    """16-bit float bits as integers in value order, so |ordered(a) - ordered(b)| is the ULP distance."""
    u = u.astype(np.int32)
    return np.where(u & 0x8000, 0x8000 - (u & 0x7FFF), 0x8000 + u)


def compare(rows: np.ndarray, ref: np.ndarray) -> dict:
    """Bitwise agreement of `rows` with `ref` (same shape, bf16 bits): share of elements that differ,
    max ULP distance, and max |diff| relative to the reference's RMS."""
    diff = rows != ref
    out = {"identical": bool(not diff.any()), "frac_diff": float(diff.mean())}
    if diff.any():
        u = np.abs(ordered(rows[diff]) - ordered(ref[diff]))
        out["max_ulp"] = int(np.max(u))
        out["diff_le1ulp"] = float(np.mean(u <= 1))  # of the differing elements
        out["diff_le2ulp"] = float(np.mean(u <= 2))
        r = bf16_to_f32(ref)
        rms = float(np.sqrt(np.mean(r.astype(np.float64) ** 2))) or 1.0
        out["max_rel_rms"] = float(np.max(np.abs(bf16_to_f32(rows[diff]) - bf16_to_f32(ref[diff])))) / rms
    return out


def classes(outs: dict) -> str:
    """Group the row counts whose outputs agree bitwise on their shared rows (with the class's first
    member), e.g. "1 | 2-96 | 128-256": a merged forward is bitwise exact only within one class."""
    groups: list[list[int]] = []
    for m in sorted(outs):
        for g in groups:
            c = min(m, g[0])
            if np.array_equal(outs[m][:c], outs[g[0]][:c]):  # rows on axis 0
                g.append(m)
                break
        else:
            groups.append([m])
    return " | ".join(f"{g[0]}" if len(g) == 1 else ",".join(map(str, g)) for g in groups)


def rotate_count(nbytes: int) -> int:
    return int(max(2, min(32, -(-ROTATE_BYTES // nbytes))))


# -- TVM -------------------------------------------------------------------------------------------

def build_gemm(model: str, mode: str, target, rotate: dict):
    """One module per (model, mode): for each shape s, `<s>_m<M>` (static) or `<s>_dyn` (symbolic M),
    each taking x and R weights and returning the R outputs (R = rotate[s])."""
    import tvm  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415
    from tvm.relax.frontend import nn  # noqa: PLC0415
    from tvm.relax.frontend.nn import op  # noqa: PLC0415

    from dlmeval.build.pipeline import bare_pipeline, offload_cublas  # noqa: PLC0415

    class Bench(nn.Module):
        pass

    out_dtype = DTYPE if mode == "cublas" else "float32"

    def mm(x, w):
        y = op.matmul(x, w, out_dtype=out_dtype)
        return y if out_dtype == DTYPE else op.astype(y, DTYPE)

    none = {"$": {"param_mode": "none", "effect_mode": "none"}}
    spec = {}
    for s, (n, k) in SHAPES[model].items():
        r = rotate[s]
        ms = ["dyn"] if mode in ("cublas", "dyn") else [f"m{m}" for m in ROWS]
        for tag in ms:
            m = "m" if tag == "dyn" else int(tag[1:])
            name = f"{s}_{tag}"

            names = ", ".join(f"w{i}" for i in range(r))  # export_tvm needs named parameters
            ns = {"mm": mm}
            exec(f"def fn(self, x, {names}):\n    return tuple(mm(x, w) for w in ({names},))", ns)  # noqa: S102
            fn = ns["fn"]

            setattr(Bench, name, fn)
            spec[name] = {"x": nn.spec.Tensor([m, k], DTYPE),
                          **{f"w{i}": nn.spec.Tensor([k, n], DTYPE) for i in range(r)}, **none}
    b = Bench()
    mod, _ = b.export_tvm(spec=nn.spec.ModuleSpec.from_raw(spec, b))
    if mode == "cublas":
        mod, _ = offload_cublas(mod)
    return tvm.compile(mod, target, relax_pipeline=bare_pipeline(target)), relax


def tvm_gemm(model: str, mode: str, dev, target, rng, number: int, repeat: int) -> list[dict]:
    import tvm_tirx  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415

    from dlmeval import artifact  # noqa: PLC0415
    import torch  # noqa: PLC0415

    rotate = {s: rotate_count(n * k * 2) for s, (n, k) in SHAPES[model].items()}
    t0 = time.perf_counter()
    ex, _ = build_gemm(model, mode, target, rotate)
    print(f"  [{model} tvm_{mode}] built in {time.perf_counter() - t0:.0f} s", flush=True)
    vm = relax.VirtualMachine(ex, dev)
    rows = []
    for s, (n, k) in SHAPES[model].items():
        r = rotate[s]
        xs = torch.from_numpy(rng.standard_normal((max(ROWS), k)).astype("float32"))
        ws = [artifact.make_param(artifact.to_numpy(torch.from_numpy(
            (rng.standard_normal((k, n)) * k ** -0.5).astype("float32")), DTYPE), DTYPE, dev) for _ in range(r)]
        outs = {}
        for m in ROWS:
            fn = f"{s}_dyn" if mode in ("cublas", "dyn") else f"{s}_m{m}"
            x = artifact.make_param(artifact.to_numpy(xs[:m], DTYPE), DTYPE, dev)
            outs[m] = bits(vm[fn](x, *ws)[0])
            te = vm.time_evaluator(fn, dev, number=number, repeat=repeat, min_repeat_ms=0)
            us = statistics.median(te(x, *ws).results) * 1e6 / r
            rows.append({"model": model, "shape": s, "n": n, "k": k, "m": m, "impl": f"tvm_{mode}", "us": us,
                         "rotate": r})
        ref, cls = outs[max(ROWS)], classes(outs)
        for row in rows:
            if row["shape"] == s and row["impl"] == f"tvm_{mode}":
                row.update(compare(outs[row["m"]], ref[:row["m"]]), classes=cls)
    return rows


# -- torch and triton ------------------------------------------------------------------------------

def _triton_kernels():
    import triton  # noqa: PLC0415
    import triton.language as tl  # noqa: PLC0415

    @triton.jit
    def mm_split(x, w, p, M, N, K, KS, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid_m, pid_n, pid_s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        k0 = pid_s * KS
        for kk in range(0, KS, BK):
            rk = k0 + kk + tl.arange(0, BK)
            a = tl.load(x + rm[:, None] * K + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
            b = tl.load(w + rk[:, None] * N + rn[None, :], mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc)
        tl.store(p + pid_s * M * N + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def reduce_fixed(p, y, MN, S: tl.constexpr, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)
        acc = tl.zeros((B,), dtype=tl.float32)
        for s in tl.static_range(S):  # fixed order: partial 0, 1, ..., S-1
            acc += tl.load(p + s * MN + i, mask=i < MN, other=0.0)
        tl.store(y + i, acc.to(y.dtype.element_ty), mask=i < MN)

    return triton, mm_split, reduce_fixed


BM, BN, BK = 16, 64, 64


def triton_plan(n: int, k: int, sms: int) -> int:
    """Split-K count from (N, K) and the SM count only (never M): enough CTAs for 2 waves at M <= 16."""
    tiles = -(-n // BN)
    s = max(1, min(-(-2 * sms // tiles), k // (4 * BK)))
    while k % (s * BK):  # equal, BK-aligned splits
        s -= 1
    return s


def torch_gemm(model: str, impl: str, dev: str, rng, number: int, repeat: int) -> list[dict]:
    import torch  # noqa: PLC0415

    cuda = dev == "cuda"
    if impl == "triton_inv":
        triton, mm_split, reduce_fixed = _triton_kernels()
        sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    for s, (n, k) in SHAPES[model].items():
        r = rotate_count(n * k * 2)
        tdt = getattr(torch, DTYPE)
        xs = torch.from_numpy(rng.standard_normal((max(ROWS), k)).astype("float32")).to(dev, tdt)
        ws = [torch.from_numpy((rng.standard_normal((k, n)) * k ** -0.5).astype("float32")).to(dev, tdt)
              for _ in range(r)]
        if impl == "triton_inv":
            splits = triton_plan(n, k, sms)
            part = torch.empty((splits, max(ROWS), n), device=dev, dtype=torch.float32)

            def call(x, w, y, splits=splits, part=part, n=n, k=k):
                m = x.shape[0]
                mm_split[(triton.cdiv(m, BM), triton.cdiv(n, BN), splits)](
                    x, w, part, m, n, k, k // splits, BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=3)
                reduce_fixed[(triton.cdiv(m * n, 1024),)](part, y, m * n, S=splits, B=1024)
        else:
            def call(x, w, y):
                torch.matmul(x, w, out=y)
        outs = {}
        for m in ROWS:
            x = xs[:m].contiguous()
            ys = [torch.empty((m, n), device=dev, dtype=tdt) for _ in range(r)]
            call(x, ws[0], ys[0])
            outs[m] = bits(ys[0])

            def run():
                for w, y in zip(ws, ys):
                    call(x, w, y)

            for _ in range(3):
                run()
            times = []
            if cuda:
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(number):
                        run()
                for _ in range(repeat):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    g.replay()
                    b.record()
                    b.synchronize()
                    times.append(a.elapsed_time(b) * 1e3 / (number * r))
            else:
                for _ in range(repeat):
                    torch.mps.synchronize()
                    t = time.perf_counter()
                    for _ in range(number):
                        run()
                    torch.mps.synchronize()
                    times.append((time.perf_counter() - t) * 1e6 / (number * r))
            row = {"model": model, "shape": s, "n": n, "k": k, "m": m, "impl": impl, "us": statistics.median(times),
                   "rotate": r}
            if impl == "triton_inv":
                row["splits"] = splits
            rows.append(row)
        ref, cls = outs[max(ROWS)], classes(outs)
        for row in rows:
            if row["shape"] == s:
                row.update(compare(outs[row["m"]], ref[:row["m"]]), classes=cls)
    return rows


# -- attention -------------------------------------------------------------------------------------

def attention(model: str, dev, target, rng, number: int, repeat: int, pasts) -> list[dict]:
    import tvm_ffi  # noqa: PLC0415
    import tvm_tirx  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from tvm import relax  # noqa: PLC0415

    from dlmeval import artifact  # noqa: PLC0415
    from dlmeval.bench.attention import build_tvm, fold_keep  # noqa: PLC0415

    a = ATTN[model]
    h, kv, d, blk = a["h"], a["kv"], a["d"], a["block"]
    folds = sorted({2 * blk, 64})
    steps = sorted({f // 2 for f in folds})
    ex = build_tvm("tir", {"h": h, "kv": kv, "d": d}, DTYPE, target, step_rows=steps, commit_rows=list(ATTN_ROWS),
                   prefill_mask=None, fold_rows=folds)
    vm = relax.VirtualMachine(ex, dev)

    def arr(x):
        return artifact.make_param(artifact.to_numpy(torch.from_numpy(x.astype("float32")), DTYPE), DTYPE, dev)

    rows = []
    for past in pasts:
        cap = past + 2 * max(ATTN_ROWS)
        q = rng.standard_normal((1, max(max(ATTN_ROWS), max(folds)), h, d))
        kc, vc = arr(rng.standard_normal((1, cap, kv, d))), arr(rng.standard_normal((1, cap, kv, d)))
        outs, times = {}, {}
        for m in ATTN_ROWS:
            args = [arr(q[:, :m]), kc, vc, tvm_ffi.Shape([past])]
            outs[m] = bits(vm[f"commit_r{m}"](*args))
            te = vm.time_evaluator(f"commit_r{m}", dev, number=number, repeat=repeat, min_repeat_ms=0)
            times[m] = statistics.median(te(*args).results) * 1e6
        ref, cls = outs[max(ATTN_ROWS)], classes({m: o[0] for m, o in outs.items()})
        for m in ATTN_ROWS:
            rows.append({"model": model, "case": "causal_rows", "past": past, "m": m, "us": times[m],
                         **compare(outs[m], ref[:, :m]), "classes": cls})
        for f in folds:
            b = f // 2
            so = bits(vm[f"step_r{b}"](arr(q[:, :b]), kc, vc, tvm_ffi.Shape([past])))
            bias = tvm_tirx.runtime.tensor(np.where(fold_keep(f, past + f), 0.0, -np.inf).astype("float32")[None, None], dev)
            fo = bits(vm[f"fold_r{f}"](arr(q[:, :f]), kc, vc, tvm_ffi.Shape([past]), bias))
            rows.append({"model": model, "case": "fold_vs_step", "past": past, "m": b, "fold_rows": f,
                         **compare(fo[:, :b], so)})
    return rows


# -- report ----------------------------------------------------------------------------------------

def markdown(gemm: list[dict], attn: list[dict], meta: dict) -> str:
    lines = [f"# Shape invariance, {meta['host']} ({meta['device']}), tvm {meta['tvm_commit']}", "",
             "## GEMM: per impl, rows identical to the M=max output? and µs per call (weights from DRAM)", ""]
    impls = sorted({r["impl"] for r in gemm})
    for model in sorted({r["model"] for r in gemm}):
        for s in SHAPES[model]:
            n, k = SHAPES[model][s]
            lines += [f"### {model} {s} (N={n}, K={k}, {n * k * 2 / 2**20:.0f} MiB)", "",
                      "| M | " + " | ".join(f"{i} µs | {i} GB/s | {i} ident" for i in impls) + " |",
                      "|---|" + "---|---|---|" * len(impls)]
            for m in ROWS:
                cells = []
                for i in impls:
                    r = next((x for x in gemm if x["model"] == model and x["shape"] == s and x["impl"] == i
                              and x["m"] == m), None)
                    if r is None:
                        cells += ["–"] * 3
                        continue
                    gbs = (n * k + m * k + m * n) * 2 / (r["us"] * 1e3)
                    idt = "yes" if r["identical"] else f"no ({r['frac_diff']:.0%}, ≤{r['max_ulp']} ulp, {r['max_rel_rms']:.1e} rms)"
                    cells += [f"{r['us']:.1f}", f"{gbs:.0f}", idt]
                lines.append(f"| {m} | " + " | ".join(cells) + " |")
            for i in impls:
                r = next((x for x in gemm if x["model"] == model and x["shape"] == s and x["impl"] == i), None)
                if r:
                    lines.append(f"\n{i} bitwise classes of M: {r['classes']}")
            lines.append("")
    if attn:
        lines += ["## Attention (`tir`)", "", "| model | case | past | rows | µs | identical | frac diff | max ulp | classes |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in attn:
            lines.append(f"| {r['model']} | {r['case']} | {r['past']} | {r['m']}"
                         f"{' (fold ' + str(r['fold_rows']) + ')' if 'fold_rows' in r else ''} | "
                         f"{r.get('us', float('nan')):.1f} | {'yes' if r['identical'] else 'no'} | "
                         f"{r['frac_diff']:.1%} | {r.get('max_ulp', 0)} | {r.get('classes', '')} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=None)
    p.add_argument("--models", default=",".join(SHAPES))
    p.add_argument("--impls", default=None, help="comma list (default: all available on this host)")
    p.add_argument("--pasts", default="256,2048")
    p.add_argument("--number", type=int, default=10)
    p.add_argument("--repeat", type=int, default=7)
    p.add_argument("--no-attn", action="store_true")
    p.add_argument("--dtype", default=None, help="bfloat16 | float16 (default: float16 on Metal, as the m4 stack)")
    p.add_argument("--out", default=None, help="output directory (default <DLMEVAL_OUT>/bench)")
    a = p.parse_args(argv)

    import subprocess  # noqa: PLC0415

    import tvm_tirx  # noqa: PLC0415

    global DTYPE
    host = a.host or presets.current()
    kind = presets.backend(host)
    DTYPE = a.dtype or ("float16" if kind == "metal" else "bfloat16")
    dev = tvm_tirx.metal(0) if kind == "metal" else tvm_tirx.cuda(0)
    target = tvm_tirx.target.Target.from_device(dev)
    tdev = "mps" if kind == "metal" else "cuda"
    impls = ["torch", "tvm_static", "tvm_dyn"] + (["tvm_cublas"] if kind == "cuda" else [])
    if kind == "cuda":
        try:
            import triton  # noqa: F401, PLC0415

            from dlmeval.run.runner import _triton_toolchain_env  # noqa: PLC0415

            _triton_toolchain_env()  # orin's Triton wheel ships no ptxas / cuda.h: point it at the system CUDA
            impls.append("triton_inv")
        except ImportError:
            print("triton not importable: triton_inv skipped")
    if a.impls:
        impls = [i for i in impls if i in a.impls.split(",")]
    commit = subprocess.run(["git", "-C", "tvm", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    meta = {"host": host, "device": str(target), "dtype": DTYPE, "tvm_commit": commit, "rows": ROWS, "impls": impls,
            "rotate_bytes": ROTATE_BYTES, "number": a.number, "repeat": a.repeat}
    gemm, attn = [], []
    for model in a.models.split(","):
        for impl in impls:
            rng = np.random.default_rng(0)
            print(f"[{model}] {impl}", flush=True)
            if impl.startswith("tvm_"):
                gemm += tvm_gemm(model, impl[4:], dev, target, rng, a.number, a.repeat)
            else:
                gemm += torch_gemm(model, impl, tdev, rng, a.number, a.repeat)
        if not a.no_attn:
            print(f"[{model}] attention", flush=True)
            attn += attention(model, dev, target, np.random.default_rng(1), a.number, a.repeat,
                              [int(x) for x in a.pasts.split(",")])
    out = Path(a.out) if a.out else paths.out() / "bench"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"shapeinv_{host}.json").write_text(json.dumps({"meta": meta, "gemm": gemm, "attn": attn}, indent=1))
    (out / f"shapeinv_{host}.md").write_text(markdown(gemm, attn, meta))
    print(f"wrote {out}/shapeinv_{host}.{{json,md}}")


if __name__ == "__main__":
    main()
