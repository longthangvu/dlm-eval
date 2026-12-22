"""Shared inputs of the analytical-principles analysis. CPU only, reads results on disk.

Inputs: the calibrated peaks (DLMEVAL_PEAKS, default <DLMEVAL_HISTORY>/report/20261207_ledger/peaks_<host>.json), the
frozen selector profiles and calibration workloads (data/selector/), and the shape-invariance benches (history:
bench/shapeinv_ws.json, orin/shapeinv_orin.json, m4/shapeinv_m4.json).
"""
import json, os, pathlib
from dlmeval import paths
from dlmeval.profile import roofline as rl  # noqa: E402

HIST = paths.history()
if HIST is None:
    raise SystemExit("principles: set DLMEVAL_HISTORY to the historical results directory")
SEL = paths.REPO / "data" / "selector"
PEAKS_DIR = pathlib.Path(os.environ.get("DLMEVAL_PEAKS", HIST / "report" / "20261207_ledger"))
def J(p): return json.loads(pathlib.Path(p).read_text())
HOSTS, MODELS = ("ws", "orin", "m4"), ("sdar", "fast_dllm_v2", "nemotron_diffusion")
PEAKS = {h: J(PEAKS_DIR / f"peaks_{h}.json") for h in HOSTS}
PROF = {(h, m): J(SEL / h / f"{m}.json") for h in HOSTS for m in MODELS}
SHAPE = {"ws": J(HIST / "bench/shapeinv_ws.json"), "orin": J(HIST / "orin/shapeinv_orin.json"),
         "m4": J(HIST / "m4/shapeinv_m4.json")}
CFG = {"sdar": dict(hidden_size=2048, num_layers=28, num_heads=16, num_kv_heads=8, head_dim=128, intermediate_size=6144, vocab_size=151936),
       "nemotron_diffusion": dict(hidden_size=3072, num_layers=26, num_heads=32, num_kv_heads=8, head_dim=128, intermediate_size=9216, vocab_size=131072),
       "fast_dllm_v2": dict(hidden_size=1536, num_layers=28, num_heads=12, num_kv_heads=2, head_dim=128, intermediate_size=8960, vocab_size=151936)}
# speculation's base state: (base kind, rows r0, rows per added state, guessed kinds)
SPEC = {"sdar": ("block", 4, ["block_m1", "block_m2", "block_m3"]),
        "nemotron_diffusion": ("block", 32, ["block_m1", "block_m2", "block_m3"]),
        "fast_dllm_v2": ("partial", 8, ["partial_m1", "partial_m2", "partial_m3"])}

def rcrit(h, b=2, bw=None, f=None):
    p = PEAKS[h]; return b * (f or p["gemm_TFLOPs"]) * 1e12 / (2 * (bw or p["bw_GBps"]) * 1e9)

def params(m):  # weights read per forward: projections + LM head
    d = rl.Dims.of(CFG[m]); return d.layers * sum(i * o for i, o in d.matmuls()) + d.hidden * d.vocab

def build(h, m): return "ms_nograph" if (h == "orin" and m == "nemotron_diffusion") else "ms"
def ms(h, m, kind, past=256, b=None):
    f = PROF[h, m]["forward"].get(kind)
    return None if f is None else f[b or build(h, m)]["value"][str(past)]

def gemm_us(h, m, impl, rows):
    """Sum of one forward's GEMMs under one kernel implementation, ms (shape bench, weights from DRAM)."""
    L = CFG[m]["num_layers"]; t = 0.0
    for g in SHAPE[h]["gemm"]:
        if g["model"] == m and g["impl"] == impl and g["m"] == rows:
            t += g["us"] * (1 if g["shape"] == "lm_head" else L)
    return t / 1e3 or None
