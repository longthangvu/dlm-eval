"""The analytical figures (capacity plane, progress x cost, kernel boundary), from analysis.json and peaks_check.json.

    python -m dlmeval.paper.principles.figures --out <dir> [--figures <dir>]   # default: next to the JSON
"""
import argparse, json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from dlmeval.paper.principles.lib import *
_ap = argparse.ArgumentParser(description=__doc__); _ap.add_argument("--out", required=True); _ap.add_argument("--figures")
_a = _ap.parse_args(); OUTDIR = pathlib.Path(_a.out); H = pathlib.Path(_a.figures or _a.out); H.mkdir(parents=True, exist_ok=True)
A = json.loads((OUTDIR / "analysis.json").read_text()); P = json.loads((OUTDIR / "peaks_check.json").read_text())
C = {"ws": "#257de0", "orin": "#f47230", "m4": "#00b894"}; N = {"ws": "Workstation", "orin": "Jetson", "m4": "M4"}
MK = {"sdar": "o", "fast_dllm_v2": "s", "nemotron_diffusion": "D"}; MN = {"sdar": "SDAR", "fast_dllm_v2": "Fast-dLLM v2", "nemotron_diffusion": "Nemotron"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False, "font.family": "DejaVu Sans"})
def legend(ax, **k):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", color=C[h], ms=7, label=N[h]) for h in C] + [Line2D([], [], marker=MK[m], ls="", mfc="none", mec=INK2, ms=7, label=MN[m]) for m in MK]
    ax.legend(handles=hs, ncol=1, fontsize=8, **k)
save = lambda f, n: (f.savefig(H / f"{n}.png", dpi=170, bbox_inches="tight"), f.savefig(H / f"{n}.pdf", bbox_inches="tight"))

# 1. every compiled kind on the normalized-capacity plane
f, ax = plt.subplots(figsize=(6.4, 4.2)); x = np.logspace(-2.1, .75, 300)
ax.fill_between(x, np.maximum(1, x), 1 + x, color="#666666", alpha=.10, lw=0)
ax.plot(x, np.maximum(1, x), color=INK2, lw=1.5, ls=(0, (6, 4))); ax.plot(x, 1 + x, color=INK2, lw=1.5, ls=(0, (6, 4)))
pts = []
for h in HOSTS:
    rc = P["peaks"][h]["rcrit_best"]
    for m in MODELS:
        seen = set()
        for k, v in PROF[h, m]["forward"].items():
            if v["rows"] in seen and k in ("commit", "fold"): continue
            seen.add(v["rows"]); y = ms(h, m, k) / (2 * params(m) / PEAKS[h]["bw_GBps"] / 1e6); pts.append((h, m, v["rows"], v["rows"] / rc, y))
            ax.plot(v["rows"] / rc, y, marker=MK[m], color=C[h], ms=7, mec="white", mew=1, ls="")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(.93, 5); ax.set_xlim(.01, 5)
ax.set_yticks([1, 1.5, 2, 3, 4], ["1", "1.5", "2", "3", "4"]); ax.minorticks_off(); ax.set_xticks([.01, .03, .1, .3, 1, 3], ["0.01", "0.03", "0.1", "0.3", "1", "3"])
ax.text(3.0, 4.3, "no overlap: 1 + x", ha="right", fontsize=8, color=INK2); ax.text(3.3, 2.55, "full overlap:\nmax(1, x)", fontsize=8, color=INK2)
ax.set_xlabel("Rows in the forward / critical rows of the platform"); ax.set_ylabel("Forward time / time to read the weights once")
ax.set_title("Measured forwards against the full- and no-overlap models (past 256; axes in measured peaks)", loc="left", fontsize=10); legend(ax, loc="upper left"); save(f, "capacity_plane")
for p in sorted(pts): print(*p[:3], f"x={p[3]:.3f} y={p[4]:.3f} [{max(1,p[3]):.2f},{1+p[3]:.2f}]")

# 2. progress against cost, measured requests
f, ax = plt.subplots(figsize=(6.4, 4.6)); g = np.linspace(.95, 1.7, 10)
for s in (0.8, 1.0, 1.2, 1.4):
    ax.plot(g, s * g, color=INK2, lw=1.5 if s == 1 else .8, ls=(0, (6, 4)) if s == 1 else "-", alpha=1 if s == 1 else .35)
for s, xx, t in ((0.8, 1.44, "0.8× speed"), (1.0, 1.27, "break-even"), (1.2, 1.275, "1.2× speed"), (1.4, 1.115, "1.4× speed")):
    ax.text(xx, s * xx + .008, t, fontsize=8, color=INK2, ha="center", va="bottom", rotation=np.degrees(np.arctan(s)), rotation_mode="anchor", transform_rotates_text=True)
for r in A["requests"]:
    fo = r["fold"] == "fold-vs-nofold"
    if r["model"] == "sdar" and r["fold"] is False: continue
    if r["d"] == 3 and r["model"] == "sdar": continue
    ax.plot(r["cost"], r["progress"], marker="*" if fo else MK[r["model"]], color=C[r["host"]], ms=13 if fo else 7.5, mec="white", mew=1, ls="")
    if r["model"] == "nemotron_diffusion": ax.annotate(f"d={r['d']}", (r["cost"], r["progress"]), xytext=(6, 5), textcoords="offset points", fontsize=8, color=INK)
ax.text(1.175, 1.60, "stars: folding", fontsize=8); ax.set_xlim(.97, 1.63); ax.set_ylim(1.05, 1.64)
ax.set_xlabel("Mean time per forward, relative to the unmodified loop"); ax.set_ylabel("Forwards saved: baseline count / new count")
ax.set_title("Progress against cost, measured on requests with equal outputs", loc="left", fontsize=10); legend(ax, loc="center left", bbox_to_anchor=(1.0, .5)); save(f, "progress_cost")

# 3. kernel realization moves the boundary
f, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True); G = {r["q"]: r["G"] for r in A["P1"] if r["host"] == "ws" and r["model"] == "nemotron_diffusion"}; G[1] = 1
KC = {"tvm_cublas": ("#257de0", "cuBLAS (measured build)"), "triton_inv": ("#f47230", "Triton, fixed tile"), "tvm_static": ("#00b894", "TVM DLight, untuned")}
for ax, h in zip(axs, ("ws", "orin")):
    q = [1, 2, 3, 4]; ax.fill_between(q, 1, [G[i] for i in q], color="#666666", alpha=.13, lw=0); ax.plot(q, [G[i] for i in q], color=INK2, lw=1.5, ls=(0, (6, 4)))
    for s in A["P2_sub"]:
        if s["host"] == h and s["impl"] in KC:
            c, l = KC[s["impl"]]; ax.plot(q, list(s["ratio"].values()), color=c, lw=2, marker="o", ms=6.5, mec="white", mew=1, label=l)
    ax.set_xticks(q, ["1\n32 rows", "2\n64", "3\n96", "4\n128"]); ax.set_title(N[h], loc="left", fontsize=10); ax.set_xlabel("States per forward")
axs[0].set_ylabel("Forward time relative to 32 rows"); axs[0].legend(fontsize=8, loc="upper left"); axs[1].text(4.05, .93, "dashed: progress G. Guesses pay below it", fontsize=8, color=INK2, ha="right", va="top")
axs[0].set_ylim(.65, 4.5); f.suptitle("Nemotron: the GEMM kernel decides which width pays (kernel times measured, forwards composed)", x=.06, ha="left", fontsize=10); f.tight_layout(); save(f, "kernel_boundary")
