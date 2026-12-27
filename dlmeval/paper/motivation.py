"""Motivation figure and numbers -> <paper>/figures/motivation.pdf, <paper>/tables/motiv_macros.tex.

    python -m dlmeval.paper.motivation --paper-dir <paper>

Reads only <paper>/data/:
  baseline_tables.md             sections A (request walls), C (request ledger), G (step windows); TVM ea01542b9ca3
  compile_m4_{short,long}.json   M4 HF eager and torch.compile (auto) walls from one suite

(a) Fast-dLLM v2 step on GSM8K, 256 new tokens: bandwidth floor, GPU time above it, GPU idle (section G;
    the M4 HF row is the 12-04 trace with a borrowed floor).
(b) Request latency of HF, TC (torch.compile) and TVM, GSM8K prompts: short (256 new tokens), 1k and 2k padded prompts.
    TC drops the requests that compiled a graph while being measured (warm_mean_ms_no_compile on the M4).
(c) TVM request by part above the floor (section C, tir rows; short = GSM8K and HumanEval pooled).

The floor is a calibrated estimate, not a bound: bytes moved ÷ each host's *measured* copy bandwidth (section H; ws
411, orin 92.9, m4 105.9 GB/s), not the datasheet peak. Like the calibrated estimate of docs/06_analysis.md, anything calibrated on a
measurement is an estimate.
The MotBound* macro names are kept because the paper's sources use them; their values are this floor.

Ledger groups -> figure labels: floor = bandwidth floor (estimate); B4 = block-caching forwards; B5 = KV-cache rewrites;
B1 + B2 = decoding policy; B3 + G + prefill above floor = generic overhead.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import argparse

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--paper-dir", required=True, type=Path, help="the paper tree: reads data/, writes figures/ and tables/")
ROOT = _ap.parse_args().paper_dir.resolve()
DATA = ROOT / "data"

INK, MUTED, GRID = "#1a1a1a", "#5f6368", "#e5e7eb"
BOUND, BLUE, ORANGE = "#c9ced6", "#1b66c2", "#f47230"          # (a)
HF_EDGE, TC, TVM = "#8a929e", "#8a929e", "#14213D"            # (b)
CACHE, REWR, POL, GEN = "#00b894", "#7a5ad8", "#d4a017", "#5b6472"  # (c)

HOSTS = [("ws", "Workstation"), ("orin", "Jetson"), ("m4", "M4")]
MODELS = [("fast_dllm_v2", "Fast-dLLM v2"), ("sdar", "SDAR"), ("nemotron_diffusion", "Nemotron")]
CTX = [("gsm8k", "256 new", "hf_gsm8k_256", "short"), ("gsm8k 1024", "1024", "hf_gsm8k_ctx1024", "1k"),
       ("gsm8k 2048", "2048", "hf_gsm8k_ctx2048", "2k")]
IMPLS = [("HF", "HF"), ("tc", "TC"), ("tir", "TVM")]
FS = 6.5


# ---------------------------------------------------------------- data
def section(prefix):
    lines = (DATA / "baseline_tables.md").read_text().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("## " + prefix))
    hdr, rows = None, []
    for l in lines[i + 1:]:
        if l.startswith("## "):
            break
        if l.startswith("|") and not l.startswith("|---"):
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            if hdr is None:
                hdr = c
            else:
                rows.append(dict(zip(hdr, c)))
    return rows


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


A = {(r["Host"], r["Model"], r["Workload"]): r for r in section("A.")}
C = {(r["Host"], r["Model"], r["Ctx"], r["Impl"]): r for r in section("C.")}
G = {}
for r in section("G."):
    if (r["Model"], r["Task"], r["Ctx"]) == ("fast_dllm_v2", "gsm8k", "256 new"):
        impl = "HF" if r["Impl"].startswith("HF") else r["Impl"]
        G[r["Host"], impl] = {k: num(r[k]) for k in ("step ms", "floor ms", "GPU above floor ms", "GPU idle ms")}

M4C = {}
for f in ("compile_m4_short.json", "compile_m4_long.json"):
    for r in json.loads((DATA / f).read_text()):
        if r["mode"] == "auto":
            M4C[r["config"], r["workload"]] = (r["eager_mean_ms"], r["warm_mean_ms_no_compile"])


def walls(h, m, c):
    """(HF, TC, TVM) request ms."""
    wl, _, m4wl, _ = c
    a = A[h, m, wl]
    if h == "m4":
        hf, tc = M4C[m, m4wl]
        return hf, tc, num(a["tir ms"])
    return num(a["HF ms"]), num(a["tc ms"]), num(a["tir ms"])


# ---------------------------------------------------------------- numbers for the text
CONFIGS = [(h, m, c) for h, _ in HOSTS for m, _ in MODELS for c in CTX]
mac = {}
ratio_hf = [walls(*k)[2] / walls(*k)[0] for k in CONFIGS]
mac["MotTvmHfLo"], mac["MotTvmHfHi"] = f"{min(ratio_hf):.2f}", f"{max(ratio_hf):.2f}"
tc_ahead = [k for k in CONFIGS if walls(*k)[1] < walls(*k)[2]]
mac["MotConfigs"] = str(len(CONFIGS))
mac["MotTvmAtLeastTc"] = str(len(CONFIGS) - len(tc_ahead))
step_hf = [G[h, "HF"]["step ms"] / G[h, "HF"]["floor ms"] for h, _ in HOSTS]
step_comp = [G[h, i]["step ms"] / G[h, i]["floor ms"] for h, _ in HOSTS for i in ("tc", "tir")]
mac["MotStepHfLo"], mac["MotStepHfHi"] = f"{min(step_hf):.1f}", f"{max(step_hf):.1f}"
mac["MotStepCompLo"], mac["MotStepCompHi"] = f"{min(step_comp):.1f}", f"{max(step_comp):.1f}"
mac["MotOrinHfStep"] = f"{G['orin', 'HF']['step ms']:.1f}"
mac["MotOrinHfIdle"] = f"{G['orin', 'HF']['GPU idle ms']:.1f}"
mac["MotMfourAboveCut"] = f"{100 * (1 - G['m4', 'tir']['GPU above floor ms'] / G['m4', 'HF']['GPU above floor ms']):.0f}"
tir = [C[h, m, c[1], "tir"] for h, m, c in CONFIGS]
# the calibrated floor's share (an estimate; the name predates the relabel)
mac["MotBoundLo"] = f"{min(num(r['floor']) for r in tir):.0f}"
mac["MotBoundHi"] = f"{max(num(r['floor']) for r in tir):.0f}"
b4 = [num(C[h, "sdar", c[1], i]["B4"]) for h in ("ws", "orin") for c in CTX for i in ("HF", "tc", "tir")]
mac["MotCacheLo"], mac["MotCacheHi"] = f"{min(b4):.0f}", f"{max(b4):.0f}"
mac["MotCacheTvmHi"] = f"{max(num(C[h, 'sdar', c[1], 'tir']['B4']) for h, _ in HOSTS for c in CTX):.0f}"


def generic(r):
    return num(r["B3"]) + num(r["G non-prefill"]) + num(r["Prefill above floor"])


gc = [generic(C[h, m, c[1], "tir"]) for h, m, c in CONFIGS if h != "m4"]
gm = [generic(C[h, m, c[1], "tir"]) for h, m, c in CONFIGS if h == "m4"]
mac["MotGenCudaLo"], mac["MotGenCudaHi"] = f"{min(gc):.0f}", f"{max(gc):.0f}"
mac["MotGenMfourLo"], mac["MotGenMfourHi"] = f"{min(gm):.0f}", f"{max(gm):.0f}"
# Where TC is ahead of TVM, TVM's extra KV-cache rewrite time exceeds the gap. The ledger's request ms and
# the walls come from different runs (traced vs untraced); the short ledger row pools GSM8K and HumanEval.
for h, m, c in tc_ahead:
    t, k = C[h, m, c[1], "tir"], C[h, m, c[1], "tc"]
    extra = num(t["B5"]) / 100 * num(t["request ms"]) - num(k["B5"]) / 100 * num(k["request ms"])
    _, tc_ms, tir_ms = walls(h, m, c)
    assert m == "fast_dllm_v2" and extra > tir_ms - tc_ms, (h, m, c, extra, tir_ms - tc_ms)
mac["MotTcAhead"] = ["zero", "one", "two", "three", "four", "five", "six"][len(tc_ahead)]
mac["MotRewriteHi"] =f"{max(num(C['orin', 'fast_dllm_v2', c[1], 'tir']['B5']) for c in CTX):.0f}"
out = ["% generated by dlmeval.paper.motivation from data/; do not edit"]
out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()]
(ROOT / "tables" / "motiv_macros.tex").write_text("\n".join(out) + "\n")
print("\n".join(out))
print("TC ahead of TVM:", [(h, m, c[3]) for h, m, c in tc_ahead])

# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.size": FS, "axes.edgecolor": "#9aa0a6", "axes.linewidth": 0.6, "xtick.color": INK,
                     "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2,
                     "ytick.major.size": 2})


def xpos():
    gap = 0.6
    return {(i, j): i * (3 + gap) + j for i in range(3) for j in range(3)}


def style(ax, grid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def panel_a(axes):
    for ax, (h, hl) in zip(axes, HOSTS):
        for y, (impl, _) in enumerate(IMPLS):
            g = G[h, impl]
            left = 0.0
            for ms, col in ((g["floor ms"], BOUND), (g["GPU above floor ms"], BLUE), (g["GPU idle ms"], ORANGE)):
                ax.barh(y, ms / g["floor ms"], left=left, height=0.66, color=col, edgecolor="white", linewidth=0.6)
                left += ms / g["floor ms"]
            ax.text(left + 0.04, y, f"{g['step ms']:.1f} ms", va="center", ha="left", fontsize=FS - 1)
        ax.axvline(1.0, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=0)
        ax.set_yticks(range(len(IMPLS)))
        ax.set_yticklabels([il for _, il in IMPLS], color=MUTED)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.set_ylim(len(IMPLS) - 0.45, -0.55)
        ax.set_xlim(0, 2.75)
        ax.set_xticks([0, 1, 2])
        ax.set_ylabel(hl, fontsize=FS, fontweight="bold", labelpad=3)
        style(ax, grid=False)
        ax.spines["left"].set_visible(False)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False, length=0)
        ax.spines["bottom"].set_visible(False)
    axes[-1].set_xticklabels(["0", "1×", "2×"])
    axes[-1].set_xlabel("Normalized step latency", labelpad=2)


def panel_b(axes):
    X, w = xpos(), 0.28
    for ax, (h, hl) in zip(axes, HOSTS):
        for i, (m, _) in enumerate(MODELS):
            for j, c in enumerate(CTX):
                hf, tc, tv = walls(h, m, c)
                x = X[i, j]
                ax.bar(x - w, hf / 1000, width=w, facecolor="white", edgecolor=HF_EDGE, linewidth=0.6)
                ax.bar(x, tc / 1000, width=w, color=TC, edgecolor="white", linewidth=0.3)
                ax.bar(x + w, tv / 1000, width=w, color=TVM, edgecolor="white", linewidth=0.3)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        style(ax)


def panel_c(axes):
    X = xpos()
    for ax, (h, hl) in zip(axes, HOSTS):
        for i, (m, _) in enumerate(MODELS):
            for j, c in enumerate(CTX):
                e = {k: num(v) for k, v in C[h, m, c[1], "tir"].items() if num(v) is not None}
                # Every segment is a share of the total request; the bandwidth floor of the prefill and
                # denoising forwards is not drawn. Block-caching forwards are counted whole.
                segs = [(e["B4"], CACHE), (e["B5"], REWR), (e["B1"] + e["B2"], POL),
                        (e["B3"] + e["G non-prefill"] + e["Prefill above floor"], GEN)]
                b = 0.0
                for v, col in segs:
                    ax.bar(X[i, j], v, bottom=b, width=0.72, color=col, edgecolor="white", linewidth=0.3)
                    b += v
                assert abs(b + e["floor"] - 100) < 0.4, (h, m, c, b)
        ax.set_ylim(0, 60)
        ax.set_yticks([0, 25, 50])
        style(ax)


def xlabels(axes):
    X = xpos()
    for ax in axes[:-1]:
        ax.set_xticks([X[k] for k in sorted(X)])
        ax.tick_params(axis="x", labelbottom=False, length=0)
    ax = axes[-1]
    ax.set_xticks([X[i, j] for i in range(3) for j in range(3)])
    ax.set_xticklabels([c[3] for _ in MODELS for c in CTX], fontsize=FS - 1.5)
    ax.tick_params(axis="x", length=0, pad=1.5)
    for i, (_, ml) in enumerate(MODELS):
        ax.text(X[i, 1], -0.30, ml, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS - 0.5)
    for a in axes:
        a.set_xlim(-0.6, X[2, 2] + 0.6)


W, H = 7.0, 2.75
fig = plt.figure(figsize=(W, H))


def box(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


BOT, TOP = 0.36, 2.02


def column(x, w):
    """Three axes, one per platform; every panel uses the same rows."""
    gap = 0.09
    hh = (TOP - BOT - 2 * gap) / 3
    return [box(x, BOT + (2 - k) * (hh + gap), w, hh) for k in range(3)]


def ylabel(x, text):
    fig.text(x / W, (BOT + TOP) / 2 / H, text, rotation=90, ha="center", va="center", fontsize=FS)


axes_a = column(0.62, 1.55)
axes_b = column(2.95, 1.90)
axes_c = column(5.30, 1.65)
panel_a(axes_a)
panel_b(axes_b)
panel_c(axes_c)
xlabels(axes_b)
xlabels(axes_c)
ylabel(2.62, "Latency (s)")
ylabel(4.98, "Request latency (%)")


def head(x, title, handles, labels, ncol):
    fig.text(x / W, 1 - 0.02 / H, title, ha="left", va="top", fontsize=FS, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(x / W, 1 - 0.22 / H), ncol=ncol,
               frameon=False, fontsize=FS - 0.5, handlelength=1.0, handleheight=0.8, columnspacing=0.6,
               handletextpad=0.4, borderaxespad=0, labelspacing=0.25)


head(0.05, "(a) Decoding step latency", [Patch(color=c) for c in (BOUND, BLUE, ORANGE)],
     ["Bandwidth floor (measured peak)", "GPU execution above floor", "GPU idle time"], 1)
head(2.55, "(b) End-to-end request latency",
     [Patch(facecolor="white", edgecolor=HF_EDGE, linewidth=0.6), Patch(color=TC), Patch(color=TVM)],
     ["HF", "TC", "TVM"], 3)
head(4.72, "(c) Remaining latency after TVM compilation", [Patch(color=c) for c in (CACHE, REWR, POL, GEN)],
     ["Block-caching forwards", "KV-cache rewrites", "Decoding policy", "Generic overhead"], 2)
fig.savefig(ROOT / "figures" / "motivation.pdf")
fig.savefig(ROOT / "figures" / "motivation.png", dpi=200)
print("figure ok")
