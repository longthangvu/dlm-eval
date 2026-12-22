"""Analytical-principles analysis. CPU only; reads results on disk (lib.py).

    python -m dlmeval.paper.principles.analyze --out <dir>     # writes analysis.json, prints the tables
"""
import argparse, copy, json, math, statistics as st
from dlmeval.paper.principles.lib import *
from dlmeval.select import estimate as es

_ap = argparse.ArgumentParser(description=__doc__); _ap.add_argument("--out", required=True)
OUTDIR = pathlib.Path(_ap.parse_args().out); OUTDIR.mkdir(parents=True, exist_ok=True)

OUT = {}
WL = {m: es.load_workloads(str(SEL / f"workload/{m}_calib.json")) for m in MODELS}
WLF = es.load_workloads(str(SEL / "workload/sdar_calib_fold.json"))

def kmax(q, rho): return max(1, q / rho) / max(1, 1 / rho)   # full overlap: max(W/B, flops/F)
def ksum(q, rho): return (1 + q / rho) / (1 + 1 / rho)       # no overlap:   W/B + flops/F

# ---- P1a: capacity, bracket, homogeneous and mixed speedups -------------------------------------
rows = []
for h in HOSTS:
    for m in MODELS:
        base, r0, ks = SPEC[m]; rho = rcrit(h) / r0; c0 = ms(h, m, base)
        for q, k in enumerate(ks, 2):
            c = ms(h, m, k)
            if c is None: continue
            wl = es.pick(WL[m], q - 1); wl0 = es.pick(WL[m], 0)
            rep = [r["depths"][str(q - 1)]["workload"]["progress"] for r in WL[m]["runs"]]
            G = sum(p["step_forwards"] for p in rep) / sum(p["forwards"] for p in rep)
            carried = [sum(p["carried"].get(str(c_), 0) if isinstance(p["carried"], dict) else (p["carried"] + [0] * 8)[c_] for p in rep) for c_ in range(4)]
            F = sum(carried); lo, hi = sorted((kmax(q, rho), ksum(q, rho)))
            mix = lambda f: sum(n * f(c_ + 1) for c_, n in enumerate(carried) if n) / F
            meas = lambda s: ms(h, m, ([base] + ks)[s - 1]) / c0
            rows.append(dict(host=h, model=m, q=q, rho=rho, G=G, k_max=kmax(q, rho), k_sum=ksum(q, rho), k_meas=c / c0,
                             inside=lo - .005 <= c / c0 <= hi + .005, S_max=G / mix(lambda s: kmax(s, rho)),
                             S_sum=G / mix(lambda s: ksum(s, rho)), S_meas=G / mix(meas), S_hom=G / (c / c0), carried=carried,
                             accept_per_guess=(G - 1) / (q - 1)))
OUT["P1"] = rows
print("P1 host model q rho G | k_max k_meas k_sum in | S_max S_meas S_sum (mixed) | S_hom")
for r in rows: print(f"{r['host']:5}{r['model'][:12]:13}{r['q']} {r['rho']:6.2f} {r['G']:.3f} | {r['k_max']:.3f} {r['k_meas']:.3f} {r['k_sum']:.3f} {'Y' if r['inside'] else 'n'} | {r['S_max']:.3f} {r['S_meas']:.3f} {r['S_sum']:.3f} | {r['S_hom']:.3f}")
print("inside bracket:", sum(r["inside"] for r in rows), "of", len(rows))

# ---- P1b: measured requests, speedup = progress x 1/cost ----------------------------------------
TASKS = {"cal": ("gsm8k", "humaneval"), "held": ("math500", "mbpp", "mbpp_plus", "ifeval")}
def run(h, m, fold, d, build, graphs="none"):
    cands = []
    rootd = HIST / (f"{m}/ws" if h == "ws" else f"{h}/{m}/{h}")
    for p in ("p7_", "p6_"):
        stem = p + ("sdar_nofold" if (m == "sdar" and not fold) else m)
        cands.append(rootd / (f"{stem}_{build}_d{d}" + (f"_{graphs}" if build == "tw" else "")))
    out = {}
    for c in cands:
        for f in c.glob("*_50/lm_eval_requests.jsonl"):
            t = f.parent.name[:-3]
            if t in out: continue
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if r["request_id"] == "0": continue
                out.setdefault(t, {})[r["request_id"]] = r
    return out
def nfwd(r):
    k = r["backend_metrics"].get("bare_keys")
    return sum(v["N"] for kk, v in k.items() if not kk.startswith("prefill")) if k else None
def decomp(a, b, tasks):
    """c0 runs a, candidate b, over requests with equal output."""
    T0 = T1 = F0 = F1 = 0.0; n = 0; ntot = 0
    for t in tasks:
        for i, r in a.get(t, {}).items():
            s = b.get(t, {}).get(i)
            if s is None: continue
            ntot += 1
            if s["response"] != r["response"] or nfwd(r) is None or nfwd(s) is None: continue
            T0 += r["latency_s"]; T1 += s["latency_s"]; F0 += nfwd(r); F1 += nfwd(s); n += 1
    return None if not n else dict(n=n, of=ntot, S=T0 / T1, progress=F0 / F1, cost=(T1 / F1) / (T0 / F0), ms0=1e3 * T0 / F0, ms1=1e3 * T1 / F1)
ALL = TASKS["held"] + TASKS["cal"]
req = []
for h in HOSTS:
    for m in MODELS:
        b = "pl" if h == "m4" else ("ng" if (h == "orin" and m == "nemotron_diffusion") else "tw")
        for fold in ((False, True) if m == "sdar" else (False,)):
            a = run(h, m, fold, 0, b)
            for d in (1, 2, 3):
                for bb in (b, "tw"):
                    x = run(h, m, fold, d, bb)
                    if x: break
                if not a or not x: continue
                aa = a if bb == b else run(h, m, fold, 0, bb)
                r = decomp(aa, x, ALL)
                if r: req.append(dict(host=h, model=m, fold=fold, d=d, build=bb, **r))
        if m == "sdar":
            r = decomp(run(h, m, False, 0, b), run(h, m, True, 0, b), ALL)
            if r: req.append(dict(host=h, model=m, fold="fold-vs-nofold", d=0, build=b, **r))
OUT["requests"] = req
print("\nmeasured requests, equal outputs: S = progress / cost")
for r in req: print(f"{r['host']:5}{r['model'][:12]:13}fold={str(r['fold']):15} d{r['d']} {r['build']} n={r['n']}/{r['of']} S={r['S']:.3f} progress={r['progress']:.3f} cost={r['cost']:.3f} ms {r['ms0']:.2f}->{r['ms1']:.2f}")

# ---- P2: kernel substitution, Nemotron (rows 32/64/96/128 are all benchmarked) -------------------
ROWS = {"block": 32, "commit": 32, "block_m1": 64, "block_m2": 96, "block_m3": 128}
STACK = {"ws": "tvm_cublas", "orin": "tvm_cublas", "m4": "tvm_static"}
sub = []; m = "nemotron_diffusion"
for h in HOSTS:
    pr0 = PROF[h, m]; ng = h == "orin"; key = "ms_nograph" if ng else "ms"
    for impl in SHAPE[h]["meta"]["impls"]:
        pr = copy.deepcopy(pr0)
        for k, f in pr["forward"].items():
            if k in ROWS:
                dl = gemm_us(h, m, impl, ROWS[k]) - gemm_us(h, m, STACK[h], ROWS[k])
                f[key]["value"] = {p: v + dl for p, v in f[key]["value"].items()}
        T = {}
        for d in range(4):
            wl = es.pick(WL[m], d)
            if any(x.split("|")[0] not in pr["forward"] for x in wl["forwards"]): continue
            T[d] = es.estimate(wl, pr, nograph=ng)["T_ms"]
        c = {r: pr["forward"][k][key]["value"]["256"] for k, r in ROWS.items() if k in pr["forward"] and k != "commit"}
        sub.append(dict(host=h, impl=impl, C=c, ratio={r: v / c[32] for r, v in c.items()}, net={d: 1 - t / T[0] for d, t in T.items()},
                        T=T, best=min(T, key=T.get), gemm={r: gemm_us(h, m, impl, r) for r in (32, 64, 96, 128)}))
OUT["P2_sub"] = sub
print("\nkernel substitution, Nemotron: composed forward ms @256, ratios, predicted request net by d")
for s in sub: print(f"{s['host']:5}{s['impl']:11} C " + " ".join(f"{r}:{v:.0f}" for r, v in s["C"].items()) + " | x32 " + " ".join(f"{v:.2f}" for v in s["ratio"].values()) + " | net " + " ".join(f"d{d}:{v:+.1%}" for d, v in s["net"].items()) + f" | best d{s['best']} T {min(s['T'].values()):.0f}")
g = {r: gemm_us("orin", m, "tvm_cublas", r) for r in (32, 64, 96, 128)}; c = {r: ms("orin", m, k) for k, r in ROWS.items() if k != "commit"}
print("orin growth explained by GEMM bench:", {r: f"{(g[r]-g[32]):.1f}/{(c[r]-c[32]):.1f}" for r in (64, 96, 128)})
per = {}
for x in SHAPE["orin"]["gemm"]:
    if x["model"] == m and x["m"] in (32, 64, 96, 128):
        L = 1 if x["shape"] == "lm_head" else 26; W = 2 * x["n"] * x["k"]
        fl = max(W / (PEAKS["orin"]["bw_GBps"] * 1e9), x["m"] * W / (PEAKS["orin"]["gemm_TFLOPs"] * 1e12)) * 1e3 * L
        per.setdefault((x["shape"], x["m"]), {})[x["impl"]] = x["us"] * L / 1e3; per[x["shape"], x["m"]]["roofline"] = fl
OUT["P2_orin_shapes"] = {f"{a}|{b}": v for (a, b), v in per.items()}
print("orin Nemotron GEMMs, ms per forward by shape:")
for (s, r), v in per.items(): print(f"  {s:8}{r:4} " + " ".join(f"{k}={x:.1f}" for k, x in v.items()))

# ---- P3: fold ------------------------------------------------------------------------------------
print("\nfold: predicted from kinds and replay")
fold = []
for h in HOSTS:
    for tname in ("gsm8k", "humaneval"):
        a = es.pick(WL["sdar"], 0, [tname]); b = es.pick(WLF, 0, [tname])
        Na = sum(f["n"] for f in a["forwards"].values()); Nb = sum(f["n"] for f in b["forwards"].values())
        nf = b["forwards"]["fold|0|8"]["n"]; blocks = a["commits"].get("block", 0)
        kap = ms(h, "sdar", "fold") / ms(h, "sdar", "block")
        S = Na / ((Nb - nf) + nf * kap)
        fold.append(dict(host=h, task=tname, N=Na, N_fold=Nb, folds=nf, n_steps=(Na - blocks) / blocks if blocks else None, kappa=kap, S_bound=Na / Nb, S_pred=S))
        print(fold[-1])
OUT["P3_fold"] = fold

# ---- P3: in-place cache: copy cost share of the weight stream, and partial recomputation ---------
print("\ncache copy / weight read = 2*kv_row*p/W")
kv = {"sdar": 114688, "nemotron_diffusion": 106496, "fast_dllm_v2": 28672}; OUT["P3_copy"] = {}
for m in MODELS:
    W = 2 * params(m); OUT["P3_copy"][m] = {p: 2 * kv[m] * p / W for p in (256, 1024, 2048, 4096)}
    print(m, f"W={W/1e9:.2f} GB", {p: f"{v:.1%}" for p, v in OUT["P3_copy"][m].items()}, {h: f"{2*kv[m]*4096/PEAKS[h]['bw_GBps']/1e6:.2f} ms@4k" for h in HOSTS})
print("partial recomputation C(32)/C(8), Fast-dLLM v2:")
for h in HOSTS:
    rc = rcrit(h); x = ms(h, "fast_dllm_v2", "block") / ms(h, "fast_dllm_v2", "partial")
    print(h, f"measured {x:.3f}  max {max(1,32/rc)/max(1,8/rc):.3f}  sum {(1+32/rc)/(1+8/rc):.3f}")
    OUT.setdefault("P3_partial", {})[h] = dict(meas=x, k_max=max(1, 32 / rc) / max(1, 8 / rc), k_sum=(1 + 32 / rc) / (1 + 8 / rc))

# ---- P4: graph break-even ------------------------------------------------------------------------
print("\ngraphs: break-even N/K = 1 + overhead/saving; ceiling = saving/forward"); OUT["P4"] = []
for h in ("ws", "orin"):
    for m in MODELS:
        for k, gr in PROF[h, m]["graph"].items():
            o, s = gr["capture_overhead_ms"], gr["replay_saving_ms"]
            for fold_ in ((False, True) if m == "sdar" else (False,)):
                src = WLF if fold_ else WL[m]
                nk = {}
                for d in range(4):
                    kv_ = es.pick(src, d)["keys"].get(k)
                    if kv_: nk[d] = kv_["N"] / kv_["K"]
                if nk:
                    be = 1 + o / s if s > 0 else math.inf
                    OUT["P4"].append(dict(host=h, model=m, kind=k, fold=fold_, breakeven=be, ceiling=s / ms(h, m, k), nk=nk))
                    print(f"{h:5}{m[:10]:11}{k:11}fold={fold_!s:6} be {be:6.1f} ceiling {s/ms(h,m,k):+.2%}  N/K " + " ".join(f"d{d}:{v:.2f}" for d, v in nk.items()))
(OUTDIR / "analysis.json").write_text(json.dumps(OUT, indent=1, default=str))
