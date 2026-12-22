"""Best observed rates over every benched GEMM against the calibrated peaks; break-even capacities; effective capacity per kernel.

    python -m dlmeval.paper.principles.peaks_check --out <dir>   # reads <dir>/analysis.json, writes peaks_check.json
"""
import argparse, json
from dlmeval.paper.principles.lib import *
_ap = argparse.ArgumentParser(description=__doc__); _ap.add_argument("--out", required=True)
OUTDIR = pathlib.Path(_ap.parse_args().out)
A = json.loads((OUTDIR / "analysis.json").read_text()); R = {}
for h in HOSTS:
    f = max(SHAPE[h]["gemm"], key=lambda g: 2 * g["m"] * g["n"] * g["k"] / g["us"]); b = max(SHAPE[h]["gemm"], key=lambda g: g["n"] * g["k"] / g["us"])
    F, B = 2 * f["m"] * f["n"] * f["k"] / f["us"] / 1e6, 2 * b["n"] * b["k"] / b["us"] / 1e3
    over = {m: max((2 * g["m"] * g["n"] * g["k"] / g["us"] / 1e6, g["impl"], g["m"], g["shape"]) for g in SHAPE[h]["gemm"] if g["model"] == m) for m in MODELS}
    R[h] = dict(F_peak=PEAKS[h]["gemm_TFLOPs"], F_best=F, F_by=(f["model"], f["shape"], f["m"], f["impl"]), B_peak=PEAKS[h]["bw_GBps"], B_best=B, B_by=(b["model"], b["shape"], b["m"], b["impl"]),
                rcrit=rcrit(h), rcrit_best=rcrit(h, bw=max(B, PEAKS[h]["bw_GBps"]), f=max(F, PEAKS[h]["gemm_TFLOPs"])))
    print(h, R[h]); print("   ", over)
print("\nbreak-even rho for q states: max q/G, sum (q-G)/(G-1); class by rho and by rho from best observed rates")
T = []
for r in A["P1"]:
    q, G = r["q"], r["G"]; lo, hi = q / G, (q - G) / (G - 1); rb = R[r["host"]]["rcrit_best"] / SPEC[r["model"]][1]
    cl = lambda x: "pays" if x > max(lo, hi) else ("loses" if x < min(lo, hi) else "kernel-decided")
    km, ks = max(1, q / rb) / max(1, 1 / rb), (1 + q / rb) / (1 + 1 / rb)
    inside = min(km, ks) - .005 <= r["k_meas"] <= max(km, ks) + .005
    T.append(dict(host=r["host"], model=r["model"], q=q, G=G, lo=lo, hi=hi, rho=r["rho"], rho_best=rb, cls=cl(r["rho"]), cls_best=cl(rb), S_hom=r["S_hom"], S_mix=r["S_meas"], k_meas=r["k_meas"], k_sum_best=ks, inside_best=inside))
    t = T[-1]; print(f"{t['host']:5}{t['model'][:12]:13}q{q} G {G:.3f} need {lo:.2f}-{hi:.2f} rho {t['rho']:.2f}/{rb:.2f} {t['cls']:15}{t['cls_best']:15} S_hom {t['S_hom']:.3f} mix {t['S_mix']:.3f} inside_best {inside} (k {r['k_meas']:.3f} sum {ks:.3f})")
print("\neffective capacity per kernel, Nemotron: B at 8 rows, F at 128 rows")
E = []
for h in HOSTS:
    for i in SHAPE[h]["meta"]["impls"]:
        P = params("nemotron_diffusion"); t8, t128 = gemm_us(h, "nemotron_diffusion", i, 8), gemm_us(h, "nemotron_diffusion", i, 128)
        Be, Fe = 2 * P / t8 / 1e6, 2 * 128 * P / t128 / 1e9
        E.append(dict(host=h, impl=i, B_eff=Be, F_eff=Fe, r_eff=Fe * 1e3 / Be, r32_64=gemm_us(h, "nemotron_diffusion", i, 64) / gemm_us(h, "nemotron_diffusion", i, 32)))
        print(f"{h:5}{i:11} B_eff {Be:6.1f} GB/s  F_eff(128) {Fe:6.2f} TF/s  r_eff {Fe*1e3/Be:6.1f}  g64/g32 {E[-1]['r32_64']:.2f}")
(OUTDIR / "peaks_check.json").write_text(json.dumps(dict(peaks=R, classes=T, eff=E), indent=1))
# host terms: alpha (both rows) against beta (guessed row only), m4 SDAR d = 2 (measured by hand on the m4)
c0, c1, X = 52.95, 56.80, 1.0  # decode ms/fwd, mean of the two tasks, before the cut
s = lambda a, b: (c0 - a) / (c1 - a - b)
print("\nhost cut, change in speedup factor: both", s(1.77, 2.13) / s(0, 0) - 1, "alpha only", s(1.77, 0) / s(0, 0) - 1, "beta only", s(0, 2.13) / s(0, 0) - 1)
