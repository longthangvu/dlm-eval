"""Select a decoding configuration for a (model, host) and emit its deployment.

    python -m dlmeval.select.configure sdar --host ws [--profile P] [--profile-nofold P] \
        [--workload W] [--workload-fold W] [--transfer T] \
        [--mode cost|argmax_g|gpu_only|host_width|rule10|default_graphs|fixed:<cfg>] [--k 0] [--theta 0.02] \
        [--out results/costmodel/<h>/deploy_<m>_<mode>.json] [--dry-run] [--export] [--gate [--gate-n 200]]

A configuration is (fold, d, G, build): build `twin` (graph mode: every kind's static regions captured, the
fixed KV buffer, graphed twins of G; G = {} exports `--cuda-graph-twins none`), `ng` (the no-graph build) or
`plain` (a host without graphs). Every mode enumerates the port's CONFIG_SPACE with the same screens:
  - structural d: the workload at d has the same forwards per request as at d - 1 (SDAR: 4 steps per block cap
    the guesses at 2), so d costs more for nothing;
  - structural kind: a graph candidate whose every call is a new key (N = K at every d: `fold`, `commit`) is
    left out of every G;
  - floor (calibrated tier, "screened", never "proven"): the roofline floor of c's forwards already reaches T(c0);
  - feasibility: M-hat (structural K_max) above the host's mem_budget_gib.
G = {} is fixed, in every mode but default_graphs, so the modes differ only in the objective:
  - cost: over (fold, d, build in {twin, ng}), argmin T among candidates with net - k sigma > theta, else c0 (K, THETA
    below);
  - default_graphs: the same rule over (fold, d) with G at the export default (`graph_default`);
The others search (fold, d) on the graph-mode build (the plain one on a host without graphs):
  - rule10: the fold as in sys, d > 0 only if it saves >= 10% against the same fold's d = 0
   , else that d = 0;
  - host_width: argmin T (host terms, no threshold);
  - gpu_only: argmin of prefill + device ms (width.py's objective: no host, no graphs, no threshold);
  - argmax_g: the fewest forwards (the highest progress G), ties to the lower T;
  - fixed:<cfg>: `tir` (the host's generic build: d = 0, no fold, the paper's tir graphs), `sys` (the paper's sys
    row), or `fold=1,d=2,graphs=a+b|default|none,build=twin|ng|plain`.
c0 is fixed:tir. Every mode's choice carries T-hat, net, sigma and M-hat, so the modes compare on one scale.

Output (deployment.json): config, export_args (bare export flags: --guesses d, twins of G only), artifact,
runner_args (the --model-args string), prediction, screens, candidates, inputs with sha256, mode, rule.
--dry-run prints the export and gate commands and writes nothing; --export runs dlmeval.build.export on this host
(skipped if the artifact exists); --gate runs dlmeval.run.suite on gsm8k (--gate-n docs) with the deployment and
dlmeval.report.gate --mode report --prefix --scorer boxed (the paper's gsm8k scorer) against
<m>/<host>/paper_tir/gsm8k_full, then the one-sided gate: fail only on a significant accuracy loss (exact one-sided
McNemar, alpha 0.05; user decision 2026-12-18).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import pathlib
import shlex
import subprocess
import sys

from dlmeval.select import estimate as E

ROOT = pathlib.Path(__file__).resolve().parents[2]

# The bare export's host flags (scripts/costmodel_p2.sh for ws and orin; the m4 Phase 2 task for m4). `row`: the
# g3 kernel-selection row a configuration's export reuses (--reuse-selected --selection-row); None on m4, whose
# exports reuse the tuning database without a row.
HOST_EXPORT = {
    "ws": {"base": ["--combine-matmul", "--lift-params", "--cublas", "--reuse-selected", "--kv-cache", "inplace",
                    "--kv-bias", "inplace", "--gqa", "stack", "--kv-attn", "tir"],
           "R": "k0_k1_k2_c1_r1_k7", "row": "_cap8k", "cap": 8192, "caps": "cap8k", "dtype": "bf16"},
    "orin": {"base": ["--combine-matmul", "--lift-params", "--cublas", "--reuse-selected", "--kv-cache", "inplace",
                      "--kv-bias", "inplace", "--gqa", "stack", "--kv-attn", "tir"],
             "R": "k0_k1_k2_c1_k7", "row": "", "cap": 4096, "caps": "cap4k", "dtype": "bf16"},
    "m4": {"base": ["--combine-matmul", "--lift-params", "--reuse-selected", "--kv-cache", "inplace",
                    "--kv-bias", "inplace", "--gqa", "stack", "--kv-attn", "tir"],
           "R": "k0_k2_c1_k7", "row": None, "cap": None, "caps": None, "dtype": "fp16"},
}
# The paper's tir graphs per host (scripts/paper_suite.sh: ws's generic build graphs the default kinds; orin's
# paper_tir and m4 have none) and its sys rows.
TIR_GRAPHS = {"ws": "default", "orin": "none", "m4": "none"}
SYS = {"ws": {"sdar": (True, 2), "nemotron_diffusion": (False, 2), "fast_dllm_v2": (False, 3)},
       "orin": {"sdar": (True, 0), "nemotron_diffusion": (False, 0), "fast_dllm_v2": (False, 2)},
       "m4": {"sdar": (True, 2), "nemotron_diffusion": (False, 0), "fast_dllm_v2": (False, 0)}}
# The calibrated rule: k is the smallest of {0, 0.5, 1, 1.5, 2, 3} without a
# harmful selection on the calibration grids of the three hosts, theta was fixed beforehand.
K, THETA = 0.0, 0.02
MODES = ("cost", "argmax_g", "gpu_only", "host_width", "rule10", "default_graphs")


def label(c: dict) -> str:
    g = "+".join(c["graphs"]) or "-"
    return f"fold={int(c['fold'])} d={c['d']} G={g} build={c['build']}"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Space:
    """The (model, host) inputs and every estimate the modes need (cached per configuration)."""

    def __init__(self, model: str, host: str, profiles: dict, workloads: dict, transfer: dict | None = None,
                 host_rel: float = 0.25, boot: int = 1000, port=None):
        self.model, self.host = model, host
        self.port = port or importlib.import_module(f"dlmeval.models.{model}.replay")
        self.cs = self.port.CONFIG_SPACE
        self.kp = self.cs.get("key_period")
        self.profiles = profiles   # {"main": profile, "nofold": profile (optional)}
        self.reps = workloads      # {False: replay, True: replay (fold ports)}
        self.transfer = transfer or {}
        self.host_rel, self.boot = host_rel, boot
        self.graph_host = bool(profiles["main"].get("graph"))
        self.folds = [f for f in self.cs["fold"] if f in self.reps]
        self.ds = list(self.cs["d"])
        self.wl = {(f, d): E.pick(self.reps[f], d) for f in self.folds for d in self.ds}
        p0 = self.wl[(False, 0)]["prompt_tokens"]
        for k, w in self.wl.items():
            if w["prompt_tokens"] != p0:
                raise ValueError(f"configure: workload {k} has other requests than the no-fold d = 0 one")
        self._est: dict = {}
        self.screens: list[dict] = []
        self._structural()

    # --- inputs -------------------------------------------------------------------------------------------------
    def profile(self, fold: bool, build: str) -> dict:
        """The profile of the artifact family a configuration runs on: the no-fold twin build where one exists;
        the no-graph ms of the main (fold) build otherwise (the plain kinds are the same functions)."""
        nf = self.profiles.get("nofold")
        if not fold and nf is not None and (build != "ng" or all("ms_nograph" in v for v in nf["forward"].values())):
            return nf
        return self.profiles["main"]

    def graph_kinds(self, fold: bool) -> list[str]:
        prof = self.profile(fold, "twin")
        return [k for k in self.cs.get("graph_candidates", ()) if k in (prof.get("graph") or {})]

    def default_graphs(self, fold: bool) -> tuple:
        return tuple(k for k in self.cs.get("graph_default", ()) if k in self.graph_kinds(fold)) if self.graph_host else ()

    # --- screens ------------------------------------------------------------------------------------------------
    def _structural(self):
        self.d_screened: set = set()
        self.kind_screened: dict = {}
        for f in self.folds:
            for d in self.ds:
                prof = self.profile(f, "twin" if self.graph_host else "plain")
                miss = sorted({k.split("|")[0] for k in self.wl[(f, d)]["forwards"]} - set(prof["forward"]))
                if miss:
                    self.d_screened.add((f, d))
                    self.screens.append({"screen": "unprofiled", "fold": f, "d": d,
                                         "reason": f"the profiled artifact has no {', '.join(miss)} (its --guesses)"})
            for d in self.ds[1:]:
                if (f, d) in self.d_screened:
                    continue
                a, b = self.wl[(f, d)], self.wl[(f, d - 1)]
                if all(sum(v["per_request"][r][0] for v in a["keys"].values())
                       == sum(v["per_request"][r][0] for v in b["keys"].values()) for r in range(a["requests"])):
                    self.d_screened.add((f, d))
                    self.screens.append({"screen": "structural_d", "fold": f, "d": d,
                                         "reason": f"every request runs the same forwards at d = {d} as at d = {d - 1}"})
            for k in self.graph_kinds(f):
                nk = [(self.wl[(f, d)]["keys"][k]["N"], self.wl[(f, d)]["keys"][k]["K"]) for d in self.ds
                      if self.wl[(f, d)]["keys"].get(k, {}).get("N")]
                if nk and all(n == kk for n, kk in nk):
                    self.kind_screened.setdefault(f, set()).add(k)
                    self.screens.append({"screen": "structural_kind", "fold": f, "kind": k,
                                         "reason": "every call is a new graph key (N = K at every d): capture only"})

    def _screen(self, entry: dict) -> None:
        if entry not in self.screens:
            self.screens.append(entry)

    def floor_ms(self, c: dict) -> float | None:
        """The roofline floor (calibrated tier) of c's forwards, mean per request; None without floor terms."""
        prof, wl = self.profile(c["fold"], c["build"]), self.wl[(c["fold"], c["d"])]
        tot = 0.0
        for key, f in wl["forwards"].items():
            fl = prof["forward"].get(key.split("|")[0], {}).get("floor_ms")
            if not fl:
                return None
            tot += sum(n * E.interp(fl["value"], int(p)) for p, n in f["past"].items())
        return tot / wl["requests"]

    # --- estimates ----------------------------------------------------------------------------------------------
    def est(self, c: dict) -> dict:
        key = (c["fold"], c["d"], tuple(c["graphs"]), c["build"])
        if key not in self._est:
            self._est[key] = E.estimate(self.wl[(c["fold"], c["d"])], self.profile(c["fold"], c["build"]),
                                        graphs=c["graphs"], nograph=c["build"] == "ng", key_period=self.kp)
        return self._est[key]

    def value(self, fold: bool, d: int, kind: str) -> float:
        """Mean ms per request a graphed kind saves: (N - K) saving - K overhead."""
        g = self.profile(fold, "twin")["graph"][kind]
        per = self.wl[(fold, d)]["keys"].get(kind, {}).get("per_request", [])
        if not per:
            return 0.0
        return sum((n - kk) * g["replay_saving_ms"] - kk * g["capture_overhead_ms"] for n, kk in per) / len(per)

    def config(self, fold, d, graphs=(), build=None) -> dict:
        graphs = tuple(graphs)
        if build is None:
            build = "twin" if graphs else ("ng" if self.graph_host else "plain")
        return {"fold": bool(fold), "d": int(d), "graphs": graphs, "build": build}

    def tir(self) -> dict:
        g = self.default_graphs(False) if TIR_GRAPHS.get(self.host) == "default" else ()
        return self.config(False, 0, g)

    def best_twin(self, fold: bool, d: int) -> tuple[dict | None, list[dict]]:
        """Diagnosis only (the Phase 6 reports; no mode uses it since G = {} is fixed): the exact best feasible G of a
        graph-mode build at (fold, d) over the kinds with positive value, and the kinds' values."""
        kinds = [k for k in self.graph_kinds(fold) if k not in self.kind_screened.get(fold, set())]
        vals = [{"kind": k, "value_ms": self.value(fold, d, k)} for k in kinds]
        pos = [v["kind"] for v in vals if v["value_ms"] > 0]
        best = None
        for n in range(len(pos) + 1):
            for s in itertools.combinations(pos, n):
                c = self.config(fold, d, s, "twin")
                e = self.est(c)
                if e["memory"]["feasible"] is False:
                    continue
                if best is None or e["T_ms"] < self.est(best)["T_ms"] - 1e-9:
                    best = c
        return best, vals

    def candidates(self, graphs: str = "select") -> list[dict]:
        """The configurations per (fold, d) that pass the structural screens. On a graph host: `select` the graph-mode
        build with G = {} and the no-graph build; `graph_mode` the former only; `default` the export-default G."""
        out = []
        for f in self.folds:
            for d in self.ds:
                if (f, d) in self.d_screened:
                    continue
                if not self.graph_host:
                    out.append(self.config(f, d))
                elif graphs == "default":
                    out.append(self.config(f, d, self.default_graphs(f)))
                else:
                    out.append(self.config(f, d, (), "twin"))
                    if graphs == "select" and all("ms_nograph" in v for v in self.profile(f, "ng")["forward"].values()):
                        out.append(self.config(f, d, (), "ng"))
        return out

    def predict(self, c: dict, base: dict | None = None) -> dict:
        base = base or self.tir()
        e, e0 = self.est(c), self.est(base)
        ts = self.transfer.get(self.model, {}).get("fold" if c["fold"] else "nofold")
        cmp_ = E.compare(e, e0, transfer_sigma=ts, host_rel=self.host_rel, boot=self.boot)
        m = e["memory"]
        fl = self.floor_ms(c)
        return {"T_ms": e["T_ms"], "T0_ms": e0["T_ms"], "parts_ms": e["parts_ms"],
                "net": cmp_["net"], "sigma": cmp_["sigma"], "sigma_parts": cmp_["sigma_parts"],
                "forwards_per_request": sum(v["N"] for v in self.wl[(c["fold"], c["d"])]["keys"].values())
                / self.wl[(c["fold"], c["d"])]["requests"],
                "device_ms": e["parts_ms"]["prefill"] + e["parts_ms"]["device"],
                "floor_ms": fl, "floor_screened": (fl is not None and fl >= e0["T_ms"]),
                "memory": {"total_gib": m["total"] / 2**30 if m["total"] else None,
                           "observed_gib": ((m["total"] - m["graphs"] + m["graphs_observed"]) / 2**30
                                            if m["total"] else None),
                           "budget_gib": round(m["budget_bytes"] / 2**30, 2) if m["budget_bytes"] else None,
                           "feasible": m["feasible"], "k_max": m["k_max"], "rest_modelled": m["rest_modelled"]}}

    # --- modes --------------------------------------------------------------------------------------------------
    def select(self, mode: str, k: float = K, theta: float = THETA) -> tuple[dict, dict]:
        """(configuration, why) of a mode."""
        c0 = self.tir()
        if mode.startswith("fixed:"):
            return self.fixed(mode[len("fixed:"):]), {"rule": "fixed"}
        cands = self.candidates({"cost": "select", "default_graphs": "default"}.get(mode, "graph_mode"))
        rows = []
        for c in cands:
            p = self.predict(c, c0)
            if p["floor_screened"]:
                self._screen({"screen": "floor", "config": label(c), "reason": "calibrated floor >= T(c0)"})
                continue
            if p["memory"]["feasible"] is False:
                self._screen({"screen": "memory", "config": label(c),
                              "reason": f"M-hat {p['memory']['total_gib']:.2f} GiB > budget"})
                continue
            rows.append((c, p))
        if mode in ("cost", "default_graphs"):
            ok = [(c, p) for c, p in rows if p["net"] - k * p["sigma"] > theta]
            why = {"rule": f"net - {k} sigma > {theta}", "passing": len(ok), "candidates": len(rows)}
        elif mode == "rule10":
            # the decision's rule: the fold as in sys, d > 0 only if it saves >= 10% against the same fold's d = 0
            fold = SYS.get(self.host, {}).get(self.model, (False, 0))[0] and True in self.folds
            base = self.config(fold, 0, (), "twin" if self.graph_host else "plain")
            t0 = self.est(base)["T_ms"]
            ok = [(c, p) for c, p in rows if c["fold"] == fold and c["d"] > 0 and 1 - p["T_ms"] / t0 >= 0.10]
            why = {"rule": "d > 0 iff 1 - T(d) / T(d = 0, same fold) >= 0.10", "passing": len(ok),
                   "candidates": len(rows)}
            if not ok and self.est(base)["memory"]["feasible"] is not False:
                return base, {**why, "fallback": "d = 0"}
        else:
            ok = rows
            why = {"rule": "none", "candidates": len(rows)}
        if not ok:
            return c0, {**why, "fallback": "c0"}
        if mode == "gpu_only":
            key = lambda cp: (cp[1]["device_ms"], cp[0]["d"])  # noqa: E731
        elif mode == "argmax_g":
            key = lambda cp: (round(cp[1]["forwards_per_request"], 6), cp[1]["T_ms"])  # noqa: E731
        else:
            key = lambda cp: (cp[1]["T_ms"], cp[0]["d"])  # noqa: E731
        return min(ok, key=key)[0], why

    def fixed(self, spec: str) -> dict:
        if spec == "tir":
            return self.tir()
        if spec == "sys":
            fold, d = SYS[self.host][self.model]
            fold = fold and fold in self.folds
            # the paper's sys rows graph what its tir rows graph: the default kinds on ws, nothing on orin and m4
            return self.config(fold, d, self.default_graphs(fold) if TIR_GRAPHS.get(self.host) == "default" else ())
        kv = dict(x.split("=", 1) for x in spec.split(","))
        fold = kv.get("fold", "0") in ("1", "true", "True")
        g = kv.get("graphs", "default")
        graphs = self.default_graphs(fold) if g == "default" else (() if g in ("none", "") else tuple(g.split("+")))
        return self.config(fold, int(kv.get("d", 0)), graphs, kv.get("build"))

    # --- deployment ---------------------------------------------------------------------------------------------
    def export_args(self, c: dict) -> tuple[list[str], str]:
        h, dep = HOST_EXPORT[self.host], self.cs.get("deploy", {})
        args = ["--host", self.host, *h["base"], "--guesses", str(c["d"]), *dep.get("export", [])]
        tag = dep.get("tag", "")
        if c["fold"]:
            args += dep.get("fold_export", [])
            tag += dep.get("fold_tag", "")
        if h["row"] is not None:
            args += ["--selection-row", f"{h['R']}_tir{dep.get('row_tag', '')}_g3{h['row']}"]
        suffix = f"_{h['R']}_tir{tag}_g{c['d']}"
        if c["build"] == "twin":
            args += ["--kv-cap", str(h["cap"]), "--cuda-graph-twins", ",".join(c["graphs"]) or "none"]
            suffix += "_tw-" + ("-".join(c["graphs"]) or "none") + "_" + h["caps"]
        elif c["build"] == "ng":
            suffix += "_ng"
        args += ["--suffix", suffix]
        return args, f"artifacts/{self.model}_bare_{h['dtype']}_{self.host}{suffix}"

    def runner_args(self, c: dict) -> str:
        dep = self.cs.get("deploy", {})
        a = ["reuse_inputs=True", *(dep.get("fold_runner", []) if c["fold"] else [])]
        if c["d"]:
            a.append(f"guesses={c['d']}")
        if c["build"] == "twin":
            a.append("graph_kinds=" + ("+".join(c["graphs"]) or "none"))
        return ",".join(a)


def load_space(model: str, host: str, profile=None, profile_nofold=None, workload=None, workload_fold=None,
               transfer=None, host_rel: float = 0.25, boot: int = 1000) -> tuple[Space, dict]:
    """The Space and its input paths (defaults: results/costmodel/<host>/<m>[_nofold].json, the calibration
    workloads results/costmodel/workload/<m>_calib[_fold].json, results/costmodel/ws/transfer.json)."""
    port = importlib.import_module(f"dlmeval.models.{model}.replay")
    profile = profile or f"results/costmodel/{host}/{model}.json"
    nf = profile_nofold or f"results/costmodel/{host}/{model}_nofold.json"
    workload = workload or f"results/costmodel/workload/{model}_calib.json"
    workload_fold = workload_fold or f"results/costmodel/workload/{model}_calib_fold.json"
    transfer = transfer or "results/costmodel/ws/transfer.json"
    paths = {"profile": profile, "workload": workload}
    profs = {"main": json.loads((ROOT / profile).read_text(encoding="utf-8"))}
    if (ROOT / nf).exists():
        profs["nofold"] = json.loads((ROOT / nf).read_text(encoding="utf-8"))
        paths["profile_nofold"] = nf
    reps = {False: E.load_workloads(str(ROOT / workload))}
    if True in port.CONFIG_SPACE["fold"] and (ROOT / workload_fold).exists():
        reps[True] = E.load_workloads(str(ROOT / workload_fold))
        paths["workload_fold"] = workload_fold
    tr = None
    if (ROOT / transfer).exists():
        tr = json.loads((ROOT / transfer).read_text(encoding="utf-8"))["transfer_sigma"]
        paths["transfer"] = transfer
    paths["port"] = f"dlmeval/models/{model}/replay.py"
    return Space(model, host, profs, reps, tr, host_rel=host_rel, boot=boot), paths


def deployment(sp: Space, mode: str, paths: dict, k: float, theta: float) -> dict:
    c, why = sp.select(mode, k=k, theta=theta)
    args, art = sp.export_args(c)
    pred = sp.predict(c)
    cands = []
    for cc in sp.candidates("select") + ([] if mode == "cost" else sp.candidates("default")):
        p = sp.predict(cc)
        cands.append({"config": label(cc), "T_ms": round(p["T_ms"], 2), "net": round(p["net"], 5),
                      "sigma": round(p["sigma"], 5), "M_gib": p["memory"]["total_gib"],
                      "feasible": p["memory"]["feasible"], "floor_ms": p["floor_ms"]})
    seen, uniq = set(), []
    for x in cands:
        if x["config"] not in seen:
            seen.add(x["config"])
            uniq.append(x)
    return {"model": sp.model, "host": sp.host, "mode": mode,
            "rule": {"k": k, "theta": theta,
                     "k_source": "calibration-freeze" if (k, theta) == (K, THETA) else "cli", **why},
            "config": {**c, "graphs": list(c["graphs"])}, "label": label(c), "c0": label(sp.tir()),
            "export_args": args, "artifact": art, "runner_args": sp.runner_args(c),
            "prediction": pred, "screens": sp.screens, "candidates": uniq,
            "inputs": {k_: {"path": v, "sha256": sha256(ROOT / v)} for k_, v in paths.items()}}


def export_cmd(dep: dict) -> list[str]:
    return [sys.executable, "-m", "dlmeval.build.export", dep["model"], *dep["export_args"]]


def gate_cmds(dep: dict, n: int) -> tuple[list[str], list[str], str]:
    run = f"deploy_{dep['mode'].replace(':', '_')}"
    suite = [sys.executable, "-m", "dlmeval.run.suite", "--model", dep["model"], "--host", dep["host"],
             "--backend", "bare", "--artifact-dir", dep["artifact"], "--tasks", "gsm8k", "--limit", f"gsm8k={n}",
             "--run-name", run, "--model-args", dep["runner_args"], "--log-samples"]
    rd = f"results/{dep['model']}/{dep['host']}/{run}/gsm8k_{n}"
    gate = [sys.executable, "-m", "dlmeval.report.gate", "gsm8k", "--run", rd,
            "--ref", f"results/{dep['model']}/{dep['host']}/paper_tir/gsm8k_full", "--mode", "report", "--prefix",
            "--scorer", "boxed"]
    return suite, gate, rd


def one_sided(report: dict, alpha: float = 0.05) -> dict:
    """The deployment gate (user decision 2026-12-18, plan 20261218 Phase 5): fail only on a significant accuracy
    *loss* against tir. Exact one-sided McNemar on the discordant pairs: p = P(X >= only_ref_right) with
    X ~ Binomial(only_run_right + only_ref_right, 1/2). A trajectory change that improves accuracy passes."""
    from math import comb  # noqa: PLC0415

    a, b = int(report["only_run_right"]), int(report["only_ref_right"])
    n = a + b
    p = sum(comb(n, j) for j in range(b, n + 1)) / 2**n if n else 1.0
    complete = report.get("compared", 0) > 0
    return {"test": "one-sided exact McNemar (loss against tir)", "only_run_right": a, "only_ref_right": b,
            "p_loss": round(p, 4), "alpha": alpha, "acc_run": report.get("acc_run"), "acc_ref": report.get("acc_ref"),
            "compared": report.get("compared"), "pass": complete and p > alpha}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--host", required=True, choices=tuple(HOST_EXPORT))
    p.add_argument("--profile", default=None)
    p.add_argument("--profile-nofold", default=None)
    p.add_argument("--workload", default=None)
    p.add_argument("--workload-fold", default=None)
    p.add_argument("--transfer", default=None)
    p.add_argument("--mode", default="cost", help=f"{' | '.join(MODES)} | fixed:<cfg>")
    p.add_argument("--k", type=float, default=K, help="sigma multiple of the rule (default: the frozen value)")
    p.add_argument("--theta", type=float, default=THETA)
    p.add_argument("--host-rel", type=float, default=0.25)
    p.add_argument("--out", default=None, help="default results/costmodel/<host>/deploy_<m>_<mode>.json")
    p.add_argument("--dry-run", action="store_true", help="print the export (and gate) commands; write nothing")
    p.add_argument("--export", action="store_true", help="run the export on this host (skipped if it exists)")
    p.add_argument("--gate", action="store_true", help="run gsm8k with the deployment and gate it against tir")
    p.add_argument("--gate-n", type=int, default=200)
    a = p.parse_args(argv)
    if a.mode not in MODES and not a.mode.startswith("fixed:"):
        p.error(f"--mode {a.mode}")
    sp, paths = load_space(a.model, a.host, a.profile, a.profile_nofold, a.workload, a.workload_fold, a.transfer,
                           host_rel=a.host_rel)
    dep = deployment(sp, a.mode, paths, a.k, a.theta)
    pr = dep["prediction"]
    print(f"{a.model} on {a.host}, mode {a.mode}: {dep['label']}  T {pr['T_ms']:.0f} ms vs c0 {pr['T0_ms']:.0f} ms, "
          f"net {pr['net']:+.1%} (sigma {pr['sigma']:.1%}), M {pr['memory']['total_gib'] or float('nan'):.2f} GiB")
    print("export:", shlex.join(export_cmd(dep)))
    print("runner:", dep["runner_args"])
    suite, gate, rd = gate_cmds(dep, a.gate_n)
    if a.gate or a.dry_run:
        print("gate:", shlex.join(suite), "&&", shlex.join(gate))
    if a.dry_run:
        return
    out = pathlib.Path(a.out or f"results/costmodel/{a.host}/deploy_{a.model}_{a.mode.replace(':', '_')}.json")
    if a.export or a.gate:
        from dlmeval import presets  # noqa: PLC0415

        if presets.current() != a.host:
            p.error(f"--export/--gate run on {a.host}, this is {presets.current()}")
    if a.export:
        if (ROOT / dep["artifact"] / "artifact.json").exists():
            dep["export"] = {"skipped": "artifact exists"}
        else:
            r = subprocess.run(export_cmd(dep), cwd=ROOT)
            dep["export"] = {"rc": r.returncode}
            if r.returncode:
                out.write_text(json.dumps(dep, indent=1) + "\n", encoding="utf-8")
                sys.exit(f"configure: export failed ({r.returncode})")
    if a.gate:
        r1 = subprocess.run(suite, cwd=ROOT)
        gj = out.with_name(out.stem + "_gate.json")
        r2 = subprocess.run([*gate, "--json-out", str(gj)], cwd=ROOT) if r1.returncode == 0 else None
        ok = r2 is not None and r2.returncode == 0 and gj.exists()
        verdict = one_sided(json.loads(gj.read_text(encoding="utf-8"))) if ok else None
        dep["gate"] = {"suite_rc": r1.returncode, "gate_rc": None if r2 is None else r2.returncode,
                       "run": rd, "report": str(gj), "one_sided": verdict, "passed": bool(verdict and verdict["pass"])}
        print("gate:", json.dumps(verdict))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dep, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
