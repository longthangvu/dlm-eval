"""Select a decoding configuration for a (model, host) with the frozen cost model.

    python -m dlmeval.select.configure sdar --host ws [--mode cost|argmax_g|gpu_only|host_width|fixed:<cfg>]
        [--k 0] [--theta 0.02] [--data data/selector] [--out <file>] [--print]

Inputs (data/selector/, the calibration freeze; see freeze.json and docs/04_configuration.md): the host's profile
`<host>/<model>.json` (and `<host>/<model>_nofold.json` where a separate no-fold twin build was profiled), the
calibration workloads `workload/<model>_calib[_fold].json`, and `ws/transfer.json` (the cross-host sigma term).

A configuration is (fold, d, G, build): build `twin` (graph mode: every kind's static regions captured, the
fixed KV buffer, graphed twins of G; G = {} exports `--cuda-graph-twins none`), `ng` (the no-graph build) or
`plain` (a host without graphs). Every mode enumerates the port's CONFIG_SPACE with the same screens:
  - structural d: the workload at d has the same forwards per request as at d - 1 (SDAR: 4 steps per block cap
    the guesses at 2), so d costs more for nothing;
  - structural kind: a graph candidate whose every call is a new key (N = K at every d: `fold`, `commit`) is
    left out of every G;
  - floor (calibrated tier, "screened", never "proven"): the roofline floor of c's forwards already reaches T(c0);
  - feasibility: M-hat (structural K_max) above the host's mem_budget_gib.
G = {} is fixed, so the modes differ only in the objective:
  - cost: over (fold, d, build in {twin, ng}), argmin T among candidates with net - k sigma > theta, else c0
    (K, THETA below: the frozen values);
The others search (fold, d) on the graph-mode build (the plain one on a host without graphs):
  - host_width: argmin T (host terms, no threshold);
  - gpu_only: argmin of prefill + device ms (no host, no graphs, no threshold);
  - argmax_g: the fewest forwards (the highest progress G), ties to the lower T;
  - fixed:<cfg>: `tir` (c0, the host's generic build: d = 0, no fold, G at the export default on ws, none
    elsewhere) or `fold=1,d=2,graphs=a+b|default|none,build=twin|ng|plain`.
Every mode's choice carries T-hat, net, sigma and M-hat, so the modes compare on one scale.

Output (deployment.json): the configuration and its label, the matching configuration of configs/<model>.toml
(`dlmeval_config`: a `grid_*` cell, run with `python -m dlmeval.run.suite <model> <name>`), runner_args, the
prediction, screens, candidates, and the inputs with their sha256. Default path:
<DLMEVAL_OUT>/selector/<host>/deploy_<model>_<mode>.json. --print writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import pathlib

from dlmeval import paths as P
from dlmeval.select import estimate as E

# c0's graph set per host: ws's generic build graphs the export-default kinds; orin's and m4's have none.
TIR_GRAPHS = {"ws": "default", "orin": "none", "m4": "none"}
HOSTS = tuple(TIR_GRAPHS)
# The calibrated rule: k is the smallest of {0, 0.5, 1, 1.5, 2, 3} without a
# harmful selection on the calibration grids of the three hosts, theta was fixed beforehand.
K, THETA = 0.0, 0.02
MODES = ("cost", "argmax_g", "gpu_only", "host_width")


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
        """Diagnosis only (no mode uses it since G = {} is fixed): the exact best feasible G of a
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
        build with G = {} and the no-graph build; `graph_mode` the former only."""
        out = []
        for f in self.folds:
            for d in self.ds:
                if (f, d) in self.d_screened:
                    continue
                if not self.graph_host:
                    out.append(self.config(f, d))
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
        cands = self.candidates("select" if mode == "cost" else "graph_mode")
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
        if mode == "cost":
            ok = [(c, p) for c, p in rows if p["net"] - k * p["sigma"] > theta]
            why = {"rule": f"net - {k} sigma > {theta}", "passing": len(ok), "candidates": len(rows)}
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
        kv = dict(x.split("=", 1) for x in spec.split(","))
        fold = kv.get("fold", "0") in ("1", "true", "True")
        g = kv.get("graphs", "default")
        graphs = self.default_graphs(fold) if g == "default" else (() if g in ("none", "") else tuple(g.split("+")))
        return self.config(fold, int(kv.get("d", 0)), graphs, kv.get("build"))

    # --- deployment ---------------------------------------------------------------------------------------------
    def dlmeval_config(self, c: dict) -> str | None:
        """The configs/<model>.toml grid cell that runs c on this host, or None if the grid has none."""
        from dlmeval import configs  # noqa: PLC0415

        if self.model not in configs.MODELS:
            return None
        kind = {"twin": "tw", "ng": "ng", "plain": "pl"}[c["build"]]
        g = "+".join(c["graphs"]) or ("none" if c["build"] == "twin" else "-")
        cell = ("nofold:" if True in self.folds and not c["fold"] else "") + f"{kind}:{c['d']}:{g}"
        if cell not in configs.load(self.model).get("grid", {}).get(self.host, []):
            return None
        return configs._cell(self.model, self.host, cell)[0]

    def runner_args(self, c: dict) -> str:
        dep = self.cs.get("deploy", {})
        a = ["reuse_inputs=True", *(dep.get("fold_runner", []) if c["fold"] else [])]
        if c["d"]:
            a.append(f"guesses={c['d']}")
        if c["build"] == "twin":
            a.append("graph_kinds=" + ("+".join(c["graphs"]) or "none"))
        return ",".join(a)


def load_space(model: str, host: str, data=None, host_rel: float = 0.25, boot: int = 1000) -> tuple[Space, dict]:
    """The Space of (model, host) from the selector data directory, and its input paths."""
    data = pathlib.Path(data) if data else P.REPO / "data" / "selector"
    port = importlib.import_module(f"dlmeval.models.{model}.replay")
    files = {"profile": data / host / f"{model}.json", "profile_nofold": data / host / f"{model}_nofold.json",
             "workload": data / "workload" / f"{model}_calib.json",
             "workload_fold": data / "workload" / f"{model}_calib_fold.json", "transfer": data / "ws" / "transfer.json"}
    if not files["profile"].exists():
        raise SystemExit(f"configure: no profile {files['profile']} (run the calibration stage on {host} first)")
    used = {"profile": files["profile"], "workload": files["workload"]}
    profs = {"main": json.loads(files["profile"].read_text(encoding="utf-8"))}
    if files["profile_nofold"].exists():
        profs["nofold"] = json.loads(files["profile_nofold"].read_text(encoding="utf-8"))
        used["profile_nofold"] = files["profile_nofold"]
    reps = {False: E.load_workloads(str(files["workload"]))}
    if True in port.CONFIG_SPACE["fold"] and files["workload_fold"].exists():
        reps[True] = E.load_workloads(str(files["workload_fold"]))
        used["workload_fold"] = files["workload_fold"]
    tr = None
    if files["transfer"].exists():
        tr = json.loads(files["transfer"].read_text(encoding="utf-8"))["transfer_sigma"]
        used["transfer"] = files["transfer"]
    return Space(model, host, profs, reps, tr, host_rel=host_rel, boot=boot), used


def deployment(sp: Space, mode: str, inputs: dict, k: float, theta: float) -> dict:
    c, why = sp.select(mode, k=k, theta=theta)
    pred = sp.predict(c)
    cands = []
    for cc in sp.candidates("select"):
        p = sp.predict(cc)
        cands.append({"config": label(cc), "T_ms": round(p["T_ms"], 2), "net": round(p["net"], 5),
                      "sigma": round(p["sigma"], 5), "M_gib": p["memory"]["total_gib"],
                      "feasible": p["memory"]["feasible"], "floor_ms": p["floor_ms"]})
    return {"model": sp.model, "host": sp.host, "mode": mode,
            "rule": {"k": k, "theta": theta,
                     "k_source": "calibration-freeze" if (k, theta) == (K, THETA) else "cli", **why},
            "config": {**c, "graphs": list(c["graphs"])}, "label": label(c), "c0": label(sp.tir()),
            "dlmeval_config": sp.dlmeval_config(c), "runner_args": sp.runner_args(c),
            "prediction": pred, "screens": sp.screens, "candidates": cands,
            "inputs": {k_: {"path": P.rel(v), "sha256": sha256(v)} for k_, v in inputs.items()}}


def one_sided(report: dict, alpha: float = 0.05) -> dict:
    """The quality gate: fail only on a significant accuracy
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
    p.add_argument("--host", required=True, choices=HOSTS)
    p.add_argument("--data", default=None, help="selector data directory (default: data/selector)")
    p.add_argument("--mode", default="cost", help=f"{' | '.join(MODES)} | fixed:<cfg>")
    p.add_argument("--k", type=float, default=K, help="sigma multiple of the rule (default: the frozen value)")
    p.add_argument("--theta", type=float, default=THETA)
    p.add_argument("--host-rel", type=float, default=0.25)
    p.add_argument("--out", default=None, help="default <DLMEVAL_OUT>/selector/<host>/deploy_<model>_<mode>.json")
    p.add_argument("--print", dest="print_only", action="store_true", help="print the choice; write nothing")
    a = p.parse_args(argv)
    if a.mode not in MODES and not a.mode.startswith("fixed:"):
        p.error(f"--mode {a.mode}")
    sp, inputs = load_space(a.model, a.host, a.data, host_rel=a.host_rel)
    dep = deployment(sp, a.mode, inputs, a.k, a.theta)
    pr = dep["prediction"]
    print(f"{a.model} on {a.host}, mode {a.mode}: {dep['label']}  T {pr['T_ms']:.0f} ms vs c0 {pr['T0_ms']:.0f} ms, "
          f"net {pr['net']:+.1%} (sigma {pr['sigma']:.1%}), M {pr['memory']['total_gib'] or float('nan'):.2f} GiB")
    print("config:", dep["dlmeval_config"], " runner:", dep["runner_args"])
    if a.print_only:
        return
    out = pathlib.Path(a.out) if a.out else P.out() / "selector" / a.host / f"deploy_{a.model}_{a.mode.replace(':', '_')}.json"
    if out.exists():
        raise SystemExit(f"configure: {out} exists (results are never overwritten)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dep, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
