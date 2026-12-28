"""The completion matrix: every cell the final evaluation needs, and where each one comes from.

    python -m dlmeval.report.completion --eval <selector eval.json> --out <new dir> [--hosts ws orin m4]

A cell is (experiment, model, preset, config, task or point, metric). The cells are:
  - **headline:** B0, B1, B2, c0, B3 and B4 on each preset, all 7 tasks, ids 0-49 (latency and accuracy);
  - **full-set quality:** the protocol's full-set configurations on its host, all 7 tasks, full sets (accuracy);
  - **every step of configs/runs.toml** (dlmeval.full): ablations, sweeps, ledgers, instrumented runs, repeats;
  - **specialized baselines** (B5c/B5e), one row per preset until their research names the engines.

Each cell gets one status:
  - `complete`: a finished new run covers it (DLMEVAL_OUT, or a preset's pulled copy: dlmeval.paths.out_for);
  - `historical-compatible`: a published run passes the historical reuse rule (below); its path and sha256 are kept;
  - `scheduled`: a configs/runs.toml item will produce it (the item id; and why the published run does not count);
  - `infeasible`: the configuration does not exist for the preset (configs/<model>.toml), with the reason;
  - `pending-research`: the specialized baselines, until their research is done;
  - `unassigned`: none of the above. The check fails while any cell is unassigned.

**The historical reuse rule** (configs/protocol.toml [historical_reuse]), as checked from a published run's records:
  1. request set: the run covers the cell's documents (ids 0-49, or the full set), its prompts equal the reference
     prompts of the same model and task (ws B0) on every common id, and its lm-eval task ran with the protocol's
     few-shot count on a pinned dataset;
  2. executable: TVM: the artifact the run loaded has the configuration's artifact name and the pinned TVM commit
     (published runs did not record artifact.json's sha256; the artifact name encodes its build flags). HF and
     torch.compile: the pinned model revision, torch and transformers versions;
  3. runtime configuration: the runner arguments the run recorded (guesses, fold, input reuse, graph set,
     torch.compile mode, generation budget) equal the configuration's;
  4. runner equivalence on that host: a new run of the same runner kind (HF, torch.compile, bare TVM) for that model
     gave responses identical to its published counterpart on every common id (at least 10).

**Repeats** (protocol [repeats]): from the selector evaluation, a (host, model) whose B4 choice beat c0, or the
next-best gate-passing measured cell, by less than the protocol's margin on the calibration tasks needs B4 and that
cell repeated; those cells are listed and scheduled under the repeats item.

Writes completion.json, completion.md and provenance.json; exits 1 while a cell is unassigned.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from dlmeval import configs, full, paths, protocol, steps
from dlmeval.port import get as get_port
from dlmeval.report import prov
from dlmeval.report import runs as R
from dlmeval.report.accuracy import instrumented, repeated, task_dir

HOSTS = ("ws", "orin", "m4")
HEADLINE = ("B0", "B1", "B2", "c0", "B3", "B4")
BARE_KINDS = {"bare"}


# --- pins ------------------------------------------------------------------------------------------------------------
def _pin() -> dict:
    out = {}
    for line in (paths.REPO / "patches" / "PIN").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _requirement(name: str) -> str | None:
    for f in sorted((paths.REPO / "env").glob("requirements*.txt")):
        for line in f.read_text().splitlines():
            m = re.match(rf"{re.escape(name)}==([^\s;#]+)", line.strip())
            if m:
                return m.group(1)
    return None


# --- run records -----------------------------------------------------------------------------------------------------
def _requests(run: Path) -> dict[int, dict]:
    return R.requests(run)


def _summary(run: Path) -> dict:
    p = run / "lm_eval_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _results(run: Path) -> dict:
    hits = sorted((run / "lm_eval_results.json").glob("**/results_*.json"))
    return json.loads(hits[-1].read_text(encoding="utf-8")) if hits else {}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def runner_kind(cfg) -> str:
    if cfg.backend != "hf":
        return "bare"
    return "compile" if "compile=" in cfg.args and "compile=off" not in cfg.args else "hf"


def _args(cfg) -> dict:
    return dict(a.split("=", 1) for a in cfg.args.split(",") if "=" in a)


def _bool(v) -> bool:
    return str(v).lower() in ("1", "true", "yes")


def new_run(model: str, preset: str, config: str, task: str, need) -> Path | None:
    """A finished, uninstrumented new run of the cell covering at least `need` documents (None: the full set)."""
    root = paths.out_for(preset) / model / preset / config
    if not root.is_dir():
        return None
    r = task_dir(root, task)
    if r is None or instrumented(r):
        return None
    docs = R.documents(r)
    return r if docs >= (float("inf") if need is None else need) else None


def historical(model: str, preset: str, config: str, task: str) -> Path | None:
    for root in R.historical_roots(model, preset, config):
        if root.is_dir() and (r := task_dir(root, task)) is not None:
            return r
    return None


# --- runner equivalence ----------------------------------------------------------------------------------------------
def _same(a: dict, b: dict, ids) -> bool:
    return all(a[i]["response"] == b[i]["response"] and a[i]["generated_tokens"] == b[i]["generated_tokens"]
               for i in ids)


class Equivalence:
    """Per (preset, model, runner kind): has a new run matched its published counterpart (>= 10 common ids)?"""

    def __init__(self):
        self._cache: dict = {}

    def check(self, model: str, preset: str, kind: str) -> dict:
        key = (model, preset, kind)
        if key not in self._cache:
            self._cache[key] = self._find(model, preset, kind)
        return self._cache[key]

    def _find(self, model: str, preset: str, kind: str) -> dict:
        tried = []
        for config in HEADLINE:
            cfg = configs.resolve(model, preset, config)
            if cfg is None or runner_kind(cfg) != kind:
                continue
            root = paths.out_for(preset) / model / preset / config
            for run in sorted(root.glob("*.*.*.*.*.*"), reverse=True) if root.is_dir() else []:
                if not (run / "done.json").is_file() or instrumented(run) or repeated(run) or not (run / "lm_eval_requests.jsonl").is_file():
                    continue
                task = run.name.split(".")[3].rsplit("_", 1)[0]
                ref = historical(model, preset, config, task)
                if ref is None:
                    continue
                a, b = _requests(run), _requests(ref)
                ids = sorted(set(a) & set(b))
                ok = len(ids) >= 10 and _same(a, b, ids)
                rec = {"pass": ok, "config": config, "run": paths.rel(run), "reference": paths.rel(ref),
                       "compared": len(ids)}
                if ok:
                    return rec
                tried.append(rec)
        return {"pass": False, "tried": tried, "reason": f"no new {kind} run on {preset} matches its published run"}


# --- the reuse rule --------------------------------------------------------------------------------------------------
class Reuse:
    def __init__(self, eq: Equivalence):
        self.eq = eq
        self.pin = _pin()
        self.torch = _requirement("torch")
        self.transformers = _requirement("transformers")
        self.fewshot = protocol.load()["request_set"]["fewshot"]
        self.pins = protocol.dataset_revisions()
        self._ref: dict = {}

    def reference(self, model: str, task: str) -> dict[int, dict] | None:
        if (model, task) not in self._ref:
            r = historical(model, "ws", "B0", task)
            self._ref[(model, task)] = _requests(r) if r is not None else None
        return self._ref[(model, task)]

    def check(self, model: str, preset: str, config: str, task: str, need) -> dict:
        cfg = configs.resolve(model, preset, config)
        run = historical(model, preset, config, task)
        if run is None:
            return {"ok": False, "reasons": ["no published run"]}
        reasons: list[str] = []
        reqs = _requests(run)
        # 1. request set
        if need is None:
            if R.documents(run) != float("inf"):
                reasons.append(f"covers {len(reqs)} documents, not the full set")
        elif not set(range(need)) <= set(reqs):
            reasons.append(f"covers {len(set(range(need)) & set(reqs))} of ids 0-{need - 1}")
        ref = self.reference(model, task)
        if ref is None:
            reasons.append("no reference prompts (ws B0)")
        else:
            common = sorted(set(ref) & set(reqs))
            bad = [i for i in common if ref[i]["prompt"] != reqs[i]["prompt"]]
            if bad:
                reasons.append(f"prompts differ from the reference on {len(bad)} ids (first {bad[0]})")
        res = _results(run)
        nshot = list((res.get("n-shot") or {}).values())
        want = self.fewshot.get(task, self.fewshot["default"])
        if nshot and nshot[0] != want:
            reasons.append(f"{nshot[0]}-shot, the protocol has {want}")
        ds = [c.get("dataset_path") for c in (res.get("configs") or {}).values()]
        if ds and ds[0] not in self.pins:
            reasons.append(f"dataset {ds[0]} is not pinned")
        # 2. executable, 3. runtime configuration
        s = _summary(run)
        gen = s.get("generation_config") or {}
        args = _args(cfg)
        if cfg.backend == "bare":
            art = Path(str(s.get("artifact_dir") or "")).name
            if art != cfg.build.artifact:
                reasons.append(f"artifact {art or '?'}, the configuration has {cfg.build.artifact}")
            tvm = (s.get("artifact") or {}).get("tvm_commit") or ""
            if not tvm or not self.pin.get("tvm_head", "").startswith(tvm):
                reasons.append(f"TVM {tvm or '?'}, not the pinned {self.pin.get('tvm_head', '?')[:12]}")
            bare = s.get("bare") or {}
            if _bool(bare.get("reuse_inputs")) != _bool(args.get("reuse_inputs", False)):
                reasons.append(f"reuse_inputs {bare.get('reuse_inputs')}, the configuration has {args.get('reuse_inputs', False)}")
            if "graph_kinds" in args:
                want_g = [] if args["graph_kinds"] == "none" else sorted(args["graph_kinds"].split("+"))
                have_g = sorted(((bare.get("cuda_graph") or {}).get("kinds")) or [])
                if have_g != want_g:
                    reasons.append(f"graph set {have_g}, the configuration has {want_g}")
        else:
            port = get_port(model)
            if s.get("hf_revision") != port.hf_revision:
                reasons.append(f"model revision {s.get('hf_revision')}, pinned {port.hf_revision}")
            for name, want_v in (("torch", self.torch), ("transformers", self.transformers)):
                have = str(s.get(name) or "").split("+")[0]
                if want_v and have != want_v:
                    reasons.append(f"{name} {have or '?'}, pinned {want_v}")
            comp = (s.get("compile") or {}).get("name", "off")
            if comp != args.get("compile", "off"):
                reasons.append(f"torch.compile {comp}, the configuration has {args.get('compile', 'off')}")
        if "guesses" in gen and int(gen["guesses"]) != int(args.get("guesses", 0)):
            reasons.append(f"guesses {gen['guesses']}, the configuration has {args.get('guesses', 0)}")
        if "merge_commit" in gen and _bool(gen["merge_commit"]) != _bool(args.get("merge_commit", False)):
            reasons.append(f"fold {gen['merge_commit']}, the configuration has {args.get('merge_commit', False)}")
        budget = protocol.load()["request_set"]["max_new_tokens"]
        if gen.get("max_new_tokens") not in (None, budget):
            reasons.append(f"budget {gen['max_new_tokens']}, the protocol has {budget}")
        # 4. runner equivalence on the host
        eq = self.eq.check(model, preset, runner_kind(cfg))
        other = list(reasons)
        if not eq["pass"]:
            reasons.append(eq["reason"] if "reason" in eq else "runner equivalence failed")
        out = {"ok": not reasons, "run": paths.rel(run), "reasons": reasons,
               "equivalence_only": bool(reasons) and not other}
        if not reasons:
            out["sha256"] = _sha(run / "lm_eval_requests.jsonl")
            out["equivalence"] = {k: eq[k] for k in ("config", "run", "reference", "compared")}
        return out


# --- cells -----------------------------------------------------------------------------------------------------------
def _cell(experiment, model, preset, config, point, metric, **kw) -> dict:
    return {"experiment": experiment, "model": model, "preset": preset, "config": config, "point": point,
            "metric": metric, **kw}


def _scheduler(hosts) -> dict:
    """(model, preset, config, task, n) -> runs.toml item id, for the suite items."""
    out = {}
    for it in full.items():
        if it["kind"] != "suite":
            continue
        tasks = protocol.load()["request_set"]["tasks"] if it.get("tasks") == "all" else it["tasks"]
        for p in it["hosts"]:
            if p not in hosts:
                continue
            for m in it.get("models", configs.MODELS):
                for c in full.item_configs(it, p, m):
                    for t in tasks:
                        out.setdefault((m, p, c, t, it.get("n")), it["id"])
    return out


def headline_cells(hosts, reuse: Reuse, sched: dict) -> list[dict]:
    pro = protocol.load()
    tasks, n = pro["request_set"]["tasks"], pro["request_set"]["common_ids"][1] + 1
    fq = pro["full_set_quality"]
    rows = []
    groups = [("headline", c, None if False else n, "latency+accuracy", hosts) for c in HEADLINE]
    groups += [("full-set quality", c, None, "accuracy", [fq["host"]]) for c in fq["configs"]]
    for exp, config, need, metric, hs in groups:
        for p in hs:
            if p not in hosts:
                continue
            for m in configs.MODELS:
                if config not in configs.names(m, p):
                    for t in tasks:
                        rows.append(_cell(exp, m, p, config, t, metric, status="infeasible",
                                          detail=f"{config} is not defined for {p} (configs/{m}.toml)"))
                    continue
                for t in tasks:
                    rows.append(_status(exp, m, p, config, t, need, metric, reuse, sched))
    return rows


def _status(exp, m, p, config, t, need, metric, reuse: Reuse, sched: dict) -> dict:
    if (r := new_run(m, p, config, t, need)) is not None:
        return _cell(exp, m, p, config, t, metric, status="complete", run=paths.rel(r),
                     sha256=_sha(r / "lm_eval_requests.jsonl"))
    chk = reuse.check(m, p, config, t, need)
    if chk["ok"]:
        return _cell(exp, m, p, config, t, metric, status="historical-compatible",
                     **{k: v for k, v in chk.items() if k not in ("ok", "equivalence_only", "reasons")})
    item = sched.get((m, p, config, t, need))
    fallback = "3b" if need is None and config in ("B0", "B1", "B2") else None  # the full sets again
    if item in (None, fallback) and chk.get("equivalence_only"):
        # everything but the runner gate holds: the cell counts once item 0 (the gate) passes for this runner
        return _cell(exp, m, p, config, t, metric, status="scheduled", item="0", historical=chk.get("run"),
                     detail="counts once the runner equivalence gate (item 0) passes; otherwise "
                            + (f"item {fallback}" if fallback else "new runs"), reuse_failed=chk["reasons"])
    item = item or fallback
    if item is not None:
        return _cell(exp, m, p, config, t, metric, status="scheduled", item=item, reuse_failed=chk["reasons"],
                     historical=chk.get("run"))
    return _cell(exp, m, p, config, t, metric, status="unassigned", reuse_failed=chk["reasons"],
                 historical=chk.get("run"))


def exported(preset: str) -> set[str]:
    """Artifacts whose export the preset's stage log records as successful (stage `build`, rc 0). A build removed after
    the items that use it (disk) is still done: its step is pending again only for 07_full, which must export it anew
    before a later item can run on it."""
    f = paths.out_for(preset) / "stages" / f"{preset}.jsonl"
    names = set()
    for line in (f.read_text(encoding="utf-8").splitlines() if f.is_file() else []):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        cmd = r.get("cmd") or []
        if r.get("stage") == "build" and r.get("rc") == 0 and "--name" in cmd[:-1]:
            names.add(cmd[cmd.index("--name") + 1])
    return names


def item_cells(hosts) -> list[dict]:
    """Every step of configs/runs.toml (except the conditional items, which the matrix assigns itself)."""
    rows = []
    for it in full.items():
        if it.get("when"):
            continue
        for p in it["hosts"]:
            if p not in hosts:
                continue
            made = exported(p)
            for s in full.expand(it, p):
                removed = not s.done and s.kind == "build" and s.out is not None and s.out.name in made
                done = s.done or removed
                rows.append({"experiment": f"[{it['id']}] {it['title']}", "model": None, "preset": p, "config": None,
                             "point": s.label, "metric": it["kind"], "status": "complete" if done else "scheduled",
                             "item": it["id"], **({"run": paths.rel(s.out)} if done and s.out else {}),
                             **({"detail": "exported (stage log), removed after use"} if removed else {}),
                             **({"detail": f"recorded limit, not rerun ({s.note})"}
                                if s.kind == "suite" and s.note.startswith("limit") else {}),
                             **({"needs": it["needs"]} if it.get("needs") else {})})
    return rows


BUILD_TAG = {"twin": "tw", "ng": "ng", "plain": "pl"}


def grid_name(model: str, label: str) -> str:
    """The grid configuration (configs/<model>.toml) of a selector label `fold=F d=D G=<set> build=<b>`."""
    f = dict(x.split("=", 1) for x in label.split())
    b = BUILD_TAG[f["build"]]
    suffix = ("_none" if f["G"] == "-" else "_" + f["G"].replace("+", "-")) if b == "tw" else ""
    return f"grid_{'nofold_' if model == 'sdar' and f['fold'] == '0' else ''}{b}_d{f['d']}{suffix}"


def repeats(ev: dict, hosts) -> list[dict]:
    """The B4 cells decided by less than the margin, with the cell each was compared with (calibration tasks)."""
    margin = protocol.load()["repeats"]["margin"]
    out = []
    for pr in ev.get("pairs", []):
        if pr["host"] not in hosts:
            continue
        cfg, b4, c0 = pr["configs"], pr["choices"]["cost"], pr["c0"]
        t = {k: v["splits"]["calibration"]["T_ms"] for k, v in cfg.items()}
        others = [k for k, v in cfg.items() if k != b4 and v["gate_pass"]]
        nxt = min(others, key=lambda k: t[k]) if others else None
        for role, alt in (("c0", c0), ("next-best", nxt)):
            if alt is None or alt == b4:
                continue
            m = t[alt] / t[b4] - 1
            out.append({"host": pr["host"], "model": pr["model"], "b4": b4, "compared": role, "cell": alt,
                        "cell_config": grid_name(pr["model"], alt), "margin": m, "repeat": abs(m) < margin})
    return out


def specialized(hosts) -> list[dict]:
    return [_cell("specialized baselines (B5c / B5e)", None, p, "B5*", "engines named by the research", "latency+accuracy",
                  status="pending-research", detail="the specialized-engine research (docs/specialized_baselines.md)")
            for p in hosts]


REPEAT_ITEM = "13"  # configs/runs.toml: the protocol's repeats (5r is a drift repeat inside one session, not this)


def repeat_item() -> dict | None:
    """The runs.toml item that runs the protocol's repeats."""
    return next((it for it in full.items() if it["id"] == REPEAT_ITEM), None)


def repeat_cells(reps: list[dict], hosts) -> list[dict]:
    """One row per repeat cell (B4 and the cell it was compared with): complete once the repeat item's runs of it are
    done. A cell the item does not list, or a cell it lists that is no repeat, is unassigned."""
    it, rows, seen = repeat_item(), [], set()
    point = "gsm8k+humaneval ids 0-49"
    for r in reps:
        if not r["repeat"]:
            continue
        for cell, why in (("B4", f"B4 ({r['b4']}) was decided by {r['margin']:+.1%}"),
                          (r["cell_config"], f"compared with B4 as {r['compared']}: {r['margin']:+.1%}")):
            key = (r["host"], r["model"], cell)
            if key in seen:
                continue
            seen.add(key)
            if cell not in configs.names(r["model"], r["host"]):
                rows.append(_cell("repeats", r["model"], r["host"], cell, point, "latency", status="unassigned",
                                  reuse_failed=[f"{cell} is not a configuration of {r['host']}"]))
                continue
            if it is None or cell not in full.item_configs(it, r["host"], r["model"]):
                rows.append(_cell("repeats", r["model"], r["host"], cell, point, "latency", status="unassigned",
                                  reuse_failed=["configs/runs.toml's repeat item does not list this cell"]))
                continue
            sts = steps.suite(r["model"], r["host"], cell, it["tasks"], it.get("n"), it.get("args", ""), it["repeat"])
            done = all(s.done for s in sts)
            rows.append(_cell("repeats", r["model"], r["host"], cell, point, "latency",
                              status="complete" if done else "scheduled", item=it["id"], detail=why,
                              **({"run": paths.rel(sts[0].out)} if done else {})))
    for p in (it["hosts"] if it else []):
        if p not in hosts:
            continue
        for m in configs.MODELS:
            for cell in full.item_configs(it, p, m):
                if (p, m, cell) not in seen:
                    rows.append(_cell("repeats", m, p, cell, point, "latency", status="unassigned",
                                      reuse_failed=["listed by configs/runs.toml's repeat item, but no repeat"]))
    return rows


def build(ev: dict, hosts) -> dict:
    eq = Equivalence()
    reuse = Reuse(eq)
    sched = _scheduler(hosts)
    rows = headline_cells(hosts, reuse, sched) + item_cells(hosts) + specialized(hosts)
    reps = repeats(ev, hosts)
    rows += repeat_cells(reps, hosts)
    equiv = [{"preset": p, "model": m, "kind": k, **eq.check(m, p, k)} for p in hosts for m in configs.MODELS
             for k in ("hf", "compile", "bare")]
    counts = Counter(r["status"] for r in rows)
    h = paths.history()
    return {"rows": rows, "repeats": reps, "equivalence": equiv, "counts": dict(counts),
            "history": str(h) if h else None, "pass": counts.get("unassigned", 0) == 0}


# --- output ----------------------------------------------------------------------------------------------------------
def render(rep: dict) -> str:
    out = ["# Completion matrix", "", f"Protocol {protocol.load()['meta']['version']}. "
           f"**{'PASS' if rep['pass'] else 'FAIL'}**: {rep['counts'].get('unassigned', 0)} unassigned cells.", "",
           *([f"Published runs: `{rep['history']}`.", ""] if rep.get("history") else
             ["**DLMEVAL_HISTORY is not set: no published run can count.**", ""]),
           "| status | cells |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in sorted(rep["counts"].items())]
    out += ["", "## By experiment, preset and status", "", "| experiment | preset | status | cells |", "|---|---|---|---|"]
    c = Counter((r["experiment"], r["preset"], r["status"]) for r in rep["rows"])
    out += [f"| {e} | {p} | {s} | {n} |" for (e, p, s), n in sorted(c.items(), key=lambda x: (x[0][0], x[0][1], x[0][2]))]
    out += ["", "## Runner equivalence (new run vs published run)", "", "| preset | model | runner | pass | evidence |",
            "|---|---|---|---|---|"]
    for e in rep["equivalence"]:
        ev = f"{e['config']}: {e['compared']} ids, {e['run']}" if e["pass"] else e.get("reason", "")
        out.append(f"| {e['preset']} | {e['model']} | {e['kind']} | {'yes' if e['pass'] else 'no'} | {ev} |")
    out += ["", "## Repeats (B4 decided by less than the margin)", "", "| host | model | B4 | vs | cell | margin | repeat |",
            "|---|---|---|---|---|---|---|"]
    out += [f"| {r['host']} | {r['model']} | {r['b4']} | {r['compared']} | `{r['cell_config']}` | {r['margin']:+.1%} | "
            f"{'yes' if r['repeat'] else 'no'} |" for r in rep["repeats"]]
    reasons = Counter((r["preset"], r["config"], why) for r in rep["rows"] if r["status"] in ("scheduled", "unassigned")
                      for why in r.get("reuse_failed", []))
    if reasons:
        out += ["", "## Why published runs do not count (headline and full-set cells)", "", "| preset | config | reason | cells |",
                "|---|---|---|---|"]
        out += [f"| {p} | {c} | {w} | {n} |" for (p, c, w), n in sorted(reasons.items(), key=lambda x: (x[0][0], x[0][1], -x[1]))]
    un = [r for r in rep["rows"] if r["status"] == "unassigned"]
    if un:
        out += ["", "## Unassigned", "", "| experiment | preset | model | config | point | why |", "|---|---|---|---|---|---|"]
        out += [f"| {r['experiment']} | {r['preset']} | {r['model']} | {r['config']} | {r['point']} | "
                f"{'; '.join(r.get('reuse_failed', []))} |" for r in un]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", required=True, help="the selector evaluation's eval.json (dlmeval.select.evaluate)")
    p.add_argument("--hosts", nargs="+", default=list(HOSTS))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    ev = json.loads(Path(a.eval).read_text(encoding="utf-8"))
    rep = build(ev, tuple(a.hosts))
    out = prov.new_dir(Path(a.out))
    (out / "completion.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "completion.md").write_text(render(rep), encoding="utf-8")
    inputs = [Path(a.eval), paths.REPO / "configs" / "runs.toml", paths.REPO / "configs" / "protocol.toml"]
    prov.write(out, "dlmeval.report.completion", inputs, protocol_sha256=protocol_sha())
    print(render(rep))
    return 0 if rep["pass"] else 1


def protocol_sha() -> str | None:
    from dlmeval import manifest  # noqa: PLC0415

    return manifest.protocol_sha256()


if __name__ == "__main__":
    raise SystemExit(main())
