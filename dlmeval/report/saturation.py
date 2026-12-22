"""Saturation of guessing (E2.1): what wider guessing would buy, from offline replay, without compiling wider variants.

    python -m dlmeval.report.saturation --replay <replay json>... [--hosts ws orin m4] [--no-measured] --out <new dir>

Inputs:
  - replay JSONs written by `python -m dlmeval.select.replay --exact --max-useful --depths 0..6` (one per model, on the
    HF-eager logs of every task). Runs whose counts equal an earlier run's (humaneval and humaneval_plus share their
    prompts) are reported but pooled once.
  - the measured grids (optional): the compiled runs at d = 0..3 with graphs off, per host (`grid_tw_d<d>_none`,
    m4 `grid_pl_d<d>`; SDAR `grid_nofold_*` where it matches the replay). New runs and the historical grids are both
    read (dlmeval.report.runs); a new run of a task wins over a historical one.

Per model, pooled over the distinct runs, by guess depth d:
  - progress G(d) = step forwards / forwards at d (G(0) = 1): the replayed denoising steps one forward covers;
  - request forwards ratio R(d) = all forwards at d / all forwards at d = 0, prefill and commit forwards included;
  - acceptance by guess position: the share of guessing forwards whose first k guesses were all confirmed;
  - the useful cap: the longest confirmed chain any replayed forward reached (`max_useful`). Past it G is flat by
    construction; SDAR's cap of 2 is structural (two-token blocks of guessable states).

The measured overlay is a **different measure** from G: the compiled runs' all-forwards ratio at d against d = 0, over
the requests whose output is identical in both (the equal-output requests; not a random sample), at the runs' own
budget (2048 new tokens) rather than the replay logs'. It is the measured counterpart of R(d), not of G(d).

Writes saturation.json, saturation.md, saturation.png and provenance.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dlmeval import paths
from dlmeval.report import prov
from dlmeval.report import runs as R

HOSTS = ("ws", "orin", "m4")
TASKS = ("gsm8k", "math500", "humaneval", "mbpp", "mbpp_plus", "ifeval")
NICE = {"sdar": "SDAR", "nemotron_diffusion": "Nemotron", "fast_dllm_v2": "Fast-dLLM v2"}
KEYS = {"sdar": ("sdar_nofold", "sdar"), "nemotron_diffusion": ("nemotron_diffusion",),
        "fast_dllm_v2": ("fast_dllm_v2",)}
MEASURED_D = (0, 1, 2, 3)


# --- replay ----------------------------------------------------------------------------------------------------------
def _sig(run: dict) -> tuple:
    return (run["requests"], run["units"], run["step_forwards"], run["all_forwards"],
            tuple(sorted((d, v["forwards"]) for d, v in run["depths"].items())))


def pool(rep: dict) -> dict:
    """One model's replay, pooled over its distinct runs."""
    seen, runs, dup = {}, [], {}
    for r in rep["runs"]:
        s = _sig(r)
        if s in seen:
            dup[r["task"]] = seen[s]
            continue
        seen[s] = r["task"]
        runs.append(r)
    depths = sorted({int(d) for r in runs for d in r["depths"]})
    steps = sum(r["step_forwards"] for r in runs)
    total = sum(r["all_forwards"] for r in runs)
    out = {"model": rep["model"], "fold": rep.get("fold"), "tasks": [r["task"] for r in runs], "duplicates": dup,
           "requests": sum(r["requests"] for r in runs), "step_forwards": steps, "all_forwards": total, "depths": {}}
    for d in depths:
        fw = sum(r["depths"][str(d)]["forwards"] for r in runs)
        acc = [a for r in runs for a in r["depths"][str(d)]["accepted"]]
        out["depths"][d] = {
            "forwards": fw, "G": steps / fw, "R": (total - steps + fw) / total,
            "accepted_by_position": [sum(a >= k for a in acc) / len(acc) if acc else 0.0 for k in range(1, d + 1)],
            "mean_accepted": sum(acc) / len(acc) if acc else 0.0, "guessing_forwards": len(acc),
            "per_task": {r["task"]: {"G": r["step_forwards"] / r["depths"][str(d)]["forwards"],
                                     "R": 1 - r["depths"][str(d)]["saved_of_request"]} for r in runs}}
    mu = [r["max_useful"] for r in runs if r.get("max_useful")]
    out["useful_cap"] = max((m["max_confirmed"] for m in mu), default=None)
    out["useful_cap_by_task"] = {r["task"]: r["max_useful"]["max_confirmed"] for r in runs if r.get("max_useful")}
    out["longest_unit_states"] = max((m["longest_unit_states"] for m in mu), default=None)
    return out


# --- measured overlay ------------------------------------------------------------------------------------------------
def all_forwards(row: dict) -> int | None:
    keys = (row.get("backend_metrics") or {}).get("bare_keys")
    return sum(v["N"] for v in keys.values()) if keys else None


def _rows(run: Path) -> dict:
    out = {}
    with (run / "lm_eval_requests.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            out[int(r["request_id"])] = (r["prompt"], r["response"], all_forwards(r))
    return out


def cell_name(host: str, key: str, d: int) -> str:
    """The graph-off grid cell at d (configs._cell names): twin build with graph set none, or m4's plain build."""
    return "grid_" + ("nofold_" if key.endswith("nofold") else "") + (f"pl_d{d}" if host == "m4" else f"tw_d{d}_none")


def cell_runs(host: str, model: str, key: str, d: int) -> dict[str, Path]:
    return R.task_runs(model, host, cell_name(host, key, d), TASKS)


def measured(host: str, model: str, fold: bool | None, files: list | None = None) -> dict | None:
    """The all-forwards ratio at d against d = 0 on equal-output requests, per task and pooled. The build key matches
    the replay's fold setting where the host ran that grid, else it is the deployed build (recorded). The request files
    read are appended to `files`."""
    for key in sorted(KEYS[model], key=lambda k: (k.endswith("nofold")) != (fold is False)):
        runs = {d: cell_runs(host, model, key, d) for d in MEASURED_D}
        if runs[0] and any(runs[d] for d in MEASURED_D[1:]):
            break
    else:
        return None
    base = {t: _rows(r) for t, r in runs[0].items()}
    out = {"key": key, "fold": not key.endswith("nofold") and model == "sdar", "d": {}}
    for d in MEASURED_D:
        if not runs[d]:
            continue
        per, num, den, n, tot = {}, 0, 0, 0, 0
        for t, r in runs[d].items():
            if t not in base:
                continue
            rows = _rows(r)
            if files is not None:
                files += [r / "lm_eval_requests.jsonl", runs[0][t] / "lm_eval_requests.jsonl"]
            same = [i for i in rows if i in base[t] and rows[i][:2] == base[t][i][:2]
                    and rows[i][2] is not None and base[t][i][2] is not None]
            a, b = sum(rows[i][2] for i in same), sum(base[t][i][2] for i in same)
            per[t] = {"ratio": a / b if b else None, "equal_output": len(same), "requests": len(rows),
                      "run": paths.rel(r), "base_run": paths.rel(runs[0][t])}
            num, den, n, tot = num + a, den + b, n + len(same), tot + len(rows)
        out["d"][d] = {"ratio": num / den if den else None, "equal_output": n, "requests": tot, "per_task": per}
    return out


# --- output ----------------------------------------------------------------------------------------------------------
def build(replays: list[Path], hosts, with_measured: bool) -> tuple[dict, list[Path]]:
    inputs, models = list(replays), []
    for p in replays:
        rep = json.loads(p.read_text(encoding="utf-8"))
        m = pool(rep)
        m["replay"] = paths.rel(p)
        m["measured"] = {}
        if with_measured:
            for h in hosts:
                if (x := measured(h, rep["model"], rep.get("fold"), inputs)) is not None:
                    m["measured"][h] = x
        models.append(m)
    return {"models": models}, inputs


def render(rep: dict) -> str:
    out = ["# Saturation of guessing (offline replay; measured compiled points overlaid)", "",
           "G(d): replayed denoising steps per forward. R(d): all forwards per request at d / at d = 0 (replay). "
           "Measured: the compiled grid's all-forwards ratio on equal-output requests, a different request set and "
           "budget than the replay; the counterpart of R, not of G.", ""]
    for m in rep["models"]:
        hs = list(m["measured"])
        out += [f"## {NICE.get(m['model'], m['model'])}", "",
                f"Replay `{m['replay']}`: {m['requests']} requests over {', '.join(m['tasks'])}"
                + (f" (pooled once: {', '.join(f'{a} = {b}' for a, b in m['duplicates'].items())})" if m["duplicates"]
                   else "") + f"; useful cap d = {m['useful_cap']} (longest confirmed chain).", "",
                "| d | G(d) | R(d) | acceptance by position | " + " | ".join(f"measured {h}" for h in hs) + " |",
                "|---|---|---|---|" + "---|" * len(hs)]
        for d, v in m["depths"].items():
            cells = []
            for h in hs:
                x = m["measured"][h]["d"].get(d)
                cells.append(f"{x['ratio']:.3f} ({x['equal_output']}/{x['requests']})" if x and x["ratio"] else "–")
            acc = " ".join(f"{a:.2f}" for a in v["accepted_by_position"]) or "–"
            cap = " (past cap)" if m["useful_cap"] is not None and d > m["useful_cap"] else ""
            out.append(f"| {d}{cap} | {v['G']:.3f} | {v['R']:.3f} | {acc} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def figure(rep: dict, path: Path) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    C = {"ws": "#257de0", "orin": "#f47230", "m4": "#00b894"}
    N = {"ws": "Workstation", "orin": "Jetson", "m4": "M4"}
    MK = {"ws": "o", "orin": "s", "m4": "D"}
    DX = {"ws": -.15, "orin": 0.0, "m4": .15}  # side by side at each d, so no host hides another
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    ms = rep["models"]
    fig, ax = plt.subplots(2, len(ms), figsize=(3.4 * len(ms), 5.6), squeeze=False, sharey="row")
    lo = min([v["R"] for m in ms for v in m["depths"].values()]
             + [x["ratio"] for m in ms for h in m["measured"].values() for x in h["d"].values() if x["ratio"]])
    for j, m in enumerate(ms):
        ds = sorted(m["depths"])
        a = ax[0][j]
        a.plot(ds, [m["depths"][d]["R"] for d in ds], color=INK2, lw=2, label="replay R(d)")
        for h, x in m["measured"].items():
            pts = [(d, v["ratio"]) for d, v in x["d"].items() if v["ratio"]]
            a.plot([p[0] + DX[h] for p in pts], [p[1] for p in pts], ls="", marker=MK[h], ms=8, color=C[h], mec="white",
                   mew=1.5, label=f"measured {N[h]}")
        if m["useful_cap"] is not None and m["useful_cap"] < ds[-1]:
            a.axvline(m["useful_cap"], color=INK2, lw=1, ls=(0, (4, 3)))
            a.text(m["useful_cap"] + .1, .98, "useful cap", color=INK2, fontsize=8, va="top",
                   transform=a.get_xaxis_transform())
        a.set_title(NICE.get(m["model"], m["model"]), color=INK, fontsize=11)
        a.set_xlabel("guess depth d", color=INK2)
        a.set_ylim(min(lo, 1) - .03, 1.02)
        if j == 0:
            a.set_ylabel("forwards per request vs d = 0", color=INK2)
        b = ax[1][j]
        acc = m["depths"][ds[-1]]["accepted_by_position"]
        b.bar(range(1, len(acc) + 1), acc, width=.6, color=INK2)
        b.set_xlabel(f"guess position (replay, d = {ds[-1]})", color=INK2)
        b.set_ylim(0, .5)
        if j == 0:
            b.set_ylabel("share of guessing forwards\nwith positions 1..k confirmed", color=INK2)
        for x in (a, b):
            x.grid(axis="y", color=GRID, lw=.8)
            x.set_axisbelow(True)
            for s in ("top", "right"):
                x.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                x.spines[s].set_color(GRID)
            x.tick_params(colors=INK2, labelsize=8)
    h, lab = [], []
    for row in ax[0]:
        for hh, ll in zip(*row.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=8, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replay", nargs="+", required=True, type=Path)
    p.add_argument("--hosts", nargs="+", default=list(HOSTS))
    p.add_argument("--no-measured", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    rep, inputs = build(a.replay, a.hosts, not a.no_measured)
    out = prov.new_dir(a.out)
    (out / "saturation.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "saturation.md").write_text(render(rep), encoding="utf-8")
    figure(rep, out / "saturation.png")
    prov.write(out, "dlmeval.report.saturation", inputs, outputs=["saturation.json", "saturation.md", "saturation.png"])
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
