"""Compile cost of a host's artifacts.

    python -m dlmeval.select.compile_cost --host ws \
        artifacts/<a>[:logs/costmodel/p2_export_<name>.time] ... --out results/costmodel/ws/compile.json

Per artifact, from its `artifact.json` and files: the build's compile seconds (TVM build of the tuned
module), the tuning metadata (tasks, the new tasks of a --reuse-selected row and whether their selection
was reused, the tune report's seconds: the database's, not necessarily this export's), the pipeline,
graph twins, `model.so` and `params.npz` bytes. With a GNU `time -v` file after `:`, the export's wall
seconds and peak RSS. Twin / no-graph variants list `variant_of`, the artifact they vary (same suffix
without `_tw` / `_ng`), when it is among the inputs, with the wall and `.so` ratios against it.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re


def _time_file(path: pathlib.Path) -> dict:
    """GNU time -v: wall seconds, peak RSS GiB, exit status."""
    text = path.read_text(encoding="utf-8")
    out: dict = {}
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", text)
    if m:
        secs = 0.0
        for part in m.group(1).split(":"):
            secs = secs * 60 + float(part)
        out["wall_s"] = round(secs, 1)
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    if m:
        out["peak_rss_gib"] = round(int(m.group(1)) / 2**20, 2)
    m = re.search(r"Exit status: (\d+)", text)
    if m:
        out["exit"] = int(m.group(1))
    return out


def entry(art: pathlib.Path, time_path: pathlib.Path | None = None) -> dict:
    meta = json.loads((art / "artifact.json").read_text(encoding="utf-8"))
    tune = meta.get("tune") or {}
    if isinstance(tune, str):
        tune = {"raw": tune}
    graph = meta.get("cuda_graph") or {}
    e = {
        "artifact": art.name, "model": meta.get("model"), "pipeline": meta.get("pipeline"),
        "adaptations": meta.get("adaptations", []),
        "graph": ("twins" if graph.get("twins") else "marked") if graph else "none",
        "graph_kinds": graph.get("kinds", []), "kv_cap": graph.get("kv_cap"),
        "compile_s": meta.get("compile_seconds"),
        "lift_params_s": (meta.get("lift_params") or {}).get("seconds"),
        "tasks_static": tune.get("tasks_static"), "tasks_dynamic": tune.get("tasks_dynamic"),
        "new_tasks": len(tune.get("new_tasks", [])), "reused_row_selection": bool(tune.get("reused_row_selection")),
        "applied_db": tune.get("applied_db"), "db_tune_s": tune.get("tune_seconds"),
        "so_bytes": (art / "model.so").stat().st_size if (art / "model.so").exists() else None,
        "params_bytes": (art / "params.npz").stat().st_size if (art / "params.npz").exists() else None,
        "tvm_commit": meta.get("tvm_commit"), "workspace_commit": meta.get("workspace_commit"),
    }
    if time_path is not None:
        e.update(_time_file(time_path))
    return e


def _base(name: str) -> str | None:
    """The artifact a twin / no-graph variant varies: `..._g3_tw_cap8k` / `..._g3_ng` -> `..._g3_cap8k`."""
    if "_tw_" in name or name.endswith("_tw"):
        return re.sub(r"_tw(?=_|$)", "", name)
    if name.endswith("_ng"):
        return name[:-3] + "_cap8k"
    return None


def collect(specs: list[str]) -> list[dict]:
    out = []
    for s in specs:
        art, _, tf = s.partition(":")
        out.append(entry(pathlib.Path(art), pathlib.Path(tf) if tf else None))
    by = {e["artifact"]: e for e in out}
    for e in out:
        b = by.get(_base(e["artifact"]) or "")
        if b is None:
            continue
        e["variant_of"] = b["artifact"]
        if e.get("so_bytes") and b.get("so_bytes"):
            e["so_ratio"] = round(e["so_bytes"] / b["so_bytes"], 3)
        if e.get("compile_s") and b.get("compile_s"):
            e["compile_ratio"] = round(e["compile_s"] / b["compile_s"], 3)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True)
    p.add_argument("specs", nargs="+", help="artifact dir, optionally :<GNU time -v file>")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    res = {"host": args.host, "artifacts": collect(args.specs)}
    for e in res["artifacts"]:
        print(f"{e['artifact']:60s} graph {e['graph']:6s} compile {e['compile_s']} s  wall {e.get('wall_s')} s  "
              f".so {e['so_bytes']}  ratio {e.get('so_ratio')}")
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
