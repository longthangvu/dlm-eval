"""The final evaluation's missing runs for one preset (configs/runs.toml; docs/07_full_runs.md).

    python -m dlmeval.full <preset> --dry-run            # what is done, what is left, what each item pairs with
    python -m dlmeval.full <preset> [--item ID]...       # run, in the file's order (on the preset's machine)
    python -m dlmeval.full <preset> --model M [--item ID]...   # only model M's steps (a device's disk: one model's
                                                              # builds at a time)

Each item expands into dlmeval.steps steps. A finished step is skipped, so the same command resumes. Items with
`needs` (a later phase) are listed and refused; items with `when` (a condition decided elsewhere) are listed and run
only when named with --item. A failed step is reported and the next one runs; the exit code is 1 if any failed.
"""

from __future__ import annotations

import argparse
import functools
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (JetPack 6)
    import tomli as tomllib

from dlmeval import configs, paths, presets, steps
from dlmeval.report import runs as R


@functools.cache
def items() -> list[dict]:
    return tomllib.loads((paths.REPO / "configs" / "runs.toml").read_text(encoding="utf-8"))["run"]


def _applies(model: str, preset: str, config: str) -> bool:
    return config.partition("@")[0] in configs.names(model, preset)


def _executable(model: str, preset: str, config: str, extra_args: str) -> tuple:
    c = configs.resolve(model, preset, config)
    args = frozenset(a for a in f"{c.args},{extra_args}".split(",") if a)
    return (c.backend, c.build.artifact if c.build else None, args)


def _per_preset(v, preset: str):
    return v.get(preset, []) if isinstance(v, dict) else v


def item_configs(item: dict, preset: str, model: str) -> list[str]:
    """The configurations an item runs for one model on one preset: a list (every model, where it applies), or a table
    per preset and model (item 13's repeat cells)."""
    c = item.get("configs", [])
    if isinstance(c, dict):
        return list(c.get(preset, {}).get(model, []))
    return [x for x in c if _applies(model, preset, x)]


def expand(item: dict, preset: str, only=()) -> list[steps.Step]:
    """The steps of one item on `preset` (none if the item doesn't run there); `only`: these models only."""
    if preset not in item["hosts"]:
        return []
    kind, models = item["kind"], [m for m in item.get("models", list(configs.MODELS)) if not only or m in only]
    n, args = item.get("n"), item.get("args", "")
    out: list[steps.Step] = []
    for m in models:
        cfgs = item_configs(item, preset, m)
        if kind == "suite":
            tasks = steps.SUITE_TASKS if item.get("tasks") == "all" else item["tasks"]
            for c in cfgs:
                out += steps.suite(m, preset, c, tasks, n, args, item.get("repeat", 0))
        elif kind == "profile":
            seen: dict = {}
            for c in cfgs:  # a configuration that is the same executable as an earlier one is profiled once
                key = _executable(m, preset, c, args)
                if key in seen:
                    out.append(steps.Step("profile", f"profile {m} {c}", [], None, True,
                                          note=f"the same executable as {seen[key]}: its profile stands for both"))
                    continue
                seen[key] = c
                out.append(steps.profile(m, preset, c, n or 10, item.get("tokens", 256), args=args, as_=item.get("as")))
        elif kind == "sweep":
            out += [steps.sweep(m, preset, c, item["axis"], v, n or 5) for c in cfgs for v in item["values"]]
        elif kind == "build":
            have = configs.builds(m, preset)
            out += [steps.build(m, preset, k) for k in _per_preset(item["builds"], preset) if k in have]
        elif kind == "retime":
            out += [steps.build(m, preset, k, retime=True) for k in configs.builds(m, preset)]
        elif kind == "kind_bench":
            have = configs.builds(m, preset)
            keys = _per_preset(item.get("builds", []), preset) or \
                [configs.resolve(m, preset, c).build.key for c in cfgs if configs.resolve(m, preset, c).build]
            out += [steps.kind_bench(m, preset, k) for k in dict.fromkeys(keys) if k in have]
        elif kind == "hostcount":
            out.append(steps.hostcount(m, preset, "current"))
        elif kind == "e34_hostcount":
            out += [steps.hostcount(m, preset, r) for r in ("round1", "round0")]
        elif kind == "log":
            out += [steps.log(m, preset, t, n or 50, item.get("tokens", 2048)) for t in item["tasks"]]
        elif kind == "cold":
            out.append(steps.cold(m, preset))
        elif kind == "microbench":
            pass
        else:
            raise SystemExit(f"configs/runs.toml item {item['id']}: unknown kind {kind!r}")
    if kind == "microbench" and models:  # one output for all the item's models: --model does not split it
        out.append(steps.microbench(preset, item.get("models", list(configs.MODELS))))
    return out


def pairs(item: dict, preset: str) -> list[str]:
    """The existing runs an item is compared with: per model and configuration, the tasks found and where."""
    lines = []
    models = item.get("models", list(configs.MODELS))
    if item["kind"] == "log":
        h = paths.history()
        for m in models:
            found = sorted(p.name for p in (h / "loop" / m).glob("*_2048") if (p / "meta.json").is_file()) if h else []
            lines.append(f"pairs {m} HF-eager logs at 2048: {', '.join(found) or 'none'}"
                         + (f" ({paths.rel(h / 'loop' / m)})" if found else ""))
        return lines
    want = item.get("pairs", [])
    tasks = steps.SUITE_TASKS if item.get("tasks") == "all" else tuple(item.get("tasks", ()))
    for m in models:
        for c in item_configs(item, preset, m) if "self" in want else []:
            lines.append(_pair_line(m, preset, c.partition("@")[0], tasks, item.get("n")))
        for c in (x for x in want if x != "self"):
            if _applies(m, preset, c):
                lines.append(_pair_line(m, preset, c, tasks, item.get("n")))
    return lines


def _pair_line(model: str, preset: str, config: str, tasks, n) -> str:
    found = R.task_runs(model, preset, config, tasks)
    roots = sorted({paths.rel(p.parent) for p in found.values()})
    return (f"pairs {model} {config}: {len(found)}/{len(tasks)} tasks"
            + (f" ({'; '.join(roots)})" if roots else "") + ("" if n else " [full sets wanted]"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("preset")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--item", action="append", default=[], help="only these items (configs/runs.toml ids)")
    p.add_argument("--verbose", action="store_true", help="--dry-run: print each step's commands")
    p.add_argument("--model", action="append", default=[], choices=configs.MODELS, help="only these models")
    a = p.parse_args(argv)
    presets.get(a.preset)
    if not a.dry_run and a.preset != presets.current():
        raise SystemExit(f"runs execute on the preset's machine (this is {presets.current()})")
    known = {it["id"] for it in items()}
    if bad := set(a.item) - known:
        raise SystemExit(f"unknown items {sorted(bad)}; configs/runs.toml has {sorted(known)}")
    failed, total, left = [], 0, 0
    listed: dict = {}  # (label, output) -> the item that listed the step first (4k and 6k share a kind_bench step)
    for it in items():
        if a.preset not in it["hosts"] or (a.item and it["id"] not in a.item):
            continue
        sts = expand(it, a.preset, a.model)
        if not sts:
            continue
        flag = (f" [needs {it['needs']}]" if it.get("needs") else "") + (f" [when {it['when']}]" if it.get("when") else "")
        print(f"\n[{it['id']}] {it['title']} ({it['kind']}, {len(sts)} steps){flag}", flush=True)
        if a.dry_run:
            for line in pairs(it, a.preset):
                print("   ", line)
        hold = bool(it.get("needs")) or (bool(it.get("when")) and it["id"] not in a.item)
        for s in sts:
            if (s.label, s.out) in listed:
                print(f"[steps] {s.label}: listed under item {listed[s.label, s.out]}")
                continue
            listed[s.label, s.out] = it["id"]
            total += 1
            if hold and not a.dry_run:
                left += not s.done
                print(f"[steps] {s.label}: held ({'needs ' + it['needs'] if it.get('needs') else 'conditional'})")
                continue
            rc = steps.run(s, dry_run=a.dry_run, show=a.verbose)
            if rc:
                failed.append(f"{it['id']}: {s.label}")
            left += not s.done and (a.dry_run or rc != 0)  # a step that ran without error is done now
    print(f"\n[full] {a.preset}: {total} steps, {total - left} done, {left} left" + (" (dry run)" if a.dry_run else ""))
    if failed:
        print("[full] FAILED:\n  " + "\n  ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
