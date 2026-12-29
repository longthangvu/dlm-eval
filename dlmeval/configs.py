"""Configurations: configs/<model>.toml resolved for a preset.

    python -m dlmeval.configs sdar --preset ws              # every configuration that applies on ws
    python -m dlmeval.configs sdar --preset ws B4           # one, resolved

A configuration is what one run executes: the HF reference (B0), torch.compile (B1), or a bare-TVM
build with runner arguments (B2, c0, B3, B4, the ablations and the grid cells `grid_*`).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import shlex
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (JetPack 6)
    import tomli as tomllib

from dlmeval import paths, presets

MODELS = ("sdar", "nemotron_diffusion", "fast_dllm_v2")


@functools.cache
def load(model: str) -> dict:
    return tomllib.loads((paths.REPO / "configs" / f"{model}.toml").read_text(encoding="utf-8"))


@dataclasses.dataclass(frozen=True)
class Build:
    key: str
    artifact: str
    export: tuple[str, ...]
    historical: bool

    def export_cmd(self, model: str) -> list[str]:
        return ["python", "-m", "dlmeval.build.export", model, "--name", self.artifact, *self.export]


@dataclasses.dataclass(frozen=True)
class Config:
    model: str
    preset: str
    name: str
    backend: str  # hf | bare
    args: str  # runner args, comma-separated (lm-eval model_args)
    device: str
    build: Build | None = None
    inductor: bool = False
    note: str = ""

    def args_dict(self) -> dict[str, str]:
        return dict(kv.split("=", 1) for kv in self.args.split(",") if kv)


def builds(model: str, preset: str) -> dict[str, Build]:
    raw = load(model).get("builds", {}).get(preset, {})
    return {k: Build(k, b["artifact"], tuple(shlex.split(b["export"])), bool(b.get("historical"))) for k, b in raw.items()}


def _cell(model: str, preset: str, cell: str) -> tuple[str, str, str]:
    """A grid cell (build:d:graph set, optionally nofold:) -> (config name, build key, runner args)."""
    nofold = cell.startswith("nofold:")
    kind, d, g = cell.removeprefix("nofold:").split(":")
    fold = model == "sdar" and not nofold
    name = "grid_" + ("nofold_" if nofold else "") + f"{kind}_d{d}" + ("" if g == "-" else "_" + g.replace("+", "-"))
    build = {"tw": "sel_tw", "ng": "sel_ng", "pl": "sel"}[kind]
    if kind == "pl" and "sel_g1" in builds(model, preset) and int(d) <= 1:
        build = "sel_g1"
    args = f"reuse_inputs=True,guesses={d}" + (",merge_commit=True" if fold else "") + ("" if g == "-" else f",graph_kinds={g}")
    return name, build, args


def names(model: str, preset: str) -> list[str]:
    """Every configuration of `model` that applies on `preset`, named rows first."""
    out = [n for n in load(model)["configs"] if _resolve_named(model, preset, n) is not None]
    return out + [_cell(model, preset, c)[0] for c in load(model).get("grid", {}).get(preset, [])]


def _resolve_named(model: str, preset: str, name: str) -> dict | None:
    c = load(model)["configs"].get(name)
    if c is None:
        return None
    if "presets" in c and preset not in c["presets"]:
        return None
    if c.get(preset) is False:
        return None
    common = {k: v for k, v in c.items() if not isinstance(v, (dict, bool)) or k == "inductor"}
    backend_key = presets.backend(preset)
    over = c.get(preset) or c.get(backend_key) or {}
    merged = {**common, **over}
    if c["backend"] == "bare" and merged.get("build") not in load(model).get("builds", {}).get(preset, {}):
        return None  # no build for this preset (a generic or new preset before its [builds.<preset>] exists)
    return merged


def resolve(model: str, preset: str, name: str) -> Config:
    """`name` may carry a variant tag, `<name>@<tag>`: the same configuration, run from a derived copy of this
    repository (history/e34: `B4@round1`) or in its own session (`B4@current`). Its runs are kept apart."""
    base, sep, tag = name.partition("@")
    if sep:
        if not tag.replace("_", "").isalnum():
            raise SystemExit(f"{name}: a variant tag is letters, digits and _")
        c = resolve(model, preset, base)
        return dataclasses.replace(c, name=name, note=f"{c.note} [variant {tag}]")
    p = presets.get(preset)
    device = p.get("device", "cuda:0")
    if name.startswith("grid_"):
        for cell in load(model).get("grid", {}).get(preset, []):
            n, build, args = _cell(model, preset, cell)
            if n == name:
                return Config(model, preset, name, "bare", args, device, builds(model, preset)[build],
                              note=f"grid cell {cell}")
        raise SystemExit(f"{model}: no grid cell {name} on {preset}")
    c = _resolve_named(model, preset, name)
    if c is None:
        raise SystemExit(f"{model}: configuration {name!r} does not apply on {preset} "
                         f"(configs/{model}.toml; available: {', '.join(names(model, preset))})")
    if c.get("inductor") and "compile=" not in c.get("args", ""):  # it would run plain eager under B1's name
        raise SystemExit(f"{model}: {name} has no compile mode for backend {presets.backend(preset)!r}; "
                         f"add one to [configs.{name}] in configs/{model}.toml")
    build = builds(model, preset)[c["build"]] if c["backend"] == "bare" else None
    return Config(model, preset, name, c["backend"], c.get("args", ""), device, build,
                  inductor=bool(c.get("inductor")), note=c.get("note", ""))


def grid_equivalent(model: str, preset: str, name: str) -> str | None:
    """The grid cell that runs exactly what the named bare configuration `name` runs (the same build and the
    same runner arguments), if there is one: c0, B3 and B4 are grid cells under another name."""
    if name.startswith("grid_"):
        return name
    c = _resolve_named(model, preset, name)
    if c is None or c["backend"] != "bare":
        return None
    art, args = builds(model, preset)[c["build"]].artifact, set(filter(None, c.get("args", "").split(",")))
    for cell in load(model).get("grid", {}).get(preset, []):
        n, build, cell_args = _cell(model, preset, cell)
        if builds(model, preset)[build].artifact == art and set(cell_args.split(",")) == args:
            return n
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--preset", default=None)
    ap.add_argument("config", nargs="?")
    a = ap.parse_intermixed_args(argv)
    preset = a.preset or presets.current()
    for n in ([a.config] if a.config else names(a.model, preset)):
        c = resolve(a.model, preset, n)
        d = dataclasses.asdict(c)
        if c.build:
            d["export_cmd"] = shlex.join(c.build.export_cmd(a.model))
        print(json.dumps(d) if a.config else f"{n:28s} {c.backend:5s} {c.build.artifact if c.build else '-':70s} {c.args}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
