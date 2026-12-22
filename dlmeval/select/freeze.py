"""Check the selector against its calibration freeze (data/selector/freeze.json).

    python -m dlmeval.select.freeze [--data data/selector]

The freeze was accepted before any held-out run. This check:
  1. hashes every frozen input in the data directory against the freeze's sha256;
  2. reruns the selector (dlmeval.select.configure) for the nine (model, host) pairs and the shipped modes
     (cost, argmax_g, gpu_only, host_width, fixed:tir) with the frozen k and theta, and compares each choice
     with the freeze's table.
It exits non-zero on any difference. The code hashes in the freeze (`code_historical`) are those of the
development workspace at the freeze; the copies here differ by renamed imports and comments, so the
reproduced choices, not the code hashes, show that the selector is the frozen one.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from dlmeval import paths as P
from dlmeval.select import configure as C


def load(data: pathlib.Path) -> dict:
    return json.loads((data / "freeze.json").read_text(encoding="utf-8"))


def check_inputs(data: pathlib.Path, fz: dict) -> list[str]:
    bad = []
    for rel, f in fz["data"].items():
        p = data / rel
        if not p.exists():
            bad.append(f"{rel}: missing")
        elif C.sha256(p) != f["sha256"]:
            bad.append(f"{rel}: sha256 {C.sha256(p)[:12]} != frozen {f['sha256'][:12]}")
    return bad


def check_choices(data: pathlib.Path, fz: dict) -> tuple[list[dict], list[str]]:
    rows, bad = [], []
    for host, models in fz["choices"].items():
        for model, frozen in models.items():
            sp, _ = C.load_space(model, host, data)
            for mode in fz["modes"]:
                got = C.label(sp.select(mode, k=fz["k"], theta=fz["theta"])[0])
                rows.append({"host": host, "model": model, "mode": mode, "frozen": frozen[mode], "got": got})
                if got != frozen[mode]:
                    bad.append(f"{host} {model} {mode}: {got} != frozen {frozen[mode]}")
    return rows, bad


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=None, help="selector data directory (default: data/selector)")
    a = p.parse_args(argv)
    data = pathlib.Path(a.data) if a.data else P.REPO / "data" / "selector"
    fz = load(data)
    bad = check_inputs(data, fz)
    print(f"inputs: {len(fz['data']) - len(bad)}/{len(fz['data'])} match the freeze")
    rows, bad_c = check_choices(data, fz)
    print(f"choices: {len(rows) - len(bad_c)}/{len(rows)} reproduce the freeze (k = {fz['k']}, theta = {fz['theta']})")
    for b in bad + bad_c:
        print("  DIFFERS", b)
    return 1 if bad or bad_c else 0


if __name__ == "__main__":
    sys.exit(main())
