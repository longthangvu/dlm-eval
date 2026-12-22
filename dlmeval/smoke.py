"""Smoke test: the environment works, and the builds decode what they decoded before.

    python -m dlmeval.smoke [--models m,...] [--configs B2,B4] [--n 3] [--tokens 128] [--compare <earlier smoke dir>]

1. The environment: torch and its device, TVM (tvm, tvm_tirx) and where it comes from, the preset, the patch set and
   this repository's commit.
2. For each model and configuration (this preset's build): dlmeval.profile.run untraced, one warm-up and n - 1
   GSM8K requests of `tokens` new tokens, into <DLMEVAL_OUT>/smoke/<preset>/<UTC stamp>/<model>/<config>/.
   A configuration whose artifact is missing is reported and skipped.
3. smoke.json beside them: per (model, config, request) the sha1 of the generated ids and the latency.
   --compare DIR: every (model, config, request) both runs have must have the same sha1 (exit 1 otherwise): a new
   TVM build (scripts/01_setup.sh) against the existing one, or one machine against itself after a change.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from dlmeval import configs, manifest, paths, presets


def environment(preset: str) -> dict:
    import torch  # noqa: PLC0415

    env = {"preset": preset, "python": sys.version.split()[0], "torch": torch.__version__,
           "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(),
           "patchset_sha256": manifest.patchset_sha256(), **presets.provenance()}
    if env["cuda"]:
        env["gpu"] = torch.cuda.get_device_name(0)
    try:
        import tvm  # noqa: PLC0415
        import tvm_tirx  # noqa: PLC0415

        env["tvm"] = str(Path(tvm.__file__).resolve().parent)
        dev = tvm_tirx.cuda(0) if presets.backend(preset) == "cuda" else tvm_tirx.metal(0)
        env["tvm_device_exists"] = bool(dev.exist)
    except Exception as e:  # noqa: BLE001
        env["tvm_error"] = f"{type(e).__name__}: {e}"
    return env


def collect(root: Path) -> dict:
    out = {}
    for f in sorted(root.glob("*/*/untraced/profile_requests.jsonl")):
        model, config = f.parts[-4], f.parts[-3]
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[f"{model}/{config}/{r['request_id']}"] = {"sha": (r.get("backend_metrics") or {}).get("out_sha"),
                                                          "latency_s": r.get("latency_s")}
    return out


def compare(a: dict, b: dict) -> list[str]:
    return [k for k in sorted(set(a) & set(b)) if a[k]["sha"] != b[k]["sha"]]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=",".join(configs.MODELS))
    p.add_argument("--configs", default="B2,B4")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--compare", default=None)
    a = p.parse_args(argv)
    preset = presets.current()
    env = environment(preset)
    print(json.dumps(env, indent=1))
    if "tvm_error" in env or not env.get("tvm_device_exists"):
        print("[smoke] TVM or its device is not usable here", file=sys.stderr)
        return 1
    root = paths.out() / "smoke" / preset / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    skipped, rc = [], 0
    for m in a.models.split(","):
        for c in a.configs.split(","):
            cfg = configs.resolve(m, preset, c)
            if cfg.build is not None and not (paths.artifact(cfg.build.artifact) / "artifact.json").is_file():
                skipped.append(f"{m} {c}: no artifact {cfg.build.artifact} (scripts/03_build.sh {m} {cfg.build.key})")
                continue
            cmd = [sys.executable, "-m", "dlmeval.profile.run", m, "--backend", cfg.backend, "--device", cfg.device,
                   *(["--artifact-dir", str(paths.artifact(cfg.build.artifact))] if cfg.build else []),
                   *[x for arg in cfg.args.split(",") if arg for x in ("--arg", arg)],
                   "--task", "gsm8k", "--n", str(a.n), "--max-new-tokens", str(a.tokens), "--kind", "untraced",
                   "--out", str(root / m / c)]
            print(f"[smoke] {m} {c}", flush=True)
            rc = subprocess.call(cmd, cwd=paths.REPO) or rc
    res = collect(root) if root.is_dir() else {}
    if root.is_dir():
        (root / "smoke.json").write_text(json.dumps({"environment": env, "requests": res, "skipped": skipped},
                                                    indent=1) + "\n")
    for k, v in res.items():
        print(f"  {k:40s} {v['sha']}  {v['latency_s']:.3f} s")
    for s in skipped:
        print(f"[smoke] skipped {s}")
    if a.compare:
        prior = json.loads((Path(a.compare) / "smoke.json").read_text(encoding="utf-8"))["requests"]
        bad = compare(res, prior)
        common = len(set(res) & set(prior))
        print(f"[smoke] compared with {a.compare}: {common - len(bad)}/{common} requests identical")
        if bad or not common:
            print("[smoke] differ: " + ", ".join(bad) if bad else "[smoke] nothing in common", file=sys.stderr)
            return 1
    print(f"[smoke] {paths.rel(root)}" if root.is_dir() else "[smoke] nothing ran")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
