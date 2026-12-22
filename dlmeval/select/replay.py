"""Replay a logged decoding loop with D guessed states per forward.

    python -m dlmeval.select.replay sdar --log <loop log dir> [--log ...] --guesses 0 1 2 3 4 5 6 \
        [--exact [--workload [--fold]]] [--max-useful] --out <new file>.json

The logs are written by dlmeval.select.log (the HF loop with every forward's state and predictions). The
calibration workloads of the freeze (data/selector/workload/<m>_calib[_fold].json) are this command with
--exact --workload [--fold] --guesses 0 1 2 3 on the gsm8k and humaneval 2048-token logs.

The verification scheme (SSD's self-drafting chain): a unit is
a run of denoising forwards whose states evolve together (a block, or a Fast-dLLM v2 window), with
states s_0 .. s_{n-1} (the input of each forward) and s_n (the state after the last). The forward on
s_j returns predictions p_j, and the port's policy gives s_{j+1} = policy(s_j, p_j, j).

With D guesses, a forward on s_j (j >= 1) also carries guesses built from the previous forward's
predictions p_{j-1}: g_1 = policy(s_j, p_{j-1}, j), g_k = policy(g_{k-1}, p_{j-1}, j + k - 1). The
forward returns predictions on s_j and on every guess; g_1 is confirmed if it equals s_{j+1}, then
its predictions are p_{j+1}, and g_2 is checked against s_{j+2}, and so on. One forward therefore
advances 1 + m states, m the confirmed prefix (m <= D, and only states that still need a forward,
j + m <= n - 1). The first forward of a unit has no predictions to guess from. The output is the
logged trajectory exactly (a guess is used only when it equals the logged state).

Self-check: policy(s_j, p_j, j) must equal the logged s_{j+1} (and the unit's final state where the
log has it) for every transition; a port whose replay does not reproduce its loop is reported as
failing and its savings are not valid.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import pathlib

import numpy as np


@dataclasses.dataclass
class Unit:
    request_id: str
    key: tuple
    states: list  # np.int64 arrays, the input state of each forward (n of them)
    preds: list   # (tokens, probs) np arrays per forward, over the unit's positions
    final: np.ndarray | None  # state after the last forward, when the log shows it
    rows: int     # rows one state copy adds to a forward
    kinds: list   # forward kind per state
    pasts: list = dataclasses.field(default_factory=list)  # each state's forward past (log `past`), if logged

    @property
    def n(self) -> int:
        return len(self.states)


def load(log_dir: str | pathlib.Path) -> tuple[list[dict], list[dict], dict]:
    d = pathlib.Path(log_dir)
    recs = [json.loads(line) for line in (d / "forwards.jsonl").read_text().splitlines() if line]
    reqs = [json.loads(line) for line in (d / "requests.jsonl").read_text().splitlines() if line]
    return recs, reqs, json.loads((d / "meta.json").read_text())


def by_request(records: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in records:
        out.setdefault(r["request_id"], []).append(r)
    return out


STEP_KINDS = frozenset({"full", "partial", "step", "refresh", "window"})  # dlmeval.profile.hooks.STEP_KINDS


def positional_units(records: list[dict], key_of, positions_of, rows: int) -> list[Unit]:
    """Units from a log, for loops whose unit is a fixed set of absolute positions.

    key_of(rec) -> hashable or None: the unit a step record belongs to (None: not a unit step);
    positions_of(rec, key) -> the unit's absolute positions (each must be among rec["positions"]).
    Consecutive step records with the same key form a unit. Its final state is read from the first
    later record of the request whose positions cover the unit's."""
    units = []
    for rid, recs in by_request(records).items():
        cur = None  # (key, positions, [record indexes])
        groups = []
        for idx, r in enumerate(recs):
            if r["kind"] not in STEP_KINDS or "tokens" not in r:
                continue
            key = key_of(r)
            if key is None:
                continue
            if cur is not None and cur[0] == key:
                cur[2].append(idx)
                continue
            cur = (key, list(positions_of(r, key)), [idx])
            groups.append(cur)
        for key, pos, idxs in groups:
            states, preds = [], []
            for i in idxs:
                r = recs[i]
                at = {p: k for k, p in enumerate(r["positions"])}
                sel = [at[p] for p in pos]
                states.append(np.asarray([r["ids"][k] for k in sel], dtype=np.int64))
                preds.append((np.asarray([r["tokens"][k] for k in sel], dtype=np.int64),
                              np.asarray([r["probs"][k] for k in sel], dtype=np.float32)))
            final = None
            for r in recs[idxs[-1] + 1:]:
                at = {p: k for k, p in enumerate(r["positions"])}
                if all(p in at for p in pos):
                    final = np.asarray([r["ids"][at[p]] for p in pos], dtype=np.int64)
                    break
            units.append(Unit(rid, tuple(key) if isinstance(key, tuple) else (key,), states, preds, final, rows,
                              [recs[i]["kind"] for i in idxs],
                              [recs[i]["past"] for i in idxs] if all("past" in recs[i] for i in idxs) else []))
    return units


def cast_threshold(threshold: float, dtype: str | None) -> np.float32:
    """The threshold as the loop compares it: a Python float against a tensor of `dtype` is rounded to
    that dtype by torch's type promotion. Returned as float32 (which holds bf16/fp16 values exactly)."""
    if dtype in (None, "float32"):
        return np.float32(threshold)
    import torch  # noqa: PLC0415

    return np.float32(torch.tensor(threshold, dtype=getattr(torch, dtype)).float().item())


def self_check(units: list[Unit], policy, meta: dict) -> dict:
    checked = bad = 0
    first_bad = None
    for u in units:
        for j in range(u.n):
            target = u.states[j + 1] if j + 1 < u.n else u.final
            if target is None:
                continue
            got = policy(u.states[j], *u.preds[j], j, meta)
            checked += 1
            if not np.array_equal(got, target):
                bad += 1
                if first_bad is None:
                    first_bad = {"request_id": u.request_id, "key": list(u.key), "j": j,
                                 "diff_at": np.nonzero(got != target)[0].tolist()}
    return {"transitions": checked, "mismatches": bad, "ok": checked > 0 and bad == 0, "first_mismatch": first_bad}


def guesses(state, tokens, probs, j: int, depth: int, policy, meta: dict, mask_id: int,
            guessable=None) -> list:
    """The chain g_1..g_c from `state` with stale predictions (dlmeval.run.multistep_driver.chain): a guess
    with no mask left needs no forward and ends the chain, as does one the port can't verify exactly
    (`guessable`, exact rule)."""
    from dlmeval.run.multistep_driver import chain  # noqa: PLC0415

    return chain(state, lambda g, k: policy(g, tokens, probs, j + k, meta), depth,
                 needs_forward=lambda g: bool((g == mask_id).any()),
                 guessable=None if guessable is None else (lambda g: guessable(g, meta)))


def simulate(u: Unit, depth: int, policy, meta: dict, mask_id: int, guessable=None) -> dict:
    """Forwards the unit takes with `depth` guesses per forward, the accepted guesses per forward, and
    each forward's (kind, carried guesses): the kind is the real state's, the carried count is the
    chain the loop would build (it doesn't know where the unit ends), acceptance stops at the unit's
    last forward. `trace` has (kind, carried, j) per forward, j the index of the state it runs on (the
    workload's per-forward context)."""
    forwards, j, accepted, tried, shapes, trace = 0, 0, [], 0, [], []
    while j < u.n:
        forwards += 1
        m, c = 0, 0
        if depth and j >= 1:
            chain_ = guesses(u.states[j], *u.preds[j - 1], j, depth, policy, meta, mask_id, guessable)
            c = len(chain_)
            tried += 1 if chain_ else 0
            for k, g in enumerate(chain_[:max(0, u.n - 1 - j)], start=1):
                if np.array_equal(g, u.states[j + k]):
                    m = k
                else:
                    break
            accepted.append(m)
        shapes.append((u.kinds[j], c))
        trace.append((u.kinds[j], c, j))
        j += 1 + m
    return {"forwards": forwards, "accepted": accepted, "tried": tried, "shapes": shapes, "trace": trace}


def replay(model: str, log_dirs: list[str], depths: list[int], exact: bool = False, workload: bool = False,
           fold: bool = False, max_useful: bool = False) -> dict:
    """exact: apply the port's `guessable` rule and count forwards by (kind, carried guesses, rows)
    with its `segment_rows(kind, c)`.
    workload: add each depth's compiled workload, with the
    port's commit fold applied when `fold`. Needs exact (the compiled kinds follow the exact rule)."""
    if workload and not exact:
        raise ValueError("replay: workload needs exact")
    port = importlib.import_module(f"dlmeval.models.{model}.replay")
    guessable = getattr(port, "guessable", None) if exact else None
    result = {"model": model, "exact": exact, "fold": fold, "runs": []}
    for d in log_dirs:
        recs, reqs, meta = load(d)
        units = port.units(recs, meta)
        check = self_check(units, port.policy, meta)
        steps = sum(u.n for u in units)
        total = sum(int(r["forwards"]) for r in reqs)
        other: dict = {}
        for r in recs:  # forwards outside the units (prefill, commit, ...), by kind
            if r["kind"] not in STEP_KINDS or "tokens" not in r:
                other[r["kind"]] = other.get(r["kind"], 0) + 1
        run = {"log": str(d), "task": meta.get("task"), "context_tokens": meta.get("context_tokens"),
               "requests": len(reqs), "units": len(units), "step_forwards": steps, "all_forwards": total,
               "other_forwards": other,
               "rows_per_state": sorted({u.rows for u in units}), "self_check": check, "depths": {}}
        for D in depths:
            sims = [simulate(u, D, port.policy, meta, meta["mask_id"], guessable) for u in units]
            fw = sum(s["forwards"] for s in sims)
            acc = [a for s in sims for a in s["accepted"]]
            hit1 = [a >= 1 for a in acc]
            run["depths"][str(D)] = {
                "forwards": fw,
                "accepted": acc,  # per guessing forward, in log order: the confirmed guesses (acceptance by position)
                "accepted_by_position": [float(np.mean([a >= k for a in acc])) if acc else 0.0 for k in range(1, D + 1)],
                "saved_of_steps": 1 - fw / steps if steps else 0.0,
                "saved_of_request": (steps - fw) / total if total else 0.0,
                "mean_accepted": float(np.mean(acc)) if acc else 0.0,
                "first_guess_hit": float(np.mean(hit1)) if hit1 else 0.0,
                "rows_per_forward": [r * (1 + D) for r in run["rows_per_state"]],
            }
            if exact:
                shapes: dict = {}
                for s in sims:
                    for kind, c in s["shapes"]:
                        key = f"{kind}|{c}|{port.segment_rows(kind, c, meta)}"
                        shapes[key] = shapes.get(key, 0) + 1
                run["depths"][str(D)]["shapes"] = dict(sorted(shapes.items()))
            if workload:
                from dlmeval.select import workload as W  # noqa: PLC0415

                run["depths"][str(D)]["workload"] = W.build(port, units, sims, recs, reqs, meta, fold=fold)
        if max_useful:
            run["max_useful"] = useful(units, port.policy, meta, guessable)
        result["runs"].append(run)
    return result


def useful(units: list[Unit], policy, meta: dict, guessable=None) -> dict:
    """The widest guess chain that can pay: the longest logged unit (a chain can't confirm past the unit's end), and
    the most guesses ever confirmed in one forward with an unbounded chain (any width beyond it confirms nothing on
    these logs), with the distribution of confirmed guesses per forward."""
    n_max = max((u.n for u in units), default=0)
    acc = [a for u in units for a in simulate(u, max(n_max - 1, 1), policy, meta, meta["mask_id"], guessable)["accepted"]]
    hist: dict = {}
    for a in acc:
        hist[str(a)] = hist.get(str(a), 0) + 1
    return {"longest_unit_states": n_max, "max_confirmed": max(acc, default=0),
            "confirmed_per_forward": dict(sorted(hist.items(), key=lambda kv: int(kv[0])))}


def table(result: dict) -> str:
    lines = ["| run | requests | step fwd | all fwd | self-check | D | saved (steps) | saved (request) | 1st guess hit | mean accepted | rows/fwd |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in result["runs"]:
        name = pathlib.Path(r["log"]).name
        c = r["self_check"]
        ck = f"{c['transitions'] - c['mismatches']}/{c['transitions']}" + ("" if c["ok"] else " FAIL")
        for D, v in r["depths"].items():
            lines.append(f"| {name} | {r['requests']} | {r['step_forwards']} | {r['all_forwards']} | {ck} | {D} | "
                         f"{v['saved_of_steps']:.1%} | {v['saved_of_request']:.1%} | {v['first_guess_hit']:.1%} | "
                         f"{v['mean_accepted']:.2f} | {','.join(map(str, v['rows_per_forward']))} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--log", action="append", required=True)
    p.add_argument("--guesses", type=int, nargs="+", default=[1, 2, 3], help="guess depths d (0 to 6)")
    p.add_argument("--exact", action="store_true",
                   help="the port's exact-verification rule (guessable) and forwards by (kind, guesses, rows)")
    p.add_argument("--workload", action="store_true",
                   help="with --exact: each depth's compiled workload")
    p.add_argument("--fold", action="store_true", help="with --workload: the port's commit fold (SDAR merge_commit)")
    p.add_argument("--max-useful", action="store_true",
                   help="per log: the longest unit and the most guesses ever confirmed with an unbounded chain")
    p.add_argument("--out", help="a new file (refused if it exists)")
    args = p.parse_args(argv)
    if args.out and pathlib.Path(args.out).exists():
        raise SystemExit(f"replay: {args.out} exists (results are never overwritten)")
    res = replay(args.model, args.log, args.guesses, exact=args.exact, workload=args.workload, fold=args.fold,
                 max_useful=args.max_useful)
    md = table(res)
    for r in res["runs"]:
        if "max_useful" in r:
            u = r["max_useful"]
            md += (f"\n{pathlib.Path(r['log']).name}: longest unit {u['longest_unit_states']} states, at most "
                   f"{u['max_confirmed']} guesses confirmed in one forward; per forward {u['confirmed_per_forward']}")
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        out.with_suffix(".md").write_text(md + "\n")
    print(md)
    if not all(r["self_check"]["ok"] for r in res["runs"]):
        raise SystemExit("self-check failed: the replay policy does not reproduce the logged loop")


if __name__ == "__main__":
    main()
