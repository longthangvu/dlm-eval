"""Paired statistics shared by the reports: ratios of means over common requests, with paired-bootstrap intervals."""

from __future__ import annotations

import random


def mean(x) -> float:
    x = list(x)
    return sum(x) / len(x)


def paired(a: dict, b: dict, n: int = 2000, seed: int = 0) -> dict:
    """mean(a) / mean(b) - 1 over the common requests, with its 95% paired-bootstrap interval."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"delta": None, "ci": [None, None], "n": 0}
    rng, v = random.Random(seed), []
    for _ in range(n):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        v.append(sum(a[i] for i in s) / sum(b[i] for i in s) - 1)
    v.sort()
    return {"delta": sum(a[i] for i in ids) / sum(b[i] for i in ids) - 1, "ci": [v[int(0.025 * n)], v[int(0.975 * n)]],
            "n": len(ids)}


def neg(p: dict) -> dict:
    """A latency change as a net reduction."""
    if p["delta"] is None:
        return {"net": None, "ci": [None, None], "n": 0}
    return {"net": -p["delta"], "ci": [-p["ci"][1], -p["ci"][0]], "n": p["n"]}
