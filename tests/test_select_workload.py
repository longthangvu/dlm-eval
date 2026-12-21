"""dlmeval.select.workload and the ports' `compiled` hooks (plan 20261218-ws-hw-aware-configuration,
Phase 1), on synthetic units and simulations (no model, no log)."""

from __future__ import annotations

import numpy as np

from dlmeval.run.bare_runner import BareForward
from dlmeval.select import workload as W
from dlmeval.select import replay as R


def unit(rid, past, n, kind="step", key=None, rows=4):
    states = [np.zeros(rows, dtype=np.int64)] * n
    return R.Unit(rid, key or (past,), states, [None] * n, None, rows, [kind] * n, [past] * n)


def sim(*fw):
    """fw: (hf_kind, carried, j) per forward."""
    return {"forwards": len(fw), "accepted": [], "tried": 0, "shapes": [(k, c) for k, c, _ in fw], "trace": list(fw)}


def req(rid, prompt, gen):
    return {"request_id": rid, "prompt_tokens": prompt, "generated": gen}


SDAR_META = {"loop": {"block_length": 4, "denoising_steps": 4}, "max_new_tokens": 8, "mask_id": 0}


def sdar_case():
    from dlmeval.models.sdar import replay as P

    # prompt 8, budget 8: blocks at 8 and 12; num_blocks = ceil(16 / 4) = 4, the budget's last block starts at 12
    units = [unit("0", 8, 3), unit("0", 12, 2)]
    sims = [sim(("step", 0, 0), ("step", 0, 1), ("step", 0, 2)), sim(("step", 0, 0), ("step", 1, 1))]
    recs = [{"request_id": "0", "kind": "prefill", "past": 0, "ids": [1] * 8},
            {"request_id": "0", "kind": "commit", "past": 8, "ids": [1] * 4},
            {"request_id": "0", "kind": "commit", "past": 12, "ids": [1] * 4}]
    return P, units, sims, recs, [req("0", 8, 8)]


def test_sdar_plain_commit_replays_the_block_key():
    P, units, sims, recs, reqs = sdar_case()
    wl = W.build(P, units, sims, recs, reqs, SDAR_META, fold=False)
    # block: 3 + 1 (c=0 steps) + 2 commits = 6 calls at pasts 8 (4) and 12 (2), plus block_m1 at 12
    assert wl["keys"]["block"] == {"N": 6, "K": 2, "per_request": [[6, 2]], "n_g": {"2": 1, "4": 1}}
    assert wl["keys"]["block_m1"]["K"] == 1 and wl["forwards"]["block_m1|1|8"]["past"] == {"12": 1}
    assert wl["prefill"] == {"n": 1, "rows": [8]}
    assert wl["commits"] == {"block": 2}


def test_sdar_fold_merges_first_forwards_and_commits_only_at_budget_end():
    P, units, sims, recs, reqs = sdar_case()
    wl = W.build(P, units, sims, recs, reqs, SDAR_META, fold=True)
    # the second block's first forward is the fold, at the first block's past (8), 2B rows
    assert wl["keys"]["fold"] == {"N": 1, "K": 1, "per_request": [[1, 1]], "n_g": {"1": 1}}
    assert wl["forwards"]["fold|0|8"]["past"] == {"8": 1}
    # block at 8: 3 steps (first unit: no fold); commit at 8 merged away; commit at 12 (budget end) runs
    assert wl["keys"]["block"]["N"] == 4 and wl["keys"]["block"]["K"] == 2
    assert wl["commits"] == {"block": 1}


def test_nemotron_commit_is_one_call_per_key():
    from dlmeval.models.nemotron_diffusion import replay as P

    meta = {"loop": {"block_length": 32}, "max_new_tokens": 64}
    units = [unit("0", 100, 3, rows=32), unit("0", 132, 2, rows=32), unit("1", 90, 1, rows=32)]
    sims = [sim(("step", 0, 0), ("step", 2, 1)), sim(("step", 0, 0), ("step", 0, 1)), sim(("step", 0, 0))]
    recs = [{"request_id": r, "kind": "commit", "past": p, "ids": [1] * 32} for r, p in (("0", 100), ("0", 132), ("1", 90))]
    wl = W.build(P, units, sims, recs, [req("0", 100, 64), req("1", 90, 32)], meta)
    assert wl["keys"]["commit"]["per_request"] == [[2, 2], [1, 1]]
    assert W.calls_per_key(wl)["commit"] == 1.0
    assert wl["keys"]["block_m2"]["N"] == 1 and wl["forwards"]["block_m2|2|96"]["n"] == 1
    assert wl["keys"]["block"]["per_request"] == [[3, 2], [1, 1]]


def test_fast_dllm_v2_partial_keyed_by_window():
    from dlmeval.models.fast_dllm_v2 import replay as P

    meta = {"loop": {"block_size": 32, "small_block_size": 8}, "max_new_tokens": 64}
    units = [unit("0", 96, 2, kind="partial", key=(96, 1), rows=8), unit("0", 96, 1, kind="partial", key=(96, 2), rows=8)]
    sims = [sim(("partial", 0, 0), ("partial", 1, 1)), sim(("partial", 0, 0))]
    recs = [{"request_id": "0", "kind": "commit", "past": 0, "ids": [1] * 32},
            {"request_id": "0", "kind": "commit", "past": 96, "ids": [1] * 32}]
    wl = W.build(P, units, sims, recs, [req("0", 96, 32)], meta)
    assert wl["keys"]["partial"] == {"N": 2, "K": 2, "per_request": [[2, 2]], "n_g": {"1": 2}}
    assert wl["forwards"]["partial_m1|1|16"]["past"] == {"104": 1}  # (start, total) = (96 + 8, 128)
    assert wl["keys"]["prefill_last"]["N"] == 1 and wl["keys"]["block"]["N"] == 1


def test_workload_needs_logged_pasts():
    from dlmeval.models.sdar import replay as P

    u = unit("0", 8, 1)
    u.pasts = []
    try:
        W.build(P, [u], [sim(("step", 0, 0))], [], [req("0", 8, 4)], SDAR_META)
    except ValueError as e:
        assert "past" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_simulate_trace_matches_shapes():
    tokens = np.array([1, 2, 3, 4])
    s = np.full(4, 99)
    states, preds = [], []
    for _ in range(4):
        states.append(s.copy())
        preds.append((tokens, np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32)))
        i = int(np.argmax(np.where(s == 99, preds[-1][1], -np.inf)))
        s[i] = tokens[i]
    u = R.Unit("0", (0,), states, preds, s, 4, ["step"] * 4, [0] * 4)

    def pol(state, tok, prob, step, meta):
        out = state.copy()
        m = state == 99
        if m.any():
            j = int(np.argmax(np.where(m, prob, -np.inf)))
            out[j] = tok[j]
        return out

    out = R.simulate(u, 2, pol, {"mask_id": 99}, 99)
    assert [(k, c) for k, c, _ in out["trace"]] == out["shapes"]
    assert [j for _, _, j in out["trace"]][0] == 0


def test_runner_take_request_keys_per_request_and_totals():
    fwd = object.__new__(BareForward)
    fwd._exec_keys, fwd.exec_keys_total = {}, {}
    for past in (8, 8, 8, 12):
        fwd._count_key("block", 4, past)
    fwd._count_key("fold", 8, 8)
    assert fwd.take_request_keys() == {"block": {"N": 4, "K": 2}, "fold": {"N": 1, "K": 1}}
    fwd._count_key("block", 4, 8)
    assert fwd.take_request_keys() == {"block": {"N": 1, "K": 1}}
    assert fwd.exec_keys_total["block"] == {"N": 5, "K": 3, "requests": 2}
    assert fwd.take_request_keys() == {}
