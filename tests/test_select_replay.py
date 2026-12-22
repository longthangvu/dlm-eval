"""dlmeval.select.replay: the guess simulation, unit grouping and the ports' replay policies, on synthetic logs (no
model); and the calibration workloads of the freeze, replayed from the historical logs."""

from __future__ import annotations

import numpy as np
import pytest

from dlmeval.select import replay as R

M = 99  # mask id


def top1_policy(state, tokens, probs, step, meta):
    """Commit the single most confident masked position."""
    masked = state == M
    conf = np.where(masked, probs, -np.inf)
    out = state.copy()
    if masked.any():
        i = int(np.argmax(conf))
        out[i] = tokens[i]
    return out


def trajectory(tokens, probs_seq):
    """States and predictions of a unit decoded by top1_policy with the given per-step probs."""
    tokens = np.asarray(tokens)
    s = np.full(len(tokens), M)
    states, preds = [], []
    for p in probs_seq:
        if not (s == M).any():
            break
        states.append(s)
        preds.append((tokens, np.asarray(p, dtype=np.float32)))
        s = top1_policy(s, tokens, np.asarray(p), 0, {})
    return R.Unit("0", (0,), states, preds, s, len(tokens), ["step"] * len(states))


def test_simulate_constant_order_saves_all_but_first():
    # the same confidence order every step: every stale guess is right
    u = trajectory([1, 2, 3, 4], [[0.4, 0.3, 0.2, 0.1]] * 4)
    assert u.n == 4
    meta = {"mask_id": M}
    assert R.simulate(u, 0, top1_policy, meta, M)["forwards"] == 4
    # D=1: forward 1 (no guess) -> s1; forward 2 on s1 confirms s2 -> s3; forward 3 on s3 -> done
    assert R.simulate(u, 1, top1_policy, meta, M)["forwards"] == 3
    # D=3: forward 1 -> s1; forward 2 on s1 + guesses s2, s3 (limit n-1-j = 2) -> done
    assert R.simulate(u, 3, top1_policy, meta, M)["forwards"] == 2


def test_simulate_changing_order_rejects_guesses():
    # the confidence order flips each step: the stale guess picks the wrong position
    probs = [[0.4, 0.3, 0.2, 0.1], [0.0, 0.1, 0.2, 0.3], [0.0, 0.3, 0.1, 0.0], [0.0, 0.0, 0.0, 0.0]]
    u = trajectory([1, 2, 3, 4], probs)
    sim = R.simulate(u, 2, top1_policy, {"mask_id": M}, M)
    assert sim["forwards"] == u.n
    assert sim["accepted"] == [0, 0, 0]


def test_self_check_detects_a_wrong_policy():
    u = trajectory([1, 2, 3, 4], [[0.4, 0.3, 0.2, 0.1]] * 4)
    ok = R.self_check([u], top1_policy, {})
    assert ok["ok"] and ok["transitions"] == 4

    def wrong(state, tokens, probs, step, meta):
        return top1_policy(state, tokens, -probs, step, meta)

    bad = R.self_check([u], wrong, {})
    assert not bad["ok"] and bad["mismatches"] > 0


def test_positional_units_groups_by_key_and_reads_final():
    recs = [
        {"request_id": "0", "i": 0, "kind": "prefill", "positions": [0, 1], "ids": [5, 6]},
        {"request_id": "0", "i": 1, "kind": "step", "positions": [2, 3], "ids": [M, M], "tokens": [7, 8], "probs": [0.5, 0.9]},
        {"request_id": "0", "i": 2, "kind": "step", "positions": [2, 3], "ids": [M, 8], "tokens": [7, 8], "probs": [0.6, 0.9]},
        {"request_id": "0", "i": 3, "kind": "commit", "positions": [2, 3], "ids": [7, 8]},
        {"request_id": "0", "i": 4, "kind": "step", "positions": [4, 5], "ids": [M, M], "tokens": [1, 1], "probs": [0.1, 0.2]},
    ]
    us = R.positional_units(recs, key_of=lambda r: r["positions"][0], positions_of=lambda r, k: range(k, k + 2), rows=2)
    assert [u.key for u in us] == [(2,), (4,)]
    assert us[0].n == 2 and us[0].final.tolist() == [7, 8]
    assert us[1].final is None
    assert R.self_check(us, top1_policy, {})["transitions"] == 2  # unit 0: 2 checked; unit 1: no final


def test_cast_threshold_bf16():
    assert R.cast_threshold(0.9, "float32") == np.float32(0.9)
    assert R.cast_threshold(0.9, "bfloat16") == np.float32(0.8984375)


def test_sdar_policy_threshold_or_top1():
    from dlmeval.models.sdar import replay as sdar

    meta = {"mask_id": M, "loop": {"block_length": 4, "denoising_steps": 4, "threshold": 0.9}}
    s = np.array([M, M, 5, M])
    tok = np.array([1, 2, 3, 4])
    # two above threshold: both committed
    out = sdar.policy(s, tok, np.array([0.95, 0.5, 0.99, 0.91], dtype=np.float32), 0, meta)
    assert out.tolist() == [1, M, 5, 4]
    # none above: the top one only (the unmasked position's prob is ignored)
    out = sdar.policy(s, tok, np.array([0.2, 0.5, 0.99, 0.3], dtype=np.float32), 0, meta)
    assert out.tolist() == [M, 2, 5, M]


def test_fast_dllm_v2_policy_bf16_threshold():
    from dlmeval.models.fast_dllm_v2 import replay as f

    meta = {"mask_id": M, "prob_dtype": "bfloat16", "loop": {"threshold": 0.9}}
    s = np.array([M, M, M])
    tok = np.array([1, 2, 3])
    # 0.8984375 is bf16(0.9): not > itself; the argmax is still committed
    out = f.policy(s, tok, np.array([0.8984375, 0.90234375, 0.1], dtype=np.float32), 0, meta)
    assert out.tolist() == [M, 2, M]


def test_nemotron_policy_ge_threshold_plus_top1():
    from dlmeval.models.nemotron_diffusion import replay as n

    meta = {"mask_id": M, "prob_dtype": "bfloat16", "loop": {"threshold": 0.9}}
    s = np.array([7, M, M, M])
    tok = np.array([7, 2, 3, 4])
    out = n.policy(s, tok, np.array([1.0, 0.8984375, 0.5, 0.2], dtype=np.float32), 0, meta)
    assert out.tolist() == [7, 2, M, M]  # 0.8984375 >= bf16(0.9): kept (and it is the top-1)
    out = n.policy(s, tok, np.array([1.0, 0.3, 0.5, 0.2], dtype=np.float32), 0, meta)
    assert out.tolist() == [7, M, 3, M]


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_simulate_never_exceeds_logged_forwards(depth):
    rng = np.random.default_rng(depth)
    for _ in range(20):
        u = trajectory(list(range(8)), rng.random((8, 8)))
        sim = R.simulate(u, depth, top1_policy, {"mask_id": M}, M)
        assert 1 <= sim["forwards"] <= u.n


# plan 20261212-ws-multistep-guess-verify, Phase 0: the shared chain, the exact rule, rows and width


def test_chain_stops_at_unguessable_and_at_no_mask():
    from dlmeval.run.multistep_driver import accepted, chain

    s = np.array([M, M, M, M])
    fill = lambda g, k: np.where(np.arange(4) == int((g != M).sum()), 7, g)  # noqa: E731  one more each step
    needs = lambda g: bool((g == M).any())  # noqa: E731
    assert len(chain(s, fill, 5, needs)) == 3  # the 4th fill has no mask: needs no forward
    assert len(chain(s, fill, 5, needs, guessable=lambda g: g[1] == M)) == 1
    g = chain(s, fill, 2, needs)
    assert accepted(g, np.array_equal, lambda i: g[i]) == 2
    assert accepted(g, np.array_equal, lambda i: s) == 0


def test_fast_dllm_v2_exact_rule_and_rows():
    from dlmeval.models.fast_dllm_v2 import replay as F

    meta = {"mask_id": M, "loop": {"block_size": 32, "small_block_size": 8}}
    assert not F.guessable(np.array([M] * 8), meta)
    assert F.guessable(np.array([5] + [M] * 7), meta)
    assert F.segment_rows("full", 0, meta) == 32 and F.segment_rows("full", 2, meta) == 48
    assert F.segment_rows("partial", 0, meta) == 8 and F.segment_rows("partial", 3, meta) == 32


def test_simulate_exact_rule_and_shapes():
    # constant order: every guess right; a guessable rule that refuses states with position 0 masked
    u = trajectory([1, 2, 3, 4], [[0.9, 0.8, 0.7, 0.6]] * 4)
    free = R.simulate(u, 2, top1_policy, {}, M)
    ruled = R.simulate(u, 2, top1_policy, {}, M, guessable=lambda g, meta: g[0] != M)
    assert free["forwards"] == ruled["forwards"] == 2  # position 0 is the first committed
    assert [c for _, c in free["shapes"]] == [0, 2]
    u2 = trajectory([1, 2, 3, 4], [[0.1, 0.8, 0.7, 0.6]] * 4)  # position 0 committed last
    assert R.simulate(u2, 2, top1_policy, {}, M, guessable=lambda g, meta: g[0] != M)["forwards"] == 4


def test_run_states_plain_batched_and_cap():
    """HF eager (no dlm_guesses): one plain call per state, in order; a bare artifact: one segment call
    up to its D, and more guesses than D raise."""
    from dlmeval.run.multistep_driver import Stats, run_states

    class M:
        pass

    log = []
    plain = lambda s: log.append(("p", s)) or s * 10  # noqa: E731
    batched = lambda ss: log.append(("b", tuple(ss))) or [s * 10 for s in ss]  # noqa: E731
    m = M()
    assert run_states(m, [1, 2, 3], plain, batched) == ([10, 20, 30], 3) and [k for k, _ in log] == ["p"] * 3
    m.dlm_guesses, log[:] = 2, []
    assert run_states(m, [1, 2, 3], plain, batched) == ([10, 20, 30], 1) and log == [("b", (1, 2, 3))]
    assert run_states(m, [4], plain, batched) == ([40], 1) and log[-1] == ("p", 4)
    with pytest.raises(ValueError, match="segment kinds up to 2"):
        run_states(m, [1, 2, 3, 4], plain, batched)
    st = Stats()
    st.add(0, 0, 1)
    st.add(3, 2, 4)
    s = st.summary()
    assert (s["forwards"], s["calls"], s["with_guesses"], s["guesses_carried"], s["guesses_accepted"]) == (2, 5, 1, 3, 2)


def test_chain_dev_equals_chain_and_read():
    """plan 20261214-ws-guessed-forward-host-cost: chain_dev cuts where chain stops (one read for all flags);
    read/leading."""
    import torch

    from dlmeval.run.multistep_driver import chain, chain_dev, leading, read

    assert read() == [] and read(torch.tensor(True), torch.tensor(0)) == [True, False]
    assert leading([True, True, False, True]) == 2 and leading([]) == 0
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        stop_at = set(torch.randint(0, 6, (2,), generator=g).tolist())
        depth = int(torch.randint(0, 5, (1,), generator=g))
        adv = lambda s, k: s + (k + 1)  # noqa: E731
        carry = lambda s: torch.tensor(int(s) not in stop_at)  # noqa: E731
        ref = chain(torch.tensor(0), adv, depth, needs_forward=lambda s: bool(carry(s)))
        got = chain_dev(torch.tensor(0), adv, depth, carry)
        assert [int(x) for x in got] == [int(x) for x in ref]


def test_chain_dev_carry_all_equals_carry():
    """chain_dev with batched flags (carry_all) cuts where the per-state carry does; read takes a 1-d tensor."""
    import torch

    from dlmeval.run.multistep_driver import chain_dev, read

    assert read(torch.tensor([True, False, True])) == [True, False, True]
    g = torch.Generator().manual_seed(4)
    for _ in range(200):
        stop_at = set(torch.randint(0, 6, (2,), generator=g).tolist())
        depth = int(torch.randint(0, 5, (1,), generator=g))
        adv = lambda s, k: s + (k + 1)  # noqa: E731
        carry = lambda s: torch.tensor(int(s) not in stop_at)  # noqa: E731
        a = chain_dev(torch.tensor(0), adv, depth, carry=carry)
        b = chain_dev(torch.tensor(0), adv, depth, carry_all=lambda ss: torch.stack([carry(s) for s in ss]))
        assert [int(x) for x in a] == [int(x) for x in b]


def test_hostcount_counts_top_level_ops_and_regions():
    """hostcount.count: a top-level aten op counts once (not its callees), syncs / launches by region."""
    from types import SimpleNamespace as NS

    from dlmeval.profile import hostcount

    def ev(name, a, b, dev="DeviceType.CPU", parent=None):
        return NS(name=name, time_range=NS(start=a, end=b), device_type=dev, cpu_parent=parent)

    top = ev("aten::where", 10, 20)
    evs = [ev("chain", 5, 40), top, ev("aten::empty", 11, 12, parent=top), ev("cudaLaunchKernel", 13, 14),
           ev("aten::eq", 50, 60), ev("cudaStreamSynchronize", 61, 62),
           ev("fwd", 100, 200), ev("aten::add", 110, 120)]
    c = hostcount.count(evs, wall_ms=1.0)
    assert c["chain"]["ops"] == 1 and c["chain"]["launches"] == 1
    assert c["loop"]["ops"] == 1 and c["loop"]["syncs"] == 1
    assert c["fwd"]["ops"] == 1 and c["calls"] == 1


def test_accept_eq_equals_old_acceptance():
    """plan 20261215-ws-guessed-call-op-count: on chain_dev chains, accept_eq (equality only) gives the same
    leading count as the old rule (reached[k - 1] needs a forward and equals the guess): carry is implied."""
    import torch

    from dlmeval.run import multistep_driver as driver

    g = torch.Generator().manual_seed(7)
    MASK = 9
    carry = lambda s: (s == MASK).any() & (s[:, 0] != 3)  # noqa: E731  needs a forward and guessable
    for _ in range(500):
        cur = torch.randint(0, 10, (1, 4), generator=g)
        cur[0, 1] = MASK
        steps = [torch.randint(0, 10, (1, 4), generator=g) for _ in range(3)]
        chain = driver.chain_dev(cur, lambda s, k: steps[k], 3, carry=carry)
        # reached: sometimes equal to the guess, sometimes not; may lose its mask or become unguessable
        reached = [s.clone() if bool(torch.rand(1, generator=g) < 0.6) else torch.randint(0, 10, (1, 4), generator=g)
                   for s in chain] + [torch.randint(0, 10, (1, 4), generator=g)]
        old = [bool(carry(reached[k - 1])) and bool((gk == reached[k - 1]).all()) for k, gk in enumerate(chain, 1)]
        if chain:
            new = driver.read(driver.accept_eq(chain, reached))
            assert driver.leading(new) == driver.leading(old)
            assert new == old


def test_max_useful_is_the_widest_confirmed_chain():
    const = trajectory([1, 2, 3, 4, 5, 6], [[0.6, 0.5, 0.4, 0.3, 0.2, 0.1]] * 6)  # every stale guess is right
    flip = trajectory([1, 2, 3, 4], [[0.4, 0.3, 0.2, 0.1], [0.0, 0.1, 0.2, 0.3], [0.0, 0.3, 0.1, 0.0], [0.0] * 4])
    u = R.useful([const, flip], top1_policy, {"mask_id": M})
    # const: forward 1 on s0, forward 2 on s1 confirms s2..s5 (4 guesses: the unit's last state needs no guess)
    assert u["longest_unit_states"] == 6 and u["max_confirmed"] == 4
    assert u["confirmed_per_forward"] == {"0": 3, "4": 1}


def test_calibration_workloads_replay_exactly():
    """d = 0..3 on the calibration logs gives the frozen workloads field for field (forwards, G, compiled keys)."""
    import json
    import pathlib

    from dlmeval import paths

    hist = paths.history()
    if hist is None or not (hist / "loop").is_dir():
        pytest.skip("DLMEVAL_HISTORY (with the loop logs) not set")
    import torch

    for f in sorted((paths.REPO / "data" / "selector" / "workload").glob("*_calib*.json")):
        old = json.loads(f.read_text())
        if old["model"] == "nemotron_diffusion" and not torch.cuda.is_available():
            # its replay re-runs torch.topk to break ties as the loop did, which is device-dependent; the frozen
            # workloads were replayed on CUDA (models/nemotron_diffusion/replay.py)
            continue
        logs = [str(hist / pathlib.Path(r["log"]).relative_to("results")) for r in old["runs"]]
        new = R.replay(old["model"], logs, [0, 1, 2, 3], exact=True, workload=True, fold=old["fold"])
        for ro, rn in zip(old["runs"], new["runs"]):
            for d, vo in ro["depths"].items():
                vn = {k: v for k, v in rn["depths"][d].items() if k not in ("accepted", "accepted_by_position")}
                assert vn == vo, (f.name, ro["log"], d)
