"""The guess chain and its acceptance.

A forward on the real state s carries the guesses g_1..g_c built from the previous forward's
predictions with the loop's own transition (SSD's self-draft rule): g_k = advance(g_{k-1}, k - 1),
g_0 = s. A guess is carried only if it still needs a forward (it has a mask left in the unit) and
its segment is the exact computation the reference loop would run on it (`guessable`); the chain
stops at the first guess that fails either. `dlmeval.select.replay` uses the same function, so the
offline study and the loops share one rule.
"""

from __future__ import annotations

from typing import Callable


def chain(state, advance: Callable, depth: int, needs_forward: Callable,
          guessable: Callable | None = None) -> list:
    """g_1..g_c (c <= depth): advance(g, k) -> the next state from stale predictions (k = 0 for g_1)."""
    out, g = [], state
    for k in range(depth):
        g = advance(g, k)
        if not needs_forward(g) or (guessable is not None and not guessable(g)):
            break
        out.append(g)
    return out


def read(*flags) -> list[bool]:
    """Bool tensors (0-d, or 1-d [n]) to host bools, in order, in one device sync."""
    import torch  # noqa: PLC0415

    if not flags:
        return []
    if len(flags) == 1:
        return [bool(v) for v in flags[0].reshape(-1).tolist()]
    return [bool(v) for v in torch.cat([f.reshape(-1).to(torch.bool) for f in flags]).tolist()]


def accept_eq(chain_states, reached):
    """The acceptance flags of a chain_dev chain, one [c] bool tensor (no sync): guess k (1-based) is accepted
    when reached[k - 1], the state the loop reaches after k - 1 accepted guesses, equals chain[k - 1]. The loop's other condition, that reached[k - 1] needs a forward (and is
    guessable), is implied: every state chain_dev returns passed `carry`, and carry is a function of the state.
    `chain_states` is a list of [1, ...] states or one stacked tensor [c, ...]; `reached` likewise with
    c + 1 rows (its last row is not compared)."""
    import torch  # noqa: PLC0415

    c = chain_states if torch.is_tensor(chain_states) else torch.cat(list(chain_states))
    r = reached if torch.is_tensor(reached) else torch.cat(list(reached))
    return (c == r[:c.shape[0]]).reshape(c.shape[0], -1).all(dim=1)


def leading(bools: list[bool]) -> int:
    """How many leading entries are True."""
    n = 0
    for b in bools:
        if not b:
            break
        n += 1
    return n


def chain_dev(state, advance: Callable, depth: int, carry: Callable | None = None,
              carry_all: Callable | None = None) -> list:
    """`chain` with one device sync: advance(g, k) builds the next state on the device (no sync), carry(g) is
    a 0-d bool tensor, True when g needs a forward and is guessable. All `depth` candidates are built, then
    the flags are read once and the chain is cut at the first False: the same guesses as `chain`. A
    candidate past the cut is pure work, dropped.
    `carry_all(states)` instead gives all the flags as one bool tensor [n] (batched flag ops: fewer launches)."""
    if depth <= 0:
        return []
    out, g = [], state
    for k in range(depth):
        g = advance(g, k)
        out.append(g)
    flags = [carry_all(out).reshape(-1)] if carry_all is not None else [carry(x) for x in out]
    return out[:leading(read(*flags))]


def accepted(chain_states: list, equal: Callable, reached) -> int:
    """How many leading guesses the loop confirms: `reached(i)` is the real state after segment i
    (i = 0 the real state's own segment), computed only as long as the previous guess matched."""
    m = 0
    for k, g in enumerate(chain_states, start=1):
        if not equal(g, reached(k - 1)):
            break
        m = k
    return m


class Stats:
    """Per request: logical forwards (one per forward the loop issues, a segment call counting once),
    the guesses each carried and how many were confirmed."""

    def __init__(self):
        self.forwards = 0
        self.carried: list[int] = []
        self.accepted: list[int] = []
        self.calls = 0  # model calls issued (emulated segments count one each)

    def add(self, carried: int, accepted_: int, calls: int) -> None:
        self.forwards += 1
        self.carried.append(carried)
        self.accepted.append(accepted_)
        self.calls += calls

    def summary(self) -> dict:
        n = len(self.carried)
        return {"forwards": self.forwards, "calls": self.calls,
                "with_guesses": sum(1 for c in self.carried if c),
                "guesses_carried": sum(self.carried), "guesses_accepted": sum(self.accepted),
                "mean_carried": sum(self.carried) / n if n else 0.0,
                "mean_accepted": sum(self.accepted) / n if n else 0.0}


def max_guesses(model) -> int | None:
    """The segment calls the model takes: the bare artifact's D (`dlm_guesses`, export --guesses), or
    None for a model without them (HF eager), on which the loop runs each state as its own call."""
    return getattr(model, "dlm_guesses", None)


def run_states(model, states: list, plain: Callable, batched: Callable) -> tuple[list, int]:
    """Logits for each state (the real one first): `batched(states)` -> per-state logits in one segment
    call when the model takes it, else `plain(state)` per state, in order (the exact reference).
    Returns (logits list, model calls issued)."""
    cap = max_guesses(model)
    if len(states) == 1:
        return [plain(states[0])], 1
    if cap is None:
        return [plain(s) for s in states], len(states)
    if len(states) - 1 > cap:
        raise ValueError(f"multistep: {len(states) - 1} guesses, the artifact has segment kinds up to {cap}")
    return batched(states), 1
