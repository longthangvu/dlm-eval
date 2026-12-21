"""Fast-dLLM v2's `generate` with guessed windows.

A copy of the checkpoint's `generate` (modeling.py at the pinned revision) for the runner's case:
`use_block_cache=True`, temperature 0, no scores. The prefill, the block and window loops, the
stop-token breaks, the block commit and the truncation are the reference's; the transition is the
reference's unmasking on `sample_with_top_p`. The one change: a window step may also carry guesses
g_1..g_c of the window's next states (`dlmeval.run.multistep_driver`), built with the same transition
from the previous step's logits on that window. A guess is carried only while it is the reference's
next call exactly: a `partial` call (its first position unmasked, modeling.py:766) over the block
cache of the step's real state; a guess is accepted while it equals the reached state, so tokens and
calls are the reference's.

Segment calls (bare artifacts with `--guesses D`):
  - the real state runs `full` (block_m{c}): the block, then c guessed windows that see the committed
    blocks, the block's rows outside the window, and themselves; the block cache is the block's;
  - the real state runs `partial` (partial_m{c}): c + 1 windows over the committed blocks and the
    block cache outside the window, each seeing itself.
On a model without segment calls (HF eager) each state is its own call, in order: the real state's
reference call, then `partial` calls over the same block cache (the exact reference). Partial calls
store nothing the loop reads again: the next call on the window overwrites the window rows first, and
the next window starts with a `full` call.
Guesses are not carried in a block without committed blocks (a prompt shorter than one block).
"""

from __future__ import annotations

import torch

from dlmeval.run import multistep_driver as driver


def prep_window(model, logits, top_p, temperature):
    """The vocabulary-wide part of the reference's window unmasking: (x_1, p of x_1)."""
    x_1, p_1t = model.sample_with_top_p(logits, top_p=top_p, temperature=temperature)
    return x_1, torch.squeeze(torch.gather(p_1t, dim=-1, index=torch.unsqueeze(x_1, -1)), -1)


def apply_window(state, pr, mask_id: int, threshold: float):
    """The reference's unmasking of one window state from prep_window(its logits), on the device (no sync):
    the same ops, with torch.where in place of the boolean-index assignment."""
    x_1, x1_p = pr
    mask_w = state == mask_id
    x1_p = torch.where(mask_w, x1_p, -torch.inf)
    unmask_idx = x1_p > threshold
    unmask_idx[torch.arange(x_1.shape[0], device=x_1.device), x1_p.argmax(dim=-1)] = True  # same rows, no H2D copy
    unmask_idx = unmask_idx & mask_w
    return torch.where(unmask_idx, x_1, state)


def stop_break_dev(x_t, prompt_length: int, stop_token: int, mask_id: int):
    """The reference's stop-token break as a 0-d bool tensor: a stop token after the prompt with no mask
    before the first one."""
    tail = x_t[0, prompt_length:]
    is_stop = tail == stop_token
    first = torch.argmax(is_stop.to(torch.int32))  # the first maximal value: the first stop token
    before = torch.arange(tail.shape[0], device=tail.device) < first
    return is_stop.any() & ~((tail == mask_id) & before).any()


def needs_windows(x_t, gs: list, start: int, end, prompt_length: int, stop_token: int, mask_id: int):
    """For window states gs (each [1, W]) at x_t[:, start:end]: whether the reference runs a forward on each, a
    [len(gs)] bool tensor, in one set of batched integer ops: a mask in the window and no stop-token break
    (stop_break_dev) on x_t with the window replaced."""
    win = torch.cat(gs, dim=0)
    x = x_t.expand(len(gs), -1).clone()
    x[:, start:end] = win
    tail = x[:, prompt_length:]
    is_stop = tail == stop_token
    first = torch.argmax(is_stop.to(torch.int32), dim=1)  # per row, the first maximal value: the first stop
    before = torch.arange(tail.shape[1], device=tail.device)[None] < first[:, None]
    stop = is_stop.any(dim=1) & ~((tail == mask_id) & before).any(dim=1)
    return (win == mask_id).any(dim=1) & ~stop


def _shift(logits):
    return torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)


@torch.no_grad()
def generate(model, input_ids, max_new_tokens: int, mask_id: int, threshold: float, small_block_size: int = 8,
             block_size: int = 32, stop_token: int = 151645, top_p: float = 0.95, temperature: float = 0.0,
             guesses: int = 0, stats=None):
    """The checkpoint's `generate(..., use_block_cache=True)` output ids (incl. the prompt)."""
    if temperature != 0:
        raise ValueError("fast_dllm_v2 multistep: temperature 0 only")
    if input_ids.shape[0] != 1:
        raise ValueError("fast_dllm_v2 multistep: batch 1 only")
    num_blocks = max_new_tokens // block_size
    original_input_length = input_ids.shape[1]

    if input_ids.shape[1] > block_size:
        output = model.forward(input_ids=input_ids[:, :(input_ids.shape[1] // block_size * block_size)],
                               use_cache=True, update_past_key_values=True, block_size=block_size)
        logits, past_key_values = output.logits, output.past_key_values
        if input_ids.shape[1] % block_size == 0:
            next_token = logits[:, -1:, :].argmax(dim=-1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
    else:
        past_key_values = None

    num_small_blocks = block_size // small_block_size
    W = small_block_size

    def stop_break(x_t, prompt_length) -> bool:  # the reference's stop-token break
        if stop_token in x_t[:, prompt_length:]:
            stop_token_idx = (x_t[:, prompt_length:] == stop_token).nonzero()[0][1]
            return bool((x_t[:, prompt_length:prompt_length + stop_token_idx] == mask_id).sum() == 0)
        return False

    def prep(logits):  # the vocabulary-wide part of the transition: once per logits tensor
        return prep_window(model, logits, top_p, temperature)

    def nxt(state, pr):  # the reference's unmasking of one window state, from prep(its window logits)
        return apply_window(state, pr, mask_id, threshold)


    kw = dict(use_cache=True, update_past_key_values=False, use_block_cache=True)
    for block_idx in range(num_blocks):
        if stop_token in input_ids[:, original_input_length:]:
            break
        prompt_length = input_ids.shape[1]
        x_init = mask_id * torch.ones((input_ids.shape[0], block_size - prompt_length % block_size),
                                      device=model.device, dtype=torch.long)
        x_t = torch.cat([input_ids, x_init], dim=1)
        block_past_key_values = None

        while True:
            if stop_break(x_t, prompt_length):
                break
            mask_idx = x_t[:, -block_size:] == mask_id
            if mask_idx.sum() == 0:
                output = model.forward(input_ids=x_t[:, -block_size:], use_cache=True,
                                       past_key_values=past_key_values, update_past_key_values=True,
                                       block_size=block_size)
                logits, past_key_values = output.logits, output.past_key_values
                next_token = logits[:, -1:, :].argmax(dim=-1)
                x_t = torch.cat([x_t, next_token], dim=1)
                break

            for small_block_idx in range(num_small_blocks):
                small_block_start_idx = small_block_idx * small_block_size
                small_block_end_idx = small_block_start_idx + small_block_size
                start = -block_size + small_block_start_idx
                end = None if block_size == small_block_end_idx else -block_size + small_block_end_idx
                a, b = small_block_start_idx, small_block_end_idx  # block-relative window
                stale = None  # prep() of the window logits of the forward that produced the window's state

                def with_window(g):
                    y = x_t.clone()
                    y[:, start:end] = g
                    return y

                def needs_all(gs):  # the reference runs a forward on each window state: a [len(gs)] bool tensor
                    return needs_windows(x_t, gs, start, end, prompt_length, stop_token, mask_id)

                while True:
                    mask_idx = x_t[:, -block_size:] == mask_id
                    if mask_idx[:, start:end].sum() == 0:
                        break
                    if stop_break(x_t, prompt_length):
                        break
                    full = block_past_key_values is None or bool((x_t[:, -block_size + a] == mask_id).any())
                    cur = x_t[:, start:end].clone()
                    chain = []
                    if guesses and stale is not None and past_key_values is not None:
                        chain = driver.chain_dev(cur, lambda g, k: nxt(g, stale), guesses,
                                                 carry_all=lambda gs: needs_all(gs) & (torch.cat(gs)[:, 0] != mask_id))
                    box = {"bc": block_past_key_values}
                    # committed (cached) rows: the block's positions start here, as the plain calls' positions
                    # (from the cache length). Not x_t.shape[1] - block_size: a prompt of exactly block_size
                    # tokens is never prefilled (the checkpoint prefills only `> block_size`), so the cache
                    # then holds block_size rows fewer than x_t before the block (IFEval request 109, plan
                    #.
                    P = 0 if past_key_values is None else past_key_values.get_seq_length()

                    def plain(state, cur=cur, full=full, box=box):
                        if state is cur and full:
                            out = model.forward(input_ids=x_t[:, -block_size:], past_key_values=past_key_values,
                                                **kw)
                            box["bc"] = out.block_past_key_values
                            return _shift(out.logits)[:, start:end]
                        out = model.forward(input_ids=state, past_key_values=past_key_values,
                                            block_past_key_values=box["bc"], replace_position=a, **kw)
                        return _shift(out.logits)

                    def batched(states, full=full, box=box, P=P, a=a, b=b):
                        n = len(states) - 1
                        win = torch.arange(P + a, P + b, device=x_t.device)
                        if full:
                            segs = [{"rows": block_size}] + [
                                {"rows": W, "call": [(0, a), (b, block_size),
                                                     (block_size + j * W, block_size + (j + 1) * W)]}
                                for j in range(n)]
                            pos = torch.cat([torch.arange(P, P + block_size, device=x_t.device), win.repeat(n)])
                            out = model.forward(input_ids=torch.cat([x_t[:, -block_size:], *states[1:]], 1),
                                                past_key_values=past_key_values, position_ids=pos[None],
                                                dlm_segments=segs, **kw)
                            box["bc"] = out.block_past_key_values
                            rest = out.logits[:, block_size:].split(W, dim=1)
                            return [_shift(out.logits[:, :block_size])[:, start:end], *map(_shift, rest)]
                        segs = [{"rows": W, "past": [(0, P + a), (P + b, P + block_size)]}] * (n + 1)
                        out = model.forward(input_ids=torch.cat(states, 1), past_key_values=past_key_values,
                                            block_past_key_values=box["bc"], position_ids=win.repeat(n + 1)[None],
                                            dlm_segments=segs, **kw)
                        return list(map(_shift, out.logits.split(W, dim=1)))

                    logits, calls = driver.run_states(model, [cur, *chain], plain, batched)
                    block_past_key_values = box["bc"]
                    # reached[j]: the window after the real state's step and j accepted guesses. The d + 1
                    # transitions are independent (each its own state and logits): one prep and one apply over
                    # the candidates stacked on dim 0 (row-wise ops: the same values as one at a time). The
                    # reference's next call would run on reached[k - 1]: guess k is accepted while every guess
                    # before it was and reached[k - 1] equals it (needs-a-forward is implied: accept_eq).
                    m = 0
                    if chain:
                        lg = torch.cat(logits, dim=0)
                        x_1, p_1 = prep(lg)
                        reached = nxt(torch.cat([cur, *chain], dim=0), (x_1, p_1))
                        m = driver.leading(driver.read(driver.accept_eq(chain, reached)))
                        new, used = reached[m:m + 1], (x_1[m:m + 1], p_1[m:m + 1])
                    else:
                        used = prep(logits[0])
                        new = nxt(cur, used)
                    if stats is not None:
                        stats.add(len(chain), m, calls)
                    x_t[:, start:end] = new
                    stale = used

        input_ids = x_t

    if stop_token in input_ids[:, original_input_length:]:
        stop_token_idx = (input_ids[:, original_input_length:] == stop_token).nonzero()[0][1]
        input_ids = input_ids[:, :stop_token_idx + original_input_length + 1]
    return input_ids
