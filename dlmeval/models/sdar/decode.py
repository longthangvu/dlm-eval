"""SDAR block-diffusion decoding, from the SDAR repo's `generate.py` (JetAstra/SDAR @ SDAR_COMMIT,
`block_diffusion_generate`), `low_confidence_dynamic` remasking only.

Differences (README.md): greedy instead of multinomial sampling (the SDAR paper's "(G) greedy"
setting: token = argmax, token_prob = its probability); batch 1; returns the generated ids cut after
the first stop token, and the number of forwards. The `store_kv` keyword is the SDAR modeling
code's own switch between scoring a block and committing its KV.

In-block forwards (denoising steps and the commit) get their attention mask as a host (CPU) tensor
(`host_block_mask`). SDARAttention.forward (modeling_sdar.py:275-276, pinned snapshot) tests
`torch.all(attention_mask)` in every one of its 28 layers to pick the decoding branch; on a device
mask that is a host sync per layer, inside the forward, so the host cannot run ahead of the GPU. The in-block mask is all ones by
construction (block-causal: block b attends to blocks 0..b), the decoding branch never reads it
(unmasked flash/SDPA over cache + block), and a CPU torch.all needs no device sync, so the decoded
tokens are unchanged. Prefill keeps the device block-causal mask: its branch uses it.

`merge_commit=True`:
the commit forward of a finished block k is folded into block k+1's first denoising step. That
step runs one forward over the 2B rows cat(block k, block k+1) at positions [k*B, (k+2)*B), with
`store_kv=True` and the block-causal mask rows for both blocks (device mask: not all ones, so
SDAR's masked SDPA branch applies it). The cache is then cropped to (k+1)*B rows, so block k's K/V
is committed and block k+1's is not; the step uses block k+1's logits. Rows see exactly what they
see in the two separate forwards, so only rounding (GEMM shapes, attention branch) differs. A
finished block followed by the stop criterion, and the last block, need no commit at all.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache

SDAR_COMMIT = "4c2749ba103448f45520e8411533710a1e66574d"


def host_block_mask(num_block: int, block_length: int) -> torch.Tensor:
    """The in-block attention mask of block `num_block`, on the host: all ones, [1, B, (num_block+1)*B] (the
    rows of block num_block in the block-causal mask see blocks 0..num_block). See the module docstring."""
    return torch.ones(1, block_length, (num_block + 1) * block_length, dtype=torch.bool)


def get_num_transfer_tokens(block_length, steps):
    base = block_length // steps
    remainder = block_length % steps
    num_transfer_tokens = torch.zeros(steps, dtype=torch.int64) + base
    num_transfer_tokens[:remainder] += 1
    return num_transfer_tokens


def greedy_tokens(logits):
    probs = F.softmax(logits.float(), dim=-1)
    token_prob, token = probs.max(dim=-1)
    return token, token_prob


def transition(cur_x, x0, x0_p, step, num_transfer_tokens, confidence_threshold, mask_id):
    """The loop's commit rule for one denoising step (low_confidence_dynamic): the next block state."""
    mask_index = (cur_x == mask_id)
    confidence = torch.where(mask_index, x0_p, -torch.inf)
    transfer_index = torch.zeros_like(x0, dtype=torch.bool)
    for j in range(confidence.shape[0]):
        high_conf_mask = confidence[j] > confidence_threshold
        num_high_confidence = high_conf_mask.sum()
        if num_high_confidence >= num_transfer_tokens[step]:
            transfer_index[j] = high_conf_mask
        else:
            _, idx = torch.topk(confidence[j], num_transfer_tokens[step])
            transfer_index[j, idx] = True
    out = cur_x.clone()
    out[transfer_index] = x0[transfer_index]
    return out


def transition_rows(cur_x, x0, x0_p, ns, confidence_threshold, mask_id):
    """`transition` on the device, with no host sync, for the rows of cur_x [R, L]: row j
    transfers num_transfer_tokens = ns[j] (host ints). Both branches (the high-confidence set and the same
    topk) are built and one is picked with torch.where; the commit is a torch.where. Rows with equal n share
    one topk over dim 1 (row-wise: each row gets what its own topk gives). Same values as `transition`."""
    mask_index = (cur_x == mask_id)
    confidence = torch.where(mask_index, x0_p, -torch.inf)
    high = confidence > confidence_threshold
    if len(set(ns)) == 1:
        groups = [(int(ns[0]), None)]
    else:
        groups = [(n, torch.tensor([j for j, v in enumerate(ns) if v == n], device=cur_x.device))
                  for n in sorted(set(int(v) for v in ns))]
    transfer_index = torch.zeros_like(high)
    for n, rows in groups:
        conf, hi = (confidence, high) if rows is None else (confidence[rows], high[rows])
        _, idx = torch.topk(conf, n, dim=1)
        top = torch.zeros_like(hi).scatter(1, idx, torch.ones_like(idx, dtype=torch.bool))
        pick = torch.where(hi.sum(dim=1, keepdim=True) >= n, hi, top)
        if rows is None:
            transfer_index = pick
        else:
            transfer_index[rows] = pick
    return torch.where(transfer_index, x0, cur_x)


def transition_dev(cur_x, x0, x0_p, step, num_transfer_tokens, confidence_threshold, mask_id):
    """`transition` on the device, with no host sync: transition_rows with every row at this step's count
    (num_transfer_tokens is a host tensor: no device sync)."""
    n = int(num_transfer_tokens[step])
    return transition_rows(cur_x, x0, x0_p, [n] * cur_x.shape[0], confidence_threshold, mask_id)


@torch.no_grad()
def block_diffusion_generate(model, input_ids, mask_id, gen_length=128, block_length=4, denoising_steps=4,
                             confidence_threshold=0.9, stopping_criteria_idx=None, merge_commit=False,
                             guesses=0, stats=None, ours=False):
    """guesses: each denoising step after a block's first
    also carries up to `guesses` guessed later block states, built from the previous step's predictions
    with `transition`; a guess whose state the loop reaches gives that state's step for free (see
    dlmeval.run.multistep_driver). On the bare stack they run as one segment call; elsewhere as separate
    calls, the exact reference. 0: the reference loop, unchanged. `stats`: a driver.Stats to fill."""
    model.eval()
    prompt_length = input_ids.shape[1]
    past_key_values = DynamicCache()
    nfe = 0

    num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
    total_length = num_blocks * block_length

    block_mask = torch.tril(torch.ones(num_blocks, num_blocks, device=model.device))
    block_diffusion_attention_mask = block_mask.repeat_interleave(block_length, dim=0)\
                                               .repeat_interleave(block_length, dim=1).unsqueeze(0)
    position_ids = torch.arange(total_length, device=model.device).unsqueeze(0)

    x = torch.full((1, total_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :prompt_length] = input_ids
    prefill_blocks = prompt_length // block_length
    prefill_length = prefill_blocks * block_length

    if prefill_length > 0:
        cur_x = x[:, :prefill_length]
        cur_attn_mask = block_diffusion_attention_mask[:, :prefill_length, :prefill_length]
        cur_position_ids = position_ids[:, :prefill_length]
        model(cur_x, attention_mask=cur_attn_mask, position_ids=cur_position_ids,
              past_key_values=past_key_values, use_cache=True, store_kv=True)
        nfe += 1

    num_transfer_tokens = get_num_transfer_tokens(block_length, denoising_steps)

    pending = None  # merge_commit: the finished, uncommitted previous block (its ids), else None
    for num_block in range(prefill_blocks, num_blocks):
        cur_x = x[:, num_block * block_length:(num_block + 1) * block_length].clone()
        cur_attn_mask = host_block_mask(num_block, block_length)  # == the device mask's block rows (all ones)
        cur_position_ids = position_ids[:, num_block * block_length:(num_block + 1) * block_length]
        if guesses or ours:  # ours: the guessed-block loop even at d = 0 (the identity check)
            cur_x, nfe, pending = _guessed_block(model, cur_x, cur_attn_mask, cur_position_ids, past_key_values, nfe,
                                                 pending, num_block, num_blocks, block_length, denoising_steps,
                                                 num_transfer_tokens, confidence_threshold, mask_id, merge_commit,
                                                 block_diffusion_attention_mask, position_ids, guesses, stats)
            x[:, num_block * block_length:(num_block + 1) * block_length] = cur_x
            if stopping_criteria_idx is not None and any(s in x[:, prompt_length:] for s in stopping_criteria_idx):
                break
            continue
        for step in range(denoising_steps + 1):
            mask_index = (cur_x == mask_id)
            if mask_index.sum() == 0:
                if merge_commit and num_block + 1 < num_blocks:
                    pending = cur_x.clone()  # committed by the next block's first forward
                    break
                if not merge_commit:
                    model(cur_x, attention_mask=cur_attn_mask, position_ids=cur_position_ids,
                          past_key_values=past_key_values, use_cache=True, store_kv=True)
                    nfe += 1
                break
            if pending is not None:
                logits = _merged_forward(model, pending, cur_x, past_key_values, block_diffusion_attention_mask,
                                         position_ids, num_block, block_length)
                pending = None
            else:
                logits = model(cur_x, attention_mask=cur_attn_mask, position_ids=cur_position_ids,
                               past_key_values=past_key_values, use_cache=True, store_kv=False).logits
            nfe += 1
            x0, x0_p = greedy_tokens(logits)
            confidence = torch.where(mask_index, x0_p, -torch.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(confidence.shape[0]):
                high_conf_mask = confidence[j] > confidence_threshold
                num_high_confidence = high_conf_mask.sum()
                if num_high_confidence >= num_transfer_tokens[step]:
                    transfer_index[j] = high_conf_mask
                else:
                    _, idx = torch.topk(confidence[j], num_transfer_tokens[step])
                    transfer_index[j, idx] = True
            cur_x[transfer_index] = x0[transfer_index]

        x[:, num_block * block_length:(num_block + 1) * block_length] = cur_x
        if stopping_criteria_idx is not None and any(stop_idx in x[:, prompt_length:] for stop_idx in stopping_criteria_idx):
            break

    return x, nfe


def _guessed_block(model, cur_x, cur_attn_mask, cur_position_ids, past_key_values, nfe, pending, num_block,
                   num_blocks, block_length, denoising_steps, num_transfer_tokens, confidence_threshold, mask_id,
                   merge_commit, block_mask, position_ids, guesses, stats):
    """One block of the reference loop with guessed states (see block_diffusion_generate). Same forwards
    as the reference except that a step may carry guesses; step indexes, commits and the fold follow
    the reference exactly. Returns (block ids, nfe, pending)."""
    from dlmeval.run import multistep_driver as driver  # noqa: PLC0415

    if cur_x.shape[0] != 1:  # the candidates are stacked on dim 0
        raise ValueError("sdar guesses: batch 1 only")

    def nxt(state, pred, step):
        return transition_dev(state, pred[0], pred[1], step, num_transfer_tokens, confidence_threshold, mask_id)

    def plain(state):
        return model(state, attention_mask=cur_attn_mask, position_ids=cur_position_ids,
                     past_key_values=past_key_values, use_cache=True, store_kv=False).logits

    def batched(states):
        n = len(states)
        logits = model(torch.cat(states, dim=1), position_ids=cur_position_ids.repeat(1, n),
                       past_key_values=past_key_values, use_cache=True, store_kv=False,
                       dlm_segments=[{"rows": block_length}] * n).logits
        return list(logits.split(block_length, dim=1))

    has_mask = lambda s: (s == mask_id).any()  # noqa: E731  (a 0-d bool tensor)
    step, stale = 0, None  # stale: the predictions of the forward that produced cur_x
    masked = bool(has_mask(cur_x))
    while step <= denoising_steps:
        if not masked:
            if merge_commit and num_block + 1 < num_blocks:
                pending = cur_x.clone()
            elif not merge_commit:
                model(cur_x, attention_mask=cur_attn_mask, position_ids=cur_position_ids,
                      past_key_values=past_key_values, use_cache=True, store_kv=True)
                nfe += 1
            break
        chain = []
        if pending is not None:  # the block's first forward: the fold, no guesses
            logits, calls = [_merged_forward(model, pending, cur_x, past_key_values, block_mask, position_ids,
                                             num_block, block_length)], 1
            pending = None
        else:
            if stale is not None:
                depth = min(guesses, denoising_steps - step)
                chain = driver.chain_dev(cur_x, lambda g, k: nxt(g, stale, step + k), depth, carry=has_mask)
            logits, calls = driver.run_states(model, [cur_x, *chain], plain, batched)
        nfe += 1
        # reached[j]: the state after the real state's step and j accepted guesses. The d + 1 transitions are
        # independent (each its own state and logits): one greedy_tokens and one transition_rows over the
        # candidates stacked on dim 0. Guess k is accepted while every guess before it was, a step is left
        # and reached[k - 1] equals it (has-a-mask is implied: accept_eq); one read for the flags and the
        # masks. Past the last step index no mask is left (the steps transfer the whole block), so no guess
        # there is accepted (the reference would index past num_transfer_tokens); such a row keeps its state.
        c, last = len(chain), min(denoising_steps, len(num_transfer_tokens) - 1)
        tok, prob = greedy_tokens(torch.cat(logits, dim=0) if c else logits[0])
        states = torch.cat([cur_x, *chain], dim=0) if c else cur_x
        live = [0] + [k for k in range(1, c + 1) if step + k <= last]  # row 0: the real step, as the reference
        ns = [int(num_transfer_tokens[step + k]) for k in live]
        if len(live) == c + 1:
            reached = transition_rows(states, tok, prob, ns, confidence_threshold, mask_id)
        else:
            rows = torch.tensor(live, device=states.device)
            reached = states.clone()
            reached[rows] = transition_rows(states[rows], tok[rows], prob[rows], ns, confidence_threshold,
                                            mask_id)
        masks = (reached == mask_id).any(dim=1)
        if c:
            vals = driver.read(driver.accept_eq(chain, reached), masks)
            m = driver.leading([a and step + k <= last for k, a in enumerate(vals[:c], start=1)])
        else:
            vals, m = driver.read(masks), 0
        if stats is not None:
            stats.add(c, m, calls)
        step += m + 1
        cur_x, stale, masked = reached[m:m + 1], (tok[m:m + 1], prob[m:m + 1]), vals[c + m]
    return cur_x, nfe, pending


def _merged_forward(model, prev_x, cur_x, past_key_values, block_mask, position_ids, num_block, block_length):
    """One forward over cat(block num_block-1, block num_block): commits the previous block's K/V and
    returns the current block's logits (see the module docstring)."""
    lo, hi = (num_block - 1) * block_length, (num_block + 1) * block_length
    logits = model(torch.cat([prev_x, cur_x], dim=1), attention_mask=block_mask[:, lo:hi, :hi],
                   position_ids=position_ids[:, lo:hi], past_key_values=past_key_values, use_cache=True,
                   store_kv=True).logits
    past_key_values.crop(num_block * block_length)
    return logits[:, block_length:]


def block_logits(model, ids: list[int], block_length: int) -> torch.Tensor:
    """One forward over `ids` (a whole number of blocks) under the block-causal mask, for scoring."""
    n = len(ids) // block_length
    mask = torch.tril(torch.ones(n, n, device=model.device)).repeat_interleave(block_length, 0)\
        .repeat_interleave(block_length, 1).unsqueeze(0)
    x = torch.tensor([ids], device=model.device)
    pos = torch.arange(len(ids), device=model.device).unsqueeze(0)
    return model(x, attention_mask=mask, position_ids=pos, use_cache=False).logits[0]
