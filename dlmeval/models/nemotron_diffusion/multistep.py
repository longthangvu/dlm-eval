"""Nemotron-Labs-Diffusion's `generate` with guessed states.

A copy of the checkpoint's `generate` (modeling_nemotron_labs_diffusion.py, `generate`) for the
runner's case: diffusion mode, `causal_context=True`, temperature 0, a threshold, no thinking budget.
The prefill, the denoising steps, the EOS break and the post-block causal commit are the reference's;
the transition is the checkpoint's own `_get_transfer_index`. The one change: a denoising step may
also carry guesses g_1..g_c of the next states (`dlmeval.run.multistep_driver`), built with the same
transition from the previous step's logits. A guess is accepted while it equals the state the
reference reaches, so the tokens and the step indexes are the reference's. With guesses=0, or on a
model without segment calls (HF eager: each state is its own plain call), the forwards per step are
the reference's.
"""

from __future__ import annotations

import sys

import torch


def _ref(model):
    """The checkpoint's module (its helpers), from the model's own `generate`."""
    return sys.modules[type(model).generate.__module__]


def prep_transfer(ref, logits):
    """The vocabulary-wide part of the checkpoint's `_get_transfer_index` at temperature 0:
    (x0 = argmax, x0_p = its softmax probability, the logits)."""
    x0 = torch.argmax(ref._add_gumbel_noise(logits, temperature=0.0), dim=-1)
    p = ref.F.softmax(logits, dim=-1)
    x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
    return x0, x0_p, logits


def apply_transfer(state, pr, mask_id: int, threshold: float):
    """The rest of `_get_transfer_index` (threshold given) and the commit, from prep_transfer: the same
    topk over the masked positions' confidence (k = the masked count, read once), the first always kept,
    the others dropped below the threshold, as tensor ops instead of a per-position host loop."""
    x0, x0_p, _ = pr
    if state.shape[0] != 1:
        raise ValueError("nemotron multistep: batch 1 only")
    mask_index = state == mask_id
    x0 = torch.where(mask_index, x0, state)
    confidence = torch.where(mask_index, x0_p, -float("inf"))
    k = int(mask_index.sum())  # the reference's num_transfer_tokens (threshold set): topk needs it on the host
    _, select_index = torch.topk(confidence[0], k=k)
    keep = ~(confidence[0, select_index] < threshold)
    keep[:1] = True
    transfer_index = torch.zeros_like(x0, dtype=torch.bool)
    transfer_index[0] = transfer_index[0].scatter(0, select_index, keep)
    return torch.where(transfer_index, x0, state)


def eos_break_rows(block, eos_token_id, mask_id: int):
    """Per row of block [R, L]: the row has an EOS and no mask before it, a [R] bool tensor."""
    if eos_token_id is None:
        return torch.zeros(block.shape[0], dtype=torch.bool, device=block.device)
    eos_mask = block == eos_token_id
    after_eos = eos_mask.cumsum(dim=1).bool()
    mask_before = (block == mask_id) & ~after_eos
    return eos_mask.any(dim=1) & ~mask_before.any(dim=1)


def eos_break_dev(block, eos_token_id, mask_id: int):
    """The reference's in-step EOS break as a 0-d bool tensor: some row has an EOS and no mask before it."""
    return eos_break_rows(block, eos_token_id, mask_id).any()


def _set_diffusion_lm(model, val: bool) -> None:
    for layer in model.encoder.layers:
        if hasattr(layer.self_attn, "diffusion_lm"):
            layer.self_attn.diffusion_lm = val


@torch.no_grad()
def generate(model, prompt_ids: torch.Tensor, max_new_tokens: int, block_length: int, threshold: float,
             eos_token_id: int | None = None, guesses: int = 0, stats=None):
    """Returns (output_ids incl. the prompt, nfe), as the checkpoint's `generate`. nfe counts logical
    forwards: a segment call (or its emulation) counts once."""
    from dlmeval.run import multistep_driver as driver  # noqa: PLC0415

    ref = _ref(model)
    if eos_token_id is None:
        eos_token_id = getattr(model.config, "eos_token_id", None)
    mask_id = model.mask_token_id
    x_accum = prompt_ids.clone()
    B = prompt_ids.shape[0]
    if B != 1:
        raise ValueError("nemotron multistep: batch 1 only")
    assert max_new_tokens % block_length == 0
    num_blocks = max_new_tokens // block_length
    steps_per_block = block_length
    nfe = 0

    _set_diffusion_lm(model, False)
    output = model(prompt_ids, use_cache=True, use_causal_mask=True)
    past_key_values = output.past_key_values
    _set_diffusion_lm(model, True)
    next_token = torch.argmax(output.logits[:, -1, :], dim=-1, keepdim=True)

    def eos_dev(block):  # the reference's in-step EOS break, on a block state, as a 0-d bool tensor (no sync)
        return eos_break_dev(block, eos_token_id, mask_id)

    for num_block in range(num_blocks):
        mask_block = torch.full((B, block_length), mask_id, dtype=prompt_ids.dtype, device=prompt_ids.device)
        mask_block[:, 0] = next_token[:, 0]
        x_accum = torch.cat([x_accum, mask_block], dim=1)
        block_start = prompt_ids.size(1) + num_block * block_length
        block_slice = slice(block_start, block_start + block_length)
        num_transfer_tokens = ref._get_num_transfer_tokens(x_accum[:, block_slice] == mask_id, steps_per_block)

        def prep(logits):  # the vocabulary-wide part of the transition: once per logits tensor
            return prep_transfer(ref, logits)

        def nxt(state, pr, i):  # the reference's transition (`_get_transfer_index`) from prep(logits)
            if threshold is None:  # the reference's own path (not the runner's case)
                mask_idx = state == mask_id
                x0, transfer_idx = ref._get_transfer_index(pr[2], 0.0, mask_idx, state,
                                                           num_transfer_tokens=num_transfer_tokens[:, i])
                return torch.where(transfer_idx, x0, state)
            return apply_transfer(state, pr, mask_id, threshold)

        def plain(state):
            return model(state, past_key_values=past_key_values, use_cache=False).logits

        def batched(states, pkv=past_key_values, start=block_start):
            n = len(states)
            pos = torch.arange(start, start + block_length, device=states[0].device).repeat(n)[None]
            logits = model(torch.cat(states, dim=1), position_ids=pos, past_key_values=pkv, use_cache=False,
                           dlm_segments=[{"rows": block_length}] * n).logits
            return list(logits.split(block_length, dim=1))

        has_mask = lambda s: (s == mask_id).any()  # noqa: E731
        # a state needs the reference's next forward: a mask left and no EOS break (0-d bool tensors)
        needs = lambda s: has_mask(s) & ~eos_dev(s)  # noqa: E731
        i, stale = 0, None  # stale: prep() of the logits of the forward that produced the current state
        cur_x = x_accum[:, block_slice]
        masked = bool(has_mask(cur_x))
        while i < steps_per_block and masked:
            chain = []
            if guesses and stale is not None:
                depth = min(guesses, steps_per_block - 1 - i)
                chain = driver.chain_dev(cur_x, lambda g, k: nxt(g, stale, i + k), depth, carry=needs)
            logits, calls = driver.run_states(model, [cur_x, *chain], plain, batched)
            nfe += 1
            # reached[j]: the state after the real state's step and j accepted guesses. Guess k is accepted
            # while every guess before it was, reached[k - 1] has no EOS break, a mask, a step left, and equals
            # it. The flags, the EOS breaks and the masks are read in one sync.
            # one prep over the candidates' logits stacked on dim 0 (row-wise: the same values as one at a
            # time); the transitions stay per candidate (each topk takes its own state's masked count).
            # Guess k is accepted while every guess before it was, a step is left and reached[k - 1] equals it
            # (no EOS break and a mask left are implied: accept_eq). The flags, the EOS breaks and the masks
            # of every reached state are read in one sync.
            c = len(chain)
            x0, x0_p, lg = prep(torch.cat(logits, dim=0) if c else logits[0])
            preps = list(zip(x0.split(1), x0_p.split(1), lg.split(1))) if c else [(x0, x0_p, lg)]
            reached = torch.cat([nxt(cur_x, preps[0], i)] + [nxt(g, preps[k], i + k)
                                                             for k, g in enumerate(chain, start=1)], dim=0)
            stops = eos_break_rows(reached, eos_token_id, mask_id)
            masks = (reached == mask_id).any(dim=1)
            vals = driver.read(driver.accept_eq(chain, reached), stops, masks) if c else driver.read(stops, masks)
            acc_v, stop_v, mask_v = vals[:c], vals[c:2 * c + 1], vals[2 * c + 1:]
            m = driver.leading([a and i + k < steps_per_block for k, a in enumerate(acc_v, start=1)])
            i += m + 1
            stop, masked = stop_v[m], mask_v[m]
            if stats is not None:
                stats.add(c, m, calls)
            cur_x, stale = reached[m:m + 1], preps[m]
            if stop:
                break
        x_accum[:, block_slice] = cur_x

        _set_diffusion_lm(model, False)
        output = model(x_accum[:, block_slice], past_key_values=past_key_values, use_cache=True,
                       use_causal_mask=True)
        past_key_values = output.past_key_values
        nfe += 1
        _set_diffusion_lm(model, True)
        next_token = torch.argmax(output.logits[:, -1, :], dim=-1, keepdim=True)

        if eos_token_id is not None:
            is_eos = x_accum[:, prompt_ids.size(1):] == eos_token_id
            if is_eos.any(dim=1).all():
                first_eos = is_eos.to(torch.int64).argmax(dim=1)
                return x_accum[:, : prompt_ids.size(1) + first_eos.max().item() + 1], nfe
    return x_accum, nfe
