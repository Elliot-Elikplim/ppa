"""Vocabulary blocks with equal load per GPU, and the static capacity of each block.

What:
  balanced_frequency_blocks(counts, n)  words sorted by frequency and cut into n bins that each hold about 1/n of all
                                        occurrences; returns perm with perm[word] = block * V/n + slot. Each GPU's
                                        vocabulary block then receives about 1/n of the targets.
  scan_capacity(batches, steps, n, ...) the largest block load over the first `steps` steps, times a margin, rounded
                                        up to a multiple of 16: the rows each block receives per step (static shape).
Origin: our research prototype's balanced_frequency_blocks (unchanged algorithm).
"""
from __future__ import annotations

import numpy as np
import torch


def balanced_frequency_blocks(counts: torch.Tensor, n_blocks: int) -> torch.Tensor:
    v = counts.numel()
    vb = v // n_blocks
    order = torch.argsort(counts.double() * (v + 1) - torch.arange(v, dtype=torch.double), descending=True)  # stable
    total = counts.sum().item()
    block_of = torch.empty(v, dtype=torch.long)
    fill = [0] * n_blocks
    cum, b = 0.0, 0
    for w in order.tolist():
        c = counts[w].item()
        if c == 0:
            break
        while b < n_blocks - 1 and (cum >= total * (b + 1) / n_blocks or fill[b] >= vb):
            b += 1
        if fill[b] >= vb:                       # every block holds exactly V/N words
            b = next(i for i in range(n_blocks) if fill[i] < vb)
        block_of[w] = b
        fill[b] += 1
        cum += c
    used = int((counts > 0).sum())
    bi = 0
    for w in order[used:].tolist():             # unused words fill the remaining slots, block by block
        while fill[bi] >= vb:
            bi += 1
        block_of[w] = bi
        fill[bi] += 1
    perm = torch.empty(v, dtype=torch.long)
    slot = [0] * n_blocks
    for w in order.tolist():
        bb = int(block_of[w])
        perm[w] = bb * vb + slot[bb]
        slot[bb] += 1
    return perm


def scan_capacity(batches, steps: int, n: int, vocab_size: int, vocab_perm: torch.Tensor | None,
                  margin: float = 1.1) -> dict:
    vb = vocab_size // n
    perm = None if vocab_perm is None else vocab_perm.numpy()
    load_max = 0
    for k in range(min(steps, batches.steps_per_epoch)):
        _, tgt = batches.get(k)
        t = tgt.reshape(-1) if perm is None else perm[tgt.reshape(-1)]
        load_max = max(load_max, int(np.bincount(t // vb, minlength=n).max()))
    cap = -(-int(load_max * margin) // 16) * 16
    return {"cap": cap, "load_max": load_max, "steps_scanned": min(steps, batches.steps_per_epoch), "margin": margin}
