"""Optimizer, learning-rate schedule and gradient clipping for a sharded model.

What: build_optimizer(model, rc) AdamW (decay on matrices, none on norm weights); lr_at(step, rc) linear warmup then
cosine to min_lr_ratio x lr; clip_global(params, max_norm) clips by the norm over ALL shares (each rank holds
different parameters, so the squared norms are summed across ranks before the scale is applied).
"""
from __future__ import annotations

import math

import torch

from ..parallel.collectives import group_active


def build_optimizer(model: torch.nn.Module, rc) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    fused = all(p.is_cuda for p in model.parameters())
    return torch.optim.AdamW([{"params": decay, "weight_decay": rc.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=rc.lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)


def lr_at(step: int, rc) -> float:
    if step < rc.warmup_steps:
        return rc.lr * (step + 1) / rc.warmup_steps
    progress = min(1.0, (step - rc.warmup_steps) / max(1, rc.steps - rc.warmup_steps))
    return rc.lr * (rc.min_lr_ratio + (1 - rc.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def clip_global(params, max_norm: float) -> torch.Tensor:
    grads = [p.grad for p in params if p.grad is not None]
    # fused per-tensor norms (a few kernels, as torch.nn.utils.clip_grad_norm_ does), not one reduction per tensor:
    # measured 2.33 ms per step with the per-tensor version on one H100 (receipt V1-P0_STEP_PROFILE)
    sq = torch.stack(torch._foreach_norm(grads, 2.0)).float().pow(2).sum()
    if group_active():
        torch.distributed.all_reduce(sq)
    norm = sq.sqrt()
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(grads, scale.to(grads[0].dtype))
    return norm
