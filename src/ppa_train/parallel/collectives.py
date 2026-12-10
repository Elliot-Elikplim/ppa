"""Collectives between the N shares (one process per GPU, torch.distributed).

What: `group_active()` says whether there is more than one process; `sum_across(x)` all-reduces with a gradient that
is also summed (both ranks' terms reach every rank); `sum_values(x)` all-reduces in the forward pass and passes the
gradient through unchanged (Megatron-LM's "g" operator: Shoeybi et al., 2019, section 3), for values each rank
computed a separate part of.
Inputs: tensors on the rank's device. Outputs: new tensors (functional collectives, so torch.compile traces them).
With one process, both are plain copies, so the single-process reference shares these code paths.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol


def group_active() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _all_reduce(t: torch.Tensor) -> torch.Tensor:
    return funcol.wait_tensor(funcol.all_reduce(t.contiguous(), "sum", dist.group.WORLD.group_name))


class _SumValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return _all_reduce(x) if group_active() else x.clone()

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad


def sum_values(x: torch.Tensor) -> torch.Tensor:
    """Forward: sum over ranks. Backward: identity (each rank owns one term of the sum)."""
    return _SumValues.apply(x)


def sum_across(x: torch.Tensor) -> torch.Tensor:
    """Forward: sum over ranks. Backward: sum over ranks (the summed value feeds every rank's computation)."""
    if not group_active():
        return x.clone()
    from torch.distributed.nn.functional import all_reduce
    return all_reduce(x)
