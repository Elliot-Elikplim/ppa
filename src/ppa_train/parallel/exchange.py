"""The all-to-all exchange between shares, in three modes.

What: `exchange(send, n, mode)` sends block j of `send` [n * rows, ...] to rank j and returns the blocks received, in
source order.
Modes: "real" exact (the default and the production mode); "fp8" the payload as FP8 e4m3 with one scale per row
piece, gradient exact (LOSSY; measured on 8 x H100 it saved 1.5% and stays off); "local" no exchange at all, same
shapes and work (MEASUREMENT ONLY: results are wrong by design; real minus local is the cost of communication).
Errors: ValueError for an unknown mode.
"""
from __future__ import annotations

import torch
import torch.distributed as dist

COMM_MODES = ("real", "fp8", "local")
EXCHANGE_IMPLS = ("autograd", "functional")


class _AllToAllFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, send, n: int):
        rows = send.view(n, -1, send.shape[-1])
        amax = rows.abs().amax(-1, keepdim=True).float().clamp_min(1e-12)
        scale = amax / 448.0
        q = (rows.float() / scale).to(torch.float8_e4m3fn)
        qr = torch.empty_like(q.view(torch.uint8))
        dist.all_to_all_single(qr, q.view(torch.uint8).contiguous())
        sr = torch.empty_like(scale)
        dist.all_to_all_single(sr, scale.contiguous())
        return (qr.view(torch.float8_e4m3fn).float() * sr).to(send.dtype).view_as(send)

    @staticmethod
    def backward(ctx, grad):
        out = torch.empty_like(grad)
        dist.all_to_all_single(out, grad.contiguous())
        return out, None


def exchange(send: torch.Tensor, n: int, mode: str = "real", impl: str = "autograd") -> torch.Tensor:
    """impl (real mode only): "autograd" torch.distributed.nn's all-to-all (an in-place collective: torch.compile
    splits its graph at every call); "functional" the functional all-to-all with autograd, which torch.compile traces
    into one graph and which runs asynchronously until its result is used (so independent work can overlap it)."""
    if n == 1 and mode == "real":          # one share: the all-to-all sends everything to itself
        return send.clone()
    if mode == "real" and impl == "functional":
        import torch.distributed._functional_collectives as funcol
        return funcol.all_to_all_single_autograd(send, None, None, dist.group.WORLD.group_name)
    if mode == "real":
        from torch.distributed.nn.functional import all_to_all_single
        return all_to_all_single(torch.empty_like(send), send)
    if mode == "fp8":
        return _AllToAllFP8.apply(send, n)
    if mode == "local":
        return send.clone()
    raise ValueError(f"mode must be one of {COMM_MODES}")
