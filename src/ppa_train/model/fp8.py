"""FP8 matrix multiply for training (the vocabulary head): y = x @ w.T in FP8, forward and backward.

What: `fp8_matmul_t(x [M, K], w [N, K])` -> [M, N] bf16. Tensorwise recipe (as in Transformer Engine and torchao):
one scale per tensor, e4m3 for activations and weights, e5m2 for gradients; each operand is converted to FP8 once per
step and the backward reuses the forward's FP8 copies. Accumulation is fp32 on the tensor cores.
Why: measured on 8 x H100 (receipt receipts/V4-S3_SHARD_FP8_HEAD_8GPU_H100): 3.68M -> 3.90M unique tokens/s, with
quality at 1x tokens inside the 0.02-nat bound (V4-S3_FP8_HEAD_CHECK_V2_H100). A row-wise recipe was measured too and
gave no speed gain, so it is not carried here.
Inputs: CUDA tensors on a GPU with FP8 tensor cores (compute capability 8.9+); K and N multiples of 16 (M is padded).
Errors: RuntimeError on a device without FP8 (no silent fallback); ValueError for shapes FP8 cannot take.
LOSSY: about 4% relative error per output element against bf16.
"""
from __future__ import annotations

import torch

E4M3_MAX = 448.0
E5M2_MAX = 57344.0


def _formats(device=None):
    """(forward FP8 dtype, its max, gradient FP8 dtype, its max) for this GPU. AMD MI300-series (gfx94x) tensor cores
    use the "fnuz" FP8 variants (e4m3 max 240); NVIDIA and newer AMD GPUs use the OCP formats (e4m3 max 448)."""
    if torch.version.hip is not None:
        arch = torch.cuda.get_device_properties(device or torch.cuda.current_device()).gcnArchName
        if arch.startswith("gfx94"):
            return torch.float8_e4m3fnuz, 240.0, torch.float8_e5m2fnuz, 57344.0
    return torch.float8_e4m3fn, E4M3_MAX, torch.float8_e5m2, E5M2_MAX


def fp8_supported(device=None) -> bool:
    if not torch.cuda.is_available() or not hasattr(torch, "_scaled_mm"):
        return False
    d = torch.device(device) if device is not None else torch.device("cuda")
    return d.type == "cuda" and torch.cuda.get_device_capability(d) >= (8, 9)


def quantize_tensor(x: torch.Tensor, dtype, max_val: float, scale_mult: float = 1.0):
    """x -> (FP8 x / scale, fp32 scalar scale). `scale_mult` exists for the negative control only."""
    scale = x.detach().abs().amax().float().clamp_min(1e-12) / max_val
    q = (x.float() / scale).clamp(-max_val, max_val).to(dtype)
    return q, scale * scale_mult


def _pad_rows(x: torch.Tensor, mult: int = 16) -> torch.Tensor:
    r = (-x.shape[0]) % mult
    return x if r == 0 else torch.cat([x, x.new_zeros(r, *x.shape[1:])])


class _FP8MatmulT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, scale_mult: float):
        m = x.shape[0]
        f_fwd, max_fwd, f_grad, max_grad = _formats(x.device)
        qx, sx = quantize_tensor(_pad_rows(x), f_fwd, max_fwd, scale_mult)
        qw, sw = quantize_tensor(w, f_fwd, max_fwd)
        y = torch._scaled_mm(qx, qw.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)[:m]
        ctx.save_for_backward(qx, sx, qw, sw)
        ctx.m, ctx.x_dtype, ctx.w_dtype, ctx.grad_fmt = m, x.dtype, w.dtype, (f_grad, max_grad)
        return y

    @staticmethod
    def backward(ctx, gy):
        qx, sx, qw, sw = ctx.saved_tensors
        qg, sg = quantize_tensor(_pad_rows(gy.contiguous()), *ctx.grad_fmt)
        gx = torch._scaled_mm(qg, qw.t().contiguous().t(), scale_a=sg, scale_b=sw,          # [M, N] @ [N, K]
                              out_dtype=torch.bfloat16)[:ctx.m].to(ctx.x_dtype)
        gw = torch._scaled_mm(qg.t().contiguous(), qx.t().contiguous().t(), scale_a=sg, scale_b=sx,  # [N, M] @ [M, K]
                              out_dtype=torch.bfloat16).to(ctx.w_dtype)
        return gx, gw, None


def fp8_matmul_t(x: torch.Tensor, w: torch.Tensor, scale_mult: float = 1.0) -> torch.Tensor:
    if not fp8_supported(x.device):
        raise RuntimeError("FP8 matmul needs a CUDA GPU with FP8 tensor cores (compute capability 8.9+)")
    if x.shape[1] % 16 or w.shape[0] % 16:
        raise ValueError(f"K ({x.shape[1]}) and N ({w.shape[0]}) must be multiples of 16")
    return _FP8MatmulT.apply(x, w, scale_mult)
