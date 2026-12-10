"""Building blocks shared by the models: RMSNorm, rotary position embedding, attention inside documents.

What: `rms_norm(x, weight, eps)`; `rope_tables(seq, head_dim, base, device, dtype)` -> (cos, sin) [seq, head_dim/2];
`apply_rope(x [B, T, H, hd], cos, sin)`; `doc_causal_attention(q, k, v [B, T, H, hd], doc_len)` causal attention
inside each document of `doc_len` tokens (PyTorch scaled_dot_product_attention picks the kernel).
Errors: ValueError when the sequence is not a whole number of documents.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def rope_tables(seq_len: int, head_dim: int, base: float, device, dtype):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float64) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float64), inv)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def rope_tables_2d(prefix: int, side: int, head_dim: int, base: float, device, dtype):
    """2D rotary positions for `prefix` caption tokens followed by a side x side grid of patches (row-major), in the
    same [T, head_dim / 2] form as rope_tables, so every attention path uses it unchanged.

    The rotation pairs are split in two: the first half turn with the patch's row, the second half with its column
    (as in Hunyuan-DiT, FiT and Lumina), so "the patch below" is the same relation at any picture size. Caption
    tokens get angle 0 (no rotation), as Flux does for its text tokens. Needs head_dim divisible by 4."""
    if head_dim % 4:
        raise ValueError(f"2D rotary positions need head_dim divisible by 4, got {head_dim}")
    quarter = head_dim // 4
    inv = 1.0 / (base ** (torch.arange(0, quarter, device=device, dtype=torch.float64) * 2 / (head_dim // 2)))
    rows = torch.arange(side, device=device, dtype=torch.float64).repeat_interleave(side)
    cols = torch.arange(side, device=device, dtype=torch.float64).repeat(side)
    grid = torch.cat([torch.outer(rows, inv), torch.outer(cols, inv)], dim=1)          # [side^2, head_dim / 2]
    angles = torch.cat([grid.new_zeros(prefix, head_dim // 2), grid], dim=0)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def qk_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """QK-normalisation (as in SD3): RMS-normalise each head's query or key vector over its last dimension. No
    learned scale, so it is exact to split across shares (each share normalises its own heads)."""
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def doc_causal_attention(q, k, v, doc_len: int) -> torch.Tensor:
    b, t, h, hd = q.shape
    if t % doc_len:
        raise ValueError(f"sequence length {t} must be a multiple of doc_len {doc_len}")
    nd = t // doc_len

    def split(z):
        return z.reshape(b * nd, doc_len, h, hd).transpose(1, 2)

    out = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=True)
    return out.transpose(1, 2).reshape(b, t, h, hd)
